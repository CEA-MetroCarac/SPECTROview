# spectroview/ai_features/stt/m_vad_segmenter.py
"""Pure-NumPy adaptive Voice Activity Detection (VAD) and streaming segmenter.

Operates on 16 kHz mono ``float32`` audio chunks and emits complete speech
segments whenever trailing silence reaches the configured timeout (default
``0.8 s``, gently relaxed after ``8.0 s`` of fluent speech) or when continuous
speech exceeds the maximum segment duration (default ``15.0 s``).

Forced continuous-speech splits search a 3 s window using a 150 ms smoothed
energy minimum (avoiding 30 ms word-internal stop-consonant closures) and
retain 3 s of left acoustic context so downstream Zipformer-TDT decoding
preserves word continuity without losing clauses or duplicating words.

This module belongs strictly to the Model layer: it performs no Qt imports.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from spectroview.ai_features.stt.m_audio_preprocess import (
    TARGET_SAMPLE_RATE,
    is_speech_present,
)


@dataclass
class VADConfig:
    """Configurable parameters controlling adaptive VAD and segmentation."""

    sample_rate: int = TARGET_SAMPLE_RATE
    frame_ms: int = 30
    silence_duration_sec: float = 0.8
    min_speech_duration_sec: float = 0.25
    max_segment_duration_sec: float = 15.0
    soft_segment_duration_sec: float = 8.0
    min_relaxed_silence_sec: float = 0.35
    pre_speech_pad_sec: float = 0.25
    post_speech_pad_sec: float = 0.15
    split_left_context_sec: float = 3.0
    min_energy_threshold: float = 0.0035
    noise_multiplier: float = 2.6
    release_multiplier: float = 1.7
    noise_alpha: float = 0.05
    noise_alpha_down: float = 0.08
    noise_alpha_up: float = 0.008
    speech_hangover_frames: int = 2

    def clamped(self) -> VADConfig:
        """Return a copy with user-configurable durations clamped to safe bounds."""
        max_seg = max(3.0, min(38.0, float(self.max_segment_duration_sec)))
        soft_seg = max(1.5, min(max_seg - 0.5, float(self.soft_segment_duration_sec)))
        return VADConfig(
            sample_rate=max(8000, int(self.sample_rate)),
            frame_ms=max(10, min(100, int(self.frame_ms))),
            silence_duration_sec=max(0.3, min(3.0, float(self.silence_duration_sec))),
            min_speech_duration_sec=max(0.1, min(2.0, float(self.min_speech_duration_sec))),
            max_segment_duration_sec=max_seg,
            soft_segment_duration_sec=soft_seg,
            min_relaxed_silence_sec=max(0.25, min(1.5, float(self.min_relaxed_silence_sec))),
            pre_speech_pad_sec=max(0.0, min(1.0, float(self.pre_speech_pad_sec))),
            post_speech_pad_sec=max(0.0, min(0.8, float(self.post_speech_pad_sec))),
            split_left_context_sec=max(0.0, min(4.0, float(self.split_left_context_sec))),
            min_energy_threshold=max(0.001, float(self.min_energy_threshold)),
            noise_multiplier=max(1.2, float(self.noise_multiplier)),
            release_multiplier=max(1.0, float(self.release_multiplier)),
            noise_alpha=max(0.005, min(0.5, float(self.noise_alpha))),
            noise_alpha_down=max(0.005, min(0.5, float(self.noise_alpha_down))),
            noise_alpha_up=max(0.001, min(0.2, float(self.noise_alpha_up))),
            speech_hangover_frames=max(1, int(self.speech_hangover_frames)),
        )


class VADSegmenter:
    """Adaptive energy-based VAD with bounded pre-speech ring buffer and left context."""

    def __init__(self, config: Optional[VADConfig] = None) -> None:
        self.config = (config or VADConfig()).clamped()
        sr = self.config.sample_rate
        self._frame_samples = max(160, int(round(sr * self.config.frame_ms / 1000.0)))
        self._silence_frames_limit = max(
            1, int(round(self.config.silence_duration_sec * 1000.0 / self.config.frame_ms))
        )
        self._min_relaxed_silence_frames = max(
            1, int(round(self.config.min_relaxed_silence_sec * 1000.0 / self.config.frame_ms))
        )
        self._soft_segment_frames = max(
            5, int(round(self.config.soft_segment_duration_sec * 1000.0 / self.config.frame_ms))
        )
        self._min_speech_frames = max(
            1, int(round(self.config.min_speech_duration_sec * 1000.0 / self.config.frame_ms))
        )
        self._max_segment_frames = max(
            10, int(round(self.config.max_segment_duration_sec * 1000.0 / self.config.frame_ms))
        )
        self._pre_pad_frames = max(
            0, int(round(self.config.pre_speech_pad_sec * 1000.0 / self.config.frame_ms))
        )
        self._post_pad_frames = max(
            0, int(round(self.config.post_speech_pad_sec * 1000.0 / self.config.frame_ms))
        )
        self._flush_min_speech_frames = max(
            1, int(round(0.15 * 1000.0 / self.config.frame_ms))
        )
        self._split_search_frames = max(
            5, int(round(3.0 * 1000.0 / self.config.frame_ms))
        )
        self._split_left_context_samples = max(
            0, int(round(self.config.split_left_context_sec * sr))
        )
        self._stationary_win_frames = max(
            10, int(round(0.6 * 1000.0 / self.config.frame_ms))
        )
        self._ambient_recover_min_frames = max(
            self._stationary_win_frames, int(round(2.5 * 1000.0 / self.config.frame_ms))
        )

        self._pre_ring: deque[np.ndarray] = deque(maxlen=max(1, self._pre_pad_frames))
        self._pending: np.ndarray = np.empty(0, dtype=np.float32)
        self._active_frames: list[np.ndarray] = []
        self._active_rms: list[float] = []
        self._next_left_context: np.ndarray = np.empty(0, dtype=np.float32)

        self._in_speech = False
        self._noise_floor = 0.0025
        self._onset_streak = 0
        self._speech_frames_count = 0
        self._trailing_silence_frames = 0
        self._visual_level = 0.0

    @property
    def is_speech_active(self) -> bool:
        """``True`` when the segmenter currently detects active speech."""
        return self._in_speech

    @property
    def visual_level(self) -> float:
        """Normalized amplitude in ``[0.0, 1.0]`` for driving live waveform UI."""
        return self._visual_level

    @property
    def noise_floor(self) -> float:
        """Current adaptive background noise floor (RMS)."""
        return self._noise_floor

    @property
    def active_duration_sec(self) -> float:
        """Current duration of buffered active speech in seconds."""
        if not self._in_speech or not self._active_frames:
            return 0.0
        return (len(self._active_frames) * self.config.frame_ms) / 1000.0

    def reset(self) -> None:
        """Clear all audio buffers and segment tracking state."""
        self._pre_ring.clear()
        self._pending = np.empty(0, dtype=np.float32)
        self._active_frames.clear()
        self._active_rms.clear()
        self._next_left_context = np.empty(0, dtype=np.float32)
        self._in_speech = False
        self._onset_streak = 0
        self._speech_frames_count = 0
        self._trailing_silence_frames = 0
        self._visual_level = 0.0

    def _clear_active(self, *, clear_context: bool = True) -> None:
        self._active_frames.clear()
        self._active_rms.clear()
        if clear_context:
            self._next_left_context = np.empty(0, dtype=np.float32)
        self._in_speech = False
        self._onset_streak = 0
        self._speech_frames_count = 0
        self._trailing_silence_frames = 0

    def _compute_visual_level(self, rms: float) -> float:
        floor = self._noise_floor
        # Scale relative to noise floor so steady ambient hum stays near flat.
        excess = max(0.0, rms - floor * 1.15)
        span = max(0.08, floor * 6.0)
        return float(min(1.0, (excess / span) ** 0.72))

    def _thresholds(self) -> tuple[float, float]:
        cfg = self.config
        onset = max(cfg.min_energy_threshold, self._noise_floor * cfg.noise_multiplier)
        release = max(cfg.min_energy_threshold * 0.65, self._noise_floor * cfg.release_multiplier)
        return onset, release

    def _effective_silence_frames_limit(self) -> int:
        """Relax required pause length gently once speech exceeds soft_segment_duration_sec."""
        n = len(self._active_frames)
        base_limit = self._silence_frames_limit
        if n <= self._soft_segment_frames:
            return base_limit
        relaxed = min(base_limit, self._min_relaxed_silence_frames)
        if relaxed >= base_limit:
            return base_limit
        span = max(1, self._max_segment_frames - self._soft_segment_frames)
        ratio = min(1.0, float(n - self._soft_segment_frames) / float(span))
        return max(relaxed, int(round(base_limit - ratio * (base_limit - relaxed))))

    def _update_noise_floor(self, rms: float) -> None:
        """Asymmetric noise-floor update resisting upward poisoning from soft speech."""
        cfg = self.config
        if rms < self._noise_floor:
            alpha = cfg.noise_alpha_down
            self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms
        elif rms <= self._noise_floor * 1.6:
            alpha = cfg.noise_alpha_up
            self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms
        self._noise_floor = float(min(0.08, max(0.001, self._noise_floor)))

    def _maybe_recover_ambient_step(self, release_thr: float) -> None:
        """Recover if steady background noise (e.g. fan spin-up) rises above release_thr mid-speech."""
        if len(self._active_rms) < self._ambient_recover_min_frames:
            return
        win = self._active_rms[-self._stationary_win_frames :]
        w_min = min(win)
        w_max = max(win)
        if w_min > release_thr and (w_max / max(w_min, 1e-6)) < 1.35:
            # Gently lift noise floor toward the stationary ambient hum.
            target = min(0.08, w_min)
            self._noise_floor = float(0.85 * self._noise_floor + 0.15 * target)

    def _emit_active_segment(self, *, keep_post_pad: bool) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if not self._active_frames:
            return None
        frames = self._active_frames
        if keep_post_pad and self._trailing_silence_frames > self._post_pad_frames:
            trim = self._trailing_silence_frames - self._post_pad_frames
            end = max(1, len(frames) - trim)
            frames = frames[:end]
        segment = np.concatenate(frames).astype(np.float32, copy=False)
        left_ctx = self._next_left_context
        self._clear_active(clear_context=True)
        return (segment, left_ctx) if segment.size > 0 else None

    def _split_continuous_segment(self, release_thr: float) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Split a long continuous utterance near a 150 ms energy valley, keeping left context."""
        n = len(self._active_frames)
        if n < self._max_segment_frames:
            return None
        search_len = min(self._split_search_frames, n // 2)
        start_idx = max(1, n - search_len)
        tail_rms = np.asarray(self._active_rms[start_idx:], dtype=np.float64)
        smooth_k = min(5, tail_rms.size)  # ~150 ms window avoids 30 ms stop-consonant closures
        if smooth_k > 1:
            kernel = np.ones(smooth_k, dtype=np.float64) / float(smooth_k)
            smoothed = np.convolve(tail_rms, kernel, mode="valid")
            min_offset = int(np.argmin(smoothed)) + (smooth_k // 2)
        else:
            min_offset = int(np.argmin(tail_rms))
        cut = min(n - 1, max(1, start_idx + min_offset + 1))

        prefix = np.concatenate(self._active_frames[:cut]).astype(np.float32, copy=False)
        prev_ctx = self._next_left_context
        remaining_frames = self._active_frames[cut:]
        remaining_rms = self._active_rms[cut:]

        if self._split_left_context_samples > 0 and prefix.size > 0:
            self._next_left_context = prefix[-self._split_left_context_samples :].copy()
        else:
            self._next_left_context = np.empty(0, dtype=np.float32)

        self._active_frames = remaining_frames
        self._active_rms = remaining_rms
        self._speech_frames_count = sum(1 for r in remaining_rms if r >= release_thr)
        self._trailing_silence_frames = 0
        # Keep _in_speech = True so the remainder continues smoothly without re-onset.
        return (prefix, prev_ctx) if prefix.size > 0 else None

    def peek_active_audio(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Return a snapshot ``(active_audio, left_context)`` for live rolling preview."""
        if not self._in_speech or not self._active_frames:
            return None
        if self._speech_frames_count < self._min_speech_frames:
            return None
        active = np.concatenate(self._active_frames).astype(np.float32, copy=True)
        left_ctx = self._next_left_context.copy() if self._next_left_context.size > 0 else np.empty(0, dtype=np.float32)
        return active, left_ctx

    def feed_with_context(self, chunk_16k: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Feed a 16 kHz mono ``float32`` chunk and return ``(segment, left_context)`` tuples."""
        if chunk_16k is None:
            return []
        arr = np.asarray(chunk_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []

        if self._pending.size > 0:
            data = np.concatenate((self._pending, arr))
        else:
            data = arr

        frame_len = self._frame_samples
        n_frames = data.size // frame_len
        if n_frames == 0:
            self._pending = data.copy()
            # Keep waveform responsive even on low-latency sub-30 ms callbacks.
            if not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            sub_rms = float(np.sqrt(np.mean(arr * arr, dtype=np.float64)))
            self._visual_level = self._compute_visual_level(sub_rms)
            return []

        emitted: list[tuple[np.ndarray, np.ndarray]] = []
        for idx in range(n_frames):
            frame = data[idx * frame_len : (idx + 1) * frame_len]
            if not np.all(np.isfinite(frame)):
                frame = np.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=-1.0)
            rms = float(np.sqrt(np.mean(frame * frame, dtype=np.float64)))
            onset_thr, release_thr = self._thresholds()

            if not self._in_speech:
                self._pre_ring.append(frame.copy())
                if rms >= onset_thr:
                    self._onset_streak += 1
                    if self._onset_streak >= self.config.speech_hangover_frames:
                        self._in_speech = True
                        self._active_frames = list(self._pre_ring)
                        self._active_rms = [
                            float(np.sqrt(np.mean(f * f, dtype=np.float64)))
                            for f in self._active_frames
                        ]
                        self._pre_ring.clear()
                        self._speech_frames_count = self._onset_streak
                        self._trailing_silence_frames = 0
                        self._onset_streak = 0
                else:
                    self._onset_streak = 0
                    self._update_noise_floor(rms)
            else:
                self._active_frames.append(frame.copy())
                self._active_rms.append(rms)
                if rms >= release_thr:
                    self._speech_frames_count += 1
                    self._trailing_silence_frames = 0
                    self._maybe_recover_ambient_step(release_thr)
                else:
                    self._trailing_silence_frames += 1

                if self._trailing_silence_frames >= self._effective_silence_frames_limit():
                    if self._speech_frames_count >= self._min_speech_frames:
                        item = self._emit_active_segment(keep_post_pad=True)
                        if item is not None:
                            emitted.append(item)
                    else:
                        # Short noise burst below min_speech_duration_sec: discard cleanly.
                        self._clear_active(clear_context=True)
                elif len(self._active_frames) >= self._max_segment_frames:
                    item = self._split_continuous_segment(release_thr)
                    if item is not None:
                        emitted.append(item)

            self._visual_level = self._compute_visual_level(rms)

        rem_start = n_frames * frame_len
        if rem_start < data.size:
            self._pending = data[rem_start:].copy()
        else:
            self._pending = np.empty(0, dtype=np.float32)

        return emitted

    def feed(self, chunk_16k: np.ndarray) -> list[np.ndarray]:
        """Backward-compatible wrapper returning only the newly emitted segments."""
        return [seg for seg, _ctx in self.feed_with_context(chunk_16k)]

    def flush_with_context(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Flush remaining buffered speech with left context on manual stop and reset."""
        pending = self._pending
        self._pending = np.empty(0, dtype=np.float32)

        if self._in_speech:
            if pending.size > 0:
                self._active_frames.append(pending.copy())
            if self._speech_frames_count >= self._flush_min_speech_frames:
                item = self._emit_active_segment(keep_post_pad=True)
                self._pre_ring.clear()
                self._visual_level = 0.0
                if item is not None and is_speech_present(item[0]):
                    return item
                return None

        self.reset()
        return None

    def flush(self) -> Optional[np.ndarray]:
        """Flush any remaining buffered speech on manual stop and reset state."""
        item = self.flush_with_context()
        return item[0] if item is not None else None
