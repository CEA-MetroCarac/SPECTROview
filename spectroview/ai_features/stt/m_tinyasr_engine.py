# spectroview/ai_features/stt/m_tinyasr_engine.py
"""Local CPU inference engine for TinyASR INT4 ONNX models.

``onnxruntime`` is deliberately imported lazily inside session creation so
application startup time is unaffected. No network requests are ever made by
this module.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable, Optional

import numpy as np

from spectroview.ai_features.stt.m_audio_preprocess import (
    HOP_LENGTH,
    TARGET_SAMPLE_RATE,
    compute_kaldi_fbank,
    is_speech_present,
    resample_to_16k,
    split_long_audio,
)
from spectroview.ai_features.stt.m_stt_models import (
    STTModelSpec,
    get_model_dir,
    get_model_spec,
    validate_model_dir,
)

log = logging.getLogger(__name__)

# Trailing digital silence appended to full-context decodes so Zipformer-TDT
# emits final words and punctuation (matches upstream dkaraush/tinyasr session.rs).
TAIL_SILENCE_SAMPLES = 12_800
_MAX_LEFT_CONTEXT_SAMPLES = 4 * TARGET_SAMPLE_RATE
_LONG_SPLIT_CONTEXT_SAMPLES = 2 * TARGET_SAMPLE_RATE


class TinyASRInferenceError(RuntimeError):
    """Raised when TinyASR fails to load or run local inference."""


class TinyASRRuntimeMissingError(TinyASRInferenceError):
    """Raised when the ``onnxruntime`` Python package is not installed."""


def is_onnxruntime_available() -> bool:
    """Return ``True`` if ``onnxruntime`` is importable without importing it."""
    return importlib.util.find_spec("onnxruntime") is not None


def _build_language_masks(tokens: list[str], config: dict[str, Any]) -> dict[str, np.ndarray]:
    """Mask foreign language vocabulary blocks and exclusive characters."""
    languages: dict[str, int] = dict(config["language_slots"])
    shared = int(config["shared_vocab_size"])
    block_size = int(config["language_vocab_size"])
    first_block_all = bool(config.get("first_block_all", True))
    characters: dict[str, str] = dict(config.get("language_characters") or {})
    reserved = set("".join(characters.values()))

    masks: dict[str, np.ndarray] = {}
    for code, slot in languages.items():
        mask = np.ones((len(tokens),), dtype=np.bool_)
        mask[: shared + (block_size if first_block_all else 0)] = False
        start = shared + int(slot) * block_size
        mask[start : start + block_size] = False
        forbidden = reserved.difference(characters.get(code, ""))
        if forbidden:
            for idx, piece in enumerate(tokens):
                if not forbidden.isdisjoint(piece):
                    mask[idx] = True
        masks[code.strip().lower()] = mask
    return masks


def _token_context(history: list[int], size: int, blank_idx: int) -> np.ndarray:
    """Left-pad token history to ``(1, size)`` ``int64``."""
    if len(history) >= size:
        ctx = history[-size:]
    else:
        ctx = [blank_idx] * (size - len(history)) + history
    return np.asarray([ctx], dtype=np.int64)


def _create_ort_session(model_path: Path, intra_threads: int) -> Any:
    """Create a CPU ``onnxruntime.InferenceSession`` tuned for desktop CPUs."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise TinyASRRuntimeMissingError(
            "onnxruntime is not installed. Install it with: pip install onnxruntime"
        ) from exc

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, intra_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    try:
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})],
        )
    except Exception:
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )


class TinyASRSession:
    """Loaded TinyASR Zipformer/TDT (or stateless RNN-T) ONNX inference session."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        *,
        num_threads: Optional[int] = None,
        session_factory: Optional[Callable[[Path, int], Any]] = None,
    ) -> None:
        self._model_dir = Path(model_dir)
        config_path = self._model_dir / "config.json"
        tokens_path = self._model_dir / "tokens.json"

        try:
            self.config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
            tokens: list[str] = json.loads(tokens_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise TinyASRInferenceError(
                f"Failed to read TinyASR metadata from '{self._model_dir}': {exc}"
            ) from exc

        self._language_slots: dict[str, int] = {
            str(k).strip().lower(): int(v) for k, v in self.config["language_slots"].items()
        }
        self._blank_idx = int(self.config["blank_idx"])
        self._eou_idx = int(self.config.get("eou_idx", -1))
        self._context_size = int(self.config["context_size"])
        self._subsampling_factor = int(self.config.get("subsampling_factor", 4))
        self._max_tokens_per_step = int(self.config.get("max_tokens_per_step", 5))
        self._max_audio_samples = int(self.config.get("max_audio_samples", 640_000))

        self._vocab: list[str] = [t.replace("▁", " ") for t in tokens]
        self._masks = _build_language_masks(tokens, self.config)

        threads = num_threads if num_threads is not None else min(4, max(1, os.cpu_count() or 2))
        factory = session_factory or _create_ort_session

        try:
            self._encoder = factory(self._model_dir / "encoder.int4.onnx", threads)
            self._decoder = factory(self._model_dir / "decoder.int4.onnx", 1)
            self._joiner = factory(self._model_dir / "joiner.int4.onnx", 1)
        except TinyASRRuntimeMissingError:
            raise
        except Exception as exc:
            raise TinyASRInferenceError(
                f"Failed to load TinyASR ONNX models from '{self._model_dir}': {exc}"
            ) from exc

        self._state_shape: Optional[tuple[int, int, int]] = None
        for inp in self._decoder.get_inputs():
            if inp.name == "h":
                raw_layers = inp.shape[0]
                raw_hidden = inp.shape[2]
                layers = int(raw_layers) if isinstance(raw_layers, int) else int(self.config.get("decoder_layers", 1))
                hidden = int(raw_hidden) if isinstance(raw_hidden, int) else int(self.config.get("decoder_hidden_size", 512))
                self._state_shape = (layers, 1, hidden)
                break

        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._active_calls = 0
        self._close_pending = False

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return tuple(sorted(self._language_slots))

    def _release_sessions_locked(self) -> None:
        self._encoder = None
        self._decoder = None
        self._joiner = None

    def close(self) -> None:
        """Release underlying ONNX Runtime sessions once any active call finishes."""
        with self._lock:
            self._close_pending = True
            if self._active_calls == 0:
                self._release_sessions_locked()

    def _has_trailing_silence(self, segment: np.ndarray, min_samples: int = TAIL_SILENCE_SAMPLES) -> bool:
        if segment.size < min_samples:
            return False
        tail = segment[-min_samples:]
        rms = float(np.sqrt(np.mean(tail * tail, dtype=np.float64)))
        return rms < 1e-4

    def _decode_segment(
        self,
        segment: np.ndarray,
        lang_code: str,
        cancel_event: Optional[threading.Event] = None,
        *,
        append_tail_silence: bool = True,
        left_context_samples: int = 0,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            return ""
        if not is_speech_present(segment):
            return ""

        work_seg = segment
        if append_tail_silence and not self._has_trailing_silence(segment, TAIL_SILENCE_SAMPLES):
            room = max(0, self._max_audio_samples - segment.size)
            pad_len = min(TAIL_SILENCE_SAMPLES, room)
            if pad_len > 0:
                work_seg = np.concatenate((segment, np.zeros(pad_len, dtype=np.float32)))

        features, features_lens = compute_kaldi_fbank(work_seg)
        if features.shape[1] == 0:
            return ""

        lang_id = self._language_slots[lang_code]
        lang_mask = self._masks[lang_code]

        enc_out, enc_lens = self._encoder.run(
            ["encoder_out", "encoder_out_lens"],
            {
                "features": features,
                "features_lens": features_lens,
                "language_id": np.asarray([lang_id], dtype=np.int64),
            },
        )
        max_frames = int(enc_out.shape[1])
        total_frames = min(int(enc_lens[0]), max_frames)
        if total_frames <= 0:
            return ""

        history: list[int] = []
        timed_tokens: list[tuple[int, int]] = []
        lstm_state: Optional[tuple[np.ndarray, np.ndarray]] = None
        if self._state_shape is not None:
            zeros = np.zeros(self._state_shape, dtype=np.float32)
            lstm_state = (zeros, zeros)

        cached_pred: Optional[np.ndarray] = None
        cached_next_lstm: Optional[tuple[np.ndarray, np.ndarray]] = None

        pos = 0
        emitted = 0
        while pos < total_frames:
            if cancel_event is not None and cancel_event.is_set():
                return ""

            if cached_pred is None:
                dec_inputs: dict[str, np.ndarray] = {
                    "tokens": _token_context(history, self._context_size, self._blank_idx)
                }
                if lstm_state is not None:
                    dec_inputs["h"] = lstm_state[0]
                    dec_inputs["c"] = lstm_state[1]
                    pred, h_out, c_out = self._decoder.run(
                        ["decoder_out", "h_out", "c_out"], dec_inputs
                    )
                    cached_next_lstm = (h_out, c_out)
                else:
                    (pred,) = self._decoder.run(["decoder_out"], dec_inputs)
                cached_pred = pred

            frame = enc_out[0, pos : pos + 1]
            outputs = self._joiner.run(
                None,
                {"encoder_out": frame, "decoder_out": cached_pred},
            )
            raw_logits = outputs[0]
            logits = raw_logits if raw_logits.flags.writeable else raw_logits.copy()
            logits[0, lang_mask] = -np.inf
            token = int(np.argmax(logits[0]))

            step = 0
            if len(outputs) > 1:
                raw_durations = outputs[1]
                durations = raw_durations if raw_durations.flags.writeable else raw_durations.copy()
                if token == self._blank_idx:
                    durations[0, 0] = -np.inf
                step = int(np.argmax(durations[0]))

            if token != self._blank_idx:
                history.append(token)
                timed_tokens.append((token, pos))
                lstm_state = cached_next_lstm
                cached_pred = None
                cached_next_lstm = None
                emitted += 1

            if step or token == self._blank_idx or emitted == self._max_tokens_per_step:
                pos += step or 1
                emitted = 0

        if left_context_samples > 0:
            frame_sec = (HOP_LENGTH * self._subsampling_factor) / float(TARGET_SAMPLE_RATE)
            cutoff_sec = (left_context_samples / float(TARGET_SAMPLE_RATE)) - 0.02
            words: list[list[Any]] = []
            for tok_idx, tok_pos in timed_tokens:
                if tok_idx == self._eou_idx or not (0 <= tok_idx < len(self._vocab)):
                    continue
                piece = self._vocab[tok_idx]
                t_sec = tok_pos * frame_sec
                if piece.startswith(" ") or not words:
                    words.append([piece.lstrip(" "), t_sec])
                else:
                    words[-1][0] += piece
            kept = [w[0] for w in words if w[0] and w[1] >= cutoff_sec]
            return " ".join(kept).strip()

        pieces = [
            self._vocab[idx]
            for idx in history
            if idx != self._eou_idx and 0 <= idx < len(self._vocab)
        ]
        return "".join(pieces).strip()

    def transcribe(
        self,
        waveform: np.ndarray,
        language: str,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        cancel_event: Optional[threading.Event] = None,
        left_context: Optional[np.ndarray] = None,
        append_tail_silence: bool = True,
    ) -> str:
        """Transcribe a mono waveform in *language* completely locally."""
        lang_code = str(language or "").strip().lower()
        if lang_code not in self._language_slots:
            raise TinyASRInferenceError(
                f"Language '{language}' is not supported by model '{self._model_dir.name}'. "
                f"Supported: {', '.join(self.supported_languages)}."
            )

        arr = resample_to_16k(waveform, sample_rate)
        if not is_speech_present(arr):
            return ""

        ctx_arr: Optional[np.ndarray] = None
        if left_context is not None:
            raw_ctx = np.asarray(left_context, dtype=np.float32).reshape(-1)
            if raw_ctx.size > 0:
                ctx_16k = resample_to_16k(raw_ctx, sample_rate)
                if ctx_16k.size > _MAX_LEFT_CONTEXT_SAMPLES:
                    ctx_16k = ctx_16k[-_MAX_LEFT_CONTEXT_SAMPLES:]
                ctx_arr = ctx_16k

        max_audio = self._max_audio_samples
        target_chunk = max(TARGET_SAMPLE_RATE * 10, max_audio - TARGET_SAMPLE_RATE * 2)

        with self._lock:
            if self._close_pending or self._encoder is None or self._decoder is None or self._joiner is None:
                raise TinyASRInferenceError("TinyASR session is closed.")
            self._active_calls += 1

        try:
            with self._infer_lock:
                parts: list[str] = []
                if ctx_arr is not None and ctx_arr.size > 0 and ctx_arr.size + arr.size <= max_audio:
                    combined = np.concatenate((ctx_arr, arr))
                    text = self._decode_segment(
                        combined,
                        lang_code,
                        cancel_event=cancel_event,
                        append_tail_silence=append_tail_silence,
                        left_context_samples=ctx_arr.size,
                    )
                    return text.strip()

                if ctx_arr is not None and ctx_arr.size > 0:
                    # Respect max_audio_samples by capping left context before splitting.
                    room_for_ctx = max(0, min(ctx_arr.size, max_audio // 4))
                    if room_for_ctx > 0:
                        arr = np.concatenate((ctx_arr[-room_for_ctx:], arr))
                        initial_ctx_len = room_for_ctx
                    else:
                        initial_ctx_len = 0
                else:
                    initial_ctx_len = 0

                segments = split_long_audio(
                    arr,
                    max_samples=max_audio - TAIL_SILENCE_SAMPLES if append_tail_silence else max_audio,
                    target_chunk_samples=target_chunk,
                )
                prev_tail = np.empty(0, dtype=np.float32)
                for idx, seg in enumerate(segments):
                    if cancel_event is not None and cancel_event.is_set():
                        return ""
                    if idx == 0:
                        seg_input = seg
                        ctx_len = initial_ctx_len
                    elif prev_tail.size > 0:
                        usable_ctx = min(
                            prev_tail.size,
                            max(0, max_audio - seg.size - (TAIL_SILENCE_SAMPLES if append_tail_silence else 0)),
                        )
                        if usable_ctx > 0:
                            seg_input = np.concatenate((prev_tail[-usable_ctx:], seg))
                            ctx_len = usable_ctx
                        else:
                            seg_input = seg
                            ctx_len = 0
                    else:
                        seg_input = seg
                        ctx_len = 0

                    text = self._decode_segment(
                        seg_input,
                        lang_code,
                        cancel_event=cancel_event,
                        append_tail_silence=append_tail_silence,
                        left_context_samples=ctx_len,
                    )
                    if text:
                        parts.append(text)
                    prev_tail = seg[-_LONG_SPLIT_CONTEXT_SAMPLES:] if seg.size > 0 else np.empty(0, dtype=np.float32)
                return " ".join(parts).strip()
        finally:
            with self._lock:
                self._active_calls = max(0, self._active_calls - 1)
                if self._close_pending and self._active_calls == 0:
                    self._release_sessions_locked()


class TinyASREngineCache:
    """Thread-safe bounded cache keeping at most one TinyASR pack in memory.

    Switching languages evicts the previous pack and releases its ONNX sessions
    to keep desktop RAM consumption bounded (~100–150 MiB).
    """

    _default_instance: Optional[TinyASREngineCache] = None
    _instance_lock = threading.Lock()

    def __init__(self, max_cached_models: int = 1) -> None:
        self._max_cached = max(1, int(max_cached_models))
        self._lock = threading.Lock()
        self._sessions: dict[str, TinyASRSession] = {}
        self._session_dirs: dict[str, str] = {}
        self._order: list[str] = []

    @classmethod
    def instance(cls) -> TinyASREngineCache:
        """Return the process-wide shared :class:`TinyASREngineCache`."""
        with cls._instance_lock:
            if cls._default_instance is None:
                cls._default_instance = cls(max_cached_models=1)
            return cls._default_instance

    @property
    def cached_model_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._order)

    def get_or_load(
        self,
        spec: STTModelSpec,
        stt_root: str | os.PathLike[str],
        *,
        session_builder: Optional[Callable[[str], TinyASRSession]] = None,
    ) -> TinyASRSession:
        """Return the cached :class:`TinyASRSession` for *spec*, loading lazily if needed."""
        model_dir = get_model_dir(stt_root, spec)
        if model_dir:
            with self._lock:
                cached = self._sessions.get(spec.model_id)
                cached_dir = self._session_dirs.get(spec.model_id)
                if (
                    cached is not None
                    and cached_dir == model_dir
                    and (Path(model_dir) / "encoder.int4.onnx").is_file()
                ):
                    if spec.model_id in self._order:
                        self._order.remove(spec.model_id)
                    self._order.append(spec.model_id)
                    return cached

        status = validate_model_dir(spec, stt_root)
        if not status.valid:
            raise TinyASRInferenceError(
                f"TinyASR model '{spec.display_name}' ({spec.model_id}) is not installed or is incomplete."
            )

        with self._lock:
            cached = self._sessions.get(spec.model_id)
            if cached is not None and self._session_dirs.get(spec.model_id) == status.model_dir:
                if spec.model_id in self._order:
                    self._order.remove(spec.model_id)
                self._order.append(spec.model_id)
                return cached

            # Evict oldest sessions before allocating a new one to keep peak RAM low.
            evicted = False
            while len(self._order) >= self._max_cached:
                oldest = self._order.pop(0)
                old_session = self._sessions.pop(oldest, None)
                self._session_dirs.pop(oldest, None)
                if old_session is not None:
                    old_session.close()
                    evicted = True
            if evicted:
                gc.collect()

            session = (
                session_builder(status.model_dir)
                if session_builder is not None
                else TinyASRSession(status.model_dir)
            )
            self._sessions[spec.model_id] = session
            self._session_dirs[spec.model_id] = status.model_dir
            self._order.append(spec.model_id)
            return session

    def transcribe(
        self,
        waveform: np.ndarray,
        lang_code: str,
        stt_root: str | os.PathLike[str],
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        cancel_event: Optional[threading.Event] = None,
        left_context: Optional[np.ndarray] = None,
        append_tail_silence: bool = True,
    ) -> str:
        """Load (or reuse) the TinyASR model for *lang_code* and transcribe locally."""
        spec = get_model_spec(lang_code)
        session = self.get_or_load(spec, stt_root)
        return session.transcribe(
            waveform,
            spec.lang_code,
            sample_rate=sample_rate,
            cancel_event=cancel_event,
            left_context=left_context,
            append_tail_silence=append_tail_silence,
        )

    def unload(self, model_id: Optional[str] = None) -> None:
        """Unload *model_id*, or all cached sessions if ``None``."""
        with self._lock:
            if model_id is None:
                for sess in self._sessions.values():
                    sess.close()
                had = bool(self._sessions)
                self._sessions.clear()
                self._session_dirs.clear()
                self._order.clear()
            else:
                sess = self._sessions.pop(model_id, None)
                self._session_dirs.pop(model_id, None)
                had = sess is not None
                if model_id in self._order:
                    self._order.remove(model_id)
                if sess is not None:
                    sess.close()
        if had:
            gc.collect()

    def clear(self) -> None:
        """Alias for :meth:`unload` with no arguments."""
        self.unload(None)
