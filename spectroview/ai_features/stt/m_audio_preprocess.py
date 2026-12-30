# spectroview/ai_features/stt/m_audio_preprocess.py
"""Pure-NumPy audio conversion, resampling, and Kaldi 80-bin log-mel features.

Matches TinyASR's ``src/fbank.rs`` defaults bit-for-algorithm:
- 16 kHz mono float32 waveform in ``[-1.0, 1.0]``
- 25 ms Povey window (400 samples) every 10 ms (160 samples)
- 512-point FFT power spectrum
- Symmetric reflection padding (``snip_edges = False``)
- Per-frame DC offset removal and pre-emphasis coefficient 0.97
- 80 Kaldi mel bins from 20 Hz to 7600 Hz (no dither)
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

TARGET_SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80
LOW_FREQ = 20.0
HIGH_FREQ = 7600.0
PREEMPH = 0.97
_FLOAT_EPS = float(np.finfo(np.float32).eps)


def pcm_bytes_to_float32(
    raw_bytes: bytes | bytearray | memoryview,
    sample_format: str = "int16",
    channels: int = 1,
) -> np.ndarray:
    """Convert raw PCM bytes to a contiguous 1D mono ``float32`` waveform in ``[-1, 1]``."""
    if not raw_bytes:
        return np.empty(0, dtype=np.float32)

    fmt = str(sample_format or "int16").strip().lower()
    if fmt in ("int16", "s16", "signed16"):
        buf_len = (len(raw_bytes) // 2) * 2
        if buf_len == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(raw_bytes, dtype=np.int16, count=buf_len // 2).astype(np.float32)
        arr *= 1.0 / 32768.0
    elif fmt in ("int32", "s32", "signed32"):
        buf_len = (len(raw_bytes) // 4) * 4
        if buf_len == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(raw_bytes, dtype=np.int32, count=buf_len // 4).astype(np.float32)
        arr *= 1.0 / 2147483648.0
    elif fmt in ("uint8", "u8", "unsigned8"):
        arr = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) * (1.0 / 128.0)
    elif fmt in ("float32", "float", "f32"):
        buf_len = (len(raw_bytes) // 4) * 4
        if buf_len == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(raw_bytes, dtype=np.float32, count=buf_len // 4).copy()
    else:
        raise ValueError(f"Unsupported PCM sample format: {sample_format}")

    ch = max(1, int(channels))
    if ch > 1:
        usable = (arr.size // ch) * ch
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        matrix = arr[:usable].reshape(-1, ch)
        if ch == 2:
            arr = matrix.mean(axis=1, dtype=np.float32)
        else:
            # For >2-channel mic arrays, pick the channel with highest peak energy
            # to avoid destructive cancellation from phase-inverted/reference channels.
            energies = np.mean(matrix * matrix, axis=0, dtype=np.float64)
            best_ch = int(np.argmax(energies)) if energies.size > 0 else 0
            arr = matrix[:, best_ch].astype(np.float32, copy=False)

    return np.ascontiguousarray(arr, dtype=np.float32)


class StreamingResampler:
    """Stateful, zero-drift streaming windowed-sinc resampler (pure NumPy).

    Maintains an overlap history buffer and exact rational phase accumulator so
    arbitrary microphone callback chunk sizes produce continuous, click-free
    16 kHz output without boundary transients or cumulative length drift.
    """

    def __init__(self, src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE) -> None:
        src = int(src_rate)
        dst = int(dst_rate)
        if src <= 0 or dst <= 0:
            raise ValueError(f"Invalid resample rates: src={src_rate}, dst={dst_rate}")
        self.src_rate = src
        self.dst_rate = dst
        self._passthrough = src == dst

        divisor = math.gcd(src, dst)
        # Input advance per output sample = step_num / step_den
        self._step_num = src // divisor
        self._step_den = dst // divisor
        self._integer_decim = (not self._passthrough) and (self._step_den == 1)

        self._history = np.empty(0, dtype=np.float32)
        self._next_pos_num = 0  # rational position = _next_pos_num / _step_den relative to current buf[0]

        if self._passthrough:
            self._half = 0
            self._kernel = np.empty(0, dtype=np.float32)
            self._polyphase = np.empty((0, 0), dtype=np.float32)
            self._n_phases = 0
            self._exact_phases = True
        elif self._integer_decim:
            # 49-tap Blackman-windowed sinc low-pass FIR for integer decimation (e.g. 48->16 kHz)
            self._half = 24
            taps = 2 * self._half + 1
            cutoff_norm = 0.465 / float(self._step_num)  # normalized to src Nyquist (0.5)
            n = np.arange(taps, dtype=np.float64) - float(self._half)
            kernel = 2.0 * cutoff_norm * np.sinc(2.0 * cutoff_norm * n) * np.blackman(taps)
            kernel_sum = float(np.sum(kernel))
            if abs(kernel_sum) > 1e-12:
                kernel /= kernel_sum
            self._kernel = kernel.astype(np.float32)
            self._polyphase = np.empty((0, 0), dtype=np.float32)
            self._n_phases = 1
            self._exact_phases = True
            self._history = np.zeros(self._half, dtype=np.float32)
            self._next_pos_num = self._half
        else:
            # Polyphase windowed-sinc table for fractional ratios (e.g. 44.1->16 kHz: 441/160)
            self._half = 16
            taps = 2 * self._half + 1
            self._exact_phases = self._step_den <= 512
            self._n_phases = self._step_den if self._exact_phases else 256
            # Cutoff slightly below destination Nyquist to suppress aliasing
            cutoff_norm = 0.465 * min(1.0, float(dst) / float(src))
            n = np.arange(-self._half, self._half + 1, dtype=np.float64)
            fracs = np.arange(self._n_phases, dtype=np.float64) / float(self._n_phases)
            # Sample filter centered at fractional offset f in [0, 1): evaluate sinc(t - f)
            offsets = n[np.newaxis, :] - fracs[:, np.newaxis]
            win_pos = (offsets + float(self._half)) / float(taps - 1)
            win = np.where(
                (win_pos >= 0.0) & (win_pos <= 1.0),
                0.42 - 0.5 * np.cos(2.0 * np.pi * win_pos) + 0.08 * np.cos(4.0 * np.pi * win_pos),
                0.0,
            )
            table = 2.0 * cutoff_norm * np.sinc(2.0 * cutoff_norm * offsets) * win
            row_sums = np.sum(table, axis=1, keepdims=True)
            row_sums = np.where(np.abs(row_sums) > 1e-12, row_sums, 1.0)
            self._polyphase = (table / row_sums).astype(np.float32)
            self._kernel = np.empty(0, dtype=np.float32)
            self._history = np.zeros(self._half, dtype=np.float32)
            self._next_pos_num = self._half * self._step_den

    def reset(self) -> None:
        """Clear filter history and phase accumulator."""
        if self._passthrough:
            self._history = np.empty(0, dtype=np.float32)
            self._next_pos_num = 0
        else:
            self._history = np.zeros(self._half, dtype=np.float32)
            self._next_pos_num = self._half * (1 if self._integer_decim else self._step_den)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Resample the next contiguous chunk of input audio."""
        if chunk is None:
            return np.empty(0, dtype=np.float32)
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.empty(0, dtype=np.float32)
        if self._passthrough:
            return np.ascontiguousarray(arr, dtype=np.float32)

        buf = np.concatenate((self._history, arr)) if self._history.size > 0 else arr
        half = self._half
        taps = 2 * half + 1

        if self._integer_decim:
            step = self._step_num
            max_center = buf.size - half - 1
            if self._next_pos_num > max_center:
                self._history = buf.copy()
                return np.empty(0, dtype=np.float32)

            count = ((max_center - self._next_pos_num) // step) + 1
            first_start = self._next_pos_num - half
            last_center = self._next_pos_num + (count - 1) * step
            needed_end = last_center + half + 1
            windows = np.lib.stride_tricks.sliding_window_view(
                buf[first_start:needed_end], taps
            )[::step][:count]
            out = np.ascontiguousarray(windows @ self._kernel, dtype=np.float32)

            next_center = self._next_pos_num + count * step
            keep_from = max(0, next_center - half)
            self._history = np.ascontiguousarray(buf[keep_from:], dtype=np.float32)
            self._next_pos_num = next_center - keep_from
            return out

        # Fractional polyphase resampling with exact rational phase accumulator
        den = self._step_den
        step_num = self._step_num
        max_center = buf.size - half - 2  # +1 margin for fractional offset < 1.0
        max_pos_num = max_center * den + (den - 1)
        if self._next_pos_num > max_pos_num:
            self._history = buf.copy()
            return np.empty(0, dtype=np.float32)

        count = ((max_pos_num - self._next_pos_num) // step_num) + 1
        pos_nums = self._next_pos_num + np.arange(count, dtype=np.int64) * step_num
        centers = pos_nums // den
        rems = pos_nums - centers * den

        if self._exact_phases:
            phase_idx = rems
        else:
            phase_idx = np.minimum(
                self._n_phases - 1, (rems * self._n_phases) // den
            )

        # Gather centered (count, taps) windows in one vectorized index operation.
        offsets = np.arange(-half, half + 1, dtype=np.int64)
        sample_idx = centers[:, np.newaxis] + offsets[np.newaxis, :]
        windows = buf[sample_idx]
        coeffs = self._polyphase[phase_idx]
        out = np.ascontiguousarray(np.sum(windows * coeffs, axis=1), dtype=np.float32)

        next_pos = self._next_pos_num + count * step_num
        next_center = int(next_pos // den)
        keep_from = max(0, next_center - half)
        self._history = np.ascontiguousarray(buf[keep_from:], dtype=np.float32)
        self._next_pos_num = int(next_pos) - keep_from * den
        return out

    def flush(self) -> np.ndarray:
        """Flush tail samples buffered inside the filter delay line."""
        if self._passthrough or self._history.size == 0:
            self.reset()
            return np.empty(0, dtype=np.float32)
        pad = np.zeros(self._half + 2, dtype=np.float32)
        out = self.process(pad)
        self.reset()
        return out


def resample_to_16k(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample a 1D waveform to 16 kHz mono ``float32``."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    if sr == TARGET_SAMPLE_RATE:
        return np.ascontiguousarray(arr, dtype=np.float32)

    # Prefer polyphase resampling via scipy when already available (lazy import).
    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(sr, TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // divisor
        down = sr // divisor
        out = resample_poly(arr, up, down).astype(np.float32, copy=False)
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        # Fast NumPy linear interpolation fallback (avoids hard scipy dependency).
        target_len = max(1, int(round(arr.size * TARGET_SAMPLE_RATE / sr)))
        old_idx = np.linspace(0.0, float(arr.size - 1), num=arr.size, dtype=np.float64)
        new_idx = np.linspace(0.0, float(arr.size - 1), num=target_len, dtype=np.float64)
        return np.ascontiguousarray(np.interp(new_idx, old_idx, arr), dtype=np.float32)


def is_speech_present(
    waveform: np.ndarray,
    *,
    min_samples: int = 1600,
    min_rms: float = 1e-4,
) -> bool:
    """Return ``True`` if *waveform* is long and energetic enough for ASR."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.size < min_samples:
        return False
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    rms = float(np.sqrt(np.mean(arr * arr, dtype=np.float64)))
    return rms >= min_rms


def _mel_scale(freq_hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


@lru_cache(maxsize=1)
def _get_povey_window() -> np.ndarray:
    """Cached 400-sample Povey window matching ``hanning(400) ** 0.85``."""
    return (np.hanning(WIN_LENGTH).astype(np.float32) ** 0.85).astype(np.float32)


@lru_cache(maxsize=1)
def _get_mel_filterbank() -> np.ndarray:
    """Cached ``(257, 80)`` Kaldi triangular mel filterbank matching TinyASR ``fbank.rs``."""
    num_bins = N_FFT // 2 + 1
    lo_mel = float(_mel_scale(LOW_FREQ))
    hi_mel = float(_mel_scale(HIGH_FREQ))
    delta = (hi_mel - lo_mel) / float(N_MELS + 1)

    freqs = np.arange(num_bins, dtype=np.float64) * (float(TARGET_SAMPLE_RATE) / float(N_FFT))
    mels = _mel_scale(freqs)
    # Bin FFT/2 (Nyquist) is excluded in fbank.rs (loop runs 0..FFT/2).
    mels[-1] = -1.0

    fbanks = np.zeros((num_bins, N_MELS), dtype=np.float32)
    for b in range(N_MELS):
        left = lo_mel + b * delta
        center = lo_mel + (b + 1) * delta
        right = lo_mel + (b + 2) * delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        fbanks[:, b] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return fbanks


def _symmetric_pad_1d(waveform: np.ndarray, pad_left: int, pad_right: int) -> np.ndarray:
    """Mirror-pad a 1D waveform safely even when shorter than either pad length."""
    n = waveform.size
    if n == 0:
        return np.zeros(pad_left + pad_right, dtype=np.float32)
    if n >= max(pad_left, pad_right):
        return np.pad(waveform, (pad_left, pad_right), mode="symmetric")
    # Mirror-fold arbitrary indices into [0, n - 1] matching TinyASR fbank.rs.
    idx = np.arange(-pad_left, n + pad_right, dtype=np.int64)
    period = 2 * n
    idx = np.mod(idx, period)
    idx = np.where(idx >= n, period - 1 - idx, idx)
    return waveform[idx]


def compute_kaldi_fbank(waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute TinyASR-compatible 80-bin Kaldi log-mel filterbank features.

    Parameters
    ----------
    waveform:
        1D mono 16 kHz ``float32`` waveform.

    Returns
    -------
    features, features_lens:
        ``features`` of shape ``(1, T, 80)`` (``float32``) and
        ``features_lens`` of shape ``(1,)`` (``int64``).
    """
    arr = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return (
            np.empty((1, 0, N_MELS), dtype=np.float32),
            np.zeros((1,), dtype=np.int64),
        )

    n = arr.size
    pad_left = WIN_LENGTH // 2 - HOP_LENGTH // 2  # 120
    pad_right = WIN_LENGTH // 2  # 200
    padded = _symmetric_pad_1d(arr, pad_left, pad_right)

    num_frames = (n + HOP_LENGTH // 2) // HOP_LENGTH
    if num_frames <= 0:
        return (
            np.empty((1, 0, N_MELS), dtype=np.float32),
            np.zeros((1,), dtype=np.int64),
        )

    frames = np.lib.stride_tricks.sliding_window_view(padded, WIN_LENGTH)[::HOP_LENGTH][:num_frames]
    frames = np.array(frames, dtype=np.float32, copy=True)

    # Remove per-frame DC offset
    frames -= frames.mean(axis=-1, keepdims=True)

    # Pre-emphasis: x[t] -= 0.97 * x[t - 1], with x[-1] = x[0]
    first_col = frames[:, :1].copy()
    frames[:, 1:] -= PREEMPH * frames[:, :-1]
    frames[:, 0] -= PREEMPH * first_col[:, 0]

    # Povey window + 512-point real FFT power spectrum
    frames *= _get_povey_window()
    spectrum = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1)).astype(np.float32) ** 2

    mel_energies = spectrum @ _get_mel_filterbank()
    log_mel = np.log(np.maximum(mel_energies, _FLOAT_EPS)).astype(np.float32, copy=False)

    return (
        np.ascontiguousarray(log_mel[np.newaxis, :, :], dtype=np.float32),
        np.array([num_frames], dtype=np.int64),
    )


def split_long_audio(
    waveform: np.ndarray,
    *,
    max_samples: int = 640_000,
    target_chunk_samples: int = 608_000,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> list[np.ndarray]:
    """Split audio longer than *max_samples* (40 s) near low-energy boundaries."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size <= max_samples:
        return [arr]

    chunks: list[np.ndarray] = []
    search_window = max(sample_rate, min(4 * sample_rate, max_samples - target_chunk_samples + 2 * sample_rate))
    frame_len = max(160, sample_rate // 10)  # 100 ms energy window
    pos = 0
    while pos < arr.size:
        remaining = arr.size - pos
        if remaining <= max_samples:
            chunks.append(arr[pos:])
            break
        lo = pos + max(sample_rate, target_chunk_samples - search_window)
        hi = min(arr.size, pos + max_samples)
        cut = pos + min(target_chunk_samples, remaining)
        if hi - lo >= frame_len * 2:
            segment = arr[lo:hi]
            n_win = segment.size // frame_len
            if n_win > 0:
                trimmed = segment[: n_win * frame_len].reshape(n_win, frame_len)
                energies = np.mean(trimmed * trimmed, axis=1)
                best_win = int(np.argmin(energies))
                cut = lo + best_win * frame_len + frame_len // 2
        if cut <= pos:
            cut = min(arr.size, pos + max_samples)
        chunks.append(arr[pos:cut])
        pos = cut
    return chunks
