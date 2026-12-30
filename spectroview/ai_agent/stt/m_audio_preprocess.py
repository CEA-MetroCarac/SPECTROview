# spectroview/ai_agent/stt/m_audio_preprocess.py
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
        arr = arr[:usable].reshape(-1, ch).mean(axis=1, dtype=np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)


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
