# spectroview/ai_features/stt/m_audio_recorder.py
"""Cross-platform streaming microphone capture service built on PySide6.QtMultimedia.

Uses ``QAudioSource.start()`` pull mode so incoming PCM frames are streamed
incrementally via ``readyRead`` through a stateful :class:`StreamingResampler`
without accumulating unbounded buffers or introducing chunk-boundary clicks.
``PySide6.QtMultimedia`` is imported lazily inside :meth:`start`.

No ``QtWidgets`` are imported here, so ``VMSTT`` can own this capture service
cleanly within SPECTROview's strict MVVM boundaries.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QTimer, Signal

from spectroview.ai_features.stt.m_audio_preprocess import (
    TARGET_SAMPLE_RATE,
    StreamingResampler,
    pcm_bytes_to_float32,
)
from spectroview.i18n import tr

log = logging.getLogger(__name__)


def _qt_sample_format_to_name(sample_format) -> tuple[str, int]:
    """Return ``(format_name, bytes_per_sample)`` for a Qt ``SampleFormat``."""
    name = getattr(sample_format, "name", str(sample_format)).lower()
    if "int16" in name:
        return "int16", 2
    if "int32" in name:
        return "int32", 4
    if "uint8" in name:
        return "uint8", 1
    if "float" in name:
        return "float32", 4
    return "int16", 2


def _select_audio_format(device, QAudioFormat):
    """Negotiate the cleanest supported microphone format (preferring mono)."""
    preferred = device.preferredFormat()
    pref_rate = int(preferred.sampleRate()) if preferred is not None and preferred.sampleRate() > 0 else 48000

    candidates = [
        (TARGET_SAMPLE_RATE, 1, QAudioFormat.SampleFormat.Int16),
        (TARGET_SAMPLE_RATE, 1, QAudioFormat.SampleFormat.Float),
        (pref_rate, 1, QAudioFormat.SampleFormat.Int16),
        (pref_rate, 1, QAudioFormat.SampleFormat.Float),
    ]
    for rate, channels, sample_fmt in candidates:
        fmt = QAudioFormat()
        fmt.setSampleRate(rate)
        fmt.setChannelCount(channels)
        fmt.setSampleFormat(sample_fmt)
        if device.isFormatSupported(fmt):
            return fmt

    if preferred is not None and preferred.sampleRate() > 0 and preferred.channelCount() > 0:
        return preferred
    return None


class MAudioRecorder(QObject):
    """Streaming microphone capture emitting click-free 16 kHz mono ``float32`` chunks."""

    recording_started = Signal()
    audio_chunk_ready = Signal(object, float)  # (chunk_16k_float32, level)
    recording_stopped = Signal(object, int)  # (empty_or_final_array, sample_rate)
    audio_level_changed = Signal(float)
    elapsed_changed = Signal(int)
    error_occurred = Signal(str)

    # 0 = unlimited session duration (bounded segments are managed by VADSegmenter).
    DEFAULT_MAX_DURATION_SEC = 0

    def __init__(
        self,
        parent: Optional[QObject] = None,
        *,
        max_duration_sec: int = DEFAULT_MAX_DURATION_SEC,
    ) -> None:
        super().__init__(parent)
        self._max_duration_sec = max(0, int(max_duration_sec))
        self._audio_source = None
        self._io_device: Optional[QIODevice] = None
        self._resampler: Optional[StreamingResampler] = None
        self._sample_rate = TARGET_SAMPLE_RATE
        self._channels = 1
        self._sample_format_name = "int16"
        self._bytes_per_sample = 2
        self._byte_remainder = b""
        self._recording = False
        self._started_at = 0.0
        self._last_reported_sec = -1

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(250)
        self._elapsed_timer.timeout.connect(self._on_elapsed_tick)

    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> bool:
        """Start capturing microphone audio asynchronously in pull/streaming mode."""
        if self._recording:
            return True

        try:
            from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
        except ImportError as exc:
            self.error_occurred.emit(
                tr("Qt Multimedia audio backend is unavailable: {error}", error=exc)
            )
            return False

        try:
            device = QMediaDevices.defaultAudioInput()
            if device is None or device.isNull():
                self.error_occurred.emit(tr("No microphone detected on this system."))
                return False

            fmt = _select_audio_format(device, QAudioFormat)
            if fmt is None:
                self.error_occurred.emit(
                    tr("The selected microphone does not report a valid audio format.")
                )
                return False

            self._sample_rate = int(fmt.sampleRate())
            self._channels = int(fmt.channelCount())
            self._sample_format_name, self._bytes_per_sample = _qt_sample_format_to_name(
                fmt.sampleFormat()
            )
            self._resampler = StreamingResampler(self._sample_rate, TARGET_SAMPLE_RATE)
            self._byte_remainder = b""

            source = QAudioSource(device, fmt, self)
            source.stateChanged.connect(self._on_audio_state_changed)
            io_dev = source.start()
            if io_dev is None:
                source.deleteLater()
                self._resampler = None
                self.error_occurred.emit(tr("Could not open audio capture buffer."))
                return False

            io_dev.readyRead.connect(self._on_audio_ready)
            self._audio_source = source
            self._io_device = io_dev
            self._recording = True
            self._started_at = time.monotonic()
            self._last_reported_sec = 0
            self._elapsed_timer.start()
            self.elapsed_changed.emit(0)
            self.recording_started.emit()
            return True
        except Exception as exc:  # noqa: BLE001
            self._release_resources()
            self.error_occurred.emit(tr("Recording failed: {error}", error=exc))
            return False

    def stop(self) -> np.ndarray:
        """Stop recording, drain remaining audio + resampler tail, and emit ``recording_stopped``."""
        if not self._recording:
            return np.empty(0, dtype=np.float32)

        self._recording = False
        self._elapsed_timer.stop()
        # Drain final unread bytes and flush the streaming resampler delay line.
        self._drain_io_device()
        tail_16k = self._resampler.flush() if self._resampler is not None else np.empty(0, dtype=np.float32)
        self._release_resources()

        if tail_16k.size > 0:
            self.audio_chunk_ready.emit(tail_16k, 0.0)

        empty = np.empty(0, dtype=np.float32)
        self.recording_stopped.emit(empty, TARGET_SAMPLE_RATE)
        return empty

    def cancel(self) -> None:
        """Abort recording immediately and discard any unread audio."""
        if self._recording or self._audio_source is not None or self._io_device is not None:
            self._release_resources()

    def _on_audio_ready(self) -> None:
        if not self._recording:
            return
        self._drain_io_device()

    def _on_audio_state_changed(self, _state) -> None:
        source = self._audio_source
        if source is None or not self._recording:
            return
        try:
            err = source.error()
            err_name = getattr(err, "name", str(err)).lower()
        except RuntimeError:
            return
        # Ignore NoError and benign UnderrunError on live streams.
        if any(k in err_name for k in ("openerror", "ioerror", "fatalerror")):
            log.warning("Audio input backend reported error: %s", err_name)
            self._release_resources()
            self.error_occurred.emit(tr("Microphone input error or permission denied."))

    def _drain_io_device(self) -> None:
        io_dev = self._io_device
        if io_dev is None:
            return
        try:
            raw_qbytes = io_dev.readAll()
            raw = bytes(raw_qbytes)
        except RuntimeError:
            return
        if not raw:
            return

        if self._byte_remainder:
            raw = self._byte_remainder + raw
            self._byte_remainder = b""

        frame_bytes = max(1, self._bytes_per_sample * self._channels)
        usable = (len(raw) // frame_bytes) * frame_bytes
        if usable == 0:
            self._byte_remainder = raw
            return
        if usable < len(raw):
            self._byte_remainder = raw[usable:]
            raw = raw[:usable]

        try:
            samples = pcm_bytes_to_float32(
                raw,
                sample_format=self._sample_format_name,
                channels=self._channels,
            )
            if samples.size == 0:
                return
            if self._resampler is not None:
                chunk_16k = self._resampler.process(samples)
            else:
                chunk_16k = samples
            if chunk_16k.size == 0:
                return
        except Exception as exc:  # noqa: BLE001
            log.debug("Failed to process incoming audio chunk: %s", exc)
            return

        self.audio_chunk_ready.emit(chunk_16k, 0.0)

    def _release_resources(self) -> None:
        self._elapsed_timer.stop()
        self._recording = False
        self._byte_remainder = b""
        self._resampler = None

        io_dev = self._io_device
        self._io_device = None
        if io_dev is not None:
            try:
                io_dev.readyRead.disconnect(self._on_audio_ready)
            except (RuntimeError, TypeError):
                pass

        source = self._audio_source
        self._audio_source = None
        if source is not None:
            try:
                source.stateChanged.disconnect(self._on_audio_state_changed)
            except (RuntimeError, TypeError):
                pass
            try:
                source.stop()
            except RuntimeError:
                pass
            try:
                source.deleteLater()
            except RuntimeError:
                pass

    def _on_elapsed_tick(self) -> None:
        if not self._recording:
            self._elapsed_timer.stop()
            return
        elapsed = int(time.monotonic() - self._started_at)
        if elapsed != self._last_reported_sec:
            self._last_reported_sec = elapsed
            self.elapsed_changed.emit(elapsed)
        if self._max_duration_sec > 0 and elapsed >= self._max_duration_sec:
            self.stop()
