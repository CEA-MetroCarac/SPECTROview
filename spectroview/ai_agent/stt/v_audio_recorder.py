# spectroview/ai_agent/stt/v_audio_recorder.py
"""Cross-platform streaming microphone recorder built on PySide6.QtMultimedia.

Uses ``QAudioSource.start()`` pull mode so incoming PCM frames are streamed
incrementally via ``readyRead`` without accumulating unbounded audio buffers in
memory. ``PySide6.QtMultimedia`` is imported lazily inside :meth:`start`.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QTimer, Signal

from spectroview.ai_agent.stt.m_audio_preprocess import (
    TARGET_SAMPLE_RATE,
    pcm_bytes_to_float32,
    resample_to_16k,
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


class VAudioRecorder(QObject):
    """Streaming microphone recorder emitting 16 kHz mono ``float32`` chunks."""

    recording_started = Signal()
    audio_chunk_ready = Signal(object, float)  # (chunk_16k_float32, visual_level)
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

            fmt = QAudioFormat()
            fmt.setSampleRate(TARGET_SAMPLE_RATE)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

            if not device.isFormatSupported(fmt):
                fmt = device.preferredFormat()
                if fmt is None or fmt.sampleRate() <= 0 or fmt.channelCount() <= 0:
                    self.error_occurred.emit(
                        tr("The selected microphone does not report a valid audio format.")
                    )
                    return False

            self._sample_rate = int(fmt.sampleRate())
            self._channels = int(fmt.channelCount())
            self._sample_format_name, self._bytes_per_sample = _qt_sample_format_to_name(
                fmt.sampleFormat()
            )
            self._byte_remainder = b""

            source = QAudioSource(device, fmt, self)
            io_dev = source.start()
            if io_dev is None:
                source.deleteLater()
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
        """Stop recording, drain any trailing chunk, and emit ``recording_stopped``."""
        if not self._recording:
            return np.empty(0, dtype=np.float32)

        self._recording = False
        self._elapsed_timer.stop()
        # Drain final unread bytes before closing the audio source.
        self._drain_io_device()
        self._release_resources()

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
            chunk_16k = resample_to_16k(samples, self._sample_rate)
            if chunk_16k.size == 0:
                return
            rms = float(np.sqrt(np.mean(chunk_16k * chunk_16k, dtype=np.float64)))
            level = float(min(1.0, (rms / 0.15) ** 0.7)) if rms > 1e-5 else 0.0
        except Exception as exc:  # noqa: BLE001
            log.debug("Failed to process incoming audio chunk: %s", exc)
            return

        self.audio_level_changed.emit(level)
        self.audio_chunk_ready.emit(chunk_16k, level)

    def _release_resources(self) -> None:
        self._elapsed_timer.stop()
        self._recording = False
        self._byte_remainder = b""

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
