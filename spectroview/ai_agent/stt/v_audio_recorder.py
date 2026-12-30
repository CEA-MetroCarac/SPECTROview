# spectroview/ai_agent/stt/v_audio_recorder.py
"""Cross-platform asynchronous microphone recorder built on PySide6.QtMultimedia.

Uses the Qt Multimedia stack already bundled with PySide6 (zero extra audio
dependencies such as PyAudio or PortAudio). ``PySide6.QtMultimedia`` is
imported lazily inside :meth:`VAudioRecorder.start` to keep startup fast.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QObject, QTimer, Signal

from spectroview.ai_agent.stt.m_audio_preprocess import (
    TARGET_SAMPLE_RATE,
    pcm_bytes_to_float32,
)
from spectroview.i18n import tr

log = logging.getLogger(__name__)


def _qt_sample_format_to_name(sample_format) -> str:
    name = getattr(sample_format, "name", str(sample_format)).lower()
    if "int16" in name:
        return "int16"
    if "int32" in name:
        return "int32"
    if "uint8" in name:
        return "uint8"
    if "float" in name:
        return "float32"
    return "int16"


class VAudioRecorder(QObject):
    """Non-blocking microphone recorder emitting raw mono float32 waveforms."""

    recording_started = Signal()
    recording_stopped = Signal(object, int)  # (np.ndarray float32, sample_rate)
    audio_level_changed = Signal(float)
    elapsed_changed = Signal(int)
    error_occurred = Signal(str)

    DEFAULT_MAX_DURATION_SEC = 120

    def __init__(
        self,
        parent: Optional[QObject] = None,
        *,
        max_duration_sec: int = DEFAULT_MAX_DURATION_SEC,
    ) -> None:
        super().__init__(parent)
        self._max_duration_sec = max(5, int(max_duration_sec))
        self._audio_source = None
        self._buffer: Optional[QBuffer] = None
        self._sample_rate = TARGET_SAMPLE_RATE
        self._channels = 1
        self._sample_format_name = "int16"
        self._recording = False
        self._started_at = 0.0
        self._last_reported_sec = -1

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(200)
        self._poll_timer.timeout.connect(self._on_poll)

    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> bool:
        """Start capturing microphone audio asynchronously."""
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
            self._sample_format_name = _qt_sample_format_to_name(fmt.sampleFormat())

            buf = QBuffer(self)
            if not buf.open(QIODevice.OpenModeFlag.ReadWrite):
                buf.deleteLater()
                self.error_occurred.emit(tr("Could not open audio capture buffer."))
                return False

            source = QAudioSource(device, fmt, self)
            source.start(buf)

            self._buffer = buf
            self._audio_source = source
            self._recording = True
            self._started_at = time.monotonic()
            self._last_reported_sec = 0
            self._poll_timer.start()
            self.elapsed_changed.emit(0)
            self.recording_started.emit()
            return True
        except Exception as exc:  # noqa: BLE001
            self._release_resources()
            self.error_occurred.emit(tr("Recording failed: {error}", error=exc))
            return False

    def stop(self) -> np.ndarray:
        """Stop recording, release hardware, and emit ``recording_stopped``."""
        if not self._recording:
            return np.empty(0, dtype=np.float32)

        raw_bytes = self._stop_and_drain()
        sample_rate = self._sample_rate
        try:
            waveform = pcm_bytes_to_float32(
                raw_bytes,
                sample_format=self._sample_format_name,
                channels=self._channels,
            )
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(tr("Failed to decode recorded audio: {error}", error=exc))
            return np.empty(0, dtype=np.float32)

        self.recording_stopped.emit(waveform, sample_rate)
        return waveform

    def cancel(self) -> None:
        """Abort recording and discard buffered audio."""
        if self._recording or self._audio_source is not None or self._buffer is not None:
            self._stop_and_drain()

    def _stop_and_drain(self) -> bytes:
        self._poll_timer.stop()
        self._recording = False
        raw = b""
        if self._audio_source is not None:
            try:
                self._audio_source.stop()
            except RuntimeError:
                pass
        if self._buffer is not None:
            try:
                raw = bytes(self._buffer.data())
            except RuntimeError:
                raw = b""
        self._release_resources()
        return raw

    def _release_resources(self) -> None:
        self._poll_timer.stop()
        self._recording = False
        if self._audio_source is not None:
            try:
                self._audio_source.deleteLater()
            except RuntimeError:
                pass
            self._audio_source = None
        if self._buffer is not None:
            try:
                if self._buffer.isOpen():
                    self._buffer.close()
                self._buffer.deleteLater()
            except RuntimeError:
                pass
            self._buffer = None

    def _on_poll(self) -> None:
        if not self._recording:
            self._poll_timer.stop()
            return
        elapsed = int(time.monotonic() - self._started_at)
        if elapsed != self._last_reported_sec:
            self._last_reported_sec = elapsed
            self.elapsed_changed.emit(elapsed)

        # Compute rough live RMS level from the latest ~100 ms of buffer data.
        if self._buffer is not None:
            try:
                size = int(self._buffer.size())
                bytes_per_sample = 4 if self._sample_format_name in ("float32", "int32") else (1 if self._sample_format_name == "uint8" else 2)
                tail_len = min(size, max(bytes_per_sample * self._channels * 1600, 3200))
                if tail_len > 0:
                    tail = bytes(self._buffer.data())[size - tail_len :]
                    samples = pcm_bytes_to_float32(tail, self._sample_format_name, self._channels)
                    if samples.size > 0:
                        rms = float(np.sqrt(np.mean(samples * samples, dtype=np.float64)))
                        self.audio_level_changed.emit(min(1.0, rms * 5.0))
            except Exception:
                pass

        if elapsed >= self._max_duration_sec:
            self.stop()
