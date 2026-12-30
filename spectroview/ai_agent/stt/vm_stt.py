# spectroview/ai_agent/stt/vm_stt.py
"""ViewModel orchestrating asynchronous local TinyASR dictation for AI Chat."""

from __future__ import annotations

import logging
import threading
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from spectroview.ai_agent.stt.m_audio_preprocess import (
    TARGET_SAMPLE_RATE,
    is_speech_present,
)
from spectroview.ai_agent.stt.m_stt_models import (
    get_model_spec,
    normalize_stt_language,
    validate_model_dir,
)
from spectroview.ai_agent.stt.m_tinyasr_engine import (
    TinyASREngineCache,
    TinyASRInferenceError,
    TinyASRRuntimeMissingError,
    is_onnxruntime_available,
)
from spectroview.ai_agent.stt.v_audio_recorder import VAudioRecorder
from spectroview.i18n import tr
from spectroview.settings.m_settings import MSettings

log = logging.getLogger(__name__)


class _TranscribeWorker(QThread):
    """Background worker executing TinyASR inference off the Qt main thread."""

    transcription_ready = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        lang_code: str,
        stt_root: str,
        engine_cache: TinyASREngineCache,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._waveform = waveform
        self._sample_rate = int(sample_rate)
        self._lang_code = lang_code
        self._stt_root = stt_root
        self._engine_cache = engine_cache
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            text = self._engine_cache.transcribe(
                self._waveform,
                self._lang_code,
                self._stt_root,
                sample_rate=self._sample_rate,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                return
            self.transcription_ready.emit(text)
        except TinyASRRuntimeMissingError as exc:
            if not self._cancel_event.is_set():
                self.error_occurred.emit(str(exc))
        except TinyASRInferenceError as exc:
            if not self._cancel_event.is_set():
                self.error_occurred.emit(tr("Transcription failed: {error}", error=exc))
        except Exception as exc:  # noqa: BLE001
            if not self._cancel_event.is_set():
                self.error_occurred.emit(tr("Transcription failed: {error}", error=exc))


class VMSTT(QObject):
    """Coordinates audio capture, language selection, and local TinyASR inference."""

    state_changed = Signal(str)  # "idle" | "recording" | "transcribing"
    elapsed_changed = Signal(int)
    text_ready = Signal(str)
    error_occurred = Signal(str)
    missing_model_detected = Signal(str, str)  # (lang_code, message)
    language_changed = Signal(str)

    def __init__(
        self,
        parent: Optional[QObject] = None,
        *,
        settings: Optional[MSettings] = None,
        engine_cache: Optional[TinyASREngineCache] = None,
        recorder: Optional[VAudioRecorder] = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings or MSettings()
        self._engine_cache = engine_cache or TinyASREngineCache.instance()
        self._recorder = recorder or VAudioRecorder(self)
        self._worker: Optional[_TranscribeWorker] = None
        self._state = "idle"
        self._language = normalize_stt_language(self._settings.get_stt_language())

        self._recorder.recording_started.connect(self._on_recording_started)
        self._recorder.recording_stopped.connect(self._on_recording_stopped)
        self._recorder.elapsed_changed.connect(self.elapsed_changed.emit)
        self._recorder.error_occurred.connect(self._on_recorder_error)

    @property
    def state(self) -> str:
        return self._state

    def _set_state(self, new_state: str) -> None:
        if self._state != new_state:
            self._state = new_state
            self.state_changed.emit(new_state)

    def get_language(self) -> str:
        return self._language

    def set_language(self, lang_code: str, *, persist: bool = True) -> None:
        norm = normalize_stt_language(lang_code)
        changed = norm != self._language
        self._language = norm
        if persist:
            self._settings.set_stt_language(norm)
        if changed:
            self.language_changed.emit(norm)

    def sync_from_settings(self) -> None:
        """Reload the persisted dictation language from settings."""
        norm = normalize_stt_language(self._settings.get_stt_language())
        if norm != self._language:
            self._language = norm
            self.language_changed.emit(norm)

    def get_stt_model_folder(self) -> str:
        return self._settings.get_stt_model_folder()

    def is_model_ready(self, lang_code: Optional[str] = None) -> bool:
        code = normalize_stt_language(lang_code or self._language)
        stt_root = self.get_stt_model_folder()
        if not stt_root:
            return False
        return validate_model_dir(get_model_spec(code), stt_root).valid

    def on_models_changed(self) -> None:
        """Release cached inference sessions when models are downloaded or deleted."""
        self._engine_cache.unload()

    def toggle_dictation(self) -> None:
        """Start recording when idle, stop & transcribe when recording, or cancel when busy."""
        if self._state == "idle":
            self.start_dictation()
        elif self._state == "recording":
            self.stop_and_transcribe()
        else:
            self.cancel()

    def start_dictation(self) -> bool:
        """Validate prerequisites and begin microphone recording."""
        if self._state != "idle":
            return False

        if not is_onnxruntime_available():
            self.error_occurred.emit(
                tr("Local STT runtime (onnxruntime) is not installed.")
            )
            return False

        stt_root = self.get_stt_model_folder()
        spec = get_model_spec(self._language)
        if not stt_root:
            self.missing_model_detected.emit(
                spec.lang_code,
                tr(
                    "No Working Folder configured. Open Settings ▸ STT to set a folder "
                    "and download the {language} TinyASR model.",
                    language=tr(spec.display_name),
                ),
            )
            return False

        status = validate_model_dir(spec, stt_root)
        if not status.valid:
            self.missing_model_detected.emit(
                spec.lang_code,
                tr(
                    "The {language} TinyASR model ({model_id}) is not installed. "
                    "Open Settings ▸ STT to download it.",
                    language=tr(spec.display_name),
                    model_id=spec.model_id,
                ),
            )
            return False

        return self._recorder.start()

    def stop_and_transcribe(self) -> None:
        """Stop microphone recording and trigger background TinyASR inference."""
        if self._state != "recording":
            return
        self._recorder.stop()

    def _on_recording_started(self) -> None:
        self._set_state("recording")

    def _on_recording_stopped(self, waveform, sample_rate: int) -> None:
        arr = np.asarray(waveform, dtype=np.float32) if waveform is not None else np.empty(0, dtype=np.float32)
        if not is_speech_present(arr):
            self._set_state("idle")
            self.error_occurred.emit(tr("No speech detected. Please try again."))
            return

        self._launch_transcription(arr, int(sample_rate or TARGET_SAMPLE_RATE))

    def _on_recorder_error(self, message: str) -> None:
        self._set_state("idle")
        self.error_occurred.emit(message)

    def _launch_transcription(self, waveform: np.ndarray, sample_rate: int) -> None:
        self._stop_worker()
        stt_root = self.get_stt_model_folder()
        lang_code = self._language
        self._set_state("transcribing")

        worker = _TranscribeWorker(
            waveform=waveform,
            sample_rate=sample_rate,
            lang_code=lang_code,
            stt_root=stt_root,
            engine_cache=self._engine_cache,
            parent=self,
        )
        self._worker = worker
        worker.transcription_ready.connect(self._on_worker_text)
        worker.error_occurred.connect(self._on_worker_error)
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _on_worker_text(self, text: str) -> None:
        clean = str(text or "").strip()
        if clean:
            self.text_ready.emit(clean)
        else:
            self.error_occurred.emit(tr("Could not recognize any speech. Please try again."))

    def _on_worker_error(self, message: str) -> None:
        self.error_occurred.emit(message)

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if self._worker is worker:
            self._worker = None
        if worker is not None:
            try:
                from shiboken6 import isValid

                if isValid(worker):
                    worker.deleteLater()
            except (RuntimeError, ReferenceError):
                pass
        if not self._recorder.is_recording():
            self._set_state("idle")

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            try:
                from shiboken6 import isValid

                if isValid(worker):
                    for sig in (
                        worker.transcription_ready,
                        worker.error_occurred,
                        worker.finished,
                    ):
                        try:
                            sig.disconnect()
                        except (RuntimeError, TypeError):
                            pass
                    if worker.isRunning():
                        worker.cancel()
                        worker.wait(2000)
                    worker.deleteLater()
            except (RuntimeError, ReferenceError):
                pass

    def cancel(self) -> None:
        """Cancel any active recording or background transcription."""
        self._recorder.cancel()
        self._stop_worker()
        self._set_state("idle")

    def shutdown(self) -> None:
        """Clean up recorder and background threads on window close."""
        self.cancel()
        self._engine_cache.unload()
