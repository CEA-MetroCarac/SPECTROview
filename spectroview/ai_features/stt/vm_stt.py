# spectroview/ai_features/stt/vm_stt.py
"""ViewModel orchestrating streaming local TinyASR dictation for AI Chat.

Architecture:
    MAudioRecorder (16 kHz stateful-resampled pull stream)
        -> VADSegmenter (adaptive energy VAD, configurable silence pause, left context)
        -> _SequentialTranscribeWorker (QThread):
             - FIFO queue for committed _SegmentJob items (ordered, never dropped)
             - single-slot latest-wins _PreviewJob for live open-utterance text
        -> partial_text_updated / segment_transcribed / text_ready signals -> UI
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import queue
import threading
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from spectroview.ai_features.stt.m_audio_preprocess import (
    TARGET_SAMPLE_RATE,
    is_speech_present,
)
from spectroview.ai_features.stt.m_audio_recorder import MAudioRecorder
from spectroview.ai_features.stt.m_stt_models import (
    get_model_spec,
    normalize_stt_language,
    validate_model_dir,
)
from spectroview.ai_features.stt.m_tinyasr_engine import (
    TinyASREngineCache,
    TinyASRInferenceError,
    TinyASRRuntimeMissingError,
    is_onnxruntime_available,
)
from spectroview.ai_features.stt.m_vad_segmenter import VADConfig, VADSegmenter
from spectroview.i18n import tr
from spectroview.settings.m_settings import MSettings

log = logging.getLogger(__name__)

# Retains parentless QThreads until finished() so teardown/cancel never triggers
# Qt's fatal "QThread: Destroyed while thread is still running" abort.
_RETAINED_STT_WORKERS: set[QThread] = set()
_MAX_QUEUED_SEGMENTS_BEFORE_COALESCE = 4


def _invoke_transcribe(
    engine_cache,
    waveform: np.ndarray,
    lang_code: str,
    stt_root: str,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    cancel_event: Optional[threading.Event] = None,
    left_context: Optional[np.ndarray] = None,
) -> str:
    """Call ``engine_cache.transcribe`` supporting legacy test fakes without ``left_context``."""
    try:
        return engine_cache.transcribe(
            waveform,
            lang_code,
            stt_root,
            sample_rate=sample_rate,
            cancel_event=cancel_event,
            left_context=left_context,
        )
    except TypeError:
        return engine_cache.transcribe(
            waveform,
            lang_code,
            stt_root,
            sample_rate=sample_rate,
            cancel_event=cancel_event,
        )


@dataclass(frozen=True)
class _WarmupJob:
    lang_code: str
    stt_root: str


@dataclass(frozen=True)
class _PreviewJob:
    utterance_id: int
    waveform: np.ndarray
    left_context: np.ndarray
    lang_code: str
    stt_root: str


@dataclass(frozen=True)
class _SegmentJob:
    seq_id: int
    utterance_id: int
    waveform: np.ndarray
    left_context: np.ndarray
    sample_rate: int
    lang_code: str
    stt_root: str


class _SequentialTranscribeWorker(QThread):
    """Persistent FIFO worker with single-slot latest-wins rolling preview."""

    segment_started = Signal(int)
    segment_transcribed = Signal(int, str)
    segment_finished = Signal(int)
    preview_ready = Signal(int, str)
    infer_timing = Signal(float)
    error_occurred = Signal(str)

    def __init__(
        self,
        engine_cache: TinyASREngineCache,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine_cache = engine_cache
        self._queue: queue.Queue[_WarmupJob | _SegmentJob | None] = queue.Queue()
        self._wake_event = threading.Event()
        self._preview_lock = threading.Lock()
        self._pending_preview: Optional[_PreviewJob] = None
        self._cancel_event = threading.Event()

    def enqueue(self, job: _WarmupJob | _SegmentJob | None) -> None:
        """Queue a warmup job, committed speech segment, or ``None`` drain sentinel."""
        self._queue.put(job)
        self._wake_event.set()

    def submit_preview(self, job: _PreviewJob) -> None:
        """Store the newest open-utterance preview snapshot (overwrites older pending one)."""
        with self._preview_lock:
            self._pending_preview = job
        self._wake_event.set()

    def clear_preview(self) -> None:
        with self._preview_lock:
            self._pending_preview = None

    def cancel(self) -> None:
        """Request immediate cancellation and drop queued jobs."""
        self._cancel_event.set()
        self.clear_preview()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(None)
        self._wake_event.set()

    def _coalesce_if_backlogged(self, first: _SegmentJob) -> tuple[_SegmentJob, list[int]]:
        """Merge excess queued same-language segments under extreme CPU contention."""
        if self._queue.qsize() < _MAX_QUEUED_SEGMENTS_BEFORE_COALESCE:
            return first, []
        merged_waves = [first.waveform]
        extra_seq_ids: list[int] = []
        deferred: list[_WarmupJob | _SegmentJob | None] = []
        while True:
            try:
                nxt = self._queue.get_nowait()
            except queue.Empty:
                break
            if (
                isinstance(nxt, _SegmentJob)
                and nxt.lang_code == first.lang_code
                and nxt.stt_root == first.stt_root
                and nxt.sample_rate == first.sample_rate
                and sum(w.size for w in merged_waves) + nxt.waveform.size <= 35 * TARGET_SAMPLE_RATE
            ):
                merged_waves.append(nxt.waveform)
                extra_seq_ids.append(nxt.seq_id)
            else:
                deferred.append(nxt)
                if nxt is None:
                    break
        for item in deferred:
            self._queue.put(item)
        if not extra_seq_ids:
            return first, []
        merged_job = _SegmentJob(
            seq_id=first.seq_id,
            utterance_id=first.utterance_id,
            waveform=np.concatenate(merged_waves).astype(np.float32, copy=False),
            left_context=first.left_context,
            sample_rate=first.sample_rate,
            lang_code=first.lang_code,
            stt_root=first.stt_root,
        )
        return merged_job, extra_seq_ids

    def run(self) -> None:
        while not self._cancel_event.is_set():
            # Always prioritize committed FIFO jobs before running a preview snapshot.
            job: _WarmupJob | _SegmentJob | None = None
            has_job = False
            try:
                job = self._queue.get_nowait()
                has_job = True
            except queue.Empty:
                pass

            if not has_job:
                preview: Optional[_PreviewJob] = None
                with self._preview_lock:
                    if self._pending_preview is not None:
                        preview = self._pending_preview
                        self._pending_preview = None
                if preview is not None:
                    t0 = time.perf_counter()
                    try:
                        text = _invoke_transcribe(
                            self._engine_cache,
                            preview.waveform,
                            preview.lang_code,
                            preview.stt_root,
                            sample_rate=TARGET_SAMPLE_RATE,
                            cancel_event=self._cancel_event,
                            left_context=preview.left_context if preview.left_context.size > 0 else None,
                        )
                        dt = time.perf_counter() - t0
                        if not self._cancel_event.is_set():
                            self.infer_timing.emit(dt)
                            self.preview_ready.emit(preview.utterance_id, str(text or "").strip())
                    except Exception as exc:  # noqa: BLE001
                        log.debug("STT live preview skipped: %s", exc)
                    continue

                self._wake_event.wait(timeout=0.15)
                self._wake_event.clear()
                continue

            if job is None:
                break

            if isinstance(job, _WarmupJob):
                try:
                    if hasattr(self._engine_cache, "get_or_load"):
                        spec = get_model_spec(job.lang_code)
                        self._engine_cache.get_or_load(spec, job.stt_root)
                except Exception as exc:  # noqa: BLE001
                    log.debug("STT warmup skipped: %s", exc)
                continue

            job, merged_seq_ids = self._coalesce_if_backlogged(job)
            seq_id = job.seq_id
            self.segment_started.emit(seq_id)
            t0 = time.perf_counter()
            try:
                text = _invoke_transcribe(
                    self._engine_cache,
                    job.waveform,
                    job.lang_code,
                    job.stt_root,
                    sample_rate=job.sample_rate,
                    cancel_event=self._cancel_event,
                    left_context=job.left_context if job.left_context.size > 0 else None,
                )
                dt = time.perf_counter() - t0
                if not self._cancel_event.is_set():
                    self.infer_timing.emit(dt)
                    clean = str(text or "").strip()
                    if clean:
                        self.segment_transcribed.emit(seq_id, clean)
            except TinyASRRuntimeMissingError as exc:
                if not self._cancel_event.is_set():
                    self.error_occurred.emit(str(exc))
            except TinyASRInferenceError as exc:
                if not self._cancel_event.is_set():
                    self.error_occurred.emit(tr("Transcription failed: {error}", error=exc))
            except Exception as exc:  # noqa: BLE001
                if not self._cancel_event.is_set():
                    self.error_occurred.emit(tr("Transcription failed: {error}", error=exc))
            finally:
                if not self._cancel_event.is_set():
                    self.segment_finished.emit(seq_id)
                    for extra_id in merged_seq_ids:
                        self.segment_finished.emit(extra_id)


class VMSTT(QObject):
    """Coordinates live capture, adaptive VAD, rolling preview, and ordered TinyASR transcription."""

    state_changed = Signal(str)  # "idle" | "listening" | "processing" | "stopping"
    audio_level_changed = Signal(float, bool)  # (normalized_level, speech_active)
    elapsed_changed = Signal(int)
    partial_text_updated = Signal(str)
    text_ready = Signal(str)
    segment_transcribed = Signal(int, str)
    error_occurred = Signal(str)
    missing_model_detected = Signal(str, str)  # (lang_code, message)
    language_changed = Signal(str)

    _PREVIEW_MIN_SPEECH_SEC = 0.45
    _PREVIEW_MIN_INTERVAL_SEC = 0.55
    _PREVIEW_MAX_INTERVAL_SEC = 2.5

    def __init__(
        self,
        parent: Optional[QObject] = None,
        *,
        settings: Optional[MSettings] = None,
        engine_cache: Optional[TinyASREngineCache] = None,
        recorder: Optional[MAudioRecorder] = None,
        vad_config: Optional[VADConfig] = None,
        enable_live_preview: bool = True,
    ) -> None:
        super().__init__(parent)
        self._settings = settings or MSettings()
        self._engine_cache = engine_cache or TinyASREngineCache.instance()
        self._recorder = recorder or MAudioRecorder(self)
        self._vad_config_override = vad_config
        self._enable_live_preview = bool(enable_live_preview)
        self._vad = VADSegmenter(vad_config or self._build_vad_config())
        self._worker: Optional[_SequentialTranscribeWorker] = None
        self._state = "idle"
        self._language = normalize_stt_language(self._settings.get_stt_language())
        self._next_seq_id = 0
        self._current_utterance_id = 0
        self._pending_segments = 0
        self._session_had_speech = False
        self._session_emitted_text = False
        self._stopping = False
        self._last_preview_at = 0.0
        self._last_infer_sec = 0.05

        self._recorder.recording_started.connect(self._on_recording_started)
        if hasattr(self._recorder, "audio_chunk_ready"):
            self._recorder.audio_chunk_ready.connect(self._on_audio_chunk)
        self._recorder.recording_stopped.connect(self._on_recording_stopped)
        self._recorder.elapsed_changed.connect(self.elapsed_changed.emit)
        self._recorder.error_occurred.connect(self._on_recorder_error)

    def _build_vad_config(self) -> VADConfig:
        if self._vad_config_override is not None:
            return self._vad_config_override
        silence_sec = 0.8
        if hasattr(self._settings, "get_stt_silence_timeout"):
            silence_sec = self._settings.get_stt_silence_timeout()
        return VADConfig(silence_duration_sec=silence_sec)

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
        prev_lang = self._language

        # Flush any buffered speech under the PREVIOUS language before switching.
        if changed and self._state in ("listening", "processing"):
            tail_item = (
                self._vad.flush_with_context()
                if hasattr(self._vad, "flush_with_context")
                else None
            )
            if tail_item is not None:
                self._enqueue_segment(
                    tail_item[0],
                    TARGET_SAMPLE_RATE,
                    left_context=tail_item[1],
                    lang_code=prev_lang,
                )
            if self._worker is not None:
                self._worker.clear_preview()
            self.partial_text_updated.emit("")

        self._language = norm
        if persist:
            self._settings.set_stt_language(norm)
        if changed:
            self.language_changed.emit(norm)

        if changed and self._state in ("listening", "processing"):
            stt_root = self.get_stt_model_folder()
            spec = get_model_spec(norm)
            if not stt_root or not validate_model_dir(spec, stt_root).valid:
                self.stop_dictation()
                self.missing_model_detected.emit(
                    spec.lang_code,
                    tr(
                        "The {language} TinyASR model ({model_id}) is not installed. "
                        "Open Settings ▸ STT to download it.",
                        language=tr(spec.display_name),
                        model_id=spec.model_id,
                    ),
                )
            elif self._worker is not None:
                self._worker.enqueue(_WarmupJob(norm, stt_root))

    def sync_from_settings(self) -> None:
        """Reload persisted dictation language from settings."""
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
        """Start when idle, gracefully drain when active, or abort when stopping."""
        if self._state == "idle":
            self.start_dictation()
        elif self._state in ("listening", "processing"):
            self.stop_dictation()
        else:
            self.cancel()

    def start_dictation(self) -> bool:
        """Validate prerequisites, start background worker, and begin streaming audio."""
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

        # Reset VAD and session counters using the latest persisted silence timeout.
        self._vad = VADSegmenter(self._build_vad_config())
        self._next_seq_id = 0
        self._current_utterance_id = 0
        self._pending_segments = 0
        self._session_had_speech = False
        self._session_emitted_text = False
        self._stopping = False
        self._last_preview_at = 0.0

        # Start persistent FIFO transcription worker and pre-warm model off-thread.
        self._ensure_worker()
        if self._worker is not None:
            self._worker.enqueue(_WarmupJob(self._language, stt_root))

        if not self._recorder.start():
            self._stop_worker()
            return False
        return True

    def stop_dictation(self) -> None:
        """Stop microphone immediately, flush final speech, and drain pending segments."""
        if self._state == "idle":
            return
        if self._stopping:
            return
        self._stopping = True
        if self._worker is not None:
            self._worker.clear_preview()
        self._recorder.stop()

    def stop_and_transcribe(self) -> None:
        """Backward-compatible alias for :meth:`stop_dictation`."""
        self.stop_dictation()

    def _ensure_worker(self) -> None:
        if self._worker is not None:
            try:
                from shiboken6 import isValid

                if isValid(self._worker) and self._worker.isRunning():
                    return
            except (RuntimeError, ReferenceError):
                pass
            self._stop_worker()

        worker = _SequentialTranscribeWorker(self._engine_cache, parent=None)
        _RETAINED_STT_WORKERS.add(worker)
        self._worker = worker
        worker.segment_started.connect(self._on_segment_started)
        worker.segment_transcribed.connect(self._on_segment_transcribed)
        worker.segment_finished.connect(self._on_segment_finished)
        worker.preview_ready.connect(self._on_preview_ready)
        worker.infer_timing.connect(self._on_infer_timing)
        worker.error_occurred.connect(self._on_worker_error)
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _enqueue_segment(
        self,
        waveform: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        left_context: Optional[np.ndarray] = None,
        lang_code: Optional[str] = None,
    ) -> None:
        if not is_speech_present(waveform):
            return
        self._ensure_worker()
        if self._worker is None:
            return
        self._worker.clear_preview()
        self._session_had_speech = True
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        utt_id = self._current_utterance_id
        self._current_utterance_id += 1
        self._pending_segments += 1
        ctx_arr = (
            np.asarray(left_context, dtype=np.float32)
            if left_context is not None and np.asarray(left_context).size > 0
            else np.empty(0, dtype=np.float32)
        )
        self._worker.enqueue(
            _SegmentJob(
                seq_id=seq_id,
                utterance_id=utt_id,
                waveform=waveform,
                left_context=ctx_arr,
                sample_rate=int(sample_rate or TARGET_SAMPLE_RATE),
                lang_code=lang_code or self._language,
                stt_root=self.get_stt_model_folder(),
            )
        )
        if not self._stopping:
            self._set_state("processing")

    def _maybe_submit_preview(self) -> None:
        if not self._enable_live_preview or self._stopping or self._worker is None:
            return
        if not self._vad.is_speech_active:
            return
        if self._vad.active_duration_sec < self._PREVIEW_MIN_SPEECH_SEC:
            return
        interval = max(
            self._PREVIEW_MIN_INTERVAL_SEC,
            min(self._PREVIEW_MAX_INTERVAL_SEC, self._last_infer_sec * 3.0),
        )
        now = time.monotonic()
        if (now - self._last_preview_at) < interval:
            return
        snap = self._vad.peek_active_audio()
        if snap is None:
            return
        active_audio, left_ctx = snap
        stt_root = self.get_stt_model_folder()
        if not stt_root:
            return
        self._last_preview_at = now
        self._worker.submit_preview(
            _PreviewJob(
                utterance_id=self._current_utterance_id,
                waveform=active_audio,
                left_context=left_ctx,
                lang_code=self._language,
                stt_root=stt_root,
            )
        )

    def _on_recording_started(self) -> None:
        self._stopping = False
        self._set_state("listening")

    def _on_audio_chunk(self, chunk_16k, _raw_level: float) -> None:
        if self._state == "idle":
            return
        arr = np.asarray(chunk_16k, dtype=np.float32) if chunk_16k is not None else np.empty(0, dtype=np.float32)
        if arr.size == 0:
            return
        items = self._vad.feed_with_context(arr)
        self.audio_level_changed.emit(self._vad.visual_level, self._vad.is_speech_active)
        if items:
            for seg, left_ctx in items:
                self._enqueue_segment(seg, TARGET_SAMPLE_RATE, left_context=left_ctx)
            self._last_preview_at = time.monotonic()
        else:
            self._maybe_submit_preview()

    def _on_recording_stopped(self, waveform, sample_rate: int) -> None:
        # Handle legacy recorders that deliver the full waveform on stop().
        if waveform is not None:
            arr = np.asarray(waveform, dtype=np.float32)
            if arr.size > 0 and is_speech_present(arr):
                self._enqueue_segment(arr, int(sample_rate or TARGET_SAMPLE_RATE))

        # Flush any remaining buffered speech segment from the VAD.
        tail_item = self._vad.flush_with_context()
        if tail_item is not None:
            self._enqueue_segment(tail_item[0], TARGET_SAMPLE_RATE, left_context=tail_item[1])

        self.audio_level_changed.emit(0.0, False)

        # Tell the worker to exit once all queued segments have finished.
        if self._worker is not None:
            self._stopping = True
            self._worker.clear_preview()
            self._worker.enqueue(None)
            if self._pending_segments > 0:
                self._set_state("stopping")
            else:
                self._finalize_session_if_idle()
        else:
            self._finalize_session_if_idle()

    def _on_recorder_error(self, message: str) -> None:
        self.cancel()
        self.error_occurred.emit(message)

    def _on_infer_timing(self, seconds: float) -> None:
        if seconds > 0.0:
            self._last_infer_sec = 0.7 * self._last_infer_sec + 0.3 * float(seconds)

    def _on_preview_ready(self, utterance_id: int, text: str) -> None:
        if self._stopping or self._state == "idle":
            return
        if utterance_id != self._current_utterance_id:
            return
        if text:
            self.partial_text_updated.emit(text)

    def _on_segment_started(self, _seq_id: int) -> None:
        if self._stopping:
            self._set_state("stopping")
        else:
            self._set_state("processing")

    def _on_segment_transcribed(self, seq_id: int, text: str) -> None:
        self._session_emitted_text = True
        self.segment_transcribed.emit(seq_id, text)
        self.text_ready.emit(text)

    def _on_segment_finished(self, _seq_id: int) -> None:
        self._pending_segments = max(0, self._pending_segments - 1)
        if self._stopping:
            if self._pending_segments == 0:
                self._set_state("stopping")
        elif self._recorder.is_recording():
            if self._pending_segments == 0:
                self._set_state("listening")
            else:
                self._set_state("processing")

    def _on_worker_error(self, message: str) -> None:
        self.error_occurred.emit(message)

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if worker is not None:
            _RETAINED_STT_WORKERS.discard(worker)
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
            self._finalize_session_if_idle()

    def _finalize_session_if_idle(self) -> None:
        self._stopping = False
        self._pending_segments = 0
        had_speech = self._session_had_speech
        emitted_text = self._session_emitted_text
        self._session_had_speech = False
        self._session_emitted_text = False
        self.partial_text_updated.emit("")
        self._set_state("idle")
        if had_speech and not emitted_text:
            self.error_occurred.emit(tr("Could not recognize any speech. Please try again."))

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            try:
                from shiboken6 import isValid

                if isValid(worker):
                    for sig in (
                        worker.segment_started,
                        worker.segment_transcribed,
                        worker.segment_finished,
                        worker.preview_ready,
                        worker.infer_timing,
                        worker.error_occurred,
                        worker.finished,
                    ):
                        try:
                            sig.disconnect()
                        except (RuntimeError, TypeError):
                            pass
                    if worker.isRunning():
                        worker.cancel()
                        if worker.wait(2000):
                            _RETAINED_STT_WORKERS.discard(worker)
                            worker.deleteLater()
                        else:
                            # Keep retained until OS thread exits so Qt never aborts.
                            worker.finished.connect(worker.deleteLater)
                            worker.finished.connect(lambda w=worker: _RETAINED_STT_WORKERS.discard(w))
                    else:
                        _RETAINED_STT_WORKERS.discard(worker)
                        worker.deleteLater()
            except (RuntimeError, ReferenceError):
                pass

    def cancel(self) -> None:
        """Abort recording and drop any pending transcription jobs immediately."""
        self._stopping = False
        self._pending_segments = 0
        self._session_had_speech = False
        self._session_emitted_text = False
        self._vad.reset()
        self._recorder.cancel()
        self._stop_worker()
        self.partial_text_updated.emit("")
        self.audio_level_changed.emit(0.0, False)
        self._set_state("idle")

    def shutdown(self) -> None:
        """Clean up recorder, worker thread, and cached ONNX engine on close."""
        self.cancel()
        self._engine_cache.unload()
