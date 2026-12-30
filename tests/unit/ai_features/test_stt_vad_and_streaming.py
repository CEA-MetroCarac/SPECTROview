"""Comprehensive tests for adaptive VAD, live waveform, and ordered streaming STT."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QTextCursor

from spectroview.ai_features.stt.m_audio_preprocess import TARGET_SAMPLE_RATE
from spectroview.ai_features.stt.m_stt_models import get_model_dir, get_model_spec
from spectroview.ai_features.stt.m_vad_segmenter import VADConfig, VADSegmenter
from spectroview.ai_features.stt.v_audio_waveform import VAudioWaveformWidget
from spectroview.ai_features.stt.vm_stt import VMSTT
from spectroview.ai_features.chat.v_chat_panel import VChatPanel
from spectroview.settings.m_settings import MSettings


def _tone(duration_sec: float, amp: float = 0.2, freq: float = 440.0) -> np.ndarray:
    n = int(round(duration_sec * TARGET_SAMPLE_RATE))
    t = np.arange(n, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _silence(duration_sec: float, amp: float = 0.0) -> np.ndarray:
    n = int(round(duration_sec * TARGET_SAMPLE_RATE))
    if amp <= 0.0:
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(42)
    return (rng.standard_normal(n).astype(np.float32) * amp)


def _feed_in_chunks(vad: VADSegmenter, audio: np.ndarray, chunk_ms: int = 40) -> list[np.ndarray]:
    step = int(round(TARGET_SAMPLE_RATE * chunk_ms / 1000.0))
    out: list[np.ndarray] = []
    for i in range(0, audio.size, step):
        out.extend(vad.feed(audio[i : i + step]))
    return out


def _install_dummy_model(stt_root: Path, lang_code: str) -> None:
    spec = get_model_spec(lang_code)
    model_dir = Path(get_model_dir(stt_root, spec))
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "tinyasr",
        "language_slots": {lang: i for i, lang in enumerate(spec.pack_languages)},
        "shared_vocab_size": 32,
        "language_vocab_size": 1024,
        "context_size": 2,
        "blank_idx": 0,
        "eou_idx": 12,
        "max_tokens_per_step": 5,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model_dir / "tokens.json").write_text(json.dumps(["<blk>", "▁ok"] * 100), encoding="utf-8")
    for fspec in spec.files:
        if fspec.filename.endswith(".onnx"):
            (model_dir / fspec.filename).write_bytes(b"\x08\x09" + b"\x00" * fspec.expected_min_bytes)


class _StreamingFakeRecorder(QObject):
    recording_started = Signal()
    audio_chunk_ready = Signal(object, float)
    recording_stopped = Signal(object, int)
    audio_level_changed = Signal(float)
    elapsed_changed = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._recording = False

    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> bool:
        self._recording = True
        self.recording_started.emit()
        return True

    def push_audio(self, audio: np.ndarray, chunk_ms: int = 40) -> None:
        step = int(round(TARGET_SAMPLE_RATE * chunk_ms / 1000.0))
        for i in range(0, audio.size, step):
            chunk = audio[i : i + step]
            rms = float(np.sqrt(np.mean(chunk * chunk, dtype=np.float64))) if chunk.size else 0.0
            self.audio_chunk_ready.emit(chunk, min(1.0, rms * 5.0))

    def stop(self):
        self._recording = False
        empty = np.empty(0, dtype=np.float32)
        self.recording_stopped.emit(empty, TARGET_SAMPLE_RATE)
        return empty

    def cancel(self) -> None:
        self._recording = False


class _OrderedSlowEngineCache:
    """Returns distinct transcripts per call and slows down the first call to verify FIFO ordering."""

    def __init__(self, transcripts: list[str], delays: list[float] | None = None) -> None:
        self._transcripts = list(transcripts)
        self._delays = list(delays or [])
        self._idx = 0
        self.warmed: list[str] = []
        self.calls: list[str] = []
        self.unloaded = 0

    def get_or_load(self, spec, stt_root) -> object:
        self.warmed.append(spec.lang_code)
        return object()

    def transcribe(self, waveform, lang_code, stt_root, sample_rate=16000, cancel_event=None) -> str:
        i = self._idx
        self._idx += 1
        self.calls.append(lang_code)
        if i < len(self._delays) and self._delays[i] > 0:
            time.sleep(self._delays[i])
        return self._transcripts[i] if i < len(self._transcripts) else f"segment-{i}"

    def unload(self, model_id=None) -> None:
        self.unloaded += 1


class TestVADSegmenter:
    def test_short_pause_below_threshold_does_not_split(self):
        vad = VADSegmenter(VADConfig(silence_duration_sec=0.8))
        stream = np.concatenate([_tone(0.8), _silence(0.35), _tone(0.8), _silence(0.2)])
        segments = _feed_in_chunks(vad, stream)
        assert segments == []
        assert vad.is_speech_active is True
        tail = vad.flush()
        assert tail is not None and tail.size > int(1.5 * TARGET_SAMPLE_RATE)

    def test_silence_at_0_8s_emits_segment_and_resumes(self):
        vad = VADSegmenter(VADConfig(silence_duration_sec=0.8))
        stream = np.concatenate([_tone(0.9), _silence(0.95), _tone(0.7), _silence(0.95)])
        segments = _feed_in_chunks(vad, stream)
        assert len(segments) == 2
        assert all(s.size > int(0.6 * TARGET_SAMPLE_RATE) for s in segments)
        assert vad.flush() is None

    def test_configurable_silence_threshold(self):
        short_vad = VADSegmenter(VADConfig(silence_duration_sec=0.4))
        long_vad = VADSegmenter(VADConfig(silence_duration_sec=1.2))
        stream = np.concatenate([_tone(0.6), _silence(0.6)])
        assert len(_feed_in_chunks(short_vad, stream)) == 1
        assert len(_feed_in_chunks(long_vad, stream)) == 0

    def test_continuous_speech_splits_at_max_duration_without_overlap(self):
        vad = VADSegmenter(VADConfig(max_segment_duration_sec=4.0, pre_speech_pad_sec=0.0))
        # Build 6 s of continuous speech with a quiet dip at 3.5 s
        part1 = _tone(3.4, amp=0.2)
        dip = _tone(0.15, amp=0.04)
        part2 = _tone(2.45, amp=0.2)
        stream = np.concatenate([part1, dip, part2])
        segments = _feed_in_chunks(vad, stream)
        assert len(segments) == 1
        tail = vad.flush()
        assert tail is not None
        # Total emitted samples must match input samples with zero overlap duplication
        total = segments[0].size + tail.size
        assert abs(total - stream.size) <= int(0.1 * TARGET_SAMPLE_RATE)

    def test_ignores_background_noise_and_short_clicks(self):
        vad = VADSegmenter(VADConfig(silence_duration_sec=0.8, min_speech_duration_sec=0.25))
        # Steady low noise + 60 ms click + steady noise
        stream = np.concatenate([_silence(1.0, amp=0.004), _tone(0.06, amp=0.15), _silence(1.2, amp=0.004)])
        segments = _feed_in_chunks(vad, stream)
        assert segments == []
        assert vad.flush() is None

    def test_quiet_mic_speech_triggers_and_ambient_stepup_recovers(self):
        # Quiet headset speech (rms ~0.0065 over 0.001 noise floor) must be detected
        vad = VADSegmenter(VADConfig(silence_duration_sec=0.6))
        quiet_stream = np.concatenate([_silence(0.6, amp=0.001), _tone(0.8, amp=0.009), _silence(0.8, amp=0.001)])
        segs = _feed_in_chunks(vad, quiet_stream)
        assert len(segs) == 1

        # Ambient fan step-up during speech must lift noise_floor instead of locking open forever
        vad2 = VADSegmenter(VADConfig(silence_duration_sec=0.6, max_segment_duration_sec=15.0))
        _feed_in_chunks(vad2, np.concatenate([_silence(0.5, amp=0.001), _tone(0.6, amp=0.15)]))
        floor_before = vad2.noise_floor
        # Steady unmodulated hum above initial release threshold for 4 seconds
        _feed_in_chunks(vad2, _silence(4.0, amp=0.012))
        assert vad2.noise_floor > floor_before

    def test_continuous_split_preserves_left_context_and_duration_relaxes_pause(self):
        vad = VADSegmenter(
            VADConfig(
                max_segment_duration_sec=4.0,
                soft_segment_duration_sec=2.0,
                silence_duration_sec=1.0,
                min_relaxed_silence_sec=0.35,
                pre_speech_pad_sec=0.0,
                split_left_context_sec=1.5,
            )
        )
        # 1) Continuous speech split emits left context for the following segment
        stream = np.concatenate([_tone(3.4, amp=0.2), _tone(0.15, amp=0.03), _tone(2.2, amp=0.2)])
        items = vad.feed_with_context(stream)
        assert len(items) == 1
        seg0, ctx0 = items[0]
        assert ctx0.size == 0
        tail_item = vad.flush_with_context()
        assert tail_item is not None
        seg1, ctx1 = tail_item
        assert ctx1.size > int(1.0 * TARGET_SAMPLE_RATE)
        assert np.allclose(ctx1, seg0[-ctx1.size :])

        # 2) After soft_segment_duration_sec, a 0.45 s pause splits even with base silence=1.0 s
        vad2 = VADSegmenter(
            VADConfig(
                max_segment_duration_sec=6.0,
                soft_segment_duration_sec=2.5,
                silence_duration_sec=1.0,
                min_relaxed_silence_sec=0.35,
            )
        )
        long_then_short_pause = np.concatenate([_tone(5.2, amp=0.2), _silence(0.55)])
        assert len(_feed_in_chunks(vad2, long_then_short_pause)) == 1


class TestWaveformWidget:
    def test_lifecycle_modes_and_offscreen_paint(self, qapp):
        wf = VAudioWaveformWidget()
        assert wf.is_animating is False
        assert wf.mode == "idle"

        wf.resize(220, 24)
        wf.set_mode("listening")
        assert wf.is_animating is True
        wf.push_level(0.8, speech_active=True)
        wf._on_tick()
        pix_speech = wf.grab()
        assert not pix_speech.isNull()

        wf.set_mode("processing")
        wf.push_level(0.05, speech_active=False)
        wf._on_tick()
        assert not wf.grab().isNull()

        wf.set_mode("stopping")
        wf._on_tick()
        assert not wf.grab().isNull()

        wf.refresh_theme_styles()
        wf.set_mode("idle")
        assert wf.is_animating is False
        wf.deleteLater()


class TestStreamingVMSTTAndChatUI:
    def test_progressive_fifo_order_with_slow_first_segment_and_drain_on_stop(
        self, qapp, qtbot, tmp_path
    ):
        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        _install_dummy_model(tmp_path / "stt_model", "en")

        rec = _StreamingFakeRecorder()
        cache = _OrderedSlowEngineCache(
            transcripts=["First sentence.", "Second sentence.", "Final fragment."],
            delays=[0.18, 0.0, 0.0],
        )
        vm = VMSTT(
            settings=settings,
            engine_cache=cache,
            recorder=rec,
            vad_config=VADConfig(silence_duration_sec=0.5),
            enable_live_preview=False,
        )
        received: list[tuple[int, str]] = []
        states: list[str] = []
        vm.segment_transcribed.connect(lambda seq, txt: received.append((seq, txt)))
        vm.state_changed.connect(states.append)

        vm.toggle_dictation()
        assert vm.state == "listening"

        # Stream sentence 1 + pause (triggers seg 0, slowed to 180 ms)
        rec.push_audio(np.concatenate([_tone(0.6), _silence(0.65)]))
        # Stream sentence 2 + pause (triggers seg 1 while seg 0 is still running!)
        rec.push_audio(np.concatenate([_tone(0.6), _silence(0.65)]))
        # Stream trailing speech WITHOUT pause and manually stop immediately
        rec.push_audio(_tone(0.5))
        vm.stop_dictation()
        assert vm.state == "stopping"

        qtbot.waitUntil(lambda: vm.state == "idle", timeout=5000)
        assert received == [
            (0, "First sentence."),
            (1, "Second sentence."),
            (2, "Final fragment."),
        ]
        assert "listening" in states
        assert "processing" in states
        assert "stopping" in states
        assert cache.warmed == ["en"]
        vm.shutdown()
        vm.deleteLater()
        rec.deleteLater()

    def test_chat_panel_dictation_bar_and_non_clobbering_edits(self, qapp, monkeypatch):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            dispatched = []
            monkeypatch.setattr(panel.vm, "process_query", lambda *a, **kw: dispatched.append(a))

            assert panel.dictation_bar.isHidden() is True

            panel._on_stt_state_changed("listening")
            assert panel.dictation_bar.isHidden() is False
            assert "Listening" in panel.lbl_stt_state.text()

            panel._on_stt_audio_level(0.7, True)
            panel._on_stt_state_changed("processing")
            assert "Transcribing" in panel.lbl_stt_state.text()
            assert panel.waveform_widget.mode == "processing"

            # User already has text and places cursor at start to edit manually
            panel.edit_input.setPlainText("Prefix text")
            start_cur = panel.edit_input.textCursor()
            start_cur.movePosition(QTextCursor.Start)
            panel.edit_input.setTextCursor(start_cur)

            # Incoming streamed segments append at end without clobbering cursor or content
            panel._on_voice_text("First chunk.")
            panel._on_voice_text("Second chunk.")
            assert panel.edit_input.toPlainText() == "Prefix text First chunk. Second chunk."
            assert panel.edit_input.textCursor().position() == 0

            panel._on_stt_state_changed("stopping")
            assert "Finishing" in panel.lbl_stt_state.text()
            assert panel.btn_stt_stop.isEnabled() is False

            panel._on_stt_state_changed("idle")
            assert panel.dictation_bar.isHidden() is True
            assert panel.waveform_widget.is_animating is False
            assert dispatched == []
        finally:
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()

    def test_chat_panel_live_partial_preview_replaces_in_place_on_commit(self, qapp, monkeypatch):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            panel.edit_input.setPlainText("Intro:")
            panel._on_voice_partial("plot the")
            assert panel.edit_input.toPlainText() == "Intro: plot the"
            panel._on_voice_partial("plot the silicon")
            assert panel.edit_input.toPlainText() == "Intro: plot the silicon"
            panel._on_voice_text("Plot the silicon peak.")
            assert panel.edit_input.toPlainText() == "Intro: Plot the silicon peak."
        finally:
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()

    def test_mid_session_language_switch_flushes_under_previous_language(self, qapp, qtbot, tmp_path):
        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        _install_dummy_model(tmp_path / "stt_model", "en")
        _install_dummy_model(tmp_path / "stt_model", "fr")

        rec = _StreamingFakeRecorder()
        cache = _OrderedSlowEngineCache(transcripts=["English part.", "French part."])
        vm = VMSTT(
            settings=settings,
            engine_cache=cache,
            recorder=rec,
            vad_config=VADConfig(silence_duration_sec=0.8),
            enable_live_preview=False,
        )
        vm.set_language("en")
        vm.toggle_dictation()
        rec.push_audio(_tone(0.6))
        # Switch EN -> FR mid-sentence before pause
        vm.set_language("fr")
        rec.push_audio(_tone(0.6))
        vm.stop_dictation()
        qtbot.waitUntil(lambda: vm.state == "idle", timeout=5000)
        assert cache.calls == ["en", "fr"]
        vm.shutdown()
        vm.deleteLater()
        rec.deleteLater()

    def test_live_preview_emits_partial_text_before_pause_commit(self, qapp, qtbot, tmp_path):
        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        _install_dummy_model(tmp_path / "stt_model", "en")

        rec = _StreamingFakeRecorder()
        cache = _OrderedSlowEngineCache(transcripts=["live preview text", "Final committed text."])
        vm = VMSTT(
            settings=settings,
            engine_cache=cache,
            recorder=rec,
            vad_config=VADConfig(silence_duration_sec=0.8),
            enable_live_preview=True,
        )
        partials: list[str] = []
        finals: list[str] = []
        vm.partial_text_updated.connect(lambda t: partials.append(t) if t else None)
        vm.text_ready.connect(finals.append)

        vm.toggle_dictation()
        # Push 0.7 s of continuous speech (no pause yet!) -> triggers rolling preview
        rec.push_audio(_tone(0.7))
        qtbot.waitUntil(lambda: len(partials) >= 1, timeout=5000)
        assert partials[0] == "live preview text"
        assert finals == []
        assert vm.state == "listening"

        # Stop flushes final committed text cleanly
        vm.stop_dictation()
        qtbot.waitUntil(lambda: vm.state == "idle", timeout=5000)
        assert finals == ["Final committed text."]
        vm.shutdown()
        vm.deleteLater()
        rec.deleteLater()

    def test_composer_height_does_not_collapse_across_multiline_partial_updates(
        self, qapp, monkeypatch
    ):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            panel.resize(480, 700)
            panel.show()
            qapp.processEvents()

            p1 = (
                "Hello spectroscopy assistant, please load the silicon wafer Raman map "
                "and normalize every spectrum to the main reference peak near five hundred "
                "twenty reciprocal centimeters before subtracting a polynomial baseline."
            )
            p2 = p1 + " Then fit two Lorentzian peaks and compare the FWHM by zone."
            p3 = p2 + " Finally plot a wafer map and a histogram in Graphs."

            panel._on_voice_partial(p1)
            qapp.processEvents()
            h1 = panel.edit_input.height()
            assert h1 > panel.edit_input._min_height + panel.edit_input.fontMetrics().lineSpacing()

            # Repeated partial updates and identical no-op updates must never collapse height
            panel._on_voice_partial(p2)
            qapp.processEvents()
            h2 = panel.edit_input.height()
            assert h2 >= h1

            panel._on_voice_partial(p2)
            qapp.processEvents()
            assert panel.edit_input.height() == h2

            panel._on_voice_text(p3)
            qapp.processEvents()
            assert panel.edit_input.height() >= h2
        finally:
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()

    def test_elapsed_tick_updates_tooltip_without_reapplying_mic_styles(
        self, qapp, monkeypatch
    ):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            panel._on_stt_state_changed("listening")
            calls: list[int] = []
            monkeypatch.setattr(panel, "_update_mic_button_ui", lambda: calls.append(1))
            panel._on_stt_elapsed_changed(7)
            assert calls == []
            assert "7s" in panel.btn_mic.toolTip()
        finally:
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()
