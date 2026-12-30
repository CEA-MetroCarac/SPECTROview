"""Unit & integration tests for STTTabPage, VMSTT, and VChatPanel dictation workflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

from spectroview.ai_features.stt.m_stt_models import get_model_dir, get_model_spec
from spectroview.ai_features.stt.vm_stt import VMSTT
from spectroview.ai_features.chat.v_chat_panel import VChatPanel
from spectroview.settings.m_settings import MSettings
from spectroview.settings.ui.settings_dialog import SettingsDialog
from spectroview.settings.vm_settings import VMSettings


def _install_dummy_model(stt_root: Path, lang_code: str) -> Path:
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
    (model_dir / "tokens.json").write_text(json.dumps(["<blk>", "▁hello"] * 100), encoding="utf-8")
    for fspec in spec.files:
        if fspec.filename.endswith(".onnx"):
            (model_dir / fspec.filename).write_bytes(b"\x08\x09" + b"\x00" * fspec.expected_min_bytes)
    return model_dir


class _FakeRecorder(QObject):
    recording_started = Signal()
    recording_stopped = Signal(object, int)
    audio_level_changed = Signal(float)
    elapsed_changed = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._recording = False
        self.next_audio = np.ones(4000, dtype=np.float32) * 0.1

    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> bool:
        self._recording = True
        self.recording_started.emit()
        return True

    def stop(self):
        self._recording = False
        self.recording_stopped.emit(self.next_audio, 16000)
        return self.next_audio

    def cancel(self) -> None:
        self._recording = False


class _FakeEngineCache:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.unloaded = 0

    def transcribe(self, waveform, lang_code, stt_root, sample_rate=16000, cancel_event=None) -> str:
        self.calls.append(lang_code)
        return "Bonjour le monde." if lang_code == "fr" else "Hello Raman world."

    def unload(self, model_id=None) -> None:
        self.unloaded += 1


class TestSTTTabUI:
    def test_stt_tab_without_working_folder_shows_configure_button(self, qapp, monkeypatch):
        vm = VMSettings()
        dialog = SettingsDialog(vm)
        dialog.select_section("stt")
        tab = dialog._tab_stt
        assert dialog._stack.currentWidget() is tab
        assert tab.btn_configure_folder.isHidden() is False
        assert tab.btn_open_folder.isEnabled() is False
        assert set(tab._cards.keys()) == {"en", "fr"}
        # Clicking Cancel (reject) must also clean up workers, not only closeEvent()
        cleaned: list[int] = []
        monkeypatch.setattr(vm, "cancel_stt_download", lambda: cleaned.append(1))
        dialog.reject()
        assert len(cleaned) >= 1
        dialog.close()

    def test_stt_tab_detects_installed_model_and_open_folder(self, qapp, tmp_path, monkeypatch):
        from PySide6.QtGui import QDesktopServices

        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        _install_dummy_model(tmp_path / "stt_model", "en")

        vm = VMSettings()
        dialog = SettingsDialog(vm)
        dialog.select_section("stt")
        tab = dialog._tab_stt

        assert tab.btn_configure_folder.isHidden() is True
        assert tab.btn_open_folder.isEnabled() is True
        assert "Installed" in tab._cards["en"].lbl_status_pill.text()
        assert "Not installed" in tab._cards["fr"].lbl_status_pill.text()

        opened: list[str] = []
        monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: opened.append(u.toLocalFile()))
        tab._on_open_folder()
        assert len(opened) == 1
        assert "stt_model" in opened[0]

        # Delete English model with confirmation mocked
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.Yes)
        tab._on_delete_requested("en")
        assert "Not installed" in tab._cards["en"].lbl_status_pill.text()
        # Clicking Cancel (reject) must also clean up workers, not only closeEvent()
        cleaned: list[int] = []
        monkeypatch.setattr(vm, "cancel_stt_download", lambda: cleaned.append(1))
        dialog.reject()
        assert len(cleaned) >= 1
        dialog.close()

    def test_stt_tab_download_progress_and_completion_updates_card(self, qapp, tmp_path):
        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        vm = VMSettings()
        dialog = SettingsDialog(vm)
        tab = dialog._tab_stt

        tab._on_download_progress("fr", 42, 19 * 1024 * 1024, 45 * 1024 * 1024)
        assert tab._cards["fr"].progress_bar.value() == 42
        assert tab._cards["fr"].progress_bar.isHidden() is False

        _install_dummy_model(tmp_path / "stt_model", "fr")
        tab._on_download_finished("fr", True, "Installed French TinyASR model (fr-de).")
        assert "Installed" in tab._cards["fr"].lbl_status_pill.text()
        assert tab._cards["fr"].progress_bar.isHidden() is True
        dialog.close()

    def test_stt_tab_copy_huggingface_link_button_order_and_clipboard(self, qapp):
        vm = VMSettings()
        dialog = SettingsDialog(vm)
        dialog.select_section("stt")
        tab = dialog._tab_stt

        clipboard = QApplication.clipboard()
        assert clipboard is not None

        for lang_code in ("en", "fr"):
            card = tab._cards[lang_code]
            assert card.btn_copy_link.isHidden() is False
            assert card.btn_copy_link.isEnabled() is True

            # Verify button order in the card's top row layout
            top_layout = card.layout().itemAt(0).layout()
            widgets = [
                top_layout.itemAt(i).widget()
                for i in range(top_layout.count())
                if top_layout.itemAt(i).widget() is not None
            ]
            assert (
                widgets.index(card.btn_copy_link)
                < widgets.index(card.btn_download)
                < widgets.index(card.btn_cancel)
                < widgets.index(card.btn_delete)
            )

            clipboard.clear()
            card.btn_copy_link.click()
            assert clipboard.text() == card.spec.huggingface_url
            assert card.btn_copy_link.text() == "Copied!"
            assert card._copy_reset_timer.isActive() is True

            card._reset_copy_link_btn()
            assert card.btn_copy_link.text() == "Copy HF Link"
            assert card.spec.huggingface_url in card.btn_copy_link.toolTip()

        dialog.close()


class TestVMSTTAndChatWorkflow:
    def test_missing_model_emits_setup_signal_and_shows_button(self, qapp, monkeypatch):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            opened = []
            panel.open_stt_settings_requested.connect(lambda: opened.append(True))

            panel._on_mic_toggle()
            cards = panel.messages_container.findChildren(QObject, "sttMissingModelCard")
            assert len(cards) == 1
            # Repeated trigger deduplicates missing-model cards instead of stacking
            panel._on_stt_missing_model("en", "missing")
            cards = panel.messages_container.findChildren(QObject, "sttMissingModelCard")
            assert len(cards) == 1
            panel.open_stt_settings_requested.emit()
            assert opened == [True]
        finally:
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()

    def test_reload_settings_preserves_warm_cache_and_send_stops_dictation(self, qapp, monkeypatch):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            unloads: list[int] = []
            monkeypatch.setattr(panel._stt, "on_models_changed", lambda: unloads.append(1))
            panel.reload_settings()
            assert unloads == []
            panel.on_stt_models_changed()
            assert unloads == [1]

            # Active dictation is cancelled cleanly before sending (when provider is ready)
            cancels: list[int] = []
            monkeypatch.setattr(panel._stt, "cancel", lambda: cancels.append(1))
            monkeypatch.setattr(panel.vm, "is_available", lambda: True)
            monkeypatch.setattr(panel.vm, "process_query", lambda *a, **kw: None)
            panel._stt._state = "listening"
            panel.edit_input.setPlainText("test prompt")
            panel._on_send()
            assert cancels == [1]
        finally:
            panel._stt._state = "idle"
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()

    def test_async_record_transcribe_and_language_switch_en_fr(self, qapp, qtbot, tmp_path):
        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        _install_dummy_model(tmp_path / "stt_model", "en")
        _install_dummy_model(tmp_path / "stt_model", "fr")

        recorder = _FakeRecorder()
        cache = _FakeEngineCache()
        vm = VMSTT(settings=settings, engine_cache=cache, recorder=recorder)
        texts: list[str] = []
        vm.text_ready.connect(texts.append)

        # English session
        vm.set_language("en")
        vm.toggle_dictation()
        assert vm.state == "listening"
        with qtbot.waitSignal(vm.text_ready, timeout=5000):
            vm.toggle_dictation()
        qtbot.waitUntil(lambda: vm.state == "idle", timeout=5000)
        assert texts[-1] == "Hello Raman world."

        # Switch to French and repeat session
        vm.set_language("fr")
        vm.toggle_dictation()
        with qtbot.waitSignal(vm.text_ready, timeout=5000):
            vm.toggle_dictation()
        qtbot.waitUntil(lambda: vm.state == "idle", timeout=5000)
        assert texts[-1] == "Bonjour le monde."
        assert cache.calls == ["en", "fr"]
        vm.shutdown()
        vm.deleteLater()
        recorder.deleteLater()

    def test_silence_returns_cleanly_to_idle_without_transcribing(self, qapp, qtbot, tmp_path):
        settings = MSettings()
        settings.set_working_folder(str(tmp_path))
        _install_dummy_model(tmp_path / "stt_model", "en")

        recorder = _FakeRecorder()
        recorder.next_audio = np.zeros(4000, dtype=np.float32)
        cache = _FakeEngineCache()
        vm = VMSTT(settings=settings, engine_cache=cache, recorder=recorder)
        errors: list[str] = []
        vm.error_occurred.connect(errors.append)

        vm.toggle_dictation()
        vm.toggle_dictation()
        qtbot.waitUntil(lambda: vm.state == "idle", timeout=5000)
        assert errors == []
        assert cache.calls == []
        vm.shutdown()
        vm.deleteLater()
        recorder.deleteLater()

    def test_chat_panel_appends_transcription_without_auto_sending(self, qapp, monkeypatch):
        monkeypatch.setattr(VChatPanel, "_refresh_status", lambda self: None)
        panel = VChatPanel()
        try:
            dispatched = []
            monkeypatch.setattr(panel.vm, "process_query", lambda *a, **kw: dispatched.append(a))

            panel.edit_input.setPlainText("Initial prompt:")
            panel._on_voice_text("plot the Si peak")
            assert panel.edit_input.toPlainText() == "Initial prompt: plot the Si peak"
            assert dispatched == []
        finally:
            panel._stt.shutdown()
            panel.vm.shutdown()
            panel.close()
