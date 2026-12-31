"""GUI and integration tests for Welcome / Onboarding, What's New, MenuBar, and Settings."""

from __future__ import annotations

import gc
import json

from PySide6.QtCore import QEvent
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog

import spectroview.main as main_mod
from spectroview import VERSION
from spectroview.i18n import get_language, set_language
from spectroview.settings.m_settings import MSettings
from spectroview.settings.ui.settings_dialog import SettingsDialog
from spectroview.settings.vm_settings import VMSettings
from spectroview.view.components.common.v_menubar import VMenuBar
from spectroview.view.theme import ThemeManager
from spectroview.welcome.m_welcome_state import WelcomeMode, resolve_startup_welcome
from spectroview.welcome.ui.v_welcome_dialog import VWelcomeDialog
from spectroview.welcome.ui.v_whats_new_view import _ImagePreviewDialog
from spectroview.welcome.vm_welcome import VMWelcome


class TestOnboardingWizardFlow:
    def test_5_step_onboarding_live_language_theme_config_restore_and_finish(
        self, qapp, tmp_path, monkeypatch
    ):
        # Create a working folder containing a portable config.json
        wf = tmp_path / "lab_working"
        wf.mkdir()
        (wf / "config.json").write_text(
            json.dumps({"version": "1.0", "fit_settings": {"max_ite": 321}}),
            encoding="utf-8",
        )

        settings = MSettings()
        vm = VMWelcome(settings=settings)
        dlg = VWelcomeDialog(
            vm,
            mode=WelcomeMode.ONBOARDING,
            current_version=VERSION,
            is_startup=True,
        )
        theme_events = []
        lang_events = []
        dlg.theme_selected.connect(theme_events.append)
        dlg.language_selected.connect(lang_events.append)
        dlg.language_selected.connect(lambda code: set_language(code, persist=False))
        try:
            ov = dlg.onboarding_view
            assert ov.current_step == 0
            assert ov.btn_back.isEnabled() is False
            assert ov.btn_skip_step.isHidden() is True

            # Step 1: live language & theme swatch selection
            fr_idx = ov.cbb_language.findData("fr")
            assert fr_idx >= 0
            ov.cbb_language.setCurrentIndex(fr_idx)
            assert lang_events == ["fr"]
            assert get_language() == "fr"
            assert ov.btn_skip_setup.text() == "Passer la configuration"

            ov._theme_swatches["dark"].selected.emit("dark")
            assert theme_events == ["dark"]

            # Step 2: working folder selection triggers config.json restore notice
            ov.btn_next.click()
            assert ov.current_step == 1
            monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(wf))
            ov.btn_browse_folder.click()
            assert ov.le_working_folder.text() == str(wf)
            assert ov.lbl_config_restored.isHidden() is False
            assert settings.load_fit_settings()["max_ite"] == 321
            ov.chk_show_whats_new.setChecked(False)

            # Step 3 (optional): pick PL (eV) + fit negative + Gray Mode plot background
            ov.btn_next.click()
            assert ov.current_step == 2
            assert ov.btn_skip_step.isHidden() is False
            ov._profile_cards["PL (eV)"].selected.emit("PL (eV)")
            ov.chk_fit_negative.setChecked(True)
            gray_idx = ov.cbb_plot_bg.findData("Gray Mode")
            assert gray_idx >= 0
            ov.cbb_plot_bg.setCurrentIndex(gray_idx)

            # Step 4 (optional): test AI connection via mocked VMSettings worker
            ov.btn_next.click()
            assert ov.current_step == 3
            assert ov.btn_skip_step.isHidden() is False
            captured_probe = []
            monkeypatch.setattr(
                vm.vm_settings,
                "test_connection",
                lambda prov, key, url, mod: (
                    captured_probe.append((prov, key, url, mod)),
                    vm.vm_settings.connection_test_finished.emit(True, "Connected OK"),
                ),
            )
            ov.edit_ai_url.setText("https://llm.lab.local/v1")
            ov.edit_ai_models.setText("model-x, model-y")
            ov.btn_test_ai.click()
            assert captured_probe == [("Custom", "", "https://llm.lab.local/v1", "model-x")]
            assert "Connected OK" in ov.lbl_ai_test_status.text()
            ov.chk_mcp_enabled.setChecked(True)

            # Step 5: summary & finish
            ov.btn_next.click()
            assert ov.current_step == 4
            assert ov.btn_next.text() == "Commencer avec SPECTROview"
            assert "PL (eV)" in ov._summary_rows["peak_profile"][1].text()
            ov.btn_next.click()

            assert dlg.result() == VWelcomeDialog.DialogCode.Accepted
            assert settings.get_onboarding_status() == "completed"
            assert settings.get_last_launched_version() == VERSION
            assert settings.get_last_seen_whats_new_version() == VERSION
            assert settings.get_language() == "fr"
            assert settings.get_theme() == "dark"
            assert settings.get_show_whats_new_on_update() is False
            assert settings.load_fit_settings()["fit_negative"] is True
            assert settings.load_fit_settings()["peak_profile"] == "PL (eV)"
            assert settings.load_view_options()["theme"] == "Gray Mode"
            assert settings.load_mcp_settings()["mcp_enabled"] is True
            assert settings.load_ai_settings()["custom_base_url"] == "https://llm.lab.local/v1"
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()

    def test_startup_skip_persists_skipped_and_reopened_cancel_rolls_back(self, qapp):
        settings = MSettings()
        vm = VMWelcome(settings=settings)
        dlg = VWelcomeDialog(
            vm,
            mode=WelcomeMode.ONBOARDING,
            current_version=VERSION,
            is_startup=True,
        )
        try:
            dlg.onboarding_view._theme_swatches["light"].selected.emit("light")
            dlg.onboarding_view.btn_skip_setup.click()
            assert settings.get_onboarding_status() == "skipped"
            assert settings.get_last_launched_version() == VERSION
            assert settings.get_last_seen_whats_new_version() == VERSION
            assert settings.get_theme() == "light"
        finally:
            dlg.close()
            dlg.deleteLater()

        # Reopened Setup Guide dismissed with Skip must roll back theme preview and keep completed status
        settings.set_onboarding_status("completed")
        settings.set_theme("gray")
        vm2 = VMWelcome(settings=settings)
        dlg2 = VWelcomeDialog(
            vm2,
            mode=WelcomeMode.ONBOARDING,
            current_version=VERSION,
            is_startup=False,
        )
        rolled_back = []
        dlg2.theme_selected.connect(rolled_back.append)
        try:
            settings.set_theme("dark")  # simulate live preview applied by Main.toggle_theme
            dlg2.onboarding_view.btn_skip_setup.click()
            assert rolled_back == ["gray"]
            assert settings.get_onboarding_status() == "completed"
        finally:
            dlg2.close()
            dlg2.deleteLater()
            qapp.processEvents()


class TestWhatsNewShowcase:
    def test_renders_cards_lightbox_svg_fallback_action_and_switch(self, qapp, monkeypatch):
        settings = MSettings()
        vm = VMWelcome(settings=settings)
        dlg = VWelcomeDialog(
            vm,
            mode=WelcomeMode.WHATS_NEW,
            current_version=VERSION,
            is_startup=True,
            is_legacy_upgrade=True,
        )
        actions = []
        dlg.action_requested.connect(actions.append)
        try:
            wnv = dlg.whats_new_view
            assert len(wnv._cards) == 4

            # Image card opens lightbox on click
            img_card = wnv._cards[0]
            assert img_card._image_path is not None
            lightbox_opened = []
            monkeypatch.setattr(
                _ImagePreviewDialog,
                "exec",
                lambda self: lightbox_opened.append(self.windowTitle()) or 1,
            )
            img_card._preview_frame.clicked.emit()
            assert len(lightbox_opened) == 1

            # Icon-only AI/STT card renders crisp SVG fallback cleanly and escapes '&' for QPushButton
            svg_card = wnv._cards[-1]
            assert svg_card._image_path is None
            assert not svg_card._lbl_preview.pixmap().isNull()
            for lbl in (
                dlg.onboarding_view.lbl_config_restored,
                dlg.onboarding_view._ai_badges[0],
                wnv._lbl_version_pill,
                svg_card._lbl_badge,
            ):
                assert "}}" not in lbl.styleSheet()
            fm = svg_card._lbl_badge.fontMetrics()
            assert svg_card._lbl_badge.sizeHint().width() >= fm.horizontalAdvance(svg_card._lbl_badge.text()) + 12
            assert svg_card._lbl_badge.sizeHint().height() >= 16
            assert svg_card._btn_action is not None
            assert "&&" in svg_card._btn_action.text()

            # Switch to Setup Guide acknowledges What's New and changes mode without auto-completing onboarding
            wnv.btn_setup_guide.click()
            assert dlg.mode == WelcomeMode.ONBOARDING
            assert settings.get_last_seen_whats_new_version() == VERSION
            assert settings.get_onboarding_status() == "not_started"

            # Re-open in What's New mode and trigger a deep-link action
            dlg2 = VWelcomeDialog(
                vm,
                mode=WelcomeMode.WHATS_NEW,
                current_version=VERSION,
                is_startup=False,
            )
            dlg2.action_requested.connect(actions.append)
            try:
                dlg2.whats_new_view._cards[1]._btn_action.click()
                assert len(actions) == 1
                assert actions[0]["type"] == "workspace"
                assert actions[0]["target"] == "maps"
            finally:
                dlg2.close()
                dlg2.deleteLater()
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()

    def test_legacy_upgrade_chains_whats_new_into_onboarding_and_finishes(
        self, qapp, tmp_path
    ):
        wf = tmp_path / "existing_lab"
        wf.mkdir()
        settings = MSettings()
        settings.set_theme("dark")
        settings.set_working_folder(str(wf))
        decision = resolve_startup_welcome(settings, VERSION)
        assert decision.mode == WelcomeMode.WHATS_NEW
        assert decision.follow_up_mode == WelcomeMode.ONBOARDING
        assert decision.is_legacy_upgrade is True

        vm = VMWelcome(settings=settings)
        dlg = VWelcomeDialog(
            vm,
            mode=decision.mode,
            current_version=VERSION,
            release=decision.release,
            is_startup=True,
            is_legacy_upgrade=decision.is_legacy_upgrade,
            follow_up_mode=decision.follow_up_mode,
        )
        try:
            wnv = dlg.whats_new_view
            ov = dlg.onboarding_view
            assert dlg.mode == WelcomeMode.WHATS_NEW
            assert wnv.btn_continue.text() == "Continue to Setup Guide"
            assert wnv.btn_setup_guide.isHidden() is True

            # Continue transitions into Onboarding pre-populated with existing settings
            wnv.btn_continue.click()
            assert dlg.mode == WelcomeMode.ONBOARDING
            assert settings.get_last_seen_whats_new_version() == VERSION
            assert settings.get_last_launched_version() == ""
            assert settings.get_onboarding_status() == "in_progress"
            assert ov.collect_choices()["theme"] == "dark"
            assert ov.le_working_folder.text() == str(wf)
            assert wnv.btn_continue.text() == "Continue"
            assert wnv.btn_setup_guide.isHidden() is False

            # Step through and finish onboarding
            while ov.current_step < 4:
                ov.btn_next.click()
            ov.btn_next.click()

            assert dlg.result() == VWelcomeDialog.DialogCode.Accepted
            assert settings.get_onboarding_status() == "completed"
            assert settings.get_last_launched_version() == VERSION
            assert settings.get_last_seen_whats_new_version() == VERSION
            assert resolve_startup_welcome(settings, VERSION).mode == WelcomeMode.NONE
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()

    def test_legacy_upgrade_rejecting_whats_new_skips_onboarding(self, qapp):
        settings = MSettings()
        settings.set_theme("dark")
        decision = resolve_startup_welcome(settings, VERSION)
        assert decision.follow_up_mode == WelcomeMode.ONBOARDING

        vm = VMWelcome(settings=settings)
        dlg = VWelcomeDialog(
            vm,
            mode=decision.mode,
            current_version=VERSION,
            release=decision.release,
            is_startup=True,
            is_legacy_upgrade=True,
            follow_up_mode=decision.follow_up_mode,
        )
        try:
            dlg.reject()
            assert settings.get_onboarding_status() == "skipped"
            assert settings.get_last_launched_version() == VERSION
            assert settings.get_last_seen_whats_new_version() == VERSION
            assert resolve_startup_welcome(settings, VERSION).mode == WelcomeMode.NONE
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()

    def test_theme_refresh_across_modern_dark_gray_and_light(self, qapp):
        settings = MSettings()
        mgr = ThemeManager(settings)
        vm = VMWelcome(settings=settings)
        dlg = VWelcomeDialog(vm, mode=WelcomeMode.ONBOARDING, current_version=VERSION)
        try:
            for theme_key in ("dark", "gray", "light"):
                mgr.apply(theme_key)
                dlg.refresh_theme_styles()
                assert not dlg.onboarding_view.grab().isNull()
                dlg.set_mode(WelcomeMode.WHATS_NEW)
                assert not dlg.whats_new_view.grab().isNull()
                dlg.set_mode(WelcomeMode.ONBOARDING)
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()


class TestMenuBarSettingsAndMainIntegration:
    def test_menubar_version_popup_menu_emits_all_signals(self, qapp):
        menubar = VMenuBar()
        try:
            menu = menubar._build_version_menu()
            non_sep = [a for a in menu.actions() if not a.isSeparator()]
            assert len(non_sep) == 3

            events = []
            menubar.whats_new_requested.connect(lambda: events.append("whats_new"))
            menubar.onboarding_requested.connect(lambda: events.append("onboarding"))
            menubar.version_requested.connect(lambda: events.append("releases"))

            non_sep[0].trigger()
            non_sep[1].trigger()
            non_sep[2].trigger()
            assert events == ["whats_new", "onboarding", "releases"]
        finally:
            menubar.close()
            menubar.deleteLater()

    def test_settings_dialog_whats_new_checkbox_and_about_buttons(self, qapp):
        vm = VMSettings()
        dlg = SettingsDialog(vm)
        events = []
        dlg.open_whats_new_requested.connect(lambda: events.append("whats_new"))
        dlg.open_onboarding_requested.connect(lambda: events.append("onboarding"))
        try:
            assert dlg.chk_show_whats_new.isChecked() is True
            dlg.chk_show_whats_new.setChecked(False)
            dlg._on_accept()

            reloaded = SettingsDialog(VMSettings())
            try:
                assert reloaded.chk_show_whats_new.isChecked() is False
            finally:
                reloaded.close()
                reloaded.deleteLater()

            dlg.btn_whats_new.click()
            dlg.btn_setup_guide.click()
            assert events == ["whats_new", "onboarding"]
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()

    def test_main_startup_detects_fresh_install_before_theme_writes_defaults(
        self, qapp, monkeypatch
    ):
        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        shown = []
        monkeypatch.setattr(
            main_mod.Main,
            "show_welcome_dialog",
            lambda self, **kwargs: shown.append(kwargs) or 1,
        )
        win = main_mod.Main()
        try:
            # ThemeManager.apply() wrote 'theme' during __init__, yet decision captured fresh install beforehand
            assert win._has_existing_user_settings is False
            assert win._startup_welcome_decision.mode == WelcomeMode.ONBOARDING

            # Default offscreen auto-call is safely suppressed
            win._maybe_show_startup_welcome(allow_offscreen=False)
            assert shown == []

            # Reset dispatch flag and test explicit allow_offscreen=True
            win._welcome_dispatched = False
            win._maybe_show_startup_welcome(allow_offscreen=True)
            assert len(shown) == 1
            assert shown[0]["mode"] == WelcomeMode.ONBOARDING
            assert shown[0]["follow_up_mode"] == WelcomeMode.NONE
            assert shown[0]["is_startup"] is True
        finally:
            win.close()
            win.deleteLater()
            qapp.sendPostedEvents(None, QEvent.DeferredDelete)
            qapp.processEvents()
            gc.collect()

    def test_main_startup_legacy_upgrade_forwards_follow_up_mode(
        self, qapp, monkeypatch
    ):
        MSettings().set_theme("dark")
        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        shown = []
        monkeypatch.setattr(
            main_mod.Main,
            "show_welcome_dialog",
            lambda self, **kwargs: shown.append(kwargs) or 1,
        )
        win = main_mod.Main()
        try:
            assert win._has_existing_user_settings is True
            assert win._startup_welcome_decision.mode == WelcomeMode.WHATS_NEW
            assert win._startup_welcome_decision.follow_up_mode == WelcomeMode.ONBOARDING

            win._welcome_dispatched = False
            win._maybe_show_startup_welcome(allow_offscreen=True)
            assert len(shown) == 1
            assert shown[0]["mode"] == WelcomeMode.WHATS_NEW
            assert shown[0]["follow_up_mode"] == WelcomeMode.ONBOARDING
            assert shown[0]["is_legacy_upgrade"] is True
            assert shown[0]["is_startup"] is True
        finally:
            win.close()
            win.deleteLater()
            qapp.sendPostedEvents(None, QEvent.DeferredDelete)
            qapp.processEvents()
            gc.collect()

    def test_main_dispatch_welcome_actions(self, qapp, monkeypatch):
        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        opened_urls = []
        opened_settings = []
        monkeypatch.setattr(
            QDesktopServices,
            "openUrl",
            lambda url: opened_urls.append(url.toString()) or True,
        )
        win = main_mod.Main()
        monkeypatch.setattr(win, "_open_settings", lambda section="general": opened_settings.append(section))
        try:
            win._dispatch_welcome_action({"type": "workspace", "target": "graphs"})
            assert win.tabWidget.currentWidget() is win.v_graphs_workspace
            win._dispatch_welcome_action({"type": "workspace", "target": "spectra"})
            assert win.tabWidget.currentWidget() is win.v_spectra_workspace
            win._dispatch_welcome_action({"type": "settings", "target": "stt"})
            assert opened_settings == ["stt"]
            win._dispatch_welcome_action({"type": "docs", "target": "user_manual/mva/"})
            assert opened_urls[-1].endswith("/user_manual/mva/")
        finally:
            win.close()
            win.deleteLater()
            qapp.sendPostedEvents(None, QEvent.DeferredDelete)
            qapp.processEvents()
            gc.collect()
