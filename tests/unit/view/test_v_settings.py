"""Tests for spectroview.settings - VSettingsDialog, VMSettings, and modular tabs.

Covers:
- AI tab's "Provider Presets" collapsible section
- Top-level AI fields round-trip
- Provider connection test flow
- Unified Working Folder controls (Browse, Open folder, Export/Restore Config buttons)
- Two-panel sidebar navigation and live search filtering
- Theme selection combobox (4 themes) and theme_selected signal
- About tab compact layout, citation retention, key capabilities removal, and update check signal
- Fit Settings dedicated fit_curve icon
- Text selectable by mouse on informational labels
- Real-time search option and groupbox highlighting
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from spectroview.view.components.v_settings import VSettingsDialog
from spectroview.viewmodel.vm_settings import VMSettings


def _dialog(qapp):
    vm = VMSettings()
    return VSettingsDialog(vm)


class TestProviderPresetsCollapsible:
    def test_collapsed_by_default(self, qapp):
        dialog = _dialog(qapp)
        assert dialog.btn_toggle_providers.isChecked() is False
        assert dialog.frame_provider_presets.isHidden() is True

    def test_toggle_expands_and_collapses(self, qapp):
        dialog = _dialog(qapp)
        dialog.btn_toggle_providers.setChecked(True)
        assert dialog.frame_provider_presets.isHidden() is False
        assert "▾" in dialog.btn_toggle_providers.text()

        dialog.btn_toggle_providers.setChecked(False)
        assert dialog.frame_provider_presets.isHidden() is True
        assert "▸" in dialog.btn_toggle_providers.text()


class TestAISettingsRoundTrip:
    def test_provider_and_top_level_fields_save_and_reload(self, qapp):
        dialog = _dialog(qapp)
        dialog.edit_custom.setText("custom-key")
        dialog.edit_custom_url.setText("https://example.com/v1")
        dialog.edit_custom_models.setText("model-a, model-b")
        dialog.edit_custom_label.setText("Lab-LLM")
        dialog.edit_openai.setText("openai-key")
        dialog.edit_anthropic.setText("anthropic-key")
        dialog.chk_mcp_enabled.setChecked(True)
        dialog.spin_mcp_port.setValue(9012)

        dialog._on_accept()

        reloaded = _dialog(qapp)
        assert reloaded.edit_custom.text() == "custom-key"
        assert reloaded.edit_custom_url.text() == "https://example.com/v1"
        assert reloaded.edit_custom_models.text() == "model-a, model-b"
        assert reloaded.edit_custom_label.text() == "Lab-LLM"
        assert reloaded.edit_openai.text() == "openai-key"
        assert reloaded.edit_anthropic.text() == "anthropic-key"
        assert reloaded.chk_mcp_enabled.isChecked() is True
        assert reloaded.spin_mcp_port.value() == 9012
        assert "9012" in reloaded.lbl_mcp_endpoint.text()

    def test_max_agent_turns_defaults_range_and_round_trip(self, qapp):
        dialog = _dialog(qapp)
        assert dialog.spin_max_agent_turns.minimum() == 50
        assert dialog.spin_max_agent_turns.maximum() == 1000
        assert dialog.spin_max_agent_turns.value() == 200

        dialog.spin_max_agent_turns.setValue(600)
        dialog._on_accept()

        reloaded = _dialog(qapp)
        assert reloaded.spin_max_agent_turns.value() == 600

    def test_search_turns_selects_ai_tab_and_highlights_agent_group(self, qapp):
        dialog = _dialog(qapp)
        dialog._search_edit.setText("turns")
        assert dialog._stack.currentWidget() is dialog._tab_ai
        assert "border" in dialog._tab_ai.grp_agent.styleSheet()


class TestAIConnectionTest:
    def test_test_connection_controls_exist(self, qapp):
        dialog = _dialog(qapp)
        assert hasattr(dialog, "cbb_test_provider")
        assert hasattr(dialog, "btn_test_connection")
        assert hasattr(dialog, "lbl_test_status")
        assert dialog.cbb_test_provider.currentText() == "Custom"
        assert "Test Connection" in dialog.btn_test_connection.text()

    def test_test_connection_success_flow(self, qapp):
        dialog = _dialog(qapp)
        dialog._on_connection_test_finished(True, "Connected to Ollama (3 models available)")
        assert dialog.btn_test_connection.isEnabled() is True
        assert "✓" in dialog.lbl_test_status.text()
        assert "#1E9E5A" in dialog.lbl_test_status.styleSheet()

    def test_test_connection_failure_flow(self, qapp):
        dialog = _dialog(qapp)
        dialog._on_connection_test_finished(False, "Connection refused: endpoint not reachable")
        assert dialog.btn_test_connection.isEnabled() is True
        assert "✕" in dialog.lbl_test_status.text()
        assert "#D14343" in dialog.lbl_test_status.styleSheet()

    def test_vm_test_connection_missing_key(self, qapp, qtbot):
        vm = VMSettings()
        with qtbot.waitSignal(vm.connection_test_finished, timeout=5000) as blocker:
            vm.test_connection("OpenAI", api_key="")
        success, msg = blocker.args
        assert success is False
        assert "API key is required" in msg
        vm.cancel_test_connection()


class TestUnifiedWorkingFolderUI:
    def test_chat_history_groupbox_removed_from_ai_tab(self, qapp):
        dialog = _dialog(qapp)
        assert not hasattr(dialog, "le_history_folder")
        assert not hasattr(dialog, "btn_history_folder")

    def test_open_working_folder_button_exists(self, qapp):
        dialog = _dialog(qapp)
        assert hasattr(dialog, "btn_open_working_folder")
        assert "Open" in dialog.btn_open_working_folder.text()

    def test_open_working_folder_triggers_desktop_services(self, qapp, tmp_path, monkeypatch):
        import os
        from PySide6.QtGui import QDesktopServices
        opened_urls = []
        monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toLocalFile()))
        dialog = _dialog(qapp)
        target_dir = str(tmp_path / "work_dir")
        dialog.le_working_folder.setText(target_dir)
        dialog._on_open_working_folder()
        assert len(opened_urls) == 1
        assert os.path.normpath(opened_urls[0]) == os.path.normpath(target_dir)

    def test_config_backup_restore_buttons_exist(self, qapp):
        dialog = _dialog(qapp)
        assert hasattr(dialog, "btn_export_config")
        assert hasattr(dialog, "btn_import_config")
        assert "Export Config" in dialog.btn_export_config.text()
        assert "Restore Config" in dialog.btn_import_config.text()

    def test_export_config_flow(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        dialog = _dialog(qapp)
        monkeypatch.setattr(dialog.vm, "export_config_dialog", lambda parent: "/path/to/backup.json")
        info_called = []
        monkeypatch.setattr(QMessageBox, "information", lambda p, t, m: info_called.append(m))
        dialog._on_export_config()
        assert len(info_called) == 1
        assert "/path/to/backup.json" in info_called[0]

    def test_import_config_flow(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        dialog = _dialog(qapp)
        monkeypatch.setattr(dialog.vm, "import_config_dialog", lambda parent: True)
        info_called = []
        monkeypatch.setattr(QMessageBox, "information", lambda p, t, m: info_called.append(m))
        dialog._on_import_config()
        assert len(info_called) == 1
        assert "restored successfully" in info_called[0]


class TestTwoPanelNavigationAndSearch:
    def test_sidebar_contains_all_four_sections(self, qapp):
        dialog = _dialog(qapp)
        assert dialog._nav_list.count() == 6
        # Verify horizontal scroll bar is disabled to keep sidebar clean
        assert dialog._nav_list.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        items = [dialog._nav_list.item(i).text() for i in range(6)]
        assert items == ["General", "Fit Settings", "AI Settings", "AI Skills", "STT", "About"]

    def test_fit_settings_uses_fit_curve_icon(self, qapp):
        dialog = _dialog(qapp)
        fit_section = dialog._sections[1]
        assert fit_section[1] == "Fit Settings"
        icon = fit_section[2]
        assert not icon.isNull()

    def test_search_filters_navigation_items(self, qapp):
        dialog = _dialog(qapp)
        # Search for "tolerance" -> only "Fit Settings" matches
        dialog._search_edit.setText("tolerance")
        assert dialog._nav_list.item(0).isHidden() is True
        assert dialog._nav_list.item(1).isHidden() is False
        assert dialog._nav_list.item(2).isHidden() is True
        assert dialog._nav_list.item(3).isHidden() is True
        assert dialog._nav_list.item(4).isHidden() is True
        assert dialog._nav_list.item(5).isHidden() is True
        assert dialog._stack.currentIndex() == 1

        # Search for "mcp" -> only "AI Settings" matches
        dialog._search_edit.setText("mcp")
        assert dialog._nav_list.item(1).isHidden() is True
        assert dialog._nav_list.item(2).isHidden() is False
        assert dialog._nav_list.item(3).isHidden() is True
        assert dialog._nav_list.item(4).isHidden() is True
        assert dialog._stack.currentIndex() == 2

        # Search for "tinyasr" -> only "STT" matches
        dialog._search_edit.setText("tinyasr")
        assert dialog._nav_list.item(4).isHidden() is False
        assert dialog._nav_list.item(5).isHidden() is True
        assert dialog._stack.currentIndex() == 4

        # Search for "citation" -> only "About" matches
        dialog._search_edit.setText("citation")
        assert dialog._nav_list.item(2).isHidden() is True
        assert dialog._nav_list.item(3).isHidden() is True
        assert dialog._nav_list.item(4).isHidden() is True
        assert dialog._nav_list.item(5).isHidden() is False
        assert dialog._stack.currentIndex() == 5

        # Clear search -> all visible
        dialog._search_edit.setText("")
        for i in range(6):
            assert dialog._nav_list.item(i).isHidden() is False

    def test_select_section_and_open_about_tab(self, qapp):
        dialog = _dialog(qapp)
        dialog.select_section("fit")
        assert dialog._stack.currentIndex() == 1
        assert dialog._content_title.text() == "Fit Settings"

        dialog.select_section("ai")
        assert dialog._stack.currentIndex() == 2
        assert dialog._content_title.text() == "AI Settings"

        dialog.select_section("skills")
        assert dialog._stack.currentIndex() == 3
        assert dialog._content_title.text() == "AI Skills"

        dialog.select_section("stt")
        assert dialog._stack.currentIndex() == 4
        assert dialog._content_title.text() == "STT"

        dialog.open_about_tab()
        assert dialog._stack.currentIndex() == 5
        assert dialog._content_title.text() == "About"

        dialog.select_section("general")
        assert dialog._stack.currentIndex() == 0
        assert dialog._content_title.text() == "General"


class TestThemeSelectionAndSynchronization:
    def test_default_theme_selection_is_modern_gray(self, qapp):
        dialog = _dialog(qapp)
        assert dialog.cbb_theme.currentData() == "gray"
        assert dialog.cbb_theme.currentText() == "Modern Gray"

    def test_theme_combobox_items(self, qapp):
        dialog = _dialog(qapp)
        assert hasattr(dialog, "cbb_theme")
        cbb = dialog.cbb_theme
        assert cbb.count() == 5
        items = [(cbb.itemText(i), cbb.itemData(i)) for i in range(cbb.count())]
        expected = [
            ("Modern Dark", "dark"),
            ("Modern Gray", "gray"),
            ("Modern Light", "light"),
            ("Classic Dark", "classic_dark"),
            ("Classic Light", "classic_light"),
        ]
        assert items == expected

    def test_theme_selection_emits_signals(self, qapp, qtbot):
        dialog = _dialog(qapp)
        with qtbot.waitSignal(dialog.theme_selected, timeout=2000) as blocker:
            idx = dialog.cbb_theme.findData("light")
            dialog.cbb_theme.setCurrentIndex(idx)
        assert blocker.args == ["light"]

        with qtbot.waitSignal(dialog.theme_selected, timeout=2000) as blocker:
            idx_gray = dialog.cbb_theme.findData("gray")
            dialog.cbb_theme.setCurrentIndex(idx_gray)
        assert blocker.args == ["gray"]

    def test_theme_round_trip_via_dialog_accept(self, qapp):
        dialog = _dialog(qapp)
        idx = dialog.cbb_theme.findData("classic_dark")
        dialog.cbb_theme.setCurrentIndex(idx)
        dialog._on_accept()

        reloaded = _dialog(qapp)
        assert reloaded.cbb_theme.currentData() == "classic_dark"

    def test_modern_gray_round_trip_and_search_highlight(self, qapp):
        dialog = _dialog(qapp)
        idx = dialog.cbb_theme.findData("gray")
        dialog.cbb_theme.setCurrentIndex(idx)
        dialog._on_accept()

        reloaded = _dialog(qapp)
        assert reloaded.cbb_theme.currentData() == "gray"

        reloaded._search_edit.setText("gray")
        assert reloaded._nav_list.item(0).isHidden() is False
        assert "border" in reloaded._tab_general.grp_theme.styleSheet()


class TestAboutTabPageRefinements:
    def test_about_tab_displays_python_and_dependencies(self, qapp):
        import platform
        from spectroview import VERSION, BUILD_NUMBER
        dialog = _dialog(qapp)
        about_page = dialog._tab_about
        assert about_page is not None

        labels = [lbl.text() for lbl in about_page.findChildren(QLabel)]
        combined_text = " ".join(labels)

        assert f"Version {VERSION}" in combined_text
        assert f"Build: {BUILD_NUMBER}" in combined_text
        assert f"Python:</b> {platform.python_version()}" in combined_text
        assert "PySide6:" in combined_text
        assert "numpy:" in combined_text
        assert "scipy:" in combined_text

    def test_key_capabilities_removed_and_citation_kept(self, qapp):
        dialog = _dialog(qapp)
        about_page = dialog._tab_about
        assert about_page.grp_citation.title() == "Citation"
        labels = [lbl.text() for lbl in about_page.findChildren(QLabel)]
        combined_text = " ".join(labels)

        assert "Key Capabilities" not in combined_text
        assert "Documentation" not in combined_text
        assert "please consider citing" in combined_text.lower()
        assert "SoftwareX" in combined_text
        assert "10.1016/j.softx.2026.102862" in combined_text

    def test_check_updates_button_emits_signal(self, qapp, qtbot):
        dialog = _dialog(qapp)
        btn = dialog._tab_about.btn_check_updates
        with qtbot.waitSignal(dialog.check_updates_requested, timeout=2000):
            btn.click()
        assert btn.isEnabled() is False
        assert "Checking" in btn.text()

    def test_runtime_package_versions_helper(self):
        from spectroview.settings.ui import get_runtime_package_versions
        versions = get_runtime_package_versions()
        assert "PySide6" in versions
        assert "numpy" in versions
        assert "scipy" in versions
        assert "matplotlib" in versions
        assert "pandas" in versions

    def test_about_tab_displays_license_and_third_party_notices(self, qapp):
        from spectroview.settings.license_info import (
            COPYRIGHT_NOTICE,
            LICENSE_SPDX,
            LICENSE_URL,
            REPO_THIRD_PARTY_URL,
            load_third_party_notices,
        )

        notices = load_third_party_notices()
        for token in ("PySide6", "certifi", "MPL-2.0", "Apache-2.0", "Lucide", "TinyASR"):
            assert token in notices

        dialog = _dialog(qapp)
        about_page = dialog._tab_about
        assert about_page.grp_license.title() == "License"
        assert not hasattr(about_page, "btn_third_party_notices")

        lic_text = about_page._lbl_license_info.text()
        assert COPYRIGHT_NOTICE in lic_text
        assert LICENSE_URL in lic_text
        assert LICENSE_SPDX in lic_text
        assert REPO_THIRD_PARTY_URL in lic_text
        assert "Third-Party Notices" in lic_text
        assert "NO WARRANTY" not in lic_text
        assert "Includes notices" not in lic_text

        # Both hyperlinks appear on the same line after <br>
        lines = lic_text.split("<br>")
        assert len(lines) == 2
        assert LICENSE_URL in lines[1]
        assert REPO_THIRD_PARTY_URL in lines[1]

        dialog.select_section("about")
        dialog._search_edit.setText("third-party")
        assert "border" in about_page.grp_license.styleSheet()
        dialog._search_edit.setText("license")
        assert "border" in about_page.grp_license.styleSheet()
        dialog._search_edit.setText("")
        assert about_page.grp_license.styleSheet() == ""


class TestUXFeaturesSelectableTextAndSearchHighlighting:
    def test_labels_are_selectable_by_mouse(self, qapp):
        dialog = _dialog(qapp)
        # General tab hint
        assert bool(dialog._tab_general.lbl_working_hint.textInteractionFlags() & Qt.TextSelectableByMouse)
        # About tab environment info
        about_labels = dialog._tab_about.findChildren(QLabel)
        selectable = [l for l in about_labels if bool(l.textInteractionFlags() & Qt.TextSelectableByMouse)]
        assert len(selectable) > 5

    def test_search_highlights_matching_options(self, qapp):
        dialog = _dialog(qapp)
        # Navigate to Fit Settings
        dialog.select_section("fit")
        # Search for "tolerance"
        dialog._search_edit.setText("tolerance")
        fit_page = dialog._tab_fit
        # Label for xtol or ftol should have highlight styling
        highlighted = [lbl for _terms, lbl, _grp in fit_page._searchable_rows if "border" in lbl.styleSheet()]
        assert len(highlighted) >= 1

        # Clear search
        dialog._search_edit.setText("")
        cleared = [lbl for _terms, lbl, _grp in fit_page._searchable_rows if "border" in lbl.styleSheet()]
        assert len(cleared) == 0

    def test_fit_settings_reset_to_defaults(self, qapp):
        dialog = _dialog(qapp)
        fit_page = dialog._tab_fit

        # Verify button exists and has correct label and icon
        assert fit_page.btn_reset_defaults is not None
        assert fit_page.btn_reset_defaults.text() == "Reset all fit settings to default"
        assert not fit_page.btn_reset_defaults.icon().isNull()

        # Mutate values away from defaults
        fit_page.chk_fit_negative.setChecked(True)
        fit_page.spin_max_iter.setValue(999)
        fit_page.spin_x_tol.setValue(1e-2)
        fit_page.spin_f_tol.setValue(1e-2)
        fit_page.spin_coef_noise.setValue(5.0)
        fit_page.combo_loss.setCurrentText("huber")
        fit_page.spin_f_scale.setValue(8.5)
        fit_page.spin_maxshift.setValue(55.0)
        fit_page.spin_minfwhm.setValue(12.0)
        fit_page.spin_maxfwhm.setValue(500.0)

        # Trigger reset
        fit_page.btn_reset_defaults.click()

        # Verify all values were reset to defaults
        settings = fit_page.get_settings()
        assert settings["fit_negative"] is False
        assert settings["max_ite"] == 200
        assert settings["xtol"] == 1e-4
        assert settings["ftol"] == 1e-4
        assert settings["coef_noise"] == 0.0
        assert settings["loss"] == "linear"
        assert settings["f_scale"] == 1.0
        assert settings["maxshift"] == 20.0
        assert settings["minfwhm"] == 0.1
        assert settings["maxfwhm"] == 200.0

    def test_fit_settings_search_highlights_reset_button(self, qapp):
        dialog = _dialog(qapp)
        dialog.select_section("fit")
        dialog._search_edit.setText("reset")
        fit_page = dialog._tab_fit
        assert "border" in fit_page.btn_reset_defaults.styleSheet()

        dialog._search_edit.setText("")
        assert fit_page.btn_reset_defaults.styleSheet() == ""

    def test_about_copy_citation_to_clipboard(self, qapp):
        from PySide6.QtWidgets import QApplication

        dialog = _dialog(qapp)
        about_page = dialog._tab_about

        assert about_page.btn_copy_citation is not None
        assert about_page.btn_copy_citation.text() == ""
        assert not about_page.btn_copy_citation.icon().isNull()
        assert about_page.btn_copy_citation.toolTip() == "Copy citation to clipboard"

        # Click Copy button
        about_page.btn_copy_citation.click()

        clipboard = QApplication.clipboard()
        if clipboard is not None:
            assert "Le, Van Hoan" in clipboard.text()
            assert "SoftwareX" in clipboard.text()
            assert "10.1016/j.softx.2026.102862" in clipboard.text()

        assert about_page.btn_copy_citation.text() == ""
        assert about_page.btn_copy_citation.toolTip() == "Copied!"

    def test_about_search_highlights_citation_and_copy(self, qapp):
        dialog = _dialog(qapp)
        dialog.select_section("about")
        dialog._search_edit.setText("copy")
        about_page = dialog._tab_about
        assert "border" in about_page.grp_citation.styleSheet()

        dialog._search_edit.setText("")
        assert about_page.grp_citation.styleSheet() == ""

    def test_dialog_compat_properties_for_new_buttons(self, qapp):
        dialog = _dialog(qapp)
        assert dialog.btn_reset_fit_defaults is dialog._tab_fit.btn_reset_defaults
        assert dialog.btn_copy_citation is dialog._tab_about.btn_copy_citation


def test_main_about_opens_settings_about_section():
    from spectroview.main import Main
    main_instance = Main.__new__(Main)
    opened = []
    main_instance._open_settings = lambda section="general": opened.append(section)
    Main.about(main_instance)
    assert opened == ["about"]


class TestPrereleaseUpdateSetting:
    def test_include_prereleases_checkbox_round_trip(self, qapp):
        dialog = _dialog(qapp)
        assert dialog._tab_general.chk_include_prereleases.isChecked() is False

        dialog._tab_general.chk_include_prereleases.setChecked(True)
        dialog._on_accept()

        reloaded = _dialog(qapp)
        assert reloaded._tab_general.chk_include_prereleases.isChecked() is True

        reloaded._tab_general.chk_include_prereleases.setChecked(False)
        reloaded._on_accept()

        reloaded2 = _dialog(qapp)
        assert reloaded2._tab_general.chk_include_prereleases.isChecked() is False

    def test_search_filters_and_highlights_prerelease_option(self, qapp):
        dialog = _dialog(qapp)
        dialog._search_edit.setText("prerelease")
        assert dialog._nav_list.item(0).isHidden() is False
        assert dialog._stack.currentIndex() == 0
        assert "border" in dialog._tab_general.grp_updates.styleSheet()

        dialog._search_edit.setText("")
        assert dialog._tab_general.grp_updates.styleSheet() == ""


class TestPeakProfilesUI:
    def test_switching_profile_updates_limits_including_sub_unit_pl_ev(self, qapp):
        dialog = _dialog(qapp)
        fit_page = dialog._tab_fit

        idx_pl = fit_page.cbb_peak_profile.findData("PL (eV)")
        assert idx_pl >= 0
        fit_page.cbb_peak_profile.setCurrentIndex(idx_pl)

        assert fit_page.spin_maxshift.value() == 0.1
        assert fit_page.spin_minfwhm.value() == 0.001
        assert fit_page.spin_maxfwhm.value() == 0.5
        assert fit_page.spin_default_fwhm.value() == 0.05
        assert fit_page.btn_delete_profile.isEnabled() is False

        # Manual edit switches combobox to Custom
        fit_page.spin_maxshift.setValue(0.35)
        assert fit_page.cbb_peak_profile.currentData() == "__custom__"
        assert fit_page.get_settings()["peak_profile"] == ""

    def test_save_profile_requires_working_folder(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox

        dialog = _dialog(qapp)
        warnings = []
        monkeypatch.setattr(QMessageBox, "warning", lambda p, t, m: warnings.append((t, m)))
        dialog._tab_fit.btn_save_profile.click()
        assert len(warnings) == 1
        assert "Working Folder" in warnings[0][0]

    def test_save_reload_and_delete_custom_profile(self, qapp, tmp_path, monkeypatch):
        from PySide6.QtWidgets import QInputDialog, QMessageBox

        dialog = _dialog(qapp)
        dialog.vm.settings.set_working_folder(str(tmp_path))
        dialog.vm.load()

        dialog._tab_fit.spin_maxshift.setValue(0.08)
        dialog._tab_fit.spin_minfwhm.setValue(0.002)
        dialog._tab_fit.spin_maxfwhm.setValue(0.4)
        dialog._tab_fit.spin_default_fwhm.setValue(0.03)

        monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("My_PL_eV", True))
        dialog._tab_fit.btn_save_profile.click()

        assert (tmp_path / "peak_profile" / "My_PL_eV.json").is_file()
        assert dialog.cbb_peak_profile.currentData() == "My_PL_eV"
        assert dialog.btn_delete_peak_profile.isEnabled() is True

        dialog._on_accept()
        reloaded = _dialog(qapp)
        assert reloaded.cbb_peak_profile.currentData() == "My_PL_eV"
        assert reloaded.spin_maxshift.value() == 0.08
        assert reloaded.spin_minfwhm.value() == 0.002
        assert reloaded.spin_maxfwhm.value() == 0.4
        assert reloaded.spin_default_fwhm.value() == 0.03

        monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
        reloaded.btn_delete_peak_profile.click()
        assert not (tmp_path / "peak_profile" / "My_PL_eV.json").is_file()
        assert reloaded.cbb_peak_profile.findData("My_PL_eV") == -1

    def test_highlight_peak_limits_and_open_settings(self, qapp, monkeypatch):
        import spectroview.main as main_mod
        from spectroview.settings.ui.settings_dialog import SettingsDialog

        dialog = _dialog(qapp)
        dialog.select_section("fit")
        dialog.highlight_peak_limits()
        assert dialog._stack.currentWidget() is dialog._tab_fit
        assert "border" in dialog._tab_fit.grp_bounds.styleSheet()

        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        win = main_mod.Main()
        captured = []
        try:
            def _fake_exec(dlg):
                captured.append((
                    dlg._stack.currentWidget() is dlg._tab_fit,
                    "border" in dlg._tab_fit.grp_bounds.styleSheet(),
                ))
                return 0

            monkeypatch.setattr(SettingsDialog, "exec", _fake_exec)
            win.v_spectra_workspace.v_fit_model_builder.btn_peak_settings.click()
            win.v_maps_workspace.v_fit_model_builder.btn_peak_settings.click()
            assert captured == [(True, True), (True, True)]
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_new_profile_saved_in_settings_updates_fit_model_builder_without_restart(
        self, qapp, tmp_path, monkeypatch
    ):
        from PySide6.QtWidgets import QInputDialog
        import spectroview.main as main_mod
        from spectroview.settings.ui.settings_dialog import SettingsDialog

        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        win = main_mod.Main()
        try:
            win.settings.set_working_folder(str(tmp_path))
            monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Live_PL", True))

            def _fake_exec(dlg):
                dlg._tab_fit.spin_maxshift.setValue(0.2)
                dlg._tab_fit.spin_minfwhm.setValue(0.005)
                dlg._tab_fit.spin_maxfwhm.setValue(0.6)
                dlg._tab_fit.spin_default_fwhm.setValue(0.04)
                dlg._tab_fit.btn_save_profile.click()
                # Verify live update works even if user cancels/closes dialog after saving profile
                assert win.v_spectra_workspace.v_fit_model_builder.cbb_peak_profile.findData("Live_PL") >= 0
                assert win.v_maps_workspace.v_fit_model_builder.cbb_peak_profile.findData("Live_PL") >= 0
                return 0

            monkeypatch.setattr(SettingsDialog, "exec", _fake_exec)
            win._open_settings(section="fit", highlight="peak_limits")

            assert win.v_spectra_workspace.v_fit_model_builder.cbb_peak_profile.findData("Live_PL") >= 0
            assert win.v_maps_workspace.v_fit_model_builder.cbb_peak_profile.findData("Live_PL") >= 0
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_peak_profile_signals_on_switch_reset_and_manual_edit(self, qapp):
        dialog = _dialog(qapp)
        fit_page = dialog._tab_fit
        emitted_page = []
        emitted_dlg = []
        fit_page.peak_profile_changed.connect(emitted_page.append)
        dialog.peak_profile_selected.connect(emitted_dlg.append)

        idx_pl = fit_page.cbb_peak_profile.findData("PL (eV)")
        fit_page.cbb_peak_profile.setCurrentIndex(idx_pl)
        assert emitted_page == ["PL (eV)"]
        assert emitted_dlg == ["PL (eV)"]

        # Manual spinbox edit moves combobox to Custom without emitting
        fit_page.spin_maxshift.setValue(0.42)
        assert fit_page.cbb_peak_profile.currentData() == "__custom__"
        assert emitted_page == ["PL (eV)"]

        # Reset to defaults emits factory Raman profile
        fit_page.reset_to_defaults()
        assert emitted_page == ["PL (eV)", "Raman (cm⁻¹)"]
        assert emitted_dlg == ["PL (eV)", "Raman (cm⁻¹)"]

    def test_vm_save_updates_xaxis_only_when_peak_profile_changes(self, qapp):
        from spectroview.settings.m_settings import MSettings

        vm = VMSettings()
        vm.settings.apply_peak_profile("Raman (cm⁻¹)")
        # User manually overrides X-axis
        vm.settings.save_view_options({"xaxis": "Binding energy (eV)"})

        # Saving unrelated settings with unchanged peak_profile preserves manual override
        data = vm.settings.load_fit_settings()
        data["max_ite"] = 350
        data["peak_profile"] = "Raman (cm⁻¹)"
        vm.save(data)
        assert MSettings().load_view_options()["xaxis"] == "Binding energy (eV)"

        # Saving with a newly selected peak_profile updates X-axis
        data2 = vm.settings.load_fit_settings()
        data2["peak_profile"] = "PL (eV)"
        vm.save(data2)
        assert MSettings().load_view_options()["xaxis"] == "Emission energy (eV)"

    def test_open_settings_live_previews_reverts_on_cancel_and_persists_on_save(
        self, qapp, monkeypatch
    ):
        import numpy as np
        import spectroview.main as main_mod
        from spectroview.settings.m_settings import MSettings
        from spectroview.settings.ui.settings_dialog import SettingsDialog

        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        win = main_mod.Main()
        try:
            win.settings.apply_peak_profile("Raman (cm⁻¹)")
            spec_sv = win.v_spectra_workspace.v_spectra_viewer
            maps_sv = win.v_maps_workspace.v_spectra_viewer
            spec_sv.set_xaxis_label("Wavenumber (cm$^{-1}$)", emit_sync=True)

            # Populate minimal plotted spectrum so ax.get_xlabel() is rendered
            x = np.linspace(100.0, 500.0, 21)
            y = np.sin(x / 50.0) + 2.0
            spec_sv.set_plot_data(
                {"type": "tensor", "x": x, "y": y[None, :], "x0": x, "y0": y[None, :], "fnames": ["s1"]}
            )

            # 1) Preview PL (eV) then Cancel -> reverts both viewers & leaves QSettings untouched
            def _preview_then_cancel(dlg):
                idx = dlg._tab_fit.cbb_peak_profile.findData("PL (eV)")
                dlg._tab_fit.cbb_peak_profile.setCurrentIndex(idx)
                assert spec_sv.cbb_xaxis.currentData() == "Emission energy (eV)"
                assert maps_sv.cbb_xaxis.currentData() == "Emission energy (eV)"
                assert spec_sv.ax.get_xlabel() == spec_sv.cbb_xaxis.currentText()
                return 0

            monkeypatch.setattr(SettingsDialog, "exec", _preview_then_cancel)
            win._open_settings(section="fit", highlight="peak_limits")

            assert spec_sv.cbb_xaxis.currentData() == "Wavenumber (cm$^{-1}$)"
            assert maps_sv.cbb_xaxis.currentData() == "Wavenumber (cm$^{-1}$)"
            assert MSettings().load_view_options()["xaxis"] == "Wavenumber (cm$^{-1}$)"

            # 2) Preview PL (nm) then Save -> persists and keeps both viewers updated
            def _preview_then_save(dlg):
                idx = dlg._tab_fit.cbb_peak_profile.findData("PL (nm)")
                dlg._tab_fit.cbb_peak_profile.setCurrentIndex(idx)
                dlg._on_accept()
                return 1

            monkeypatch.setattr(SettingsDialog, "exec", _preview_then_save)
            win._open_settings(section="fit", highlight="peak_limits")

            assert spec_sv.cbb_xaxis.currentData() == "Wavelength (nm)"
            assert maps_sv.cbb_xaxis.currentData() == "Wavelength (nm)"
            assert spec_sv.ax.get_xlabel() == spec_sv.cbb_xaxis.currentText()
            assert MSettings().load_view_options()["xaxis"] == "Wavelength (nm)"
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()


class TestAISkillsTab:
    def test_lists_builtin_and_user_skills_and_protects_builtins(self, qapp, tmp_path):
        from spectroview.ai_features.skills.m_skill_manager import create_user_skill

        vm = VMSettings()
        vm.settings.set_working_folder(str(tmp_path))
        create_user_skill(
            tmp_path / "skills",
            "lab-mos2-fit",
            "Lab optimized MoS2 protocol.",
            category="fitting",
        )
        dialog = VSettingsDialog(vm)
        dialog.select_section("skills")
        tab = dialog.tab_ai_skills

        names = [dialog.tbl_skills.item(r, 1).text() for r in range(dialog.tbl_skills.rowCount())]
        assert "spectroview-spectroscopy" in names
        assert "lab-mos2-fit" in names

        # Select built-in skill -> Edit & Delete disabled, Customize Copy enabled
        builtin_row = names.index("spectroview-spectroscopy")
        dialog.tbl_skills.selectRow(builtin_row)
        assert dialog.btn_edit_skill.isEnabled() is False
        assert dialog.btn_delete_skill.isEnabled() is False
        assert dialog.btn_duplicate_skill.isEnabled() is True
        assert "SKILL.md" in tab.txt_preview.toPlainText() or "SPECTROview" in tab.txt_preview.toPlainText()

        # Select user skill -> Edit & Delete enabled
        user_row = names.index("lab-mos2-fit")
        dialog.tbl_skills.selectRow(user_row)
        assert dialog.btn_edit_skill.isEnabled() is True
        assert dialog.btn_delete_skill.isEnabled() is True

        # Toggle enabled checkbox persists to MSettings
        chk_item = dialog.tbl_skills.item(user_row, 0)
        chk_item.setCheckState(Qt.Unchecked)
        assert vm.settings.is_skill_enabled("lab-mos2-fit") is False

        dialog.close()
        dialog.deleteLater()

    def test_search_skills_selects_ai_skills_tab(self, qapp):
        dialog = _dialog(qapp)
        dialog._search_edit.setText("skills")
        assert dialog._stack.currentWidget() is dialog._tab_ai_skills
        dialog.close()
        dialog.deleteLater()

