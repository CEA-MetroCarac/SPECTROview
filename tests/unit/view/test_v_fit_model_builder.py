"""Unit tests for VFitModelBuilder drag and drop."""
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, QMimeData, QPoint
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

from spectroview.view.components.lower_tabs import VFitModelBuilder


class TestVFitModelBuilderDragDrop:
    def test_accept_drops_and_tooltips(self, qapp):
        builder = VFitModelBuilder()
        assert builder.acceptDrops() is True
        assert "drag and drop" in builder.cbb_model.toolTip().lower()
        assert "drag and drop" in builder.btn_load.toolTip().lower()

    def test_drag_enter_and_move_accepts_json(self, qapp, tmp_path):
        builder = VFitModelBuilder()
        json_file = tmp_path / "model.json"
        json_file.write_text("{}")

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(json_file))])

        enter_event = QDragEnterEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        builder.dragEnterEvent(enter_event)
        assert enter_event.isAccepted()

        move_event = QDragMoveEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        builder.dragMoveEvent(move_event)
        assert move_event.isAccepted()

    def test_drag_enter_ignores_non_json(self, qapp, tmp_path):
        builder = VFitModelBuilder()
        txt_file = tmp_path / "spectrum.txt"
        txt_file.write_text("1 2")

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(txt_file))])

        enter_event = QDragEnterEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        builder.dragEnterEvent(enter_event)
        assert not enter_event.isAccepted()

    def test_drop_event_emits_signal(self, qapp, tmp_path):
        builder = VFitModelBuilder()
        json_file = tmp_path / "my_model.json"
        json_file.write_text("{}")

        dropped_paths = []
        builder.fit_model_dropped.connect(dropped_paths.append)

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(json_file))])

        drop_event = QDropEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        builder.dropEvent(drop_event)

        assert drop_event.isAccepted()
        assert [Path(p) for p in dropped_paths] == [json_file]

    def test_drop_event_ignores_non_json(self, qapp, tmp_path):
        builder = VFitModelBuilder()
        txt_file = tmp_path / "spectrum.txt"
        txt_file.write_text("1 2")

        dropped_paths = []
        builder.fit_model_dropped.connect(dropped_paths.append)

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(txt_file))])

        drop_event = QDropEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        builder.dropEvent(drop_event)

        assert not drop_event.isAccepted()
        assert dropped_paths == []


class TestVFitModelBuilderCopyPasteFeedback:
    def test_copy_paste_visual_feedback(self, qapp):
        builder = VFitModelBuilder()

        # Baseline copy/paste
        base_copy_emitted = []
        builder.baseline_copy_requested.connect(lambda: base_copy_emitted.append(True))
        builder.btn_base_copy.click()
        assert len(base_copy_emitted) == 1

        base_paste_emitted = []
        builder.baseline_paste_requested.connect(base_paste_emitted.append)
        builder.btn_base_paste.click()
        assert len(base_paste_emitted) == 1

        # Peak copy/paste
        peak_copy_emitted = []
        builder.peaks_copy_requested.connect(lambda: peak_copy_emitted.append(True))
        builder.btn_peak_copy.click()
        assert len(peak_copy_emitted) == 1

        peak_paste_emitted = []
        builder.peaks_paste_requested.connect(peak_paste_emitted.append)
        builder.btn_peak_paste.click()
        assert len(peak_paste_emitted) == 1

        # Fit button size (minimum increased by 50% from 54px to 81px; expandable for i18n)
        assert builder.btn_fit.minimumWidth() == 81
        assert builder.btn_fit.minimumHeight() == 24

        # Apply fit model button size (minimum increased by 30% from 66px to 86px)
        assert builder.btn_apply.minimumWidth() == 86

        # Fit model combobox size (reduced maximum width by 10% from 336px to 302px)
        assert builder.cbb_model.maximumWidth() == 302
        assert builder.btn_refresh.width() == 30

        # Fit model copy/paste (clicking emits signal; check feedback triggered via flash_feedback)
        fit_copy_emitted = []
        builder.fitmodel_copy_requested.connect(lambda: fit_copy_emitted.append(True))
        builder.btn_copy.click()
        assert len(fit_copy_emitted) == 1
        assert builder.btn_copy.text() == "Copy"

        fit_paste_emitted = []
        builder.fitmodel_paste_requested.connect(fit_paste_emitted.append)
        builder.btn_paste.click()
        assert len(fit_paste_emitted) == 1
        assert builder.btn_paste.text() == "Paste"

        # Verify flash_feedback triggers check icon without changing button text
        builder.flash_feedback("fitmodel_copy")
        assert builder.btn_copy.text() == "Copy"
        builder.flash_feedback("fitmodel_paste")
        assert builder.btn_paste.text() == "Paste"
        builder.flash_feedback("baseline_copy")
        builder.flash_feedback("peaks_copy")

    def test_peak_settings_gear_button_emits_signal(self, qapp):
        builder = VFitModelBuilder()
        emitted = []
        builder.fit_settings_requested.connect(lambda: emitted.append(True))
        assert hasattr(builder, "btn_peak_settings")
        assert not builder.btn_peak_settings.icon().isNull()
        assert "Global Peak Limits" in builder.btn_peak_settings.toolTip()
        builder.btn_peak_settings.click()
        assert emitted == [True]

    def test_peak_profile_combobox_in_peaks_group_emits_and_syncs_workspaces(self, qapp, monkeypatch):
        import spectroview.main as main_mod
        from spectroview.model.m_settings import MSettings

        builder = VFitModelBuilder()
        builder.set_peak_profiles(["Raman (cm⁻¹)", "PL (eV)"], "Raman (cm⁻¹)")
        assert builder.cbb_peak_profile.currentData() == "Raman (cm⁻¹)"

        selected = []
        builder.peak_profile_changed.connect(selected.append)
        idx_pl = builder.cbb_peak_profile.findData("PL (eV)")
        builder.cbb_peak_profile.setCurrentIndex(idx_pl)
        assert selected == ["PL (eV)"]

        # Selecting Custom does not emit a profile switch
        idx_custom = builder.cbb_peak_profile.findData("__custom__")
        builder.cbb_peak_profile.setCurrentIndex(idx_custom)
        assert selected == ["PL (eV)"]

        monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
        win = main_mod.Main()
        try:
            spec_cbb = win.v_spectra_workspace.v_fit_model_builder.cbb_peak_profile
            maps_cbb = win.v_maps_workspace.v_fit_model_builder.cbb_peak_profile
            spec_xaxis = win.v_spectra_workspace.v_spectra_viewer.cbb_xaxis
            maps_xaxis = win.v_maps_workspace.v_spectra_viewer.cbb_xaxis
            for profile_name, expected_xaxis in (
                ("PL (eV)", "Emission energy (eV)"),
                ("PL (nm)", "Wavelength (nm)"),
                ("XRD (°)", r"$2\theta$ (°)"),
                ("Raman (cm⁻¹)", "Wavenumber (cm$^{-1}$)"),
            ):
                idx = spec_cbb.findData(profile_name)
                assert idx >= 0
                spec_cbb.setCurrentIndex(idx)
                assert maps_cbb.currentData() == profile_name
                assert spec_xaxis.currentData() == expected_xaxis
                assert maps_xaxis.currentData() == expected_xaxis
                assert MSettings().load_view_options()["xaxis"] == expected_xaxis
            idx = spec_cbb.findData("PL (eV)")
            spec_cbb.setCurrentIndex(idx)
            assert MSettings().load_fit_settings()["default_fwhm"] == 0.05
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()

    def test_action_button_colors_persist_across_themes_and_fit_toggle(self, qapp):
        from spectroview.model.m_settings import MSettings
        from spectroview.view.theme import ThemeManager

        orig_qss = qapp.styleSheet()
        tm = ThemeManager(MSettings())
        orig_theme = tm.current_theme
        builder = VFitModelBuilder()
        try:
            # X-axis correction button order: Undo on the left, Correct at far right
            xcorr_layout = builder.btn_xcorrect.parentWidget().layout()
            assert xcorr_layout.indexOf(builder.btn_undo_corr) < xcorr_layout.indexOf(
                builder.btn_xcorrect
            )
            assert xcorr_layout.indexOf(builder.btn_xcorrect) == xcorr_layout.count() - 1

            # Initial state
            assert builder.btn_fit.property("variant") == "success"
            assert "#2E7D32" in builder.btn_fit.styleSheet()
            for btn in (builder.btn_xcorrect, builder.btn_extract, builder.btn_base_subtract):
                assert btn.property("variant") == "primary"
                assert "#1565C0" in btn.styleSheet()
                assert not btn.icon().isNull()

            # Persists across all themes
            for theme_name in ("dark", "gray", "light", "classic_dark"):
                tm.apply(theme_name)
                builder.apply_theme(theme_name)
                assert builder.btn_fit.property("variant") == "success", theme_name
                assert "#2E7D32" in builder.btn_fit.styleSheet(), theme_name
                for btn in (builder.btn_xcorrect, builder.btn_extract, builder.btn_base_subtract):
                    assert btn.property("variant") == "primary", theme_name
                    assert "#1565C0" in btn.styleSheet(), theme_name
                    assert not btn.icon().isNull(), theme_name

            # Preserves green style when toggled off -> on
            builder.set_fit_buttons_enabled(False)
            assert not builder.btn_fit.isEnabled()
            assert builder.btn_fit.text() == "Fitting"
            # Theme switch during active fit does not overwrite Fitting indicator
            builder.apply_theme("dark")
            assert "#2E7D32" not in builder.btn_fit.styleSheet()

            builder.set_fit_buttons_enabled(True)
            assert builder.btn_fit.isEnabled()
            assert builder.btn_fit.text() == "Fit"
            assert builder.btn_fit.property("variant") == "success"
            assert "#2E7D32" in builder.btn_fit.styleSheet()
        finally:
            builder.close()
            builder.deleteLater()
            tm.apply(orig_theme)
            qapp.setStyleSheet(orig_qss)
            qapp.processEvents()


class TestLowerTabsPackageExports:
    def test_package_exports_and_mva_hierarchy(self, qapp):
        from spectroview.view.components.lower_tabs import (
            ROW_HEIGHT,
            MVAPlotMixin,
            VFitModelBuilder as ExportedBuilder,
            VFitResults,
            VMoreTab,
            VMVA,
            VPeakTable,
            _PlotTab,
        )

        assert ExportedBuilder is VFitModelBuilder
        assert ROW_HEIGHT == 28
        assert issubclass(VMVA, MVAPlotMixin)
        assert VFitResults is not None
        assert VMoreTab is not None
        assert VPeakTable is not None
        assert _PlotTab is not None

