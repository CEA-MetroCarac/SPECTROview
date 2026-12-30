"""Unit tests for MVA plot tabs and custom bottom control bar."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import matplotlib.backend_bases as mbb
from matplotlib.colors import to_hex
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog

from spectroview.model.spectra.spectra_store import SpectraStore
from spectroview.view.components.lower_tabs import (
    MVAOptionsMenuMixin,
    MVAPlotMixin,
    VMVA,
    _PlotTab,
)
from spectroview.view.workspaces.v_workspace_maps import VWorkspaceMaps
from spectroview.view.workspaces.v_workspace_spectra import VWorkspaceSpectra


class TestMVAPlotTabToolbar:
    """Tests for the themed bottom custom toolbar inside _PlotTab."""

    def test_layout_order_canvas_top_toolbar_bottom(self, qapp):
        tab = _PlotTab(export_stem="mva_test")
        try:
            tab.show()
            qapp.processEvents()

            layout = tab.layout()
            assert layout.count() == 2
            assert layout.itemAt(0).widget() is tab.canvas_card
            assert layout.itemAt(1).widget() is tab.control_bar
            assert tab.toolbar.isHidden()
            assert tab.control_bar.objectName() == "controlBarPanel"
            assert tab.canvas_card.objectName() == "canvasCard"
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()

    def test_custom_toolbar_buttons_initialized(self, qapp):
        tab = _PlotTab(export_stem="mva_test")
        try:
            assert tab.btn_rescale is tab.btn_home
            for btn in (
                tab.btn_home,
                tab.btn_pan,
                tab.btn_zoom,
                tab.btn_copy,
                tab.btn_export,
            ):
                assert not btn.icon().isNull()
                assert btn.width() == 28 and btn.height() == 28

            assert not tab.btn_home.isCheckable()
            assert tab.btn_pan.isCheckable()
            assert tab.btn_zoom.isCheckable()
            assert not tab.btn_copy.isCheckable()
            assert not tab.btn_export.isCheckable()
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()

    def test_pan_zoom_toggle_sync_and_home(self, qapp):
        tab = _PlotTab(export_stem="mva_test")
        try:
            assert not tab.btn_pan.isChecked()
            assert not tab.btn_zoom.isChecked()
            assert tab.toolbar.mode == ""

            tab.btn_pan.click()
            assert tab.btn_pan.isChecked()
            assert not tab.btn_zoom.isChecked()
            assert tab.toolbar.mode == "pan/zoom"

            tab.btn_zoom.click()
            assert not tab.btn_pan.isChecked()
            assert tab.btn_zoom.isChecked()
            assert tab.toolbar.mode == "zoom rect"

            tab.btn_zoom.click()
            assert not tab.btn_pan.isChecked()
            assert not tab.btn_zoom.isChecked()
            assert tab.toolbar.mode == ""

            with patch.object(tab.toolbar, "home") as mock_home:
                tab.btn_home.click()
                mock_home.assert_called_once()
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()

    def test_live_coordinates_update_and_clear(self, qapp):
        tab = _PlotTab(export_stem="mva_test")
        try:
            tab.show()
            assert not tab.lbl_coordinates.isHidden()
            assert tab.lbl_coordinates.minimumWidth() >= 160

            tab.toolbar.set_message("x=123.4   y=56.7")
            assert tab.lbl_coordinates.text() == "x=123.4 y=56.7"
            assert "123.4" in tab.toolbar.locLabel.text()

            leave_event = mbb.LocationEvent("figure_leave_event", tab.canvas, 0, 0)
            tab._on_figure_leave(leave_event)
            assert tab.lbl_coordinates.text() == ""
            assert tab.toolbar.locLabel.text() == ""
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()

    def test_copy_button_calls_helper_and_flashes_icon(self, qapp):
        tab = _PlotTab(export_stem="mva_test")
        try:
            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.copy_fig_to_clb"
            ) as mock_copy:
                tab.btn_copy.click()
                mock_copy.assert_called_once_with(tab.canvas, size_ratio=None)
                assert not tab.btn_copy.icon().isNull()

            tab._reset_copy_feedback()
            assert not tab.btn_copy.icon().isNull()
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()

    def test_export_warns_without_plot_and_opens_dialog_with_plot(self, qapp):
        tab = _PlotTab(export_stem="mva_loadings")
        try:
            tab.clear_and_placeholder()
            assert not tab._has_plot

            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.show_notification"
            ) as mock_notify, patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.VFigureExportDialog"
            ) as mock_dialog_cls:
                tab.btn_export.click()
                mock_notify.assert_called_once()
                mock_dialog_cls.assert_not_called()

            tab.ax.plot([1, 2, 3], [4, 5, 6])
            tab.redraw()
            assert tab._has_plot

            mock_dialog = MagicMock()
            mock_dialog.exec.return_value = QDialog.DialogCode.Accepted
            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.VFigureExportDialog",
                return_value=mock_dialog,
            ) as mock_dialog_cls:
                tab.btn_export.click()
                mock_dialog_cls.assert_called_once()
                kwargs = mock_dialog_cls.call_args.kwargs
                assert kwargs["default_filename_stem"] == "mva_loadings"
                assert kwargs["title_key"] == "Export Figure"
                assert kwargs["retheme_callback"] == tab._apply_export_theme
                mock_dialog.exec.assert_called_once()

            tab._reset_export_feedback()
            assert not tab.btn_export.icon().isNull()
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()

    def test_export_theme_round_trip_restores_colors(self, qapp):
        tab = _PlotTab(export_stem="mva_summary")
        try:
            axs = tab.figure.subplots(2, 1)
            axs[0].plot(np.linspace(0, 1, 5), np.linspace(0, 2, 5), label="PC1")
            axs[0].set_title("Loadings")
            axs[0].set_xlabel("X")
            axs[0].set_ylabel("Y")
            axs[0].legend()
            axs[1].scatter([1, 2], [3, 4])
            tab.redraw()

            orig_fig_fc = to_hex(tab.figure.get_facecolor())
            orig_ax_fc = to_hex(axs[0].get_facecolor())
            orig_title_c = to_hex(axs[0].title.get_color())
            orig_xlabel_c = to_hex(axs[0].xaxis.label.get_color())
            orig_leg_fc = to_hex(axs[0].get_legend().get_frame().get_facecolor())

            tab._apply_export_theme("dark")
            assert to_hex(tab.figure.get_facecolor()) != orig_fig_fc
            assert to_hex(axs[0].get_facecolor()) != orig_ax_fc

            tab._apply_export_theme("light")
            assert to_hex(tab.figure.get_facecolor()) == orig_fig_fc
            assert to_hex(axs[0].get_facecolor()) == orig_ax_fc
            assert to_hex(axs[0].title.get_color()) == orig_title_c
            assert to_hex(axs[0].xaxis.label.get_color()) == orig_xlabel_c
            assert to_hex(axs[0].get_legend().get_frame().get_facecolor()) == orig_leg_fc
            assert tab._export_theme_snapshot is None
        finally:
            tab.close()
            tab.deleteLater()
            qapp.processEvents()


class TestVMVAToolbarIntegration:
    """Integration tests for VMVA plot tabs and theme propagation."""

    def test_all_tabs_have_export_stems_and_hidden_default_toolbar(self, qapp):
        mva = VMVA()
        try:
            expected_stems = {
                mva.tab_summary: "mva_summary",
                mva.tab_scree: "mva_scree",
                mva.tab_spectrum_fit: "mva_spectrum_fit",
                mva.tab_loadings: "mva_loadings",
                mva.tab_heatmap: "mva_heatmap",
                mva.tab_scores: "mva_scores",
                mva.tab_residuals: "mva_residuals",
            }
            tabs = mva._all_plot_tabs()
            assert len(tabs) == 7
            for tab in tabs:
                assert tab._export_stem == expected_stems[tab]
                assert tab.toolbar.isHidden()
                assert tab.layout().itemAt(0).widget() is tab.canvas_card
                assert tab.layout().itemAt(1).widget() is tab.control_bar
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()

    def test_apply_theme_propagates_to_all_plot_tabs(self, qapp):
        mva = VMVA()
        try:
            with patch.object(mva.tab_summary, "apply_theme") as m_sum, \
                 patch.object(mva.tab_scree, "apply_theme") as m_scree, \
                 patch.object(mva.tab_spectrum_fit, "apply_theme") as m_fit, \
                 patch.object(mva.tab_loadings, "apply_theme") as m_load, \
                 patch.object(mva.tab_heatmap, "apply_theme") as m_heat, \
                 patch.object(mva.tab_scores, "apply_theme") as m_scores, \
                 patch.object(mva.tab_residuals, "apply_theme") as m_res:
                mva.apply_theme("dark")
                for mock in (m_sum, m_scree, m_fit, m_load, m_heat, m_scores, m_res):
                    mock.assert_called_once_with("dark")

            assert mva.btn_run.property("variant") == "success"
            assert "#2E7D32" in mva.btn_run.styleSheet()

            mva.apply_global_theme("light")
            assert mva.btn_run.property("variant") == "success"
            assert "#2E7D32" in mva.btn_run.styleSheet()
            for tab in mva._all_plot_tabs():
                for btn in (tab.btn_home, tab.btn_pan, tab.btn_zoom, tab.btn_copy, tab.btn_export):
                    assert not btn.icon().isNull()
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()


def _populate_test_map(store: SpectraStore, map_name: str = "wafer_a", n_pts: int = 6):
    x0 = np.linspace(100.0, 500.0, 20)
    rng = np.random.default_rng(7)
    y0 = rng.uniform(1.0, 10.0, size=(n_pts, len(x0))).astype(np.float32)
    coords = np.column_stack([np.arange(n_pts, dtype=float), np.zeros(n_pts, dtype=float)])
    fnames = [f"{map_name}_({i}, 0)" for i in range(n_pts)]
    store.add_map(
        name=map_name,
        x0=x0,
        Y0=y0,
        coords=coords,
        fnames=fnames,
        is_active=np.ones(n_pts, dtype=bool),
    )


class TestMapsWorkspaceMVASync:
    """Regression tests ensuring Maps workspace MVA never falls back to Spectra mode."""

    def test_maps_workspace_runs_pca_on_single_multi_spectrum_map(self, qapp):
        ws = VWorkspaceMaps()
        try:
            _populate_test_map(ws.vm.store, "map_one", n_pts=5)
            ws.vm.maps["map_one"] = ws.vm._build_map_df_from_md(
                ws.vm.store.get_map_data("map_one")
            )
            ws.vm.select_map("map_one")

            assert ws.vm_mva._maps_mode is True
            assert ws.vm_mva._store is ws.vm.store
            assert ws.vm_mva._current_map_name == "map_one"

            results = []
            errors = []
            ws.vm_mva.pca_results_ready.connect(results.append)
            ws.vm_mva.notify.connect(errors.append)

            ws.vm_mva.run_pca(2, True)
            assert len(results) == 1
            assert not any("At least 2 active spectra" in msg for msg in errors)
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize("method", ["pca", "nmf"])
    def test_pca_and_nmf_click_to_inspect_syncs_viewers_and_guardrails(self, qapp, method):
        from types import SimpleNamespace

        ws_maps = VWorkspaceMaps()
        ws_spec = VWorkspaceSpectra()
        try:
            # Maps workspace: 6-point 2D map
            x0 = np.linspace(100.0, 500.0, 20)
            rng = np.random.default_rng(19)
            coords = np.array([
                [0.0, 0.0], [1.0, 0.0], [2.0, 0.0],
                [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
            ])
            y0 = rng.uniform(1.0, 10.0, size=(6, len(x0))).astype(np.float32)
            fnames = [f"wafer_({c[0]}, {c[1]})" for c in coords]
            ws_maps.vm.store.add_map(
                name="wafer",
                x0=x0,
                Y0=y0,
                coords=coords,
                fnames=fnames,
                is_active=np.ones(6, dtype=bool),
            )
            ws_maps.vm.maps["wafer"] = ws_maps.vm._build_map_df_from_md(
                ws_maps.vm.store.get_map_data("wafer")
            )
            ws_maps.vm.select_map("wafer")

            if method == "pca":
                ws_maps.vm_mva.run_pca(3, True)
                scores_mat = ws_maps.v_mva._pca_payload["result"].scores
            else:
                ws_maps.vm_mva.run_nmf(3, max_iter=100, tol=1e-3, seed=42)
                scores_mat = ws_maps.v_mva._nmf_payload["result"].W

            assert ws_maps.v_mva.tab_heatmap.ax.collections[0].get_cmap().name == "jet"
            assert ws_maps.v_mva.cbb_fit_spectrum.count() == 0

            inspected = []
            ws_maps.v_mva.spectrum_inspected.connect(inspected.append)

            # Click point 4 on Heatmap
            target_hm = 4
            ev_hm = SimpleNamespace(
                inaxes=ws_maps.v_mva.tab_heatmap.ax,
                xdata=float(coords[target_hm, 0]),
                ydata=float(coords[target_hm, 1]),
                button=1,
            )
            ws_maps.v_mva._on_heatmap_canvas_click(ev_hm)
            assert inspected[-1] == fnames[target_hm]
            assert ws_maps.vm.selected_fnames == [fnames[target_hm]]
            assert ws_maps.v_spectra_viewer.get_plotted_spectra_snapshot()["fnames"] == [
                fnames[target_hm]
            ]
            assert ws_maps.v_map_viewer.selected_points == [
                (float(coords[target_hm, 0]), float(coords[target_hm, 1]))
            ]

            # Click point 2 on Scores
            target_sc = 2
            ix = ws_maps.v_mva.cbb_score_x.currentIndex()
            iy = ws_maps.v_mva.cbb_score_y.currentIndex()
            ev_sc = SimpleNamespace(
                inaxes=ws_maps.v_mva.tab_scores.ax,
                xdata=float(scores_mat[target_sc, ix]),
                ydata=float(scores_mat[target_sc, iy]),
                button=1,
            )
            ws_maps.v_mva._on_scores_canvas_click(ev_sc)
            assert inspected[-1] == fnames[target_sc]
            assert ws_maps.vm.selected_fnames == [fnames[target_sc]]
            assert ws_maps.v_spectra_viewer.get_plotted_spectra_snapshot()["fnames"] == [
                fnames[target_sc]
            ]
            assert ws_maps.v_map_viewer.selected_points == [
                (float(coords[target_sc, 0]), float(coords[target_sc, 1]))
            ]

            # Guardrails: toolbar mode active, right-click, colorbar axes click
            prev_count = len(inspected)
            ws_maps.v_mva.tab_scores.toolbar.mode = "zoom rect"
            ws_maps.v_mva._on_scores_canvas_click(ev_sc)
            ws_maps.v_mva.tab_scores.toolbar.mode = ""
            ws_maps.v_mva.tab_heatmap.toolbar.mode = "pan/zoom"
            ws_maps.v_mva._on_heatmap_canvas_click(ev_hm)
            ws_maps.v_mva.tab_heatmap.toolbar.mode = ""

            ev_right_sc = SimpleNamespace(
                inaxes=ws_maps.v_mva.tab_scores.ax,
                xdata=float(scores_mat[0, ix]),
                ydata=float(scores_mat[0, iy]),
                button=3,
            )
            ws_maps.v_mva._on_scores_canvas_click(ev_right_sc)

            cbar_ax = next(
                ax for ax in ws_maps.v_mva.tab_heatmap.figure.axes
                if ax is not ws_maps.v_mva.tab_heatmap.ax
            )
            ev_cbar = SimpleNamespace(
                inaxes=cbar_ax,
                xdata=0.5,
                ydata=0.5,
                button=1,
            )
            ws_maps.v_mva._on_heatmap_canvas_click(ev_cbar)
            assert len(inspected) == prev_count

            # Spectra workspace: discrete spectra click on Scores
            spec_names = [f"spec_{i}" for i in range(4)]
            for i, name in enumerate(spec_names):
                y_i = rng.uniform(1.0, 10.0, size=(1, len(x0))).astype(np.float32)
                ws_spec.vm.store.add_map(name, x0, y_i, np.zeros((1, 2)), [name])
            if method == "pca":
                ws_spec.vm_mva.run_pca(2, True)
                sp_scores = ws_spec.v_mva._pca_payload["result"].scores
            else:
                ws_spec.vm_mva.run_nmf(2, max_iter=100, tol=1e-3, seed=42)
                sp_scores = ws_spec.v_mva._nmf_payload["result"].W
            ev_sp = SimpleNamespace(
                inaxes=ws_spec.v_mva.tab_scores.ax,
                xdata=float(sp_scores[3, 0]),
                ydata=float(sp_scores[3, 1]),
                button=1,
            )
            ws_spec.v_mva._on_scores_canvas_click(ev_sp)
            assert ws_spec.vm.selected_fnames == [spec_names[3]]
            assert ws_spec.v_spectra_viewer.get_plotted_spectra_snapshot()["fnames"] == [
                spec_names[3]
            ]
        finally:
            ws_maps.close()
            ws_maps.deleteLater()
            ws_spec.close()
            ws_spec.deleteLater()
            qapp.processEvents()

    def test_maps_mode_without_selected_map_reports_no_map_selected(self, qapp):
        ws = VWorkspaceMaps()
        try:
            # Even with >=2 spectra in store (each 1-spectrum map), Maps mode must not fall back
            _populate_test_map(ws.vm.store, "m1", n_pts=1)
            _populate_test_map(ws.vm.store, "m2", n_pts=1)
            ws.vm_mva.set_current_map_name(None)

            notices = []
            ws.vm_mva.notify.connect(notices.append)
            ws.vm_mva.run_pca(2, True)
            assert any("No map selected." in msg for msg in notices)
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_load_work_rebinds_store_in_spectra_and_maps_workspaces(self, qapp):
        ws_maps = VWorkspaceMaps()
        ws_spec = VWorkspaceSpectra()
        try:
            new_maps_store = SpectraStore()
            _populate_test_map(new_maps_store, "loaded_map", n_pts=4)

            def _fake_maps_load(_path):
                ws_maps.vm.store = new_maps_store
                ws_maps.vm.maps = {
                    "loaded_map": ws_maps.vm._build_map_df_from_md(
                        new_maps_store.get_map_data("loaded_map")
                    )
                }
                ws_maps.vm.current_map_name = "loaded_map"
                ws_maps.vm.selected_map_names = ["loaded_map"]

            with patch.object(ws_maps.vm, "load_work", side_effect=_fake_maps_load):
                ws_maps.load_work("dummy.maps")

            assert ws_maps.vm_mva._maps_mode is True
            assert ws_maps.vm_mva._store is new_maps_store
            assert ws_maps.vm_mva._current_map_name == "loaded_map"

            new_spec_store = SpectraStore()
            _populate_test_map(new_spec_store, "spec_1", n_pts=1)

            def _fake_spec_load(_path):
                ws_spec.vm.store = new_spec_store

            with patch.object(ws_spec.vm, "load_work", side_effect=_fake_spec_load):
                ws_spec.load_work("dummy.spectra")

            assert ws_spec.vm_mva._store is new_spec_store
        finally:
            ws_maps.close()
            ws_maps.deleteLater()
            ws_spec.close()
            ws_spec.deleteLater()
            qapp.processEvents()


class TestMVACtrlClickDataCopy:
    """Tests for Ctrl+Click Excel-ready TSV data copy across all 6 MVA tabs."""

    def test_ctrl_click_without_data_warns_user(self, qapp):
        mva = VMVA()
        try:
            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.QApplication.keyboardModifiers",
                return_value=Qt.ControlModifier,
            ), patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.show_notification"
            ) as mock_notify:
                mva.tab_loadings.btn_copy.click()
                mock_notify.assert_called_once()
                assert "No data to copy." in mock_notify.call_args.args[0]
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()

    def test_ctrl_click_copies_tsv_for_all_pca_and_nmf_tabs(self, qapp):
        from spectroview.model.analysis.m_mva import MMVA

        mva = VMVA()
        try:
            rng = np.random.default_rng(42)
            x_axis = np.linspace(200.0, 400.0, 10)
            x_mat = rng.uniform(1.0, 5.0, size=(5, len(x_axis)))
            fnames = [f"sample_({i}, {i * 2})" for i in range(5)]
            model = MMVA()

            # PCA
            pca_res = model.run_pca(x_mat, 3, center=True)
            pca_err = model.reconstruction_error_per_spectrum(
                x_mat, pca_res.scores, pca_res.loadings, pca_res.mean_spectrum
            )
            mva.display_pca_results({
                "result": pca_res,
                "x_axis": x_axis,
                "fnames": fnames,
                "reconstruction_errors": pca_err,
                "data_matrix": x_mat,
            })

            expected_headers = {
                mva.tab_summary: ("Component", "Wavenumber", "PC1_loading", "Spectrum", "PC1_score"),
                mva.tab_scree: ("Component", "Explained Variance (%)", "Cumulative Variance (%)"),
                mva.tab_loadings: ("Wavenumber", "PC1", "PC2", "PC3"),
                mva.tab_heatmap: ("Spectrum", "X", "Y", "PC1"),
                mva.tab_scores: ("Spectrum", "PC1", "PC2"),
                mva.tab_residuals: ("Spectrum", "Reconstruction Error (L2)"),
            }

            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.QApplication.keyboardModifiers",
                return_value=Qt.ControlModifier,
            ):
                for tab, headers in expected_headers.items():
                    tab.btn_copy.click()
                    text = QApplication.clipboard().text()
                    assert "\t" in text
                    first_line = text.splitlines()[0]
                    for h in headers:
                        assert h in first_line

            # NMF
            nmf_res = model.run_nmf(x_mat, 2, max_iter=50, tol=1e-3, seed=42)
            nmf_err = model.reconstruction_error_per_spectrum(
                x_mat, nmf_res.W, nmf_res.H, mean_spectrum=None
            )
            mva.display_nmf_results({
                "result": nmf_res,
                "x_axis": x_axis,
                "fnames": fnames,
                "reconstruction_errors": nmf_err,
                "data_matrix": x_mat,
            })

            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.QApplication.keyboardModifiers",
                return_value=Qt.ControlModifier,
            ):
                mva.tab_loadings.btn_copy.click()
                assert "NMF1" in QApplication.clipboard().text().splitlines()[0]

                mva.tab_scores.btn_copy.click()
                scores_hdr = QApplication.clipboard().text().splitlines()[0]
                assert "NMF1" in scores_hdr and "NMF2" in scores_hdr

                mva.tab_heatmap.btn_copy.click()
                assert "NMF1" in QApplication.clipboard().text().splitlines()[0]
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()


class TestMVAViewOptionsGearMenu:
    """Tests for the 'More view options' gear button and DEFAULT_COLORS palette support."""

    def test_package_export_and_shared_gear_button_on_all_tabs(self, qapp):
        assert issubclass(VMVA, MVAOptionsMenuMixin)
        assert issubclass(VMVA, MVAPlotMixin)

        mva = VMVA()
        try:
            assert hasattr(mva, "options_menu")
            for tab in mva._all_plot_tabs():
                assert hasattr(tab, "btn_options")
                assert not tab.btn_options.isHidden()
                assert tab.btn_options.width() == 28 and tab.btn_options.height() == 28
                assert not tab.btn_options.icon().isNull()
                assert tab.btn_options.menu() is mva.options_menu

            mva.apply_theme("dark")
            for tab in mva._all_plot_tabs():
                assert not tab.btn_options.icon().isNull()
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()

    def test_default_colors_and_all_view_options_update_artists(self, qapp):
        from spectroview import DEFAULT_COLORS
        from spectroview.model.analysis.m_mva import MMVA

        mva = VMVA()
        try:
            rng = np.random.default_rng(123)
            x_axis = np.linspace(100.0, 500.0, 15)
            x_mat = rng.uniform(1.0, 5.0, size=(6, len(x_axis)))
            fnames = [f"pt_({i}, {i * 2})" for i in range(6)]
            model = MMVA()
            pca_res = model.run_pca(x_mat, 3, center=True)
            pca_err = model.reconstruction_error_per_spectrum(
                x_mat, pca_res.scores, pca_res.loadings, pca_res.mean_spectrum
            )
            mva.display_pca_results({
                "result": pca_res,
                "x_axis": x_axis,
                "fnames": fnames,
                "reconstruction_errors": pca_err,
                "data_matrix": x_mat,
            })

            # Default palette is DEFAULT_COLORS and default heatmap colormap is jet
            assert mva.get_options_state()["color_palette"] == "DEFAULT_COLORS"
            assert mva.get_options_state()["heatmap_cmap"] == "jet"
            assert mva.cbb_heatmap_cmap.currentText() == "jet"
            assert mva.tab_heatmap.ax.collections[0].get_cmap().name == "jet"
            for i in range(3):
                assert to_hex(mva.tab_loadings.ax.lines[i].get_color()).lower() == DEFAULT_COLORS[i].lower()
            assert to_hex(mva.tab_scree.ax.patches[0].get_facecolor()).lower() == DEFAULT_COLORS[0].lower()
            assert to_hex(mva.tab_residuals.ax.patches[0].get_facecolor()).lower() == DEFAULT_COLORS[1].lower()

            # Legend visible inside by default, fill_between present
            assert mva.tab_loadings.ax.get_legend() is not None
            assert len(mva.tab_loadings.ax.collections) == 3

            # Change options and verify artists update
            mva.cbb_color_palette.setCurrentText("Dark2")
            assert to_hex(mva.tab_loadings.ax.lines[0].get_color()).lower() != DEFAULT_COLORS[0].lower()

            mva.cbb_heatmap_cmap.setCurrentText("plasma")
            assert mva.tab_heatmap.ax.collections[0].get_cmap().name == "plasma"

            mva.spin_lw.setValue(2.5)
            assert mva.tab_loadings.ax.lines[0].get_linewidth() == 2.5

            mva.spin_dotsize.setValue(8.0)
            assert mva.tab_scores.ax.collections[0].get_sizes()[0] > 50.0

            mva.cbb_xaxis.setCurrentIndex(1)  # Wavelength (nm)
            assert "nm" in mva.tab_loadings.ax.get_xlabel()

            mva.chk_legend_outside.setChecked(True)
            leg = mva.tab_loadings.ax.get_legend()
            assert leg is not None and leg._bbox_to_anchor is not None

            mva.chk_show_legend.setChecked(False)
            assert mva.tab_loadings.ax.get_legend() is None

            mva.chk_fill_loading_area.setChecked(False)
            assert len(mva.tab_loadings.ax.collections) == 0

            mva.chk_grid.setChecked(True)
            assert mva.tab_loadings.ax.xaxis.get_gridlines()[0].get_visible()

            mva.cbb_theme.setCurrentIndex(1)  # Dark Mode
            assert to_hex(mva.tab_loadings.figure.patch.get_facecolor()).lower() == "#232323"

            # Copy honors copied figure size and theme swap
            mva.width_entry.setText("6.5")
            mva.width_entry.editingFinished.emit()
            mva.height_entry.setText("4.5")
            mva.height_entry.editingFinished.emit()
            mva.cbb_copy_theme.setCurrentIndex(0)  # Light Mode vs Dark Mode plot
            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.copy_fig_to_clb"
            ) as mock_copy:
                mva.tab_loadings.btn_copy.click()
                mock_copy.assert_called_once()
                assert mock_copy.call_args.kwargs["size_ratio"] == (6.5, 4.5)
            # Restored back to Dark Mode after copy
            assert to_hex(mva.tab_loadings.figure.patch.get_facecolor()).lower() == "#232323"

            # Reset restores defaults
            mva.reset_view_options()
            state = mva.get_options_state()
            assert state["color_palette"] == "DEFAULT_COLORS"
            assert state["heatmap_cmap"] == "jet"
            assert mva.tab_heatmap.ax.collections[0].get_cmap().name == "jet"
            assert state["plot_theme"] == "Light Mode"
            assert state["show_legend"] is True
            assert state["fill_loading_area"] is True
            assert state["show_grid"] is False
            assert to_hex(mva.tab_loadings.ax.lines[0].get_color()).lower() == DEFAULT_COLORS[0].lower()
            assert to_hex(mva.tab_loadings.figure.patch.get_facecolor()).lower() == "#ffffff"
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()


class TestMVASubpackageAndTabLabel:
    """Tests for lower_tabs.mva subpackage exports and 5-language tab retranslation."""

    def test_mva_subpackage_exports_match_lower_tabs(self):
        from spectroview.view.components import lower_tabs
        from spectroview.view.components.lower_tabs import mva as mva_pkg

        for symbol in (
            "DEFAULT_MVA_VIEW_OPTIONS",
            "MVAOptionsMenuMixin",
            "MVAPlotMixin",
            "VMVA",
            "_PlotTab",
        ):
            assert hasattr(mva_pkg, symbol)
            assert getattr(mva_pkg, symbol) is getattr(lower_tabs, symbol)

    def test_mva_tab_label_across_workspaces_and_languages(self, qapp):
        from spectroview.i18n import set_language

        expected_labels = {
            "en": "Multivariate Analysis (MVA)",
            "fr": "Analyse multivariée (MVA)",
            "de": "Multivariate Analyse (MVA)",
            "ru": "Многомерный анализ (MVA)",
            "zh": "多元分析 (MVA)",
        }

        ws_spectra = VWorkspaceSpectra()
        ws_maps = VWorkspaceMaps()
        try:
            for ws in (ws_spectra, ws_maps):
                idx = ws.bottom_tabs.indexOf(ws.v_mva)
                assert idx >= 0
                assert ws.bottom_tabs.tabText(idx) == "Multivariate Analysis (MVA)"
                assert "beta" not in ws.bottom_tabs.tabText(idx).lower()

            for lang, expected in expected_labels.items():
                set_language(lang, persist=False)
                for ws in (ws_spectra, ws_maps):
                    idx = ws.bottom_tabs.indexOf(ws.v_mva)
                    assert ws.bottom_tabs.tabText(idx) == expected
                    assert "beta" not in ws.bottom_tabs.tabText(idx).lower()
        finally:
            set_language("en", persist=False)
            ws_spectra.close()
            ws_spectra.deleteLater()
            ws_maps.close()
            ws_maps.deleteLater()
            qapp.processEvents()


class TestMVACLSWorkflow:
    """End-to-end unit & integration tests for CLS fitting, references, tabs, and synthesis."""

    @staticmethod
    def _lorentz(x, x0, gamma, amp=1.0):
        return amp / (1.0 + ((x - x0) / gamma) ** 2)

    def test_cls_controls_subpackage_export_and_tab_switching(self, qapp):
        from spectroview.view.components.lower_tabs import VCLSControls
        from spectroview.view.components.lower_tabs.mva import VCLSControls as SubCLS

        assert VCLSControls is SubCLS
        mva = VMVA()
        try:
            mva.resize(980, 380)
            mva.show()
            qapp.processEvents()

            # Default method is CLS placed leftmost before PCA and NMF
            assert mva.rb_cls.isChecked()
            assert not mva.rb_pca.isChecked()
            assert not mva.rb_nmf.isChecked()
            assert mva.rb_cls.x() < mva.rb_pca.x() < mva.rb_nmf.x()
            assert mva.plot_tabs.indexOf(mva.tab_scree) < 0
            assert mva.plot_tabs.indexOf(mva.tab_spectrum_fit) >= 0
            assert not mva.cls_controls.isHidden()

            # PCA: Scree visible, Spectrum Fit hidden, CLS controls hidden
            mva.rb_pca.setChecked(True)
            assert mva.plot_tabs.indexOf(mva.tab_scree) >= 0
            assert mva.plot_tabs.indexOf(mva.tab_spectrum_fit) < 0
            assert mva.cls_controls.isHidden()

            # NMF: neither Scree nor Spectrum Fit visible
            mva.rb_nmf.setChecked(True)
            assert mva.plot_tabs.indexOf(mva.tab_scree) < 0
            assert mva.plot_tabs.indexOf(mva.tab_spectrum_fit) < 0

            # CLS: Spectrum Fit visible, Scree hidden
            mva.rb_cls.setChecked(True)
            assert mva.plot_tabs.indexOf(mva.tab_scree) < 0
            assert mva.plot_tabs.indexOf(mva.tab_spectrum_fit) >= 0
            assert not mva.cls_controls.isHidden()
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()

    def test_single_spectrum_cls_auto_focuses_spectrum_fit_and_copies_tsv(self, qapp):
        ws = VWorkspaceSpectra()
        try:
            x = np.linspace(200.0, 700.0, 120)
            y_a = self._lorentz(x, 320.0, 12.0)
            y_b = self._lorentz(x, 520.0, 10.0)
            y_mix = 2.5 * y_a + 1.2 * y_b + 15.0

            ws.vm.store.add_map("RefA", x, y_a.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["RefA"])
            ws.vm.store.add_map("RefB", x, y_b.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["RefB"])
            ws.vm.store.add_map("Mix1", x, y_mix.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["Mix1"])

            ws.v_mva.rb_cls.setChecked(True)
            # Simplified reference toolbar check
            ctrl = ws.v_mva.cls_controls
            assert hasattr(ctrl, "btn_add_selected")
            assert ctrl.btn_add_selected.text() == "+ Add selected spectra"
            assert ctrl.btn_add_selected.property("variant") == "primary"
            assert "#1565C0" in ctrl.btn_add_selected.styleSheet()
            ctrl.apply_theme("dark")
            assert ctrl.btn_add_selected.property("variant") == "primary"
            assert "#1565C0" in ctrl.btn_add_selected.styleSheet()
            assert hasattr(ctrl, "btn_load_files")
            assert hasattr(ctrl, "btn_clear_refs")
            assert not hasattr(ctrl, "btn_add_ws")
            assert not hasattr(ctrl, "btn_add_spectra_tab")
            assert not hasattr(ctrl, "btn_add_roi")

            # Add references from currently plotted Spectra Viewer selection
            ws.vm.set_selected_fnames(["RefA", "RefB"])
            assert ws.vm_mva.add_cls_references_from_selection() == 2
            assert ctrl.tbl_refs.rowCount() == 2

            # Deactivate refs in target store so only Mix1 (N=1!) is active
            ws.vm.store.get_map_data("RefA").is_active[0] = False
            ws.vm.store.get_map_data("RefB").is_active[0] = False

            # PCA must still enforce N>=2
            pca_notices = []
            ws.vm_mva.notify.connect(pca_notices.append)
            ws.vm_mva.run_pca(2, True)
            assert any("At least 2 active spectra" in m for m in pca_notices)

            # CLS succeeds with N=1 and focuses Spectrum Fit tab
            cfg = ws.v_mva.cls_controls.build_config()
            cfg.ref_norm = "none"
            cfg.baseline_order = 0
            ws.vm_mva.run_cls(cfg)
            assert ws.v_mva.plot_tabs.currentWidget() is ws.v_mva.tab_spectrum_fit
            assert ws.v_mva._cls_payload["result"].n_spectra == 1
            assert np.allclose(ws.v_mva._cls_payload["result"].scores[0], [2.5, 1.2], atol=1e-4)

            # Toggle overlays and copy TSV from Spectrum Fit
            ws.v_mva.cb_fit_residual.setChecked(False)
            ws.v_mva.cb_fit_residual.setChecked(True)
            ws.v_mva.spin_fit_decimals.setValue(4)
            with patch(
                "spectroview.view.components.lower_tabs.mva.v_mva_plots.QApplication.keyboardModifiers",
                return_value=Qt.ControlModifier,
            ):
                ws.v_mva.tab_spectrum_fit.btn_copy.click()
                hdr = QApplication.clipboard().text().splitlines()[0]
                for col in ("Wavenumber", "Observed", "Sum_Fit", "Residual", "Baseline", "RefA", "RefB"):
                    assert col in hdr

            # Non-destructive Subtract derived spectrum leaves Mix1.Y0 untouched
            orig_y0 = ws.vm.store.get_map_data("Mix1").Y0.copy()
            ws.vm_mva.set_cls_reference_enabled(1, False)  # subtract RefA only
            assert ws.vm_mva.synthesize_cls_dataset("subtract") is True
            assert np.array_equal(ws.vm.store.get_map_data("Mix1").Y0, orig_y0)
            assert any("CLS_sub" in name for name in ws.vm.store.map_names)
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_maps_cls_selection_average_file_push_and_synthesis(self, qapp, tmp_path):
        from spectroview.i18n import set_combo_by_data_or_text

        ws_maps = VWorkspaceMaps()
        try:
            x = np.linspace(250.0, 650.0, 100)
            y_sub = self._lorentz(x, 380.0, 12.0)
            y_ovl = self._lorentz(x, 520.0, 10.0)

            # External reference file
            ext_file = tmp_path / "Std_Ovl.txt"
            np.savetxt(ext_file, np.column_stack([x, y_ovl]), delimiter="\t")

            # Create 4-pixel 2D map with spatial coords (pixel 0 is pure Sub, pixel 2 is pure Ovl)
            coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
            coeffs = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 2.5]])
            Y_map = (coeffs @ np.vstack([y_sub, y_ovl]) + 10.0).astype(np.float32)
            fnames = [f"film_({c[0]}, {c[1]})" for c in coords]
            ws_maps.vm.store.add_map("film", x, Y_map, coords, fnames)
            ws_maps.vm.maps["film"] = ws_maps.vm._build_map_df_from_md(
                ws_maps.vm.store.get_map_data("film")
            )
            ws_maps.vm.select_map("film")

            # Add selected spectrum plotted in VSpectraViewer (average mode OFF)
            ws_maps.vm.set_selected_fnames([fnames[0]])
            assert ws_maps.v_spectra_viewer.is_average_mode_active() is False
            assert ws_maps.vm_mva.add_cls_references_from_selection() == 1

            # Load external reference file via m_io
            assert ws_maps.vm_mva.load_cls_reference_files([str(ext_file)]) == 1

            # Activate "Average selected spectra" in VSpectraViewer -> adds averaged loading
            ws_maps.vm.set_selected_fnames([fnames[0], fnames[1]])
            ws_maps.v_spectra_viewer.btn_average.setChecked(True)
            assert ws_maps.v_spectra_viewer.is_average_mode_active() is True
            assert ws_maps.vm_mva.add_cls_references_from_selection() == 1
            assert ws_maps.vm_mva.get_cls_references()[2].source_kind == "selection_avg"
            ws_maps.v_spectra_viewer.btn_average.setChecked(False)
            ws_maps.vm_mva.remove_cls_reference(2)  # drop averaged ref so fit uses clean 2 standards

            # Rename & recolor reference (note: pixel 0 has +10 baseline offset handled by baseline_order=0)
            ws_maps.vm_mva.rename_cls_reference(0, "Sub")
            ws_maps.vm_mva.set_cls_reference_color(0, "#FF5500")
            assert ws_maps.vm_mva.get_cls_references()[0].name == "Sub"
            assert ws_maps.vm_mva.get_cls_references()[0].color == "#FF5500"

            cfg = ws_maps.v_mva.cls_controls.build_config()
            cfg.ref_norm = "none"
            cfg.baseline_order = 0
            ws_maps.vm_mva.run_cls(cfg)
            res = ws_maps.vm_mva._last_cls_result
            assert res is not None
            assert np.allclose(res.scores, coeffs, atol=1e-3)

            # Switch Heatmap across Fit Error & Dominant Component modes
            for key in ("__rmse__", "__error_pct__", "__one_minus_r2__", "__dominant__"):
                assert set_combo_by_data_or_text(ws_maps.v_mva.cbb_heatmap_comp, key)
                ws_maps.v_mva._replot_heatmap()
                assert ws_maps.v_mva.tab_heatmap._has_plot is True

            # Click-to-inspect jumps Spectrum Fit and emits spectrum_inspected
            inspected = []
            ws_maps.v_mva.spectrum_inspected.connect(inspected.append)
            ws_maps.v_mva._select_inspected_spectrum(2)
            assert ws_maps.v_mva.cbb_fit_spectrum.currentIndex() == 2
            assert inspected == [fnames[2]]

            # Push to Map Viewer (preserving any existing VBF peak column)
            ws_maps.vm.df_fit_results = __import__("pandas").DataFrame({
                "Filename": ["film"] * 4,
                "X": coords[:, 0],
                "Y": coords[:, 1],
                "x0_1": [380.1, 380.2, 380.3, 380.4],
            })
            assert ws_maps.vm_mva.push_cls_to_map_viewer() is True
            df_fit = ws_maps.vm.df_fit_results
            for col in ("x0_1", "CLS_Sub", "CLS_Std_Ovl", "CLS_RMSE", "CLS_Error_Pct", "CLS_R2", "CLS_Dominant"):
                assert col in df_fit.columns
            z_items = [
                ws_maps.v_map_viewer.cbb_zparameter.itemData(i)
                for i in range(ws_maps.v_map_viewer.cbb_zparameter.count())
            ]
            assert "CLS_Sub" in z_items and "CLS_Error_Pct" in z_items

            # Export to Graphs includes X, Y + CLS metrics
            exported = []
            ws_maps.vm_mva.send_df_to_graphs.connect(lambda n, d: exported.append((n, d)))
            ws_maps.vm_mva.send_to_graphs("cls_out")
            assert len(exported) == 1
            exp_df = exported[0][1]
            for col in ("Spectrum", "X", "Y", "Sub", "Std_Ovl", "CLS_RMSE", "CLS_Error_Pct", "CLS_R2"):
                assert col in exp_df.columns

            # Non-destructive Sum synthesis creates a new map leaving raw film.Y0 intact
            orig_map_y0 = ws_maps.vm.store.get_map_data("film").Y0.copy()
            assert ws_maps.vm_mva.synthesize_cls_dataset("sum") is True
            assert "film_CLS_sum" in ws_maps.vm.maps
            assert np.array_equal(ws_maps.vm.store.get_map_data("film").Y0, orig_map_y0)
        finally:
            ws_maps.close()
            ws_maps.deleteLater()
            qapp.processEvents()

    def test_cls_left_panel_no_horizontal_overflow_or_cell_clipping_across_languages(self, qapp):
        from PySide6.QtWidgets import QCheckBox, QPushButton, QToolButton
        from spectroview.i18n import set_language
        from spectroview.model.analysis.m_cls import CLSReference
        from spectroview.model.m_settings import MSettings
        from spectroview.view.theme import ThemeManager

        orig_qss = qapp.styleSheet()
        ThemeManager(MSettings()).apply("dark")
        mva = VMVA()
        try:
            mva.set_maps_mode(True)
            mva.resize(980, 380)
            mva.show()
            mva.rb_cls.setChecked(True)
            x = np.linspace(50.0, 950.0, 100)
            mva.cls_controls.update_references({
                "references": [
                    CLSReference("2_MoS2_map_(1757.0, 65.7)", x, np.ones(100), color="#FF0000"),
                    CLSReference("2_MoS2_map_ROI_1", x, np.ones(100), color="#00AA00"),
                ],
                "n_enabled": 2,
                "overlap": (57.3, 954.0, 571),
                "max_vif": 5.0,
                "condition_number": 10.0,
                "warnings": [],
            })

            for lang in ("en", "fr", "de", "ru", "zh"):
                set_language(lang, persist=False)
                qapp.processEvents()
                c = mva.cls_controls
                assert c.rb_full_overlap.isChecked(), lang
                assert c.range_bounds_widget.isHidden(), lang
                assert mva.left_scroll_area.horizontalScrollBar().maximum() == 0, (
                    f"{lang}: vp={mva.left_scroll_area.viewport().width()} "
                    f"lp={mva.left_panel.width()} lp_min={mva.left_panel.minimumSizeHint().width()} "
                    f"opt={c.grp_options.minimumSizeHint().width()}"
                )
                assert mva.rb_nmf.geometry().right() <= mva.left_panel.rect().right(), lang
                # Verify no overflow when Use Zoom reveals Min/Max spinboxes
                c.rb_use_zoom.setChecked(True)
                qapp.processEvents()
                assert not c.range_bounds_widget.isHidden(), lang
                assert mva.left_scroll_area.horizontalScrollBar().maximum() == 0, (
                    f"{lang} (Use Zoom): vp={mva.left_scroll_area.viewport().width()} "
                    f"opt={c.grp_options.minimumSizeHint().width()}"
                )
                c.rb_full_overlap.setChecked(True)
                qapp.processEvents()
                tbl = c.tbl_refs
                chk = tbl.cellWidget(0, 0).findChild(QCheckBox)
                btn_color = tbl.cellWidget(0, 1).findChild(QPushButton)
                btn_del = tbl.cellWidget(0, 3).findChild(QToolButton)
                assert chk is not None and chk.width() >= 15, lang
                assert btn_color is not None and btn_color.width() >= 16, lang
                assert btn_del is not None and btn_del.width() >= 18, lang
        finally:
            set_language("en", persist=False)
            mva.close()
            mva.deleteLater()
            qapp.setStyleSheet(orig_qss)
            qapp.processEvents()

    def test_cls_ref_name_inline_editor_is_opaque_and_emits_rename(self, qapp):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QLineEdit
        from spectroview.model.analysis.m_cls import CLSReference
        from spectroview.model.m_settings import MSettings
        from spectroview.view.theme import ThemeManager, current_tokens

        orig_qss = qapp.styleSheet()
        tm = ThemeManager(MSettings())
        orig_theme = tm.current_theme
        try:
            for theme_name in ("gray", "dark", "light", "classic_dark"):
                tm.apply(theme_name)
                expected_bg = current_tokens().input_bg.lower()
                mva = VMVA()
                try:
                    mva.set_maps_mode(True)
                    mva.resize(980, 380)
                    mva.show()
                    mva.rb_cls.setChecked(True)
                    x = np.linspace(50.0, 950.0, 100)
                    c = mva.cls_controls
                    c.update_references({
                        "references": [
                            CLSReference("2_MoS2_map_(1764.2, 70.9)", x, np.ones(100), color="#FF0000"),
                            CLSReference("2_MoS2_map_(1759.4, 73.7)", x, np.ones(100), color="#00AA00"),
                        ],
                        "n_enabled": 2,
                        "overlap": (50.0, 950.0, 100),
                        "max_vif": 1.0,
                        "condition_number": 1.0,
                        "warnings": [],
                    })
                    qapp.processEvents()

                    renamed = []
                    c.ref_renamed.connect(lambda row, name: renamed.append((row, name)))

                    tbl = c.tbl_refs
                    idx = tbl.model().index(0, 2)
                    tbl.setCurrentIndex(idx)
                    tbl.edit(idx)
                    qapp.processEvents()

                    editor = tbl.viewport().findChild(QLineEdit, "clsRefNameEditor")
                    assert editor is not None, theme_name
                    assert editor.isVisible(), theme_name
                    style = editor.styleSheet()
                    assert "background-color:" in style, theme_name
                    assert "transparent" not in style.lower(), theme_name
                    assert editor.geometry() == tbl.visualRect(idx), theme_name

                    editor.setText("SiO2")
                    editor.deselect()
                    qapp.processEvents()

                    px = editor.grab().toImage().pixelColor(
                        editor.width() - 10, editor.height() // 2
                    )
                    assert px.alpha() == 255, theme_name
                    assert px.name().lower() == expected_bg, theme_name

                    QTest.keyClick(editor, Qt.Key_Return)
                    qapp.processEvents()

                    assert tbl.item(0, 2).text() == "SiO2", theme_name
                    assert renamed == [(0, "SiO2")], theme_name
                finally:
                    mva.close()
                    mva.deleteLater()
                    qapp.processEvents()
        finally:
            tm.apply(orig_theme)
            qapp.setStyleSheet(orig_qss)
            qapp.processEvents()

    def test_cls_range_radio_buttons_toggle_bounds_and_request_zoom(self, qapp):
        ws = VWorkspaceSpectra()
        try:
            c = ws.v_mva.cls_controls
            # Default: Full overlap checked, Min/Max hidden, config has None bounds
            assert c.rb_full_overlap.isChecked()
            assert not c.rb_use_zoom.isChecked()
            assert c.range_bounds_widget.isHidden()
            cfg = c.build_config()
            assert cfg.x_min is None and cfg.x_max is None

            # Set viewer X-axis zoom bounds and click Use Zoom radio button
            ws.v_spectra_viewer.ax.set_xlim(120.0, 880.0)
            zoom_requests = []
            c.use_viewer_zoom_requested.connect(lambda: zoom_requests.append(True))
            c.rb_use_zoom.click()
            qapp.processEvents()

            assert len(zoom_requests) == 1
            assert c.rb_use_zoom.isChecked()
            assert not c.range_bounds_widget.isHidden()
            assert c.spin_xmin.value() == pytest.approx(120.0)
            assert c.spin_xmax.value() == pytest.approx(880.0)
            cfg = c.build_config()
            assert cfg.x_min == pytest.approx(120.0)
            assert cfg.x_max == pytest.approx(880.0)

            # Switch back to Full overlap: Min/Max hidden and bounds cleared
            c.rb_full_overlap.click()
            qapp.processEvents()
            assert c.rb_full_overlap.isChecked()
            assert c.range_bounds_widget.isHidden()
            cfg = c.build_config()
            assert cfg.x_min is None and cfg.x_max is None
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_background_mva_thread_runs_cls(self, qapp, qtbot):
        from spectroview.viewmodel.analysis.vm_mva import VMMVA

        store = SpectraStore()
        x = np.linspace(200.0, 600.0, 80)
        y1 = self._lorentz(x, 320.0, 12.0)
        y2 = self._lorentz(x, 480.0, 12.0)
        coords = np.column_stack([np.arange(4, dtype=float), np.zeros(4, dtype=float)])
        Y = np.vstack([y1, y2, y1 + y2, 2.0 * y1]).astype(np.float32)
        store.add_map("m_async", x, Y, coords, [f"m_async_({i}, 0)" for i in range(4)])
        store.add_map("r1", x, y1.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["r1"])
        store.add_map("r2", x, y2.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["r2"])

        vm = VMMVA()
        try:
            vm.set_store(store)
            vm.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y1, y2],
                    "fnames": ["r1", "r2"],
                    "labels": ["r1", "r2"],
                    "colors": [None, None],
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            vm.set_maps_mode(True)
            vm.set_current_map_name("m_async")
            assert vm.add_cls_references_from_selection() == 2
            vm.ASYNC_ELEMENTS_THRESHOLD = 10  # force MVAThread path

            with qtbot.waitSignal(vm.cls_results_ready, timeout=5000) as blocker:
                vm.run_cls({"ref_norm": "none", "add_baseline": False})
            payload = blocker.args[0]
            assert payload["result"].scores.shape == (4, 2)
            assert np.allclose(payload["result"].scores[2], [1.0, 1.0], atol=1e-4)
        finally:
            vm.shutdown()
            vm.deleteLater()
            qapp.processEvents()

    def test_run_analysis_button_is_above_map_synthesis_groupbox(self, qapp):
        mva = VMVA()
        try:
            mva.set_maps_mode(True)
            mva.resize(980, 720)
            mva.show()
            qapp.processEvents()

            left_layout = mva.left_panel.layout()
            idx_cls = left_layout.indexOf(mva.cls_controls)
            idx_run = left_layout.indexOf(mva.btn_run)
            idx_actions = left_layout.indexOf(mva.cls_controls.grp_actions)
            assert idx_cls >= 0 and idx_run >= 0 and idx_actions >= 0
            assert idx_cls < idx_run < idx_actions

            # Visible in CLS mode with Run Analysis positioned visually above Map & Synthesis
            mva.rb_cls.setChecked(True)
            qapp.processEvents()
            assert not mva.cls_controls.grp_actions.isHidden()
            assert (
                mva.btn_run.geometry().bottom()
                < mva.cls_controls.grp_actions.geometry().top()
            )

            # Hidden in PCA and NMF modes while Run Analysis stays visible
            mva.rb_pca.setChecked(True)
            qapp.processEvents()
            assert mva.cls_controls.grp_actions.isHidden()
            assert not mva.btn_run.isHidden()

            mva.rb_nmf.setChecked(True)
            qapp.processEvents()
            assert mva.cls_controls.grp_actions.isHidden()
            assert not mva.btn_run.isHidden()

            # Send to Graphs (all 3 methods) and Push to Map Viewer keep blue styling across themes
            from spectroview.model.m_settings import MSettings
            from spectroview.view.theme import ThemeManager

            orig_qss = qapp.styleSheet()
            tm = ThemeManager(MSettings())
            orig_theme = tm.current_theme
            try:
                for rb in (mva.rb_cls, mva.rb_pca, mva.rb_nmf):
                    rb.setChecked(True)
                    assert mva.btn_send.property("variant") == "primary"
                    assert "#1565C0" in mva.btn_send.styleSheet()
                    assert not mva.btn_send.icon().isNull()

                for theme_name in ("dark", "gray", "light", "classic_dark"):
                    tm.apply(theme_name)
                    mva.apply_theme(theme_name)
                    assert mva.btn_send.property("variant") == "primary", theme_name
                    assert "#1565C0" in mva.btn_send.styleSheet(), theme_name
                    assert not mva.btn_send.icon().isNull(), theme_name
                    assert mva.cls_controls.btn_push_map_viewer.property("variant") == "primary", theme_name
                    assert "#1565C0" in mva.cls_controls.btn_push_map_viewer.styleSheet(), theme_name
            finally:
                tm.apply(orig_theme)
                qapp.setStyleSheet(orig_qss)
                qapp.processEvents()
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()
