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

            assert mva.get_options_state()["remove_outlier"] is True
            assert mva.chk_remove_outlier.isChecked() is True
            mva.chk_remove_outlier.setChecked(False)
            assert mva.get_options_state()["remove_outlier"] is False
            assert mva.act_remove_outlier.isChecked() is False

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
            assert state["remove_outlier"] is True
            assert mva.chk_remove_outlier.isChecked() is True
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
                assert tbl.minimumHeight() == 72, lang
                assert tbl.maximumHeight() == 120, lang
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
            idx_run = left_layout.indexOf(mva.run_actions_row)
            idx_actions = left_layout.indexOf(mva.cls_controls.grp_actions)
            assert idx_cls >= 0 and idx_run >= 0 and idx_actions >= 0
            assert idx_cls < idx_run < idx_actions

            # Visible in CLS mode with Run Analysis + Reinit on the same line above Map & Synthesis
            mva.rb_cls.setChecked(True)
            qapp.processEvents()
            assert not mva.cls_controls.grp_actions.isHidden()
            assert not mva.btn_run.isHidden()
            assert not mva.btn_reinit.isHidden()
            assert mva.btn_reinit.geometry().left() >= mva.btn_run.geometry().right()
            assert mva.btn_reinit.geometry().top() < mva.btn_run.geometry().bottom()
            assert mva.btn_run.geometry().top() < mva.btn_reinit.geometry().bottom()
            assert (
                mva.run_actions_row.geometry().bottom()
                < mva.cls_controls.grp_actions.geometry().top()
            )

            # Hidden in PCA and NMF modes while Run Analysis and Reinit stay visible
            mva.rb_pca.setChecked(True)
            qapp.processEvents()
            assert mva.cls_controls.grp_actions.isHidden()
            assert not mva.btn_run.isHidden()
            assert not mva.btn_reinit.isHidden()

            mva.rb_nmf.setChecked(True)
            qapp.processEvents()
            assert mva.cls_controls.grp_actions.isHidden()
            assert not mva.btn_run.isHidden()
            assert not mva.btn_reinit.isHidden()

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
                    assert not mva.btn_reinit.icon().isNull(), theme_name
            finally:
                tm.apply(orig_theme)
                qapp.setStyleSheet(orig_qss)
                qapp.processEvents()
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()


class TestMVAInteractiveSyncAndOverlays:
    """Comprehensive tests for Heatmap/Scores interactivity, bidirectional sync, and overlays."""

    @staticmethod
    def _lorentz(x, x0, gamma, amp=1.0):
        return amp / (1.0 + ((x - x0) / gamma) ** 2)

    @staticmethod
    def _build_grid_map(ws_maps: VWorkspaceMaps, name: str = "grid", nx: int = 3, ny: int = 3, offset: float = 0.0):
        x = np.linspace(200.0, 600.0, 60)
        y_a = TestMVAInteractiveSyncAndOverlays._lorentz(x, 320.0, 12.0)
        y_b = TestMVAInteractiveSyncAndOverlays._lorentz(x, 480.0, 12.0)
        coords = []
        coeffs = []
        for j in range(ny):
            for i in range(nx):
                coords.append([float(i * 10), float(j * 10)])
                coeffs.append([float(i + 1) * 0.5, float(j + 1) * 0.8])
        coords = np.asarray(coords, dtype=np.float64)
        coeffs = np.asarray(coeffs, dtype=np.float64)
        Y = (coeffs @ np.vstack([y_a, y_b]) + offset).astype(np.float32)
        fnames = [f"{name}_({c[0]}, {c[1]})" for c in coords]
        ws_maps.vm.store.add_map(name, x, Y, coords, fnames)
        ws_maps.vm.maps[name] = ws_maps.vm._build_map_df_from_md(
            ws_maps.vm.store.get_map_data(name)
        )
        return x, y_a, y_b, coords, coeffs, fnames

    @staticmethod
    def _ev(canvas, ax, x, y, *, button=1, key=None):
        from types import SimpleNamespace

        px, py = ax.transData.transform((x, y))
        return SimpleNamespace(
            canvas=canvas,
            inaxes=ax,
            xdata=float(x),
            ydata=float(y),
            x=float(px),
            y=float(py),
            button=button,
            key=key,
            modifiers=(),
        )

    def test_heatmap_regular_grid_drag_ctrl_and_bidirectional_sync(self, qapp):
        from matplotlib.collections import PatchCollection, QuadMesh

        ws = VWorkspaceMaps()
        try:
            _x, _ya, _yb, coords, _coeffs, fnames = self._build_grid_map(ws, "gmap", 3, 3, offset=5.0)
            ws.vm.select_map("gmap")
            ws.vm_mva.run_pca(2, True)

            mva = ws.v_mva
            hm_ax = mva.tab_heatmap.ax
            assert isinstance(hm_ax.collections[0], QuadMesh)
            assert hm_ax.collections[0].get_cmap().name == "jet"

            # Open detached dialog viewer to verify multi-viewer sync
            ws._on_add_viewer_requested(1)
            dlg = ws.viewer_dialogs[0]

            # 1) Single-pixel click on Heatmap -> site (20, 10) = index 5
            ev5 = self._ev(mva.tab_heatmap.canvas, hm_ax, 20.0, 10.0)
            mva._on_heatmap_mouse_press(ev5)
            mva._on_heatmap_mouse_release(ev5)
            assert ws.vm.selected_fnames == [fnames[5]]
            assert ws.v_map_viewer.selected_points == [(20.0, 10.0)]
            assert dlg.map_viewer.selected_points == [(20.0, 10.0)]
            assert isinstance(mva._hm_selector.selection_collection, PatchCollection)
            assert len(mva._hm_selector.selection_collection.get_paths()) == 1
            assert mva._scores_selector.selection_markers is not None
            assert len(mva._scores_selector.selection_markers.get_xdata()) == 1

            # 2) Ctrl+Click adds site (0, 20) = index 6
            ev6 = self._ev(mva.tab_heatmap.canvas, hm_ax, 0.0, 20.0, key="control")
            mva._on_heatmap_mouse_press(ev6)
            mva._on_heatmap_mouse_release(ev6)
            assert set(ws.vm.selected_fnames) == {fnames[5], fnames[6]}
            assert set(ws.v_map_viewer.selected_points) == {(20.0, 10.0), (0.0, 20.0)}
            assert len(mva._hm_selector.selection_collection.get_paths()) == 2
            assert len(mva._scores_selector.selection_markers.get_xdata()) == 2
            # Multi-selection hides single-spectrum MVA overlay
            assert ws.v_spectra_viewer._get_active_mva_overlay() is None

            # 3) Ctrl+Click same pixel toggles it off
            mva._on_heatmap_mouse_press(ev6)
            mva._on_heatmap_mouse_release(ev6)
            assert ws.vm.selected_fnames == [fnames[5]]
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None

            # 4) Rectangular drag selects sites in [0..10, 0..10] -> indices 0, 1, 3, 4
            p0 = self._ev(mva.tab_heatmap.canvas, hm_ax, -2.0, -2.0)
            pm = self._ev(mva.tab_heatmap.canvas, hm_ax, 12.0, 12.0)
            mva._on_heatmap_mouse_press(p0)
            mva._on_heatmap_mouse_move(pm)
            assert mva._hm_selector.rect_patch is not None
            mva._on_heatmap_mouse_release(pm)
            expected_rect = {fnames[0], fnames[1], fnames[3], fnames[4]}
            assert set(ws.vm.selected_fnames) == expected_rect
            assert len(ws.v_map_viewer.selected_points) == 4
            assert len(dlg.map_viewer.selected_points) == 4
            assert len(mva._scores_selector.selection_markers.get_xdata()) == 4

            # 5) Empty drag clears selection across all synchronized views
            pe0 = self._ev(mva.tab_heatmap.canvas, hm_ax, -10.0, -10.0)
            pem = self._ev(mva.tab_heatmap.canvas, hm_ax, -6.0, -6.0)
            mva._on_heatmap_mouse_press(pe0)
            mva._on_heatmap_mouse_move(pem)
            mva._on_heatmap_mouse_release(pem)
            assert ws.vm.selected_fnames == []
            assert ws.v_map_viewer.selected_points == []
            assert mva._hm_selector.selection_collection is None
            assert mva._scores_selector.selection_markers is None

            # 6) Guardrails: toolbar mode active or right-click ignored
            mva._on_heatmap_mouse_press(ev5)
            mva._on_heatmap_mouse_release(ev5)
            assert ws.vm.selected_fnames == [fnames[5]]
            mva.tab_heatmap.toolbar.mode = "zoom rect"
            mva._on_heatmap_mouse_press(ev6)
            mva._on_heatmap_mouse_release(ev6)
            mva.tab_heatmap.toolbar.mode = ""
            assert ws.vm.selected_fnames == [fnames[5]]
            ev_rc = self._ev(mva.tab_heatmap.canvas, hm_ax, 0.0, 20.0, button=3)
            mva._on_heatmap_mouse_press(ev_rc)
            mva._on_heatmap_mouse_release(ev_rc)
            assert ws.vm.selected_fnames == [fnames[5]]
        finally:
            for d in list(ws.viewer_dialogs):
                d.close()
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_heatmap_irregular_grid_uses_patch_collection(self, qapp):
        from matplotlib.collections import PatchCollection

        ws = VWorkspaceMaps()
        try:
            x = np.linspace(200.0, 500.0, 40)
            coords = np.array([[0.0, 0.0], [1.2, 0.1], [3.5, 2.0], [0.5, 4.8], [5.1, 5.2]])
            rng = np.random.default_rng(11)
            Y = rng.uniform(1.0, 5.0, size=(5, len(x))).astype(np.float32)
            fnames = [f"irr_({c[0]}, {c[1]})" for c in coords]
            ws.vm.store.add_map("irr", x, Y, coords, fnames)
            ws.vm.maps["irr"] = ws.vm._build_map_df_from_md(ws.vm.store.get_map_data("irr"))
            ws.vm.select_map("irr")
            ws.vm_mva.run_pca(2, True)

            col0 = ws.v_mva.tab_heatmap.ax.collections[0]
            assert isinstance(col0, PatchCollection)
            assert col0.get_cmap().name == "jet"
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_scores_ctrl_drag_and_reverse_sync_without_recursion(self, qapp):
        ws = VWorkspaceMaps()
        try:
            _x, _ya, _yb, coords, _coeffs, fnames = self._build_grid_map(ws, "smap", 3, 3)
            ws.vm.select_map("smap")
            ws.vm_mva.run_pca(3, True)

            mva = ws.v_mva
            sc_ax = mva.tab_scores.ax
            scores = mva._pca_payload["result"].scores

            emissions = []
            mva.spectra_selected.connect(emissions.append)

            # 1) Single-point click on Scores
            p2 = self._ev(mva.tab_scores.canvas, sc_ax, float(scores[2, 0]), float(scores[2, 1]))
            mva._on_scores_mouse_press(p2)
            mva._on_scores_mouse_release(p2)
            assert ws.vm.selected_fnames == [fnames[2]]
            assert ws.v_map_viewer.selected_points == [(float(coords[2, 0]), float(coords[2, 1]))]
            assert len(emissions) == 1
            assert mva._scores_scatter.get_alpha() == pytest.approx(0.35)

            # 2) Ctrl+Click second point
            p7 = self._ev(mva.tab_scores.canvas, sc_ax, float(scores[7, 0]), float(scores[7, 1]), key="control")
            mva._on_scores_mouse_press(p7)
            mva._on_scores_mouse_release(p7)
            assert set(ws.vm.selected_fnames) == {fnames[2], fnames[7]}
            assert len(emissions) == 2

            # 3) Switching Scores axes preserves active selection markers
            mva.cbb_score_y.setCurrentIndex(2)
            qapp.processEvents()
            assert mva._scores_selector.selection_markers is not None
            assert len(mva._scores_selector.selection_markers.get_xdata()) == 2

            # 4) Reverse sync from MapViewer MUST NOT re-emit MVA spectra_selected
            prev_emissions = len(emissions)
            ws.v_map_viewer.set_selected_points([(0.0, 0.0), (10.0, 10.0)])
            ws._on_map_viewer_selection([(0.0, 0.0), (10.0, 10.0)])
            assert len(emissions) == prev_emissions
            assert set(mva._selected_fnames) == {fnames[0], fnames[4]}
            assert len(mva._hm_selector.selection_collection.get_paths()) == 2
            assert len(mva._scores_selector.selection_markers.get_xdata()) == 2

            # 5) Drag rectangle on Scores plot selects all enclosed points
            x0, x1 = float(scores[:, 0].min()) - 1.0, float(scores[:, 0].max()) + 1.0
            y0, y1 = float(scores[:, 1].min()) - 1.0, float(scores[:, 1].max()) + 1.0
            mva.cbb_score_y.setCurrentIndex(1)
            qapp.processEvents()
            d0 = self._ev(mva.tab_scores.canvas, mva.tab_scores.ax, x0, y0)
            dm = self._ev(mva.tab_scores.canvas, mva.tab_scores.ax, x1, y1)
            mva._on_scores_mouse_press(d0)
            mva._on_scores_mouse_move(dm)
            mva._on_scores_mouse_release(dm)
            assert len(ws.vm.selected_fnames) == 9
            assert len(ws.v_map_viewer.selected_points) == 9
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_spectra_workspace_reverse_sync_from_list_and_overlay(self, qapp):
        ws = VWorkspaceSpectra()
        try:
            x = np.linspace(200.0, 600.0, 50)
            rng = np.random.default_rng(5)
            names = [f"spec_{i}" for i in range(5)]
            for name in names:
                y = rng.uniform(1.0, 10.0, size=(1, len(x))).astype(np.float32)
                ws.vm.store.add_map(name, x, y, np.zeros((1, 2)), [name])
            ws.vm._emit_list_update()
            ws.vm_mva.run_pca(2, True)

            emissions = []
            ws.v_mva.spectra_selected.connect(emissions.append)

            # Reverse sync from SpectraList selection
            ws.vm.set_selected_fnames([names[1], names[3]])
            assert len(emissions) == 0
            assert set(ws.v_mva._selected_fnames) == {names[1], names[3]}
            assert ws.v_spectra_viewer._get_active_mva_overlay() is None

            # Select single point via Scores -> syncs list silently and shows overlay
            sc = ws.v_mva._pca_payload["result"].scores
            ev = self._ev(ws.v_mva.tab_scores.canvas, ws.v_mva.tab_scores.ax, float(sc[4, 0]), float(sc[4, 1]))
            ws.v_mva._on_scores_mouse_press(ev)
            ws.v_mva._on_scores_mouse_release(ev)
            assert ws.vm.selected_fnames == [names[4]]
            assert ws.v_spectra_list.selected_model_indices() == [4]
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None
            assert len(emissions) == 1
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_loading_overlays_for_cls_pca_nmf_toggle_and_norm(self, qapp):
        from spectroview.model.analysis.m_cls import MCLS

        ws = VWorkspaceMaps()
        try:
            x, y_a, y_b, coords, _coeffs, fnames = self._build_grid_map(ws, "omap", 3, 2, offset=12.0)
            ws.vm.store.add_map("ref_a", x, y_a.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["ref_a"])
            ws.vm.store.add_map("ref_b", x, y_b.reshape(1, -1).astype(np.float32), np.zeros((1, 2)), ["ref_b"])
            ws.vm.select_map("omap")

            # Seed CLS references directly via plotted provider
            ws.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["ref_a", "ref_b"],
                    "labels": ["CompA", "CompB"],
                    "colors": ["#E11D48", "#2563EB"],
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            assert ws.vm_mva.add_cls_references_from_selection() == 2

            # 1) CLS with normalize_scores=True + simultaneous baseline
            cfg = ws.v_mva.cls_controls.build_config()
            cfg.ref_norm = "none"
            cfg.normalize_scores = True
            cfg.add_baseline = True
            cfg.baseline_order = 0
            ws.vm_mva.run_cls(cfg)
            ws.vm.set_selected_fnames([fnames[3]])

            ov_cls = ws.v_spectra_viewer._get_active_mva_overlay()
            assert ov_cls is not None and ov_cls["method"] == "cls"
            assert ov_cls["baseline_offset_components"] is True
            assert ov_cls["y_baseline"] is not None
            assert all("%" in c["score_text"] for c in ov_cls["components"])
            assert ws.v_spectra_viewer._mva_readout_box is not None
            rec_expected = MCLS.reconstruct_spectrum(
                ws.vm_mva._last_cls_result, ws.vm_mva._last_data_matrix[3], 3
            )
            assert np.allclose(ov_cls["y_fit"], rec_expected["y_fit"])
            assert np.allclose(ov_cls["components"][0]["y"], rec_expected["components"][0])

            # 2) Toggle overlay checkbox off/on
            ws.v_mva.cb_overlay_spectra.setChecked(False)
            assert ws.v_spectra_viewer._get_active_mva_overlay() is None
            assert ws.v_spectra_viewer._mva_readout_box is None
            ws.v_mva.cb_overlay_spectra.setChecked(True)
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None

            # 3) PCA with center=True -> Mean present, signed score strings
            ws.vm_mva.run_pca(2, True)
            ov_pca = ws.v_spectra_viewer._get_active_mva_overlay()
            assert ov_pca is not None and ov_pca["method"] == "pca"
            assert ov_pca["y_mean"] is not None
            assert ov_pca["baseline_offset_components"] is False
            assert ov_pca["components"][0]["score_text"][0] in ("+", "-")
            comp_sum = sum(c["y"] for c in ov_pca["components"])
            assert np.allclose(ov_pca["y_fit"], ov_pca["y_mean"] + comp_sum)

            # PCA with center=False -> Mean omitted
            ws.vm_mva.run_pca(2, False)
            ov_pca_nc = ws.v_spectra_viewer._get_active_mva_overlay()
            assert ov_pca_nc["y_mean"] is None

            # 4) NMF -> additive non-negative components, sum == y_fit
            ws.vm_mva.run_nmf(2, max_iter=100, tol=1e-3, seed=42)
            ov_nmf = ws.v_spectra_viewer._get_active_mva_overlay()
            assert ov_nmf is not None and ov_nmf["method"] == "nmf"
            assert ov_nmf["y_mean"] is None and ov_nmf["y_baseline"] is None
            assert np.allclose(
                ov_nmf["y_fit"],
                sum(c["y"] for c in ov_nmf["components"]),
            )

            # 5) Normalization scales overlay curves without error
            ws.v_spectra_viewer.btn_norm.setChecked(True)
            ws.v_spectra_viewer._plot()
            assert ws.v_spectra_viewer._mva_readout_box is not None
            ws.v_spectra_viewer.btn_norm.setChecked(False)
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_map_switch_persists_results_and_clear_workspace_resets(self, qapp):
        ws = VWorkspaceMaps()
        try:
            x, y_a, y_b, _c1, _k1, f1 = self._build_grid_map(ws, "map_A", 3, 2)
            self._build_grid_map(ws, "map_B", 2, 2, offset=3.0)
            ws.vm.select_map("map_A")

            ws.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["r1", "r2"],
                    "labels": ["R1", "R2"],
                    "colors": None,
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            assert ws.vm_mva.add_cls_references_from_selection() == 2

            ws.vm_mva.run_pca(2, True)
            orig_scores = ws.v_mva._pca_payload["result"].scores.copy()
            ws.vm.set_selected_fnames([f1[1]])
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None

            # Switch to unrun map_B -> display clears (no stale overlay), map_A state & CLS refs preserved
            ws.vm.select_map("map_B")
            assert not ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva._pca_payload is None
            assert ws.v_mva._selected_fnames == []
            assert ws.v_spectra_viewer._get_active_mva_overlay() is None
            assert len(ws.vm_mva.get_cls_references()) == 2
            assert ws.vm.store.get_map_data("map_A").mva_state is not None

            # Switch back to map_A -> original PCA results restored WITHOUT recomputation
            with patch.object(ws.vm_mva.model, "run_pca") as mock_run_pca:
                ws.vm.select_map("map_A")
                mock_run_pca.assert_not_called()
            assert ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva._pca_payload is not None
            np.testing.assert_allclose(
                ws.v_mva._pca_payload["result"].scores, orig_scores
            )
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None

            # Clear workspace drops overlay and results cleanly
            ws.clear_workspace()
            assert not ws.vm_mva.has_results_for_current_context()
            assert ws.v_spectra_viewer._mva_overlay is None
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_large_regular_grid_heatmap_performance_and_in_place_selection(self, qapp):
        import time
        from matplotlib.collections import QuadMesh

        ws = VWorkspaceMaps()
        try:
            _x, _ya, _yb, _coords, _coeffs, fnames = self._build_grid_map(ws, "big", 50, 50)
            ws.vm.select_map("big")
            ws.vm_mva.run_pca(2, True)

            assert isinstance(ws.v_mva.tab_heatmap.ax.collections[0], QuadMesh)
            t0 = time.perf_counter()
            ws.v_mva.set_selected_fnames([fnames[0], fnames[100], fnames[1234]])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 200.0
            assert len(ws.v_mva._hm_selector.selection_collection.get_paths()) == 3
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_heatmap_remove_outlier_option_filters_spikes_and_skips_dominant(self, qapp):
        ws = VWorkspaceMaps()
        try:
            x = np.linspace(200.0, 600.0, 60)
            y_a = self._lorentz(x, 320.0, 12.0)
            y_b = self._lorentz(x, 480.0, 12.0)
            coords = np.array(
                [[float(i * 10), float(j * 10)] for j in range(4) for i in range(4)],
                dtype=np.float64,
            )
            coeffs = np.ones((16, 2), dtype=np.float64)
            coeffs[:, 0] = np.linspace(1.0, 2.0, 16)
            coeffs[:, 1] = 1.0
            # Inject an extreme single-pixel outlier spike
            coeffs[5, 0] = 500.0
            Y = (coeffs @ np.vstack([y_a, y_b])).astype(np.float32)
            fnames = [f"spk_({c[0]}, {c[1]})" for c in coords]
            ws.vm.store.add_map("spk", x, Y, coords, fnames)
            ws.vm.maps["spk"] = ws.vm._build_map_df_from_md(ws.vm.store.get_map_data("spk"))
            ws.vm.select_map("spk")
            ws.vm_mva.run_pca(2, True)

            mva = ws.v_mva
            # Default Remove Outlier = True suppresses the spike in heatmap color limits
            assert mva.get_options_state()["remove_outlier"] is True
            clim_filtered = mva.tab_heatmap.ax.collections[0].get_clim()
            raw_df = mva._build_heatmap_clipboard_df()
            raw_span = float(raw_df["PC1"].max() - raw_df["PC1"].min())

            # Disabling Remove Outlier exposes the full raw spike range
            mva.chk_remove_outlier.setChecked(False)
            clim_raw = mva.tab_heatmap.ax.collections[0].get_clim()
            assert (clim_raw[1] - clim_raw[0]) > (clim_filtered[1] - clim_filtered[0]) * 10.0
            assert (clim_raw[1] - clim_raw[0]) == pytest.approx(raw_span, rel=1e-4)

            # Ctrl+Click TSV data remains raw regardless of Remove Outlier toggle
            mva.chk_remove_outlier.setChecked(True)
            filtered_df = mva._build_heatmap_clipboard_df()
            assert float(filtered_df["PC1"].max() - filtered_df["PC1"].min()) == pytest.approx(raw_span)

            # CLS Dominant Component mode must NOT interpolate discrete integer class IDs
            ws.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["ref_a", "ref_b"],
                    "labels": ["A", "B"],
                    "colors": None,
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            ws.vm_mva.add_cls_references_from_selection()
            cfg = mva.cls_controls.build_config()
            cfg.add_baseline = False
            ws.vm_mva.run_cls(cfg)

            idx_dom = mva.cbb_heatmap_comp.findData("__dominant__")
            assert idx_dom >= 0
            mva.cbb_heatmap_comp.setCurrentIndex(idx_dom)
            qapp.processEvents()
            z_dom = np.asarray(mva.tab_heatmap.ax.collections[0].get_array(), dtype=np.float64)
            finite_dom = z_dom[np.isfinite(z_dom)]
            assert finite_dom.size > 0
            assert np.allclose(finite_dom, np.round(finite_dom))
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_heatmap_selection_emits_no_matplotlib_aspect_warning(self, qapp, caplog):
        import logging

        ws = VWorkspaceMaps()
        try:
            # Non-square regular grid (5x2) triggers the old adjustable="datalim" warning
            _x, _ya, _yb, _coords, _coeffs, fnames = self._build_grid_map(ws, "rect", 5, 2)
            ws.vm.select_map("rect")
            with caplog.at_level(logging.WARNING, logger="matplotlib.axes._base"):
                ws.vm_mva.run_pca(2, True)
                mva = ws.v_mva
                hm_ax = mva.tab_heatmap.ax
                hm_canvas = mva.tab_heatmap.canvas
                hm_canvas.draw()

                assert hm_ax.get_adjustable() == "box"
                assert hm_ax.get_aspect() == 1.0

                ev0 = self._ev(hm_canvas, hm_ax, 10.0, 0.0)
                mva._on_heatmap_mouse_press(ev0)
                mva._on_heatmap_mouse_release(ev0)
                hm_canvas.draw()

                ev_ctrl = self._ev(hm_canvas, hm_ax, 30.0, 10.0, key="control")
                mva._on_heatmap_mouse_press(ev_ctrl)
                mva._on_heatmap_mouse_release(ev_ctrl)
                hm_canvas.draw()

                p0 = self._ev(hm_canvas, hm_ax, -2.0, -2.0)
                mva._on_heatmap_mouse_press(p0)
                for mx in (5.0, 15.0, 25.0):
                    mva._on_heatmap_mouse_move(self._ev(hm_canvas, hm_ax, mx, 12.0))
                    hm_canvas.draw()
                mva._on_heatmap_mouse_release(self._ev(hm_canvas, hm_ax, 25.0, 12.0))
                hm_canvas.draw()

            # Irregular grid also emits no fixed-limit warning
            x = np.linspace(200.0, 500.0, 40)
            coords = np.array([[0.0, 0.0], [5.0, 0.2], [12.0, 1.0], [2.0, 3.0], [10.0, 2.5]])
            rng = np.random.default_rng(7)
            Y = rng.uniform(1.0, 5.0, size=(5, len(x))).astype(np.float32)
            ws.vm.store.add_map("irr_warn", x, Y, coords, [f"iw_({c[0]}, {c[1]})" for c in coords])
            ws.vm.maps["irr_warn"] = ws.vm._build_map_df_from_md(ws.vm.store.get_map_data("irr_warn"))
            ws.vm.select_map("irr_warn")
            with caplog.at_level(logging.WARNING, logger="matplotlib.axes._base"):
                ws.vm_mva.run_pca(2, True)
                ws.v_mva.tab_heatmap.canvas.draw()

            assert "Ignoring fixed" not in caplog.text
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_reinit_button_clears_mva_results_plots_and_viewer_overlay(self, qapp):
        ws = VWorkspaceMaps()
        try:
            x, y_a, y_b, _coords, _coeffs, fnames = self._build_grid_map(ws, "reinit_map", 3, 3)
            ws.vm.select_map("reinit_map")
            ws.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["r1", "r2"],
                    "labels": ["R1", "R2"],
                    "colors": None,
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            assert ws.vm_mva.add_cls_references_from_selection() == 2

            # Run PCA and select a single spectrum so overlay & plots are populated
            ws.vm_mva.run_pca(2, True)
            ws.vm.set_selected_fnames([fnames[2]])
            assert ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva.tab_summary._has_plot is True
            assert ws.v_mva.tab_heatmap._has_plot is True
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None

            # Reinit clears results, plots, selection, and viewer overlay while preserving context & CLS refs
            ws.v_mva.btn_reinit.click()
            qapp.processEvents()
            assert not ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva._pca_payload is None
            assert ws.v_mva._nmf_payload is None
            assert ws.v_mva._cls_payload is None
            assert ws.v_mva._selected_fnames == []
            assert all(not tab._has_plot for tab in ws.v_mva._all_plot_tabs())
            assert ws.v_spectra_viewer._get_active_mva_overlay() is None
            assert ws.v_mva.lbl_status.text() == "Ready"
            assert ws.vm_mva._current_map_name == "reinit_map"
            assert len(ws.vm_mva.get_cls_references()) == 2

            # Reinit button stays enabled while background busy so user can cancel & reset
            ws.v_mva.set_busy(True)
            assert not ws.v_mva.btn_run.isEnabled()
            assert ws.v_mva.btn_reinit.isEnabled()
            ws.v_mva.set_busy(False)

            # A fresh CLS run still works immediately using preserved map context and references
            cfg = ws.v_mva.cls_controls.build_config()
            cfg.add_baseline = False
            ws.vm_mva.run_cls(cfg)
            ws.vm.set_selected_fnames([fnames[1]])
            assert ws.vm_mva.has_results_for_current_context()
            assert ws.v_spectra_viewer._get_active_mva_overlay() is not None
            ws.v_mva.btn_reinit.click()
            qapp.processEvents()
            assert not ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva._cls_payload is None
            assert ws.v_spectra_viewer._get_active_mva_overlay() is None
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

        # Also verify Reinit wiring in Spectra workspace
        ws_spec = VWorkspaceSpectra()
        try:
            x = np.linspace(200.0, 500.0, 30)
            rng = np.random.default_rng(19)
            names = [f"sp_{i}" for i in range(4)]
            for name in names:
                y = rng.uniform(1.0, 8.0, size=(1, len(x))).astype(np.float32)
                ws_spec.vm.store.add_map(name, x, y, np.zeros((1, 2)), [name])
            ws_spec.vm._emit_list_update()
            ws_spec.vm_mva.run_pca(2, True)
            ws_spec.vm.set_selected_fnames([names[0]])
            assert ws_spec.v_spectra_viewer._get_active_mva_overlay() is not None

            ws_spec.v_mva.btn_reinit.click()
            qapp.processEvents()
            assert not ws_spec.vm_mva.has_results_for_current_context()
            assert all(not tab._has_plot for tab in ws_spec.v_mva._all_plot_tabs())
            assert ws_spec.v_spectra_viewer._get_active_mva_overlay() is None
        finally:
            ws_spec.close()
            ws_spec.deleteLater()
            qapp.processEvents()

    def test_persistent_mva_across_maps_methods_empty_click_and_reinit_isolation(self, qapp):
        ws = VWorkspaceMaps()
        try:
            x, y_a, y_b, _c1, _k1, f_a = self._build_grid_map(ws, "map_A", 3, 2)
            self._build_grid_map(ws, "map_B", 2, 2, offset=2.0)
            self._build_grid_map(ws, "map_C", 2, 2, offset=5.0)
            ws.vm._emit_maps_list_update()

            ws.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["r1", "r2"],
                    "labels": ["R1", "R2"],
                    "colors": None,
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            assert ws.vm_mva.add_cls_references_from_selection() == 2

            # Map A: run PCA (3 comps) AND CLS
            ws.vm.select_map("map_A")
            ws.vm_mva.run_pca(3, False)
            pca_a_scores = ws.v_mva._pca_payload["result"].scores.copy()
            assert ws.v_mva.rb_pca.isChecked()

            cfg_a = ws.v_mva.cls_controls.build_config()
            cfg_a.add_baseline = False
            ws.vm_mva.run_cls(cfg_a)
            cls_a_scores = ws.v_mva._cls_payload["result"].scores.copy()
            assert ws.v_mva.rb_cls.isChecked()

            # Toggle method radio on Map A -> switches between CLS and PCA without losing either
            with patch.object(ws.vm_mva.model, "run_pca") as mock_pca, \
                 patch.object(ws.vm_mva.model, "run_nmf") as mock_nmf:
                ws.v_mva.rb_nmf.setChecked(True)
                qapp.processEvents()
                # Unrun method shows placeholders without deleting PCA or CLS
                assert ws.v_mva._nmf_payload is None
                assert ws.v_mva._pca_payload is None
                assert ws.v_mva._cls_payload is None
                assert "pca" in ws.vm.store.get_map_data("map_A").mva_state.results
                assert "cls" in ws.vm.store.get_map_data("map_A").mva_state.results

                ws.v_mva.rb_pca.setChecked(True)
                qapp.processEvents()
                mock_pca.assert_not_called()
                mock_nmf.assert_not_called()
                np.testing.assert_allclose(ws.v_mva._pca_payload["result"].scores, pca_a_scores)
                assert ws.v_mva.spin_n_components_pca.value() == 3
                assert ws.v_mva.cb_center.isChecked() is False

            # Map B: run NMF
            ws.vm.select_map("map_B")
            ws.vm_mva.run_nmf(2, max_iter=60, tol=1e-3, seed=11)
            nmf_b_w = ws.v_mva._nmf_payload["result"].W.copy()
            assert ws.v_mva.rb_nmf.isChecked()

            # Map C: unrun -> shows placeholders
            ws.vm.select_map("map_C")
            assert not ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva._pca_payload is None
            assert ws.v_mva._nmf_payload is None
            assert ws.v_mva._cls_payload is None

            # Click empty space in Map List (emits [], None) -> MUST NOT destroy saved MVA state
            ws.v_maps_list.maps_list.clearSelection()
            qapp.processEvents()
            assert ws.vm.current_map_name is None
            assert ws.vm.store.get_map_data("map_A").mva_state is not None
            assert ws.vm.store.get_map_data("map_B").mva_state is not None

            # Ctrl+Click / multi-selection leaving Primary unchanged does not reset MVA
            ws.vm.select_map("map_A")
            assert ws.v_mva.rb_pca.isChecked()
            np.testing.assert_allclose(ws.v_mva._pca_payload["result"].scores, pca_a_scores)
            ws.vm.select_maps(["map_A", "map_C"], primary_name="map_A")
            assert ws.v_mva._pca_payload is not None
            np.testing.assert_allclose(ws.v_mva._pca_payload["result"].scores, pca_a_scores)

            # Reorder maps and switch repeatedly (remembers last active method per map)
            ws.vm.reorder_maps([2, 0, 1])  # [map_C, map_A, map_B]
            for expected_a in ("pca", "cls"):
                ws.vm.select_map("map_B")
                assert ws.v_mva.rb_nmf.isChecked()
                np.testing.assert_allclose(ws.v_mva._nmf_payload["result"].W, nmf_b_w)
                ws.vm.select_map("map_A")
                if expected_a == "pca":
                    assert ws.v_mva.rb_pca.isChecked()
                    np.testing.assert_allclose(ws.v_mva._pca_payload["result"].scores, pca_a_scores)
                    ws.v_mva.rb_cls.setChecked(True)
                    qapp.processEvents()
                    np.testing.assert_allclose(ws.v_mva._cls_payload["result"].scores, cls_a_scores)
                else:
                    assert ws.v_mva.rb_cls.isChecked()
                    np.testing.assert_allclose(ws.v_mva._cls_payload["result"].scores, cls_a_scores)
                    ws.v_mva.rb_pca.setChecked(True)
                    qapp.processEvents()
                    np.testing.assert_allclose(ws.v_mva._pca_payload["result"].scores, pca_a_scores)

            # Delete map_C -> surviving maps keep results
            ws.vm.remove_map("map_C")
            assert ws.vm.store.get_map_data("map_A").mva_state is not None
            assert ws.vm.store.get_map_data("map_B").mva_state is not None

            # Reinit on map_A clears ONLY map_A; map_B remains intact
            ws.vm.select_map("map_A")
            ws.v_mva.btn_reinit.click()
            qapp.processEvents()
            assert ws.vm.store.get_map_data("map_A").mva_state is None
            assert not ws.vm_mva.has_results_for_current_context()
            assert len(ws.vm_mva.get_cls_references()) == 2
            ws.vm.select_map("map_B")
            np.testing.assert_allclose(ws.v_mva._nmf_payload["result"].W, nmf_b_w)
            ws.vm.select_map("map_A")
            assert not ws.vm_mva.has_results_for_current_context()
            assert ws.v_mva._pca_payload is None
            assert ws.v_mva._cls_payload is None
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()

    def test_save_and_reopen_maps_workspace_restores_mva_results_and_legacy_compat(
        self, qapp, tmp_path, monkeypatch, zip_maps_workspace
    ):
        from PySide6.QtWidgets import QFileDialog

        save_path = tmp_path / "mva_session.maps"
        ws1 = VWorkspaceMaps()
        try:
            x, y_a, y_b, _c1, _k1, f_a = self._build_grid_map(ws1, "map_A", 3, 2)
            self._build_grid_map(ws1, "map_B", 2, 2, offset=3.5)
            ws1.vm._emit_maps_list_update()

            ws1.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["r1", "r2"],
                    "labels": ["RefA", "RefB"],
                    "colors": None,
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            assert ws1.vm_mva.add_cls_references_from_selection() == 2

            # Map A: PCA + CLS (with CLS left active)
            ws1.vm.select_map("map_A")
            ws1.vm_mva.run_pca(2, True)
            pca_a_scores = ws1.v_mva._pca_payload["result"].scores.copy()
            cfg = ws1.v_mva.cls_controls.build_config()
            cfg.add_baseline = False
            ws1.vm_mva.run_cls(cfg)
            cls_a_scores = ws1.v_mva._cls_payload["result"].scores.copy()

            # Map B: NMF
            ws1.vm.select_map("map_B")
            ws1.vm_mva.run_nmf(2, max_iter=50, tol=1e-3, seed=42)
            nmf_b_w = ws1.v_mva._nmf_payload["result"].W.copy()

            monkeypatch.setattr(
                QFileDialog, "getSaveFileName", lambda *a, **k: (str(save_path), "")
            )
            ws1.vm.save_work()
            assert save_path.exists()
        finally:
            ws1.close()
            ws1.deleteLater()
            qapp.processEvents()

        # Reopen into a completely fresh workspace instance
        ws2 = VWorkspaceMaps()
        try:
            ws2.load_work(str(save_path))
            qapp.processEvents()

            # CLS references restored
            assert [r.name for r in ws2.vm_mva.get_cls_references()] == ["RefA", "RefB"]

            # Active map (map_A) restores CLS results, overlay, and Spectrum Fit observed curve
            assert ws2.vm.current_map_name == "map_A"
            assert ws2.v_mva.rb_cls.isChecked()
            np.testing.assert_allclose(ws2.v_mva._cls_payload["result"].scores, cls_a_scores)
            assert ws2.v_mva._cls_payload["data_matrix"] is not None
            assert ws2.v_mva.tab_spectrum_fit._has_plot is True
            assert ws2.v_spectra_viewer._get_active_mva_overlay() is not None

            # Export to Graphs and CLS synthesis work directly from restored results
            exported = []
            ws2.vm_mva.send_df_to_graphs.connect(lambda n, df: exported.append((n, df)))
            ws2.vm_mva.send_to_graphs("CLS_restored")
            assert len(exported) == 1 and "RefA" in exported[0][1].columns
            assert ws2.vm_mva.synthesize_cls_dataset("sum") is True

            # Secondary method (PCA) on map_A restores cleanly
            ws2.v_mva.rb_pca.setChecked(True)
            qapp.processEvents()
            np.testing.assert_allclose(ws2.v_mva._pca_payload["result"].scores, pca_a_scores)

            # Switching to map_B restores NMF without recomputation
            with patch.object(ws2.vm_mva.model, "run_nmf") as mock_nmf:
                ws2.vm.select_map("map_B")
                mock_nmf.assert_not_called()
            assert ws2.v_mva.rb_nmf.isChecked()
            np.testing.assert_allclose(ws2.v_mva._nmf_payload["result"].W, nmf_b_w)

            # Opening an older .maps workspace without MVA results remains fully compatible
            ws2.load_work(str(zip_maps_workspace))
            qapp.processEvents()
            assert not ws2.vm_mva.has_results_for_current_context()
            assert ws2.v_mva._pca_payload is None
            assert ws2.v_mva._nmf_payload is None
            assert ws2.v_mva._cls_payload is None
            assert ws2.vm_mva.get_cls_references() == []
        finally:
            ws2.close()
            ws2.deleteLater()
            qapp.processEvents()

    def test_cls_restore_handles_missing_data_matrix_gracefully(self, qapp):
        ws = VWorkspaceMaps()
        try:
            x, y_a, y_b, _c1, _k1, _f = self._build_grid_map(ws, "crop_map", 3, 2)
            self._build_grid_map(ws, "other_map", 2, 2, offset=2.0)
            ws.vm.select_map("crop_map")
            ws.vm_mva.set_plotted_spectra_provider(
                lambda: {
                    "type": "tensor_list",
                    "x": [x, x],
                    "y": [y_a, y_b],
                    "fnames": ["r1", "r2"],
                    "labels": ["A", "B"],
                    "colors": None,
                    "average_mode": False,
                    "is_baseline_subtracted": False,
                }
            )
            ws.vm_mva.add_cls_references_from_selection()
            cfg = ws.v_mva.cls_controls.build_config()
            cfg.add_baseline = False
            ws.vm_mva.run_cls(cfg)

            # Simulate user replacing data with incompatible dimensions while away
            ws.vm.select_map("other_map")
            md = ws.vm.store.get_map_data("crop_map")
            md.x = md.x0[:10].copy()
            md.Y = md.Y0[:, :10].copy()
            md.x0 = md.x0[:10].copy()
            md.Y0 = md.Y0[:, :10].copy()

            # Switch back to crop_map -> restores CLS scores without crashing on Spectrum Fit
            ws.vm.select_map("crop_map")
            assert ws.v_mva._cls_payload is not None
            assert ws.v_mva._cls_payload["data_matrix"] is None
            assert ws.v_mva._cls_payload["result"].n_components == 2
            assert ws.v_mva.tab_loadings._has_plot is True
            assert ws.v_mva.tab_summary._has_plot is True
            assert ws.v_mva.tab_spectrum_fit._has_plot is True
            df_clip = ws.v_mva._build_spectrum_fit_clipboard_df()
            assert df_clip is not None and "Sum_Fit" in df_clip.columns and "Observed" not in df_clip.columns
        finally:
            ws.close()
            ws.deleteLater()
            qapp.processEvents()
