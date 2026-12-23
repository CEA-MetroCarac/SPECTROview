"""Unit tests for MVA plot tabs and custom bottom control bar."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import matplotlib.backend_bases as mbb
from matplotlib.colors import to_hex
import numpy as np
from PySide6.QtWidgets import QDialog

from spectroview.view.components.lower_tabs.v_mva import VMVA
from spectroview.view.components.lower_tabs.v_mva_plots import _PlotTab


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
                "spectroview.view.components.lower_tabs.v_mva_plots.copy_fig_to_clb"
            ) as mock_copy:
                tab.btn_copy.click()
                mock_copy.assert_called_once_with(tab.canvas)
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
                "spectroview.view.components.lower_tabs.v_mva_plots.show_notification"
            ) as mock_notify, patch(
                "spectroview.view.components.lower_tabs.v_mva_plots.VFigureExportDialog"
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
                "spectroview.view.components.lower_tabs.v_mva_plots.VFigureExportDialog",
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
                mva.tab_loadings: "mva_loadings",
                mva.tab_heatmap: "mva_heatmap",
                mva.tab_scores: "mva_scores",
                mva.tab_residuals: "mva_residuals",
            }
            tabs = mva._all_plot_tabs()
            assert len(tabs) == 6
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
                 patch.object(mva.tab_loadings, "apply_theme") as m_load, \
                 patch.object(mva.tab_heatmap, "apply_theme") as m_heat, \
                 patch.object(mva.tab_scores, "apply_theme") as m_scores, \
                 patch.object(mva.tab_residuals, "apply_theme") as m_res:
                mva.apply_theme("dark")
                for mock in (m_sum, m_scree, m_load, m_heat, m_scores, m_res):
                    mock.assert_called_once_with("dark")

            mva.apply_global_theme("light")
            for tab in mva._all_plot_tabs():
                for btn in (tab.btn_home, tab.btn_pan, tab.btn_zoom, tab.btn_copy, tab.btn_export):
                    assert not btn.icon().isNull()
        finally:
            mva.close()
            mva.deleteLater()
            qapp.processEvents()
