"""Tests for view/components/v_multipanel_dialog.py - the multi-panel figure
composer (combine several open graphs into one exported figure).

Pure-function tests (panel_label/suggest_grid) need no Qt at all. The
dialog/composition tests use real, already-plotted VGraph widgets exactly
as VWorkspaceGraphs wires them up (see test_v_graph_plotting.py's own
docstring for why this codebase makes an exception to its usual
"View layer: not tested" policy for the Graph Workspace).
"""
import pytest

from spectroview.view.components.graphs.v_graph import VGraph
from spectroview.view.components.graphs.v_multipanel_dialog import (
    VMultiPanelDialog, panel_label, suggest_grid,
)


class TestPanelLabel:
    def test_lowercase_letters(self):
        assert [panel_label("a, b, c, ...", i) for i in range(4)] == ["a", "b", "c", "d"]

    def test_uppercase_letters(self):
        assert [panel_label("A, B, C, ...", i) for i in range(4)] == ["A", "B", "C", "D"]

    def test_roman_numerals(self):
        assert [panel_label("i, ii, iii, ...", i) for i in range(4)] == ["i", "ii", "iii", "iv"]

    def test_arabic_numerals(self):
        assert [panel_label("1, 2, 3, ...", i) for i in range(4)] == ["1", "2", "3", "4"]

    def test_unknown_style_falls_back_to_lowercase(self):
        assert panel_label("not a real style", 0) == "a"

    def test_wraps_past_26_letters_without_raising(self):
        assert panel_label("a, b, c, ...", 26) == "a1"
        assert panel_label("A, B, C, ...", 27) == "A2"


class TestSuggestGrid:
    @pytest.mark.parametrize("n,expected", [
        (0, (1, 1)), (1, (1, 1)), (2, (1, 2)), (3, (2, 2)),
        (4, (2, 2)), (5, (2, 3)), (6, (2, 3)), (9, (3, 3)),
    ])
    def test_grid_fits_and_is_roughly_square(self, n, expected):
        assert suggest_grid(n) == expected

    @pytest.mark.parametrize("n", range(1, 20))
    def test_grid_always_has_enough_cells(self, n):
        rows, cols = suggest_grid(n)
        assert rows * cols >= n


def _plotted_graph(graph_id, excel_df, plot_style="scatter", x="x0_Si", y=None, z=None):
    vg = VGraph(graph_id=graph_id)
    vg.create_plot_widget(dpi=72)
    vg.df_name = "sheet1"
    vg.x = x
    vg.y = y if y is not None else ["ampli_Si"]
    vg.z = z
    vg.plot_style = plot_style
    vg.plot(excel_df)
    return vg


class TestVMultiPanelDialogUI:
    def test_populate_graph_list_shows_all_checked_by_default(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df), 2: _plotted_graph(2, excel_df, x="Zone")}
        dialog = VMultiPanelDialog(widgets)
        assert dialog.graph_list.count() == 2
        assert dialog._checked_graph_ids_in_order() == [1, 2]

    def test_unchecking_excludes_from_order(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df), 2: _plotted_graph(2, excel_df, x="Zone")}
        dialog = VMultiPanelDialog(widgets)
        from PySide6.QtCore import Qt
        dialog.graph_list.item(0).setCheckState(Qt.Unchecked)
        assert dialog._checked_graph_ids_in_order() == [2]

    def test_move_down_then_up_reorders_list(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df), 2: _plotted_graph(2, excel_df, x="Zone")}
        dialog = VMultiPanelDialog(widgets)
        dialog.graph_list.setCurrentRow(0)
        dialog._move_selected_down()
        assert dialog._checked_graph_ids_in_order() == [2, 1]
        dialog._move_selected_up()
        assert dialog._checked_graph_ids_in_order() == [1, 2]

    def test_auto_grid_matches_checked_count(self, qapp, excel_df):
        widgets = {i: _plotted_graph(i, excel_df, x="Zone") for i in range(1, 5)}
        dialog = VMultiPanelDialog(widgets)
        assert (dialog.spin_rows.value(), dialog.spin_cols.value()) == suggest_grid(4)

        from PySide6.QtCore import Qt
        dialog.graph_list.item(0).setCheckState(Qt.Unchecked)
        dialog._auto_grid()
        assert (dialog.spin_rows.value(), dialog.spin_cols.value()) == suggest_grid(3)


class TestComposeFigure:
    def test_creates_one_axes_per_graph(self, qapp, excel_df):
        widgets = {
            1: _plotted_graph(1, excel_df, plot_style="scatter"),
            2: _plotted_graph(2, excel_df, plot_style="bar", x="Zone"),
            3: _plotted_graph(3, excel_df, plot_style="line"),
        }
        dialog = VMultiPanelDialog(widgets)
        composed = dialog._compose_figure()
        # No colorbars in this mix, so axes count == graph count exactly.
        assert len(composed.axes) == 3

    def test_raises_when_nothing_checked(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df)}
        dialog = VMultiPanelDialog(widgets)
        from PySide6.QtCore import Qt
        dialog.graph_list.item(0).setCheckState(Qt.Unchecked)
        with pytest.raises(ValueError):
            dialog._compose_figure()

    def test_grid_smaller_than_selection_silently_drops_overflow(self, qapp, excel_df):
        widgets = {i: _plotted_graph(i, excel_df, x="Zone") for i in range(1, 5)}
        dialog = VMultiPanelDialog(widgets)
        dialog.spin_rows.setValue(1)
        dialog.spin_cols.setValue(2)  # only 2 cells for 4 checked graphs
        composed = dialog._compose_figure()
        assert len(composed.axes) == 2

    def test_source_widgets_fully_restored_after_compose(self, qapp, excel_df):
        """The core safety property: composing must never leave a live
        graph widget pointed at the throwaway composed figure."""
        widgets = {
            1: _plotted_graph(1, excel_df, plot_style="scatter", z="Quadrant"),
            2: _plotted_graph(2, excel_df, plot_style="bar", x="Zone"),
        }
        original_ax = {gid: gw.ax for gid, gw in widgets.items()}
        original_figure = {gid: gw.figure for gid, gw in widgets.items()}
        original_canvas = {gid: gw.canvas for gid, gw in widgets.items()}

        dialog = VMultiPanelDialog(widgets)
        composed = dialog._compose_figure()

        for gid, gw in widgets.items():
            assert gw.ax is original_ax[gid]
            assert gw.figure is original_figure[gid]
            assert gw.canvas is original_canvas[gid]
            # And the restored ax must still belong to the ORIGINAL figure,
            # not the composed one.
            assert gw.ax not in composed.axes
            assert gw.ax.figure is gw.figure

    def test_shared_labels_suppress_interior_panel_labels(self, qapp, excel_df):
        widgets = {i: _plotted_graph(i, excel_df, x="Zone", plot_style="bar") for i in range(1, 5)}
        dialog = VMultiPanelDialog(widgets)
        dialog.spin_rows.setValue(2)
        dialog.spin_cols.setValue(2)
        dialog.cb_shared_labels.setChecked(True)
        composed = dialog._compose_figure()

        top_left, top_right, bottom_left, bottom_right = composed.axes[:4]
        # Top row (not last in its column) -> x label suppressed.
        assert top_left.get_xlabel() == ""
        assert top_right.get_xlabel() == ""
        # Bottom row -> x label kept.
        assert bottom_left.get_xlabel() != ""
        # Right column -> y label suppressed; left column kept.
        assert top_right.get_ylabel() == ""
        assert top_left.get_ylabel() != ""

    def test_shared_labels_off_keeps_every_panel_labeled(self, qapp, excel_df):
        widgets = {i: _plotted_graph(i, excel_df, x="Zone", plot_style="bar") for i in range(1, 5)}
        dialog = VMultiPanelDialog(widgets)
        dialog.spin_rows.setValue(2)
        dialog.spin_cols.setValue(2)
        dialog.cb_shared_labels.setChecked(False)
        composed = dialog._compose_figure()
        assert all(ax.get_xlabel() != "" for ax in composed.axes[:4])

    def test_panel_labels_added_when_enabled(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df), 2: _plotted_graph(2, excel_df, x="Zone")}
        dialog = VMultiPanelDialog(widgets)
        dialog.cb_panel_labels.setChecked(True)
        composed = dialog._compose_figure()
        all_texts = [t.get_text() for ax in composed.axes for t in ax.texts]
        assert "a" in all_texts and "b" in all_texts

    def test_panel_labels_omitted_when_disabled(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df), 2: _plotted_graph(2, excel_df, x="Zone")}
        dialog = VMultiPanelDialog(widgets)
        dialog.cb_panel_labels.setChecked(False)
        composed = dialog._compose_figure()
        all_texts = [t.get_text() for ax in composed.axes for t in ax.texts]
        assert "a" not in all_texts

    def test_graph_with_active_broken_axis_composes_without_corrupting_live_panel(self, qapp, excel_df):
        """Regression guard for the trickiest edge case in this feature: a
        source graph with its own active broken axis has TWO live Axes
        (self.ax + self.ax_break_secondary). Composing it into a single
        grid cell must not remove/repurpose the live secondary panel --
        _render_graph_onto() takes a deliberately simplified path
        (_render_series_on(), not the full two-panel plot()) specifically
        to avoid that."""
        vg = _plotted_graph(1, excel_df, plot_style="scatter")
        vg.axis_breaks = {"x": {"start": 514.8, "end": 514.9}, "y": None}
        vg.plot(excel_df)
        assert vg._current_break_mode == "x"
        live_primary, live_secondary = vg.ax, vg.ax_break_secondary

        widgets = {1: vg, 2: _plotted_graph(2, excel_df, x="Zone", plot_style="bar")}
        dialog = VMultiPanelDialog(widgets)
        composed = dialog._compose_figure()  # must not raise

        # The live broken-axis graph's own two panels are completely
        # untouched -- same objects, still both attached to the real figure.
        assert vg.ax is live_primary
        assert vg.ax_break_secondary is live_secondary
        assert vg._current_break_mode == "x"
        assert live_primary in vg.figure.axes
        assert live_secondary in vg.figure.axes
        assert live_primary not in composed.axes
        assert live_secondary not in composed.axes

    def test_export_uses_configured_physical_size(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df)}
        dialog = VMultiPanelDialog(widgets)
        dialog.spin_fig_width.setValue(100.0)
        dialog.spin_fig_height.setValue(80.0)
        composed = dialog._compose_figure()
        from spectroview.view.components.graphs.v_multipanel_dialog import _MM_PER_INCH
        w_in, h_in = composed.get_size_inches()
        assert w_in == pytest.approx(100.0 / _MM_PER_INCH, abs=0.01)
        assert h_in == pytest.approx(80.0 / _MM_PER_INCH, abs=0.01)
        dialog.close()


class TestMultiPanelPreview:
    def test_refresh_preview_renders_valid_pixmap(self, qapp, excel_df):
        widgets = {
            1: _plotted_graph(1, excel_df, plot_style="scatter"),
            2: _plotted_graph(2, excel_df, plot_style="bar", x="Zone"),
        }
        dialog = VMultiPanelDialog(widgets)
        dialog.refresh_preview()
        pix = dialog.preview_canvas._pixmap
        assert pix is not None
        assert not pix.isNull()
        assert pix.width() > 0 and pix.height() > 0
        dialog.close()

    def test_unchecking_all_shows_empty_message(self, qapp, excel_df):
        from PySide6.QtCore import Qt

        widgets = {1: _plotted_graph(1, excel_df)}
        dialog = VMultiPanelDialog(widgets)
        dialog.graph_list.item(0).setCheckState(Qt.Unchecked)
        dialog.refresh_preview()
        assert dialog.preview_canvas._pixmap is None
        assert dialog.preview_canvas._message == "Select at least one graph to preview."
        dialog.close()

    def test_preview_updates_with_size_theme_transparency_and_reorder(self, qapp, excel_df):
        from PySide6.QtGui import QColor
        from spectroview.i18n import set_combo_by_data_or_text

        widgets = {
            1: _plotted_graph(1, excel_df, plot_style="scatter"),
            2: _plotted_graph(2, excel_df, plot_style="bar", x="Zone"),
        }
        dialog = VMultiPanelDialog(widgets)

        # Aspect ratio tracks physical size
        dialog.spin_fig_width.setValue(240.0)
        dialog.spin_fig_height.setValue(100.0)
        dialog.refresh_preview()
        wide_pix = dialog.preview_canvas._pixmap
        assert wide_pix.width() > wide_pix.height() * 1.4

        dialog.spin_fig_width.setValue(100.0)
        dialog.spin_fig_height.setValue(220.0)
        dialog.refresh_preview()
        tall_pix = dialog.preview_canvas._pixmap
        assert tall_pix.height() > tall_pix.width() * 1.4

        # Light vs Dark mode background pixels
        dialog.spin_fig_width.setValue(180.0)
        dialog.spin_fig_height.setValue(150.0)
        set_combo_by_data_or_text(dialog.panel.combo_theme, "light")
        dialog.panel.cb_transparent.setChecked(False)
        dialog.refresh_preview()
        light_img = dialog.preview_canvas._pixmap.toImage()
        light_corner = QColor(light_img.pixelColor(2, 2))
        assert light_corner.lightness() > 200

        set_combo_by_data_or_text(dialog.panel.combo_theme, "dark")
        dialog.refresh_preview()
        dark_img = dialog.preview_canvas._pixmap.toImage()
        dark_corner = QColor(dark_img.pixelColor(2, 2))
        assert dark_corner.lightness() < 80

        # Panel label text color matches theme (light in Dark Mode, dark in Light Mode)
        dark_fig = dialog._compose_figure(dpi_override=72)
        dark_label_texts = [t for ax in dark_fig.axes for t in ax.texts if t.get_text() == "a"]
        assert dark_label_texts
        assert QColor(dark_label_texts[0].get_color()).lightness() > 150

        set_combo_by_data_or_text(dialog.panel.combo_theme, "light")
        light_fig = dialog._compose_figure(dpi_override=72)
        light_label_texts = [t for ax in light_fig.axes for t in ax.texts if t.get_text() == "a"]
        assert light_label_texts
        assert QColor(light_label_texts[0].get_color()).lightness() < 100

        # Transparent background produces transparent corners and sets checkerboard flag
        dialog.panel.cb_transparent.setChecked(True)
        dialog.refresh_preview()
        assert dialog.preview_canvas._transparent is True
        trans_img = dialog.preview_canvas._pixmap.toImage()
        assert trans_img.pixelColor(2, 2).alpha() == 0

        # Reordering triggers a changed preview
        before_bytes = bytes(dialog.preview_canvas._pixmap.toImage().bits())
        dialog.graph_list.setCurrentRow(0)
        dialog._move_selected_down()
        dialog.refresh_preview()
        after_bytes = bytes(dialog.preview_canvas._pixmap.toImage().bits())
        assert before_bytes != after_bytes

        # Panel labels toggle disables combo and updates preview
        dialog.cb_panel_labels.setChecked(False)
        assert dialog.combo_label_style.isEnabled() is False
        dialog.cb_panel_labels.setChecked(True)
        assert dialog.combo_label_style.isEnabled() is True
        dialog.combo_label_style.setCurrentText("A, B, C, ...")
        dialog.refresh_preview()
        assert dialog.preview_canvas._pixmap is not None

        # Shared labels toggle updates preview
        dialog.cb_shared_labels.setChecked(False)
        dialog.refresh_preview()
        assert dialog.preview_canvas._pixmap is not None
        dialog.close()

    def test_overflow_warning_and_metadata_label(self, qapp, excel_df):
        widgets = {i: _plotted_graph(i, excel_df, x="Zone") for i in range(1, 5)}
        dialog = VMultiPanelDialog(widgets)
        dialog.spin_fig_width.setValue(200.0)
        dialog.spin_fig_height.setValue(120.0)
        dialog.panel.spin_dpi.setValue(600)
        dialog.panel.combo_format.setCurrentText("PDF")
        dialog._update_preview_meta()
        assert "200 × 120 mm" in dialog.lbl_preview_meta.text()
        assert "600 DPI" in dialog.lbl_preview_meta.text()
        assert "PDF" in dialog.lbl_preview_meta.text()
        assert dialog.lbl_preview_warning.isHidden() is True

        # Shrink grid to 1x2 -> 2 of 4 graphs hidden
        dialog.spin_rows.setValue(1)
        dialog.spin_cols.setValue(2)
        dialog._update_preview_meta()
        assert dialog.lbl_preview_warning.isHidden() is False
        assert "2" in dialog.lbl_preview_warning.text()
        assert "4" in dialog.lbl_preview_warning.text()

        # Expand grid back -> warning hides
        dialog.spin_rows.setValue(2)
        dialog.spin_cols.setValue(2)
        dialog._update_preview_meta()
        assert dialog.lbl_preview_warning.isHidden() is True
        dialog.close()

    def test_secondary_axis_preserved_on_composed_and_source(self, qapp, excel_df):
        vg = _plotted_graph(1, excel_df, plot_style="line")
        vg.y2 = "fwhm_Si"
        vg.plot(excel_df)
        assert vg.ax2 is not None
        orig_ax = vg.ax
        orig_ax2 = vg.ax2
        orig_fig = vg.figure

        dialog = VMultiPanelDialog({1: vg})
        composed = dialog._compose_figure(dpi_override=72)
        # Primary + twinx secondary axes both present on composed figure
        assert len(composed.axes) == 2
        assert vg.ax is orig_ax
        assert vg.ax2 is orig_ax2
        assert vg.figure is orig_fig
        assert orig_ax2 in orig_fig.axes
        assert orig_ax2 not in composed.axes
        dialog.close()

    def test_close_and_reject_stop_preview_timer(self, qapp, excel_df):
        widgets = {1: _plotted_graph(1, excel_df)}
        dialog = VMultiPanelDialog(widgets)
        dialog._schedule_preview(delay_ms=500)
        assert dialog._preview_timer.isActive() is True
        dialog.close()
        assert dialog._preview_timer.isActive() is False

        dialog2 = VMultiPanelDialog(widgets)
        dialog2._schedule_preview(delay_ms=500)
        assert dialog2._preview_timer.isActive() is True
        dialog2.reject()
        assert dialog2._preview_timer.isActive() is False

    def test_preview_canvas_paint_event_succeeds(self, qapp, excel_df):
        widgets = {
            1: _plotted_graph(1, excel_df, plot_style="scatter"),
            2: _plotted_graph(2, excel_df, plot_style="bar", x="Zone"),
        }
        dialog = VMultiPanelDialog(widgets)
        dialog.refresh_preview()
        # Exercise paintEvent for pixmap, transparent checkerboard, and empty message states
        rendered = dialog.preview_canvas.grab()
        assert not rendered.isNull()

        dialog.panel.cb_transparent.setChecked(True)
        dialog.refresh_preview()
        rendered_trans = dialog.preview_canvas.grab()
        assert not rendered_trans.isNull()

        dialog.preview_canvas.set_message("Select at least one graph to preview.")
        rendered_empty = dialog.preview_canvas.grab()
        assert not rendered_empty.isNull()
        dialog.close()
