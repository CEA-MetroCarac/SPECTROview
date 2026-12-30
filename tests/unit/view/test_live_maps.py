"""Unit tests for VLiveMaps and LiveMapSubpanel."""

import numpy as np
import pytest
from matplotlib.colors import LogNorm

from spectroview.model.spectra.spectral_parameters import (
    PARAM_INTEGRATED_INTENSITY,
    PARAM_PEAK_POSITION,
    PARAM_RB_RATIO,
    SELECTOR_RED,
    SELECTOR_BLUE,
    SELECTOR_GREEN,
)
from spectroview.view.components.rgb_live_maps import (
    LiveMapsLegendEditorDialog,
    LiveMapSubpanel,
    VLiveMaps,
)


def test_live_map_subpanel_creation(qapp):
    panel = LiveMapSubpanel(SELECTOR_RED)
    assert panel.color_id == SELECTOR_RED
    assert panel.cbb_param.currentText() == PARAM_INTEGRATED_INTENSITY

    # Signal on parameter change
    emitted = []
    panel.parameter_changed.connect(lambda cid, p: emitted.append((cid, p)))
    panel.set_selected_parameter(PARAM_PEAK_POSITION)
    assert len(emitted) == 1
    assert emitted[0] == (SELECTOR_RED, PARAM_PEAK_POSITION)

    # Range label update
    panel.set_range_text(100.5, 250.8)
    assert "[100.5, 250.8]" in panel.lbl_range.text()


def test_live_map_subpanel_render(qapp):
    panel = LiveMapSubpanel(SELECTOR_BLUE)
    grid = np.arange(12, dtype=float).reshape(3, 4)
    extent = [0.0, 4.0, 0.0, 3.0]

    panel.update_map(grid, extent, 0.0, 11.0, status_msg="OK", theme="Light Mode")
    assert panel.img is not None
    assert panel.cbar is not None
    orig_img = panel.img
    orig_cbar = panel.cbar

    # In-place update with new grid preserves existing image and colorbar (no redraw bounce)
    grid2 = np.arange(12, dtype=float).reshape(3, 4) * 2.0
    panel.update_map(grid2, extent, 0.0, 22.0, status_msg="OK", theme="Light Mode")
    assert panel.img is orig_img
    assert panel.cbar is orig_cbar

    # Render None / empty grid gracefully
    panel.update_map(None, extent, 0.0, 1.0, status_msg="No data", theme="Dark Mode")
    assert panel.cbar is None


def test_v_live_maps_visibility_toggling(qapp):
    live_maps = VLiveMaps()
    live_maps.show()

    # Initially placeholder visible, maps container hidden
    assert live_maps.lbl_placeholder.isVisible() is True
    assert live_maps.maps_container.isVisible() is False
    assert live_maps.panels[SELECTOR_RED].isVisible() is False

    # Activate Red
    live_maps.set_selector_active(SELECTOR_RED, True)
    assert live_maps.lbl_placeholder.isVisible() is False
    assert live_maps.maps_container.isVisible() is True
    assert live_maps.panels[SELECTOR_RED].isVisible() is True
    assert live_maps.panels[SELECTOR_BLUE].isVisible() is False
    assert live_maps.panels[SELECTOR_GREEN].isVisible() is False

    # Activate Blue
    live_maps.set_selector_active(SELECTOR_BLUE, True)
    assert live_maps.panels[SELECTOR_RED].isVisible() is True
    assert live_maps.panels[SELECTOR_BLUE].isVisible() is True
    assert live_maps.panels[SELECTOR_GREEN].isVisible() is False

    # Deactivate both
    live_maps.set_selector_active(SELECTOR_RED, False)
    live_maps.set_selector_active(SELECTOR_BLUE, False)
    assert live_maps.lbl_placeholder.isVisible() is True
    assert live_maps.maps_container.isVisible() is False


def test_v_live_maps_update_data_and_theme(qapp):
    live_maps = VLiveMaps()
    live_maps.set_selector_active(SELECTOR_GREEN, True)

    grid = np.ones((5, 5))
    live_maps.update_map_data(SELECTOR_GREEN, grid, [0, 5, 0, 5], 0.0, 1.0, "OK")
    assert live_maps.panels[SELECTOR_GREEN].img is not None

    # Apply dark theme
    live_maps.apply_theme("dark")
    assert live_maps._current_theme == "Dark Mode"
    assert live_maps.get_view_options()["plot_theme"] == "Dark Mode"
    # Global UI theme updates Qt icons only without overriding plot_theme
    live_maps.apply_global_theme("light")
    assert live_maps.get_view_options()["plot_theme"] == "Dark Mode"


def test_live_map_subpanel_spectra_series_render(qapp):
    """Test LiveMapSubpanel and VLiveMaps in 'spectra' mode (1D parameter variation graph)."""
    live_maps = VLiveMaps(mode="spectra")
    live_maps.show()
    red_panel = live_maps.panels[SELECTOR_RED]

    # In spectra mode, 2D colormap selector is hidden
    assert red_panel.cbb_palette.isHidden() is True

    live_maps.set_selector_active(SELECTOR_RED, True)
    vals = np.array([10.0, 20.0, 15.0, 30.0])
    labels = ["S1", "S2", "S3", "S4"]

    live_maps.update_series_data(SELECTOR_RED, vals, labels, "OK")
    assert red_panel.line is not None
    orig_line = red_panel.line
    assert np.allclose(red_panel.line.get_ydata(), vals)

    # Fast in-place update when dragging bracket (same spectrum count) preserves line artist
    vals2 = np.array([12.0, 24.0, 18.0, 36.0])
    live_maps.update_series_data(SELECTOR_RED, vals2, labels, "OK")
    assert red_panel.line is orig_line
    assert np.allclose(red_panel.line.get_ydata(), vals2)

    # Empty / NaN series renders status message gracefully and clears line artist
    live_maps.update_series_data(SELECTOR_RED, np.array([]), [], "No spectra selected")
    assert red_panel.line is None


# ── 1D profile maps & R/B ratio ──────────────────────────────────────────────


def test_live_map_profile_render_in_map_mode(qapp):
    """1D profile maps render a line plot vs. position and hide the colormap selector."""
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]
    assert panel.cbb_palette.isHidden() is False

    pos = np.array([0.0, 0.5, 1.0, 1.5])
    vals = np.array([1.0, 3.0, 2.0, 5.0])
    live_maps.update_profile_data(SELECTOR_RED, pos, vals, "X", "OK")
    assert panel.line is not None
    assert panel.img is None and panel.cbar is None
    np.testing.assert_allclose(panel.line.get_xdata(), pos)
    np.testing.assert_allclose(panel.line.get_ydata(), vals)
    assert panel.ax.get_xlabel() == "X (mm)"
    assert panel.cbb_palette.isHidden() is True
    xmin, xmax = panel.ax.get_xlim()
    assert xmin < 0.0 and xmax > 1.5

    # Fast in-place update while dragging keeps the same artist
    orig_line = panel.line
    live_maps.update_profile_data(SELECTOR_RED, pos, vals * 2, "X", "OK")
    assert panel.line is orig_line
    np.testing.assert_allclose(panel.line.get_ydata(), vals * 2)

    # Same length, different profile axis (map switch) still updates x data/label
    live_maps.update_profile_data(SELECTOR_RED, pos * 10, vals, "Y", "OK")
    np.testing.assert_allclose(panel.line.get_xdata(), pos * 10)
    assert panel.ax.get_xlabel() == "Y (mm)"


def test_live_map_switch_heatmap_profile_heatmap(qapp):
    live_maps = VLiveMaps(mode="map")
    live_maps.resize(900, 280)
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_BLUE, True)
    panel = live_maps.panels[SELECTOR_BLUE]

    live_maps.update_map_data(SELECTOR_BLUE, np.ones((3, 3)), [-20, 20, -20, 20], 0.0, 1.0, "OK")
    panel.canvas.draw()
    assert panel.img is not None and panel.line is None
    assert panel.ax.get_aspect() in ("equal", 1.0)

    # Switching from 2D heatmap (aspect="equal") to 1D profile with large Y vs X
    # span must reset aspect to "auto" so the axes does not collapse into a line.
    x_pos = np.linspace(-20.0, 20.0, 41)
    y_vals = np.linspace(5000.0, 40000.0, 41)
    live_maps.update_profile_data(SELECTOR_BLUE, x_pos, y_vals, "X", "OK")
    panel.canvas.draw()
    assert panel.line is not None and panel.img is None and panel.cbar is None
    assert panel.cbb_palette.isHidden() is True
    assert panel.ax.get_aspect() == "auto"
    pos_bbox = panel.ax.get_position()
    assert pos_bbox.width > 0.5 and pos_bbox.height > 0.5

    live_maps.update_map_data(SELECTOR_BLUE, np.ones((3, 3)) * 2, [-20, 20, -20, 20], 0.0, 2.0, "OK")
    panel.canvas.draw()
    assert panel.img is not None and panel.cbar is not None and panel.line is None
    assert panel.cbb_palette.isHidden() is False
    assert panel.ax.get_aspect() in ("equal", 1.0)


def test_live_map_profile_empty_and_nan_values(qapp):
    live_maps = VLiveMaps(mode="map")
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    live_maps.update_profile_data(SELECTOR_RED, np.array([]), np.array([]), "X", "Unable")
    assert panel.line is None

    # NaN (masked) points are drawn as gaps without breaking axis limits
    live_maps.update_profile_data(
        SELECTOR_RED, np.arange(4.0), np.array([1.0, np.nan, 2.0, 3.0]), "X", "OK"
    )
    assert panel.line is not None
    ymin, ymax = panel.ax.get_ylim()
    assert np.isfinite(ymin) and np.isfinite(ymax)


def test_live_map_theme_reapply_keeps_profile_plot(qapp):
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]
    pos = np.array([2.0, 4.0, 6.0])
    live_maps.update_profile_data(SELECTOR_RED, pos, np.array([1.0, 2.0, 3.0]), "Distance", "OK")

    live_maps.apply_theme("dark")
    assert panel.line is not None and panel.img is None
    np.testing.assert_allclose(panel.line.get_xdata(), pos)
    assert panel.ax.get_xlabel() == "Distance (mm)"


def test_green_panel_offers_rb_ratio_option(qapp):
    green = LiveMapSubpanel(SELECTOR_GREEN)
    red = LiveMapSubpanel(SELECTOR_RED)
    assert green.cbb_param.findText(PARAM_RB_RATIO) >= 0
    assert red.cbb_param.findText(PARAM_RB_RATIO) < 0
    # Default remains the standard Green intensity
    assert green.cbb_param.currentText() == PARAM_INTEGRATED_INTENSITY

    emitted = []
    green.parameter_changed.connect(lambda cid, p: emitted.append((cid, p)))
    green.set_range_text(800.0, 900.0)
    green.set_selected_parameter(PARAM_RB_RATIO)
    assert emitted[-1] == (SELECTOR_GREEN, PARAM_RB_RATIO)
    assert green.is_ratio_display()
    assert "Red" in green.lbl_range.text() and "Blue" in green.lbl_range.text()

    # Range updates while in ratio mode keep the ratio label; switching back restores range
    green.set_range_text(810.0, 910.0)
    assert "Red" in green.lbl_range.text()
    green.set_selected_parameter(PARAM_INTEGRATED_INTENSITY)
    assert "[810.0, 910.0]" in green.lbl_range.text()


def test_v_live_maps_multi_profile_legend_theme_and_fast_path(qapp):
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    # Switching from 2D heatmap -> multi-1D must reset aspect="auto" and show legend header
    live_maps.update_map_data(SELECTOR_RED, np.ones((4, 4)), [-10, 10, -10, 10], 0.0, 1.0, "OK")
    entries = [
        {"name": "p1", "positions": np.array([0.0, 1.0, 2.0]), "values": np.array([10.0, 20.0, 30.0]), "is_primary": True, "axis_label": "X", "out_of_range": False, "msg": "OK"},
        {"name": "p2", "positions": np.array([0.0, 1.0, 2.0]), "values": np.array([5.0, np.nan, 15.0]), "is_primary": False, "axis_label": "X", "out_of_range": False, "msg": "OK"},
        {"name": "p3_disjoint", "positions": np.array([0.0, 1.0]), "values": np.array([np.nan, np.nan]), "is_primary": False, "axis_label": "X", "out_of_range": True, "msg": "Out of range"},
    ]
    live_maps.update_multi_profile_data(SELECTOR_RED, entries, shared_x_label="X", status_msg="Excluded 2D map(s): m2d")
    panel.canvas.draw()

    assert panel.img is None
    assert panel.ax.get_aspect() == "auto"
    assert len(panel.lines) == 3
    expected_lw = live_maps.get_view_options()["line_width"]
    assert panel.lines[0].get_linewidth() == pytest.approx(expected_lw)
    assert panel.lines[1].get_linewidth() == pytest.approx(expected_lw)
    live_maps.spb_linewidth.setValue(2.6)
    assert panel.lines[0].get_linewidth() == pytest.approx(2.6)
    assert panel.lines[1].get_linewidth() == pytest.approx(2.6)
    live_maps.spb_linewidth.setValue(expected_lw)
    ymin, ymax = panel.ax.get_ylim()
    assert np.isfinite(ymin) and np.isfinite(ymax)
    assert live_maps.header_bar.isVisible() is True
    assert not hasattr(live_maps, "legend_scroll")
    assert "Excluded 2D" in live_maps.lbl_context_status.text()

    # Fast path reuses Line2D objects in-place on value change
    first_line = panel.lines[0]
    entries_moved = [dict(e) for e in entries]
    entries_moved[0]["values"] = np.array([12.0, 24.0, 36.0])
    live_maps.update_multi_profile_data(SELECTOR_RED, entries_moved, shared_x_label="X", status_msg="Excluded 2D map(s): m2d")
    assert panel.lines[0] is first_line

    # Theme switch preserves multi-profile curves
    live_maps.apply_theme("dark")
    assert len(panel.lines) == 3

    # Clear resets all artists & header
    live_maps.clear_all()
    assert panel.lines == []
    assert live_maps.header_bar.isVisible() is False


def test_v_live_maps_2d_switcher_emits_active_map_requested(qapp):
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)

    requested = []
    live_maps.active_2d_map_requested.connect(requested.append)

    live_maps.update_2d_candidates(["m1", "m2", "m3"], "m1", "Excluded 1D profile(s): p1")
    assert live_maps.switcher_container.isVisible() is True
    assert live_maps.btn_prev_2d.isEnabled() is False
    assert live_maps.btn_next_2d.isEnabled() is True

    live_maps.btn_next_2d.click()
    assert requested[-1] == "m2"
    assert live_maps.btn_prev_2d.isEnabled() is True
    live_maps.btn_next_2d.click()
    assert requested[-1] == "m3"
    assert live_maps.btn_next_2d.isEnabled() is False

    # Shrinking to 1 candidate without exclusion hides header
    live_maps.update_2d_candidates(["m1"], "m1", "")
    assert live_maps.switcher_container.isVisible() is False
    assert live_maps.header_bar.isVisible() is False


def test_v_live_maps_view_options_plot_styles_and_scales(qapp):
    """Plot styles (line/dot/line+dots), line width, dot size, and Linear/Log X & Y scaling."""
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    assert live_maps.top_bar.isVisible() is False

    live_maps.set_selector_active(SELECTOR_RED, True)
    assert live_maps.top_bar.isVisible() is True
    assert live_maps.btn_legend.isVisible() is True
    assert live_maps.btn_options.isVisible() is True
    assert live_maps.header_bar.isVisible() is False  # context bar stays hidden for single profile

    pos = np.array([1.0, 2.0, 4.0, 8.0])
    vals = np.array([10.0, 100.0, 500.0, 1000.0])
    live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")

    panel = live_maps.panels[SELECTOR_RED]
    # Defaults: Light Mode, Line style, linewidth=1.5, dotsize=1.5, grid=False
    init_opts = live_maps.get_view_options()
    assert init_opts["plot_theme"] == "Light Mode"
    assert init_opts["plot_style"] == "line"
    assert init_opts["line_width"] == pytest.approx(1.5)
    assert init_opts["dot_size"] == pytest.approx(1.5)
    assert init_opts["show_grid"] is False
    assert panel.line.get_linestyle() == "-"
    assert panel.line.get_marker() in ("", "None")
    assert panel.line.get_linewidth() == pytest.approx(1.5)

    # Switch to Line + Dots and verify marker uses default dot size
    live_maps.cbb_plot_style.setCurrentText("Line + Dots")
    assert panel.line.get_linestyle() == "-"
    assert panel.line.get_marker() == "o"
    assert panel.line.get_markersize() == pytest.approx(1.5)

    # Switch back to Line only with thicker width
    live_maps.cbb_plot_style.setCurrentText("Line")
    live_maps.spb_linewidth.setValue(3.2)
    assert panel.line.get_linestyle() == "-"
    assert panel.line.get_marker() in ("", "None")
    assert panel.line.get_linewidth() == pytest.approx(3.2)

    # Switch to Dot only with larger dot size
    live_maps.cbb_plot_style.setCurrentText("Dot")
    live_maps.spb_dotsize.setValue(8.0)
    assert panel.line.get_linestyle() in ("None", "none")
    assert panel.line.get_marker() == "o"
    assert panel.line.get_markersize() == pytest.approx(8.0)

    # Switch X and Y scales to Log on strictly positive data
    live_maps.cbb_xscale.setCurrentText("Log")
    live_maps.cbb_yscale.setCurrentText("Log")
    assert panel.ax.get_xscale() == "log"
    assert panel.ax.get_yscale() == "log"

    # Non-positive values gracefully fall back to linear instead of raising
    live_maps.update_profile_data(
        SELECTOR_RED, np.array([-2.0, -1.0, 0.0]), np.array([-5.0, 0.0, -1.0]), axis_label="X", status_msg="OK"
    )
    assert panel.ax.get_xscale() == "linear"
    assert panel.ax.get_yscale() == "linear"

    # Reset restores defaults cleanly
    live_maps.reset_view_options()
    opts = live_maps.get_view_options()
    assert opts["plot_theme"] == "Light Mode"
    assert opts["xscale"] == "linear"
    assert opts["yscale"] == "linear"
    assert opts["plot_style"] == "line"
    assert opts["line_width"] == pytest.approx(1.5)
    assert opts["dot_size"] == pytest.approx(1.5)
    assert opts["show_grid"] is False


def test_v_live_maps_2d_view_options_zscale_smoothing_colorbar_and_grid(qapp):
    """2D heatmaps support LogNorm Z-scale, bilinear smoothing, colorbar toggle, and grid."""
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)

    grid = np.array([[1.0, 10.0], [100.0, 1000.0]])
    live_maps.update_map_data(SELECTOR_RED, grid, [1.0, 3.0, 1.0, 3.0], 1.0, 1000.0, "OK")
    panel = live_maps.panels[SELECTOR_RED]
    assert panel.img is not None
    assert panel.cbar is not None
    assert panel.img.get_interpolation() == "none"

    live_maps.cbb_zscale.setCurrentText("Log")
    assert isinstance(panel.img.norm, LogNorm)

    live_maps.act_smoothing.setChecked(True)
    assert panel.img.get_interpolation() == "bilinear"

    live_maps.act_show_colorbar.setChecked(False)
    assert panel.cbar is None

    live_maps.act_show_colorbar.setChecked(True)
    assert panel.cbar is not None

    # Non-positive 2D grid safely avoids invalid LogNorm
    neg_grid = np.array([[-5.0, -1.0], [0.0, -2.0]])
    live_maps.update_map_data(SELECTOR_RED, neg_grid, [0.0, 2.0, 0.0, 2.0], -5.0, 0.0, "OK")
    assert not isinstance(panel.img.norm, LogNorm)


def test_v_live_maps_share_y_and_legend_customization(qapp, monkeypatch):
    """Share Y-axis synchronizes 1D limits and legend editor updates canvas labels, colors, and header chips."""
    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    live_maps.set_selector_active(SELECTOR_BLUE, True)

    entries_r = [
        {"name": "p1", "positions": np.array([0.0, 1.0]), "values": np.array([10.0, 20.0]), "is_primary": True, "axis_label": "X", "out_of_range": False, "msg": "OK"},
        {"name": "p2", "positions": np.array([0.0, 1.0]), "values": np.array([15.0, 30.0]), "is_primary": False, "axis_label": "X", "out_of_range": False, "msg": "OK"},
    ]
    entries_b = [
        {"name": "p1", "positions": np.array([0.0, 1.0]), "values": np.array([100.0, 500.0]), "is_primary": True, "axis_label": "X", "out_of_range": False, "msg": "OK"},
        {"name": "p2", "positions": np.array([0.0, 1.0]), "values": np.array([200.0, 1000.0]), "is_primary": False, "axis_label": "X", "out_of_range": False, "msg": "OK"},
    ]
    live_maps.update_multi_profile_data(SELECTOR_RED, entries_r, shared_x_label="X", status_msg="OK")
    live_maps.update_multi_profile_data(SELECTOR_BLUE, entries_b, shared_x_label="X", status_msg="OK")

    panel_r = live_maps.panels[SELECTOR_RED]
    panel_b = live_maps.panels[SELECTOR_BLUE]
    orig_ylim_r = panel_r.ax.get_ylim()
    assert orig_ylim_r != panel_b.ax.get_ylim()

    live_maps.act_share_y.setChecked(True)
    assert panel_r.ax.get_ylim() == panel_b.ax.get_ylim()

    live_maps.act_share_y.setChecked(False)
    assert panel_r.ax.get_ylim() == pytest.approx(orig_ylim_r)

    # Toggle legend on & verify button + action sync + box creation
    live_maps.btn_legend.click()
    assert live_maps.act_show_legend.isChecked() is True
    assert panel_r._legend is not None

    # Location, columns, font size
    live_maps.cbb_legend_loc.setCurrentText("outside right")
    live_maps.spb_legend_ncol.setValue(2)
    live_maps.spb_legend_fontsize.setValue(11)
    assert panel_r._legend is not None
    assert round(panel_r._legend.get_texts()[0].get_fontsize()) == 11

    # Mock dialog edit via LiveMapsLegendEditorDialog
    def _fake_exec(self):
        self.cbb_loc.setCurrentText("upper left")
        self._row_widgets[0][4].setText("Sample Alpha")
        self._row_widgets[0][3].setCurrentIndex(1)
        return 1

    monkeypatch.setattr(LiveMapsLegendEditorDialog, "exec", _fake_exec)
    live_maps.open_legend_editor()

    texts = [t.get_text() for t in panel_r._legend.get_texts()]
    assert "Sample Alpha" in texts
    assert live_maps.get_view_options()["custom_colors"].get("p1") is not None

    # Double-clicking inside rendered legend box emits legend_edit_requested
    edited = []
    panel_r.legend_edit_requested.connect(lambda: edited.append(True))
    panel_r.canvas.draw()
    bbox = panel_r._legend.get_window_extent(renderer=panel_r.canvas.get_renderer())
    cx = 0.5 * (bbox.x0 + bbox.x1)
    cy = 0.5 * (bbox.y0 + bbox.y1)
    fake_event = type("Evt", (), {"dblclick": True, "x": cx, "y": cy})()
    panel_r._on_canvas_button_press(fake_event)
    assert edited == [True]

    # Toggle legend off hides canvas legend box cleanly
    live_maps.btn_legend.click()
    assert panel_r._legend is None


def test_v_live_maps_dark_theme_legend_contrast_and_text_size(qapp):
    """Dark mode paints non-white canvas + readable legend text; text_fontsize scales 1D and 2D fonts."""
    from matplotlib import colors as mcolors

    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    # Crisp 96 DPI baseline & default 10 pt text size
    assert panel.figure.get_dpi() == 96
    assert live_maps.spb_text_fontsize.value() == 10

    entries = [
        {"name": "p1", "positions": np.array([0.0, 1.0, 2.0]), "values": np.array([10.0, 20.0, 30.0]), "is_primary": True, "axis_label": "X", "out_of_range": False, "msg": "OK"},
        {"name": "p2", "positions": np.array([0.0, 1.0, 2.0]), "values": np.array([15.0, 25.0, 35.0]), "is_primary": False, "axis_label": "X", "out_of_range": False, "msg": "OK"},
    ]
    live_maps.update_multi_profile_data(SELECTOR_RED, entries, shared_x_label="X", status_msg="OK")
    live_maps.btn_legend.click()
    assert panel._legend is not None

    # Switch to Modern Dark: figure/axes must NOT remain white, and legend text must be white on dark frame
    live_maps.apply_theme("dark")
    panel.canvas.draw()
    fig_rgb = mcolors.to_rgb(panel.figure.get_facecolor())
    ax_rgb = mcolors.to_rgb(panel.ax.get_facecolor())
    assert max(fig_rgb) < 0.3
    assert max(ax_rgb) < 0.3
    assert panel._legend is not None
    assert mcolors.to_rgb(panel._legend.get_texts()[0].get_color()) == pytest.approx((1.0, 1.0, 1.0))
    frame_rgb = mcolors.to_rgb(panel._legend.get_frame().get_facecolor())
    assert max(frame_rgb) < 0.35

    # Fast-path legend toggle off -> on in dark mode must preserve high-contrast colors
    live_maps.btn_legend.click()
    assert panel._legend is None
    live_maps.btn_legend.click()
    assert panel._legend is not None
    assert mcolors.to_rgb(panel._legend.get_texts()[0].get_color()) == pytest.approx((1.0, 1.0, 1.0))

    # Fast-path value update in dark mode must keep dark background and white legend text
    entries2 = [dict(e) for e in entries]
    entries2[0]["values"] = np.array([11.0, 22.0, 33.0])
    live_maps.update_multi_profile_data(SELECTOR_RED, entries2, shared_x_label="X", status_msg="OK")
    assert max(mcolors.to_rgb(panel.ax.get_facecolor())) < 0.3
    assert mcolors.to_rgb(panel._legend.get_texts()[0].get_color()) == pytest.approx((1.0, 1.0, 1.0))

    # Light theme sets dark legend text on light frame
    live_maps.apply_theme("light")
    assert mcolors.to_rgb(panel._legend.get_texts()[0].get_color()) == pytest.approx(mcolors.to_rgb("#111111"))
    assert min(mcolors.to_rgb(panel._legend.get_frame().get_facecolor())) > 0.9

    # Adjusting Text size scales 1D labels, title, and tick labels
    live_maps.spb_text_fontsize.setValue(15)
    assert panel.ax.title.get_fontsize() == pytest.approx(15.0)
    assert panel.ax.xaxis.label.get_fontsize() == pytest.approx(15.0)
    assert panel.ax.yaxis.label.get_fontsize() == pytest.approx(15.0)
    assert panel.ax.get_xticklabels()[0].get_fontsize() == pytest.approx(14.0)

    # Adjusting Text size also scales 2D heatmap title/labels and colorbar ticks
    grid = np.arange(9, dtype=float).reshape(3, 3)
    live_maps.update_map_data(SELECTOR_RED, grid, [0.0, 2.0, 0.0, 2.0], 0.0, 8.0, "OK")
    assert panel.ax.title.get_fontsize() == pytest.approx(15.0)
    assert panel.ax.xaxis.label.get_fontsize() == pytest.approx(15.0)
    assert panel.cbar is not None
    assert panel.cbar.ax.get_yticklabels()[0].get_fontsize() == pytest.approx(14.0)

    # Reset restores 10 pt default
    live_maps.reset_view_options()
    assert live_maps.spb_text_fontsize.value() == 10
    assert panel.ax.title.get_fontsize() == pytest.approx(10.0)


def test_v_live_maps_plot_theme_option_and_grid_warning_free(qapp):
    """Plot theme combo switches canvas independently of apply_global_theme; grid toggles cleanly without warnings."""
    import warnings
    from matplotlib import colors as mcolors

    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    # Global UI theme updates Qt icons only, leaving Plot theme Light Mode by default
    live_maps.apply_global_theme("dark")
    assert live_maps.get_view_options()["plot_theme"] == "Light Mode"
    assert min(mcolors.to_rgb(panel.ax.get_facecolor())) > 0.9

    pos = np.array([0.0, 1.0, 2.0])
    vals = np.array([10.0, 20.0, 30.0])
    live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")

    emitted = []
    live_maps.view_options_changed.connect(emitted.append)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        live_maps.cbb_plot_theme.setCurrentText("Dark Mode")
        assert live_maps.get_view_options()["plot_theme"] == "Dark Mode"
        assert max(mcolors.to_rgb(panel.ax.get_facecolor())) < 0.3
        assert emitted and emitted[-1]["plot_theme"] == "Dark Mode"

        live_maps.act_show_grid.setChecked(True)
        panel.canvas.draw()
        assert any(gl.get_visible() for gl in panel.ax.get_xgridlines())

        live_maps.act_show_grid.setChecked(False)
        panel.canvas.draw()
        assert not any(gl.get_visible() for gl in panel.ax.get_xgridlines())

    grid_warnings = [str(w.message) for w in caught if "grid" in str(w.message).lower()]
    layout_warnings = [str(w.message) for w in caught if "constrained_layout" in str(w.message).lower()]
    assert grid_warnings == []
    assert layout_warnings == []

    # Expanding to normal height engages compressed layout safely then freezes once settled
    live_maps.resize(900, 450)
    qapp.processEvents()
    assert panel._has_layout_headroom() is True
    panel._request_relayout()
    engine = panel.figure.get_layout_engine()
    assert type(engine).__name__ in ("ConstrainedLayoutEngine", "CompressedLayoutEngine")
    assert getattr(engine, "_compress", True) is True
    panel.canvas.draw()
    assert panel._relayout_needed is False
    assert type(panel.figure.get_layout_engine()).__name__ == "PlaceHolderLayoutEngine"


def test_v_live_maps_subpanel_rescale_pan_zoom_tools(qapp):
    """Each LiveMapSubpanel provides Rescale, Pan, and Zoom actions without breaking legend double-click."""
    from spectroview.view.components.common.customized_widgets import NoDoubleClickZoomToolbar

    live_maps = VLiveMaps(mode="map")
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    assert isinstance(panel.toolbar, NoDoubleClickZoomToolbar)
    assert panel.btn_home is panel.btn_rescale

    # Mutually exclusive Pan <-> Zoom toggling synced with toolbar mode
    panel.btn_pan.click()
    assert panel.btn_pan.isChecked() is True
    assert panel.btn_zoom.isChecked() is False
    assert panel.toolbar.mode == "pan/zoom"

    panel.btn_zoom.click()
    assert panel.btn_zoom.isChecked() is True
    assert panel.btn_pan.isChecked() is False
    assert panel.toolbar.mode == "zoom rect"

    # Double-click while zoom is active must be ignored cleanly by NoDoubleClickZoomToolbar
    dbl_evt = type(
        "DblEvt",
        (),
        {"dblclick": True, "button": 1, "x": 10.0, "y": 10.0, "inaxes": panel.ax, "key": None, "step": 0},
    )()
    panel.toolbar.press_zoom(dbl_evt)  # Should return early without crash or view push

    panel.btn_zoom.click()
    assert panel.btn_zoom.isChecked() is False
    assert panel.toolbar.mode == ""

    # 1D Rescale restores full domain bounds after zoom
    live_maps.update_profile_data(
        SELECTOR_RED, np.array([0.0, 5.0, 10.0]), np.array([10.0, 30.0, 50.0]), axis_label="X", status_msg="OK"
    )
    nat_xlim = panel.ax.get_xlim()
    nat_ylim = panel.ax.get_ylim()
    panel.ax.set_xlim(2.0, 4.0)
    panel.ax.set_ylim(15.0, 25.0)
    panel.btn_home.click()
    assert panel.ax.get_xlim() == pytest.approx(nat_xlim)
    assert panel.ax.get_ylim() == pytest.approx(nat_ylim)

    # 2D Rescale restores full map extent after zoom
    grid = np.arange(16, dtype=float).reshape(4, 4)
    live_maps.update_map_data(SELECTOR_RED, grid, [0.0, 10.0, 0.0, 10.0], 0.0, 15.0, "OK")
    panel.ax.set_xlim(2.0, 6.0)
    panel.ax.set_ylim(3.0, 7.0)
    panel.btn_home.click()
    assert panel.ax.get_xlim() == pytest.approx((0.0, 10.0))
    assert panel.ax.get_ylim() == pytest.approx((0.0, 10.0))


def test_v_live_maps_copied_figure_size_theme_and_two_column_menu(qapp):
    """Clipboard copy uses fixed size & theme regardless of window size; options menu uses 2 columns."""
    import warnings
    from PySide6.QtWidgets import QApplication, QFrame
    from matplotlib import colors as mcolors

    live_maps = VLiveMaps(mode="map")
    live_maps.resize(460, 320)
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    # Menu uses a 2-column widget container separated by a vertical divider
    menu = live_maps.options_menu
    assert len(menu.actions()) == 1
    container = menu.actions()[0].defaultWidget()
    v_lines = [
        f for f in container.findChildren(QFrame)
        if f.frameShape() == QFrame.VLine
    ]
    assert len(v_lines) == 1
    assert container.sizeHint().height() < 360

    # Sync check between top toolbar toggle, checkbox, and QAction
    live_maps.btn_legend.click()
    assert live_maps.chk_show_legend.isChecked() is True
    assert live_maps.act_show_legend.isChecked() is True
    live_maps.chk_show_grid.click()
    assert live_maps.act_show_grid.isChecked() is True
    live_maps.chk_show_grid.click()
    assert live_maps.act_show_grid.isChecked() is False
    live_maps.btn_legend.click()

    pos = np.array([0.0, 2.0, 5.0, 10.0])
    vals = np.array([10.0, 25.0, 40.0, 15.0])
    live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")
    qapp.processEvents()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Copy at small window dimensions with default 5.5 x 4.0 in
        panel._copy_to_clipboard()
        pm_small = QApplication.clipboard().pixmap()
        assert not pm_small.isNull()

        # Dramatically resize SPECTROview window -> copied figure dimensions stay invariant
        live_maps.resize(1320, 680)
        qapp.processEvents()
        panel._copy_to_clipboard()
        pm_large = QApplication.clipboard().pixmap()
        assert abs(pm_large.width() - pm_small.width()) <= 15
        assert abs(pm_large.height() - pm_small.height()) <= 15

        # Custom aspect ratio (e.g. 7.0 x 3.5) and Copied figure theme Dark Mode while preview stays Light Mode
        live_maps.width_entry.setText("7.0")
        live_maps.height_entry.setText("3.5")
        live_maps._commit_copy_size_entries()
        live_maps.cbb_copy_theme.setCurrentText("Dark Mode")

        panel._copy_to_clipboard()
        pm_wide = QApplication.clipboard().pixmap()
        assert pm_wide.width() > pm_wide.height() * 1.5
        # Screen figure theme remains Light Mode after dark copy completes
        assert min(mcolors.to_rgb(panel.ax.get_facecolor())) > 0.9
        # Copied corner pixel is dark background
        corner_px = pm_wide.toImage().pixelColor(2, 2)
        assert max(corner_px.red(), corner_px.green(), corner_px.blue()) < 90

    layout_warnings = [str(w.message) for w in caught if "constrained_layout" in str(w.message).lower()]
    assert layout_warnings == []


def test_v_live_maps_show_figure_label_toggle(qapp):
    """Figure title label above RGB canvas defaults to Off and toggles cleanly across 1D and 2D."""
    import warnings

    live_maps = VLiveMaps(mode="map")
    live_maps.resize(700, 420)
    live_maps.show()
    live_maps.set_selector_active(SELECTOR_RED, True)
    panel = live_maps.panels[SELECTOR_RED]

    # Default is Off across options, QAction, and menu checkbox
    assert live_maps.get_view_options()["show_figure_label"] is False
    assert live_maps.act_show_figure_label.isChecked() is False
    assert live_maps.chk_show_figure_label.isChecked() is False

    pos = np.array([0.0, 1.0, 2.0])
    vals = np.array([10.0, 20.0, 30.0])
    live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")
    assert panel.ax.get_title() == ""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Turn On via checkbox -> label appears on 1D plot & syncs QAction
        live_maps.chk_show_figure_label.click()
        assert live_maps.act_show_figure_label.isChecked() is True
        assert live_maps.get_view_options()["show_figure_label"] is True
        assert panel.ax.get_title() == f"Red: {PARAM_INTEGRATED_INTENSITY}"

        # Also persists onto 2D heatmap renders & parameter switches
        grid = np.arange(9, dtype=float).reshape(3, 3)
        live_maps.update_map_data(SELECTOR_RED, grid, [0.0, 2.0, 0.0, 2.0], 0.0, 8.0, "OK")
        assert panel.ax.get_title() == f"Red: {PARAM_INTEGRATED_INTENSITY}"

        # Reset or uncheck restores Off state (empty axes title)
        live_maps.chk_show_figure_label.click()
        assert live_maps.act_show_figure_label.isChecked() is False
        assert panel.ax.get_title() == ""

        live_maps.act_show_figure_label.setChecked(True)
        assert panel.ax.get_title() == f"Red: {PARAM_INTEGRATED_INTENSITY}"
        live_maps.reset_view_options()
        assert live_maps.chk_show_figure_label.isChecked() is False
        assert panel.ax.get_title() == ""

    layout_warnings = [str(w.message) for w in caught if "constrained_layout" in str(w.message).lower()]
    assert layout_warnings == []


def _fire_canvas_mouse(panel, name: str, xd: float, yd: float, *, key=None, button: int = 1, dblclick: bool = False):
    """Build and dispatch a real Matplotlib MouseEvent from data coordinates."""
    from matplotlib.backend_bases import MouseEvent

    px, py = panel.ax.transData.transform((xd, yd))
    ev = MouseEvent(name, panel.canvas, int(round(px)), int(round(py)), button=button, key=key, dblclick=dblclick)
    panel.canvas.callbacks.process(name, ev)
    return ev


def test_v_live_maps_2d_interactive_selection_click_ctrl_and_drag(qapp):
    """Single click, Ctrl+Click, and box drag select XY sites across R/B subpanels and skip unchecked sites."""
    live_maps = VLiveMaps(mode="map")
    live_maps.resize(900, 440)
    live_maps.show()
    try:
        live_maps.set_selector_active(SELECTOR_RED, True)
        live_maps.set_selector_active(SELECTOR_BLUE, True)

        xs = [0.0, 1.0, 2.0]
        ys = [0.0, 1.0, 2.0]
        coords = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)
        active = np.ones(len(coords), dtype=bool)
        grid = np.arange(9, dtype=np.float64).reshape(3, 3)

        live_maps.set_spatial_sites({"map_name": "m1", "is_profile": False, "coords": coords, "active_mask": active})
        live_maps.update_map_data(SELECTOR_RED, grid, [-0.5, 2.5, -0.5, 2.5], 0.0, 8.0, "OK")
        live_maps.update_map_data(SELECTOR_BLUE, grid * 2.0, [-0.5, 2.5, -0.5, 2.5], 0.0, 16.0, "OK")

        red = live_maps.panels[SELECTOR_RED]
        blue = live_maps.panels[SELECTOR_BLUE]
        red.canvas.draw()
        blue.canvas.draw()

        emitted = []
        live_maps.spectra_selected.connect(emitted.append)

        # 1. Single click near (1.0, 1.0)
        _fire_canvas_mouse(red, "button_press_event", 0.9, 1.1)
        _fire_canvas_mouse(red, "button_release_event", 0.9, 1.1)
        assert emitted[-1] == [(1.0, 1.0)]
        assert red._selector.selection_collection is not None
        assert len(red._selector.selection_collection.get_paths()) == 1
        assert blue._selector.selection_collection is not None
        assert len(blue._selector.selection_collection.get_paths()) == 1

        # 2. Ctrl+Click near (2.0, 2.0) appends; Ctrl+Click on (1.0, 1.0) toggles off
        _fire_canvas_mouse(red, "button_press_event", 1.9, 2.1, key="control")
        _fire_canvas_mouse(red, "button_release_event", 1.9, 2.1, key="control")
        assert emitted[-1] == [(1.0, 1.0), (2.0, 2.0)]
        assert len(blue._selector.selection_collection.get_paths()) == 2

        _fire_canvas_mouse(red, "button_press_event", 1.05, 0.95, key="control")
        _fire_canvas_mouse(red, "button_release_event", 1.05, 0.95, key="control")
        assert emitted[-1] == [(2.0, 2.0)]

        # 3. Drag rectangle around (0..1, 0..1) replaces selection cleanly
        _fire_canvas_mouse(red, "button_press_event", -0.2, -0.2)
        _fire_canvas_mouse(red, "motion_notify_event", 1.2, 1.2)
        assert red._selector.rect_patch is not None
        _fire_canvas_mouse(red, "button_release_event", 1.2, 1.2)
        assert red._selector.rect_patch is None
        assert set(emitted[-1]) == {(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)}
        assert len(blue._selector.selection_collection.get_paths()) == 4

        # 4. Ctrl+Drag around (2.0, 2.0) merges into existing 4-point selection
        _fire_canvas_mouse(red, "button_press_event", 1.8, 1.8, key="control")
        _fire_canvas_mouse(red, "motion_notify_event", 2.2, 2.2, key="control")
        _fire_canvas_mouse(red, "button_release_event", 2.2, 2.2, key="control")
        assert set(emitted[-1]) == {(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 2.0)}

        # 5. Unchecked site (0.0, 0.0) cannot be selected on click
        active_masked = active.copy()
        active_masked[0] = False
        live_maps.set_spatial_sites({"map_name": "m1", "is_profile": False, "coords": coords, "active_mask": active_masked})
        _fire_canvas_mouse(red, "button_press_event", 0.0, 0.0)
        _fire_canvas_mouse(red, "button_release_event", 0.0, 0.0)
        assert emitted[-1] != [(0.0, 0.0)]
        assert emitted[-1] in ([(1.0, 0.0)], [(0.0, 1.0)])
    finally:
        live_maps.close()
        live_maps.deleteLater()


def test_v_live_maps_selection_guards_pan_zoom_legend_and_dark_theme(qapp):
    """Selection respects Pan/Zoom tools, legend hits, Spectra mode, and adapts marquee color."""
    from matplotlib.backend_bases import MouseEvent

    live_maps = VLiveMaps(mode="map")
    live_maps.resize(720, 420)
    live_maps.show()
    try:
        live_maps.set_selector_active(SELECTOR_RED, True)
        panel = live_maps.panels[SELECTOR_RED]
        coords = np.array([[2.0, 0.0], [2.0, 5.0], [2.0, 10.0], [2.0, 15.0]], dtype=np.float64)
        pos = np.array([0.0, 5.0, 10.0, 15.0], dtype=np.float64)
        vals = np.array([100.0, 500.0, 200.0, 800.0], dtype=np.float64)

        live_maps.set_spatial_sites({"map_name": "p1", "is_profile": True, "coords": coords, "positions": pos})
        live_maps.set_view_options({"show_legend": True, "legend_loc": "upper right"}, emit_signal=False)
        live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="Y", status_msg="OK")
        panel.canvas.draw()

        emitted = []
        live_maps.spectra_selected.connect(emitted.append)

        # Pan active -> click & drag do NOT select
        panel.btn_pan.click()
        assert panel.btn_pan.isChecked()
        _fire_canvas_mouse(panel, "button_press_event", 5.0, 400.0)
        _fire_canvas_mouse(panel, "motion_notify_event", 10.0, 400.0)
        assert panel._selector.rect_patch is None
        _fire_canvas_mouse(panel, "button_release_event", 10.0, 400.0)
        assert emitted == []
        panel.btn_pan.click()

        # Zoom active -> click & drag do NOT select
        panel.btn_zoom.click()
        assert panel.btn_zoom.isChecked()
        _fire_canvas_mouse(panel, "button_press_event", 5.0, 400.0)
        _fire_canvas_mouse(panel, "motion_notify_event", 10.0, 400.0)
        assert panel._selector.rect_patch is None
        _fire_canvas_mouse(panel, "button_release_event", 10.0, 400.0)
        assert emitted == []
        panel.btn_zoom.click()

        # After Rescale, clicking works normally on 1D profile
        panel.btn_home.click()
        _fire_canvas_mouse(panel, "button_press_event", 5.1, 450.0)
        _fire_canvas_mouse(panel, "button_release_event", 5.1, 450.0)
        assert emitted[-1] == [(2.0, 5.0)]
        markers = panel._selector.selection_markers
        assert markers is not None
        np.testing.assert_allclose(markers.get_xdata(), [5.0])
        np.testing.assert_allclose(markers.get_ydata(), [500.0])

        # Drag box in 1D profile filters on both position X and value Y
        _fire_canvas_mouse(panel, "button_press_event", -0.2, 60.0)
        _fire_canvas_mouse(panel, "motion_notify_event", 11.0, 250.0)
        assert panel._selector.rect_patch is not None
        assert panel._selector.rect_patch.get_edgecolor()[:3] == (0x11 / 255.0, 0x11 / 255.0, 0x11 / 255.0)
        _fire_canvas_mouse(panel, "button_release_event", 11.0, 250.0)
        assert emitted[-1] == [(2.0, 0.0), (2.0, 10.0)]

        # Dark Mode uses high-contrast white marquee outline
        live_maps.set_view_options({"plot_theme": "Dark Mode"}, emit_signal=False)
        panel.canvas.draw()
        _fire_canvas_mouse(panel, "button_press_event", 0.0, 100.0)
        _fire_canvas_mouse(panel, "motion_notify_event", 8.0, 400.0)
        assert panel._selector.rect_patch is not None
        assert panel._selector.rect_patch.get_edgecolor()[:3] == (1.0, 1.0, 1.0)
        _fire_canvas_mouse(panel, "button_release_event", 8.0, 400.0)

        # Clicking inside visible legend box is excluded from XY selection
        prev_count = len(emitted)
        renderer = panel.canvas.get_renderer()
        bbox = panel._legend.get_window_extent(renderer=renderer)
        lx, ly = int(round((bbox.x0 + bbox.x1) / 2.0)), int(round((bbox.y0 + bbox.y1) / 2.0))
        panel.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", panel.canvas, lx, ly, button=1))
        panel.canvas.callbacks.process("button_release_event", MouseEvent("button_release_event", panel.canvas, lx, ly, button=1))
        assert len(emitted) == prev_count

        # Spectra mode keeps XY selection disabled
        live_maps.set_mode("spectra")
        live_maps.update_series_data(SELECTOR_RED, np.array([1.0, 2.0, 3.0]), ["s1", "s2", "s3"], "OK")
        panel.canvas.draw()
        _fire_canvas_mouse(panel, "button_press_event", 2.0, 2.0)
        _fire_canvas_mouse(panel, "button_release_event", 2.0, 2.0)
        assert len(emitted) == prev_count
    finally:
        live_maps.close()
        live_maps.deleteLater()






def test_v_live_maps_1d_normalization_controls_visibility_and_theme(qapp):
    """Normalization controls appear on 1D line plots, hide on 2D heatmaps, and follow themes."""
    live_maps = VLiveMaps(mode="map")
    live_maps.resize(860, 420)
    live_maps.show()
    try:
        live_maps.set_selector_active(SELECTOR_RED, True)
        panel = live_maps.panels[SELECTOR_RED]

        # Initially empty in map mode: 2D colormap shown, 1D norm controls hidden
        assert panel.cbb_palette.isHidden() is False
        assert panel.btn_norm.isHidden() is True
        assert panel.norm_xmin.isHidden() is True
        assert panel.norm_xmax.isHidden() is True

        # Single 1D profile map: hides palette and reveals norm button + bounds
        pos = np.array([5.0, 10.0, 15.0, 20.0])
        vals = np.array([10.0, 100.0, 50.0, 25.0])
        live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")
        assert panel.cbb_palette.isHidden() is True
        assert panel.btn_norm.isHidden() is False
        assert panel.norm_xmin.isHidden() is False
        assert panel.norm_xmax.isHidden() is False

        # Multi-1D profile comparison: norm controls remain visible
        entries = [
            {"name": "p1", "positions": pos, "values": vals, "is_primary": True},
            {"name": "p2", "positions": pos, "values": vals * 4.0, "is_primary": False},
        ]
        live_maps.update_multi_profile_data(SELECTOR_RED, entries, shared_x_label="X", status_msg="OK")
        assert panel.cbb_palette.isHidden() is True
        assert panel.btn_norm.isHidden() is False

        # Check button + switch UI theme preserves checked state and warning style
        panel.btn_norm.click()
        assert panel.btn_norm.isChecked() is True
        live_maps.apply_global_theme("Dark Mode")
        assert panel.btn_norm.isChecked() is True
        assert "border:" in panel.btn_norm.styleSheet()

        # Switching to 2D heatmap hides norm controls and restores colormap selector
        grid = np.arange(9, dtype=np.float64).reshape(3, 3)
        live_maps.update_map_data(SELECTOR_RED, grid, [0.0, 3.0, 0.0, 3.0], 0.0, 8.0, "OK")
        assert panel.cbb_palette.isHidden() is False
        assert panel.btn_norm.isHidden() is True
        assert panel.norm_xmin.isHidden() is True
        assert panel.norm_xmax.isHidden() is True

        # Switching back to 1D restores norm controls and keeps user's checked setting
        live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")
        assert panel.btn_norm.isHidden() is False
        assert panel.btn_norm.isChecked() is True
        np.testing.assert_allclose(panel.line.get_ydata(), vals / 100.0)
    finally:
        live_maps.close()
        live_maps.deleteLater()


def test_v_live_maps_1d_normalization_global_xrange_and_view_only(qapp):
    """Normalization supports full-curve max, [Xmin, Xmax] peak search, edge guards, and Rescale."""
    live_maps = VLiveMaps(mode="map")
    live_maps.resize(860, 420)
    live_maps.show()
    try:
        live_maps.set_selector_active(SELECTOR_RED, True)
        panel = live_maps.panels[SELECTOR_RED]

        pos = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
        v1 = np.array([20.0, 40.0, 3400.0, 500.0, 800.0, 1500.0])
        v2 = np.array([10.0, 20.0, 250.0, np.nan, 60.0, 100.0])
        v_zero = np.zeros_like(pos)
        entries = [
            {"name": "100%", "positions": pos, "values": v1.copy(), "is_primary": True},
            {"name": "10%", "positions": pos, "values": v2.copy(), "is_primary": False},
            {"name": "zero", "positions": pos, "values": v_zero.copy(), "is_primary": False},
        ]
        live_maps.update_multi_profile_data(SELECTOR_RED, entries, shared_x_label="X", status_msg="OK")

        # Raw curves before normalization
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1)
        np.testing.assert_allclose(panel.lines[1].get_ydata(), v2, equal_nan=True)

        # Toggle global max normalization ON (view-only: cached raw data untouched)
        panel.btn_norm.click()
        assert panel.btn_norm.isChecked() is True
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1 / 3400.0)
        np.testing.assert_allclose(panel.lines[1].get_ydata(), v2 / 250.0, equal_nan=True)
        np.testing.assert_allclose(panel.lines[2].get_ydata(), v_zero)
        np.testing.assert_allclose(entries[0]["values"], v1)

        # Restrict peak search to [Xmin, Xmax] = [20, 30]
        panel.norm_xmin.setText("20")
        panel.norm_xmax.setText("30")
        panel.norm_xmax.editingFinished.emit()
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1 / 1500.0)
        np.testing.assert_allclose(panel.lines[1].get_ydata(), v2 / 100.0, equal_nan=True)

        # Swapped bounds + comma decimal still normalize cleanly on [20, 30]
        panel.norm_xmin.setText("30,0")
        panel.norm_xmax.setText("20")
        panel.norm_xmin.editingFinished.emit()
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1 / 1500.0)

        # Narrow range falling between discrete samples resolves nearest sample (x=15)
        panel.norm_xmin.setText("14.1")
        panel.norm_xmax.setText("14.9")
        panel.norm_xmax.editingFinished.emit()
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1 / 3400.0)

        # Rescale (Home button) preserves normalized Y bounds instead of snapping to raw range
        panel.ax.set_ylim(0.2, 0.6)
        panel.btn_home.click()
        ylo, yhi = panel.ax.get_ylim()
        assert yhi < 2.0

        # Invalid text safely falls back to global max
        panel.norm_xmin.setText("bad")
        panel.norm_xmax.setText("text")
        panel.norm_xmax.editingFinished.emit()
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1 / 3400.0)

        # Toggle OFF restores exact raw curves and Y range
        panel.btn_norm.click()
        assert panel.btn_norm.isChecked() is False
        np.testing.assert_allclose(panel.lines[0].get_ydata(), v1)
        assert panel.ax.get_ylim()[1] > 3000.0
    finally:
        live_maps.close()
        live_maps.deleteLater()


def test_v_live_maps_normalization_per_panel_share_y_and_selection(qapp):
    """Per-panel normalization syncs Share Y-axis and keeps 1D click/box selection aligned."""
    live_maps = VLiveMaps(mode="map")
    live_maps.resize(900, 440)
    live_maps.show()
    try:
        live_maps.set_selector_active(SELECTOR_RED, True)
        live_maps.set_selector_active(SELECTOR_BLUE, True)
        red = live_maps.panels[SELECTOR_RED]
        blue = live_maps.panels[SELECTOR_BLUE]

        pos = np.array([0.0, 5.0, 10.0, 15.0])
        coords = np.column_stack([np.full(4, 2.0), pos])
        vals_red = np.array([50.0, 500.0, 200.0, 100.0])
        vals_blue = np.array([100.0, 2000.0, 800.0, 400.0])

        live_maps.set_spatial_sites({"map_name": "p1", "is_profile": True, "coords": coords, "positions": pos})
        live_maps.update_profile_data(SELECTOR_RED, pos, vals_red, axis_label="Y", status_msg="OK")
        live_maps.update_profile_data(SELECTOR_BLUE, pos, vals_blue, axis_label="Y", status_msg="OK")

        # Normalize Red only; normalize Blue separately via Share Y-axis check
        live_maps.set_view_options({"share_y": True}, emit_signal=False)
        red.btn_norm.click()
        # Blue is still unnormalized (~2000), so shared Y spans up to >2000
        assert red.ax.get_ylim()[1] > 1800.0
        assert blue.ax.get_ylim()[1] > 1800.0

        # Normalize Blue too -> Share Y-axis collapses both panels cleanly onto [~ -0.1, 1.1]
        blue.btn_norm.click()
        assert red.ax.get_ylim()[1] < 2.0
        assert blue.ax.get_ylim()[1] < 2.0
        assert red.ax.get_ylim() == pytest.approx(blue.ax.get_ylim())

        # Click at normalized coordinates selects the spectrum and places red dot at y=1.0
        emitted = []
        live_maps.spectra_selected.connect(emitted.append)
        red.canvas.draw()
        _fire_canvas_mouse(red, "button_press_event", 5.1, 0.96)
        _fire_canvas_mouse(red, "button_release_event", 5.1, 0.96)
        assert emitted[-1] == [(2.0, 5.0)]
        markers = red._selector.selection_markers
        assert markers is not None
        np.testing.assert_allclose(markers.get_xdata(), [5.0])
        np.testing.assert_allclose(markers.get_ydata(), [1.0])

        # Box drag in normalized Y coordinates [0.3..0.5] selects only the x=10 (0.4) point
        _fire_canvas_mouse(red, "button_press_event", -0.2, 0.3)
        _fire_canvas_mouse(red, "motion_notify_event", 15.2, 0.5)
        _fire_canvas_mouse(red, "button_release_event", 15.2, 0.5)
        assert emitted[-1] == [(2.0, 10.0)]

        # Unchecking normalization shifts the active red selection dot back to raw Y=200.0
        red.btn_norm.click()
        np.testing.assert_allclose(red._selector.selection_markers.get_ydata(), [200.0])
    finally:
        live_maps.close()
        live_maps.deleteLater()


def test_live_map_subpanel_style_cache_skips_redundant_tick_work_and_reuses_1d_overlay(qapp, monkeypatch):
    """Repeated fast-path 1D updates reuse overlay markers and skip redundant tick/grid churn."""
    panel = LiveMapSubpanel(SELECTOR_RED, mode="map")
    panel.resize(480, 320)
    panel.show()
    try:
        pos = np.array([0.0, 5.0, 10.0, 15.0])
        coords = np.column_stack([np.full(4, 2.0), pos])
        vals = np.array([10.0, 40.0, 20.0, 30.0])

        panel.set_spatial_sites({"map_name": "p1", "is_profile": True, "coords": coords, "positions": pos})
        panel.set_selected_points([(2.0, 5.0)])
        panel.update_series(vals, labels=[], status_msg="OK", x_values=pos, x_label="X (mm)")

        orig_line_id = id(panel.line)
        orig_marker_id = id(panel._selector.selection_markers)

        tick_calls = []
        grid_calls = []
        locator_calls = []
        orig_tick_params = panel.ax.tick_params
        orig_grid = panel.ax.grid
        orig_set_locator = panel.ax.xaxis.set_major_locator

        monkeypatch.setattr(panel.ax, "tick_params", lambda *a, **kw: (tick_calls.append((a, kw)), orig_tick_params(*a, **kw))[1])
        monkeypatch.setattr(panel.ax, "grid", lambda *a, **kw: (grid_calls.append((a, kw)), orig_grid(*a, **kw))[1])
        monkeypatch.setattr(panel.ax.xaxis, "set_major_locator", lambda *a, **kw: (locator_calls.append(a), orig_set_locator(*a, **kw))[1])

        # Second series update with identical domain and styling takes fast cached path
        panel.update_series(vals * 3.0, labels=[], status_msg="OK", x_values=pos, x_label="X (mm)")
        assert id(panel.line) == orig_line_id
        assert id(panel._selector.selection_markers) == orig_marker_id
        np.testing.assert_allclose(panel._selector.selection_markers.get_ydata(), [120.0])
        assert tick_calls == []
        assert grid_calls == []
        assert locator_calls == []

        # Style/grid changes invalidate and apply cleanly
        panel.apply_view_options_fast({"plot_theme": "Dark Mode", "show_grid": True}, {"plot_theme", "show_grid"})
        assert len(tick_calls) >= 1
        assert len(grid_calls) >= 1

        # Explicit zoom followed by reset_view() clears cached X domain signature and restores limits
        panel.ax.set_xlim(4.0, 6.0)
        panel.reset_view()
        x0, x1 = panel.ax.get_xlim()
        assert x0 < 0.0 and x1 > 15.0
    finally:
        panel.close()
        panel.deleteLater()


def test_v_live_maps_ctrl_click_copy_data_across_1d_and_2d_modes(qapp):
    """Click copies figure canvas; Ctrl+Click emits copy_data_requested and copies TSV data across modes."""
    import io
    import pandas as pd
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    live_maps = VLiveMaps(mode="map")
    live_maps.resize(700, 420)
    live_maps.show()
    try:
        red = live_maps.panels[SELECTOR_RED]
        blue = live_maps.panels[SELECTOR_BLUE]
        live_maps.set_selector_active(SELECTOR_RED, True)
        live_maps.set_selector_active(SELECTOR_BLUE, True)

        assert "Ctrl + Click" in red.btn_copy.toolTip()

        requested = []
        live_maps.copy_data_requested.connect(requested.append)

        # Empty panel: Ctrl+Click does not emit/overwrite clipboard
        QApplication.clipboard().setText("keep-me")
        QTest.mouseClick(red.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        assert QApplication.clipboard().text() == "keep-me"

        # 1) Single 1D profile: raw values copied even when view-only Normalization is checked
        pos = np.array([0.0, 5.0, 10.0])
        vals = np.array([100.0, 250.0, 50.0])
        live_maps.update_profile_data(SELECTOR_RED, pos, vals, axis_label="X", status_msg="OK")
        red.btn_norm.setChecked(True)
        qapp.processEvents()

        QTest.mouseClick(red.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        assert requested[-1] == SELECTOR_RED
        df_prof = pd.read_csv(io.StringIO(QApplication.clipboard().text()), sep="\t")
        assert list(df_prof.columns) == ["X (mm)", PARAM_INTEGRATED_INTENSITY]
        np.testing.assert_allclose(df_prof["X (mm)"], pos)
        np.testing.assert_allclose(df_prof[PARAM_INTEGRATED_INTENSITY], vals)

        # Plain click still copies figure image
        QApplication.clipboard().clear()
        QTest.mouseClick(red.btn_copy, Qt.LeftButton)
        assert not QApplication.clipboard().pixmap().isNull()

        # 2) Multi-1D profile: shared X grid & custom legend labels -> shared X column
        live_maps.set_view_options({"custom_labels": {"P1": "Sample A"}}, emit_signal=False)
        live_maps.update_multi_profile_data(
            SELECTOR_RED,
            [
                {"name": "P1", "positions": np.array([0.0, 2.0, 4.0]), "values": np.array([10.0, 20.0, 30.0]), "axis_label": "Y", "is_primary": True},
                {"name": "P2", "positions": np.array([0.0, 2.0, 4.0]), "values": np.array([5.0, 15.0, 25.0]), "axis_label": "Y", "is_primary": False},
            ],
            shared_x_label="Y",
            status_msg="OK",
        )
        QTest.mouseClick(red.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        df_multi_shared = pd.read_csv(io.StringIO(QApplication.clipboard().text()), sep="\t")
        assert list(df_multi_shared.columns) == ["Y (mm)", "Sample A", "P2"]
        np.testing.assert_allclose(df_multi_shared["Sample A"], [10.0, 20.0, 30.0])

        # Differing X grids across multi-profile -> paired columns per profile
        live_maps.update_multi_profile_data(
            SELECTOR_BLUE,
            [
                {"name": "M1", "positions": np.array([0.0, 1.0]), "values": np.array([1.0, 2.0]), "axis_label": "X", "is_primary": True},
                {"name": "M2", "positions": np.array([0.5, 1.5, 2.5]), "values": np.array([3.0, 4.0, 5.0]), "axis_label": "X", "is_primary": False},
            ],
            shared_x_label="X",
            status_msg="OK",
        )
        QTest.mouseClick(blue.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        df_multi_diff = pd.read_csv(io.StringIO(QApplication.clipboard().text()), sep="\t")
        assert list(df_multi_diff.columns) == [
            "M1 (X (mm))",
            f"M1 ({PARAM_INTEGRATED_INTENSITY})",
            "M2 (X (mm))",
            f"M2 ({PARAM_INTEGRATED_INTENSITY})",
        ]
        assert len(df_multi_diff) == 3

        # 3) 2D map standalone fallback (reconstructs exact cell centers from grid & extent)
        grid = np.array([[1.0, 2.0], [3.0, 4.0]])
        live_maps.update_map_data(SELECTOR_RED, grid, [0.0, 2.0, 10.0, 14.0], 1.0, 4.0, "OK")
        QTest.mouseClick(red.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        df_2d_fallback = pd.read_csv(io.StringIO(QApplication.clipboard().text()), sep="\t")
        assert list(df_2d_fallback.columns) == ["X (mm)", "Y (mm)", PARAM_INTEGRATED_INTENSITY]
        np.testing.assert_allclose(df_2d_fallback["X (mm)"], [0.5, 1.5, 0.5, 1.5])
        np.testing.assert_allclose(df_2d_fallback["Y (mm)"], [11.0, 11.0, 13.0, 13.0])
        np.testing.assert_allclose(df_2d_fallback[PARAM_INTEGRATED_INTENSITY], [1.0, 2.0, 3.0, 4.0])

        # 4) 2D map with raw site provider -> exact un-interpolated coordinates & values
        live_maps.set_2d_data_provider(
            lambda cid: (np.array([-1.2, 3.4]), np.array([5.6, -7.8]), np.array([42.0, 84.0]))
            if cid == SELECTOR_RED else None
        )
        QTest.mouseClick(red.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        df_2d_raw = pd.read_csv(io.StringIO(QApplication.clipboard().text()), sep="\t")
        np.testing.assert_allclose(df_2d_raw["X (mm)"], [-1.2, 3.4])
        np.testing.assert_allclose(df_2d_raw["Y (mm)"], [5.6, -7.8])
        np.testing.assert_allclose(df_2d_raw[PARAM_INTEGRATED_INTENSITY], [42.0, 84.0])

        # 5) Spectra workspace mode -> Spectrum #, Spectrum, <parameter>
        live_maps.set_mode("spectra")
        assert "Ctrl + Click" in red.btn_copy.toolTip()
        live_maps.update_series_data(SELECTOR_RED, np.array([11.0, 22.0, 33.0]), ["Sp1", "Sp2", "Sp3"], "OK")
        QTest.mouseClick(red.btn_copy, Qt.LeftButton, Qt.ControlModifier)
        df_spec = pd.read_csv(io.StringIO(QApplication.clipboard().text()), sep="\t")
        assert list(df_spec.columns) == ["Spectrum #", "Spectrum", PARAM_INTEGRATED_INTENSITY]
        assert list(df_spec["Spectrum"]) == ["Sp1", "Sp2", "Sp3"]
        np.testing.assert_allclose(df_spec[PARAM_INTEGRATED_INTENSITY], [11.0, 22.0, 33.0])
    finally:
        live_maps.close()
        live_maps.deleteLater()


def test_live_maps_export_button_and_formats(qapp, monkeypatch, tmp_path):
    """LiveMapSubpanel exposes btn_export with mode-aware tooltips and exports PNG/SVG."""
    from PySide6.QtWidgets import QDialog
    from spectroview.view.components.graphs import v_export_dialog as exp_mod

    live_maps = VLiveMaps(mode="map")
    try:
        red = live_maps.panels[SELECTOR_RED]
        assert hasattr(red, "btn_export")
        assert not red.btn_export.icon().isNull()
        assert "PNG, SVG, PDF, TIFF, EPS" in red.btn_export.toolTip()

        red.apply_icon_theme("#ffffff")
        assert not red.btn_export.icon().isNull()

        # Render a 2D live map
        grid = np.array([[1.0, 2.0], [3.0, 4.0]])
        live_maps.update_map_data(SELECTOR_RED, grid, [0.0, 2.0, 0.0, 2.0], 1.0, 4.0, "OK")
        qapp.processEvents()

        for fmt_display, ext in (("PNG", "png"), ("SVG", "svg")):
            target = str(tmp_path / f"live_red.{ext}")
            monkeypatch.setattr(
                exp_mod.QFileDialog,
                "getSaveFileName",
                staticmethod(lambda *a, _t=target, **k: (_t, "")),
            )

            def _fake_exec(dlg, _fmt=fmt_display):
                dlg.panel.combo_format.setCurrentText(_fmt)
                dlg._on_export_clicked()
                return QDialog.DialogCode.Accepted

            monkeypatch.setattr(exp_mod.VFigureExportDialog, "exec", _fake_exec)
            red.btn_export.click()

            assert (tmp_path / f"live_red.{ext}").is_file()
            assert (tmp_path / f"live_red.{ext}").stat().st_size > 0

        red._reset_export_feedback()
        assert not red.btn_export.icon().isNull()

        # Mode switch updates tooltip
        live_maps.set_mode("spectra")
        assert "graph" in red.btn_export.toolTip().lower()
    finally:
        live_maps.close()
        live_maps.deleteLater()


def test_overlay_rgb_combo_rendering_legend_copy_and_transitions(qapp):
    """All 3 subpanels offer Overlay RGB in map mode, render RGBA without colorbar, and support fast updates."""
    from spectroview.model.spectra.spectral_parameters import PARAM_RGB_OVERLAY

    live_maps = VLiveMaps(mode="map")
    try:
        live_maps.show()
        zscales = []
        live_maps.zscale_changed.connect(zscales.append)

        # Available on all 3 channels in map mode, hidden in spectra mode
        for cid in (SELECTOR_RED, SELECTOR_BLUE, SELECTOR_GREEN):
            p = live_maps.panels[cid]
            assert p.cbb_param.findData(PARAM_RGB_OVERLAY) >= 0

        live_maps.set_mode("spectra")
        for cid in (SELECTOR_RED, SELECTOR_BLUE, SELECTOR_GREEN):
            assert live_maps.panels[cid].cbb_param.findData(PARAM_RGB_OVERLAY) < 0

        # Switching back to map mode restores cleanly without duplicates
        live_maps.set_mode("map")
        for cid in (SELECTOR_RED, SELECTOR_BLUE, SELECTOR_GREEN):
            p = live_maps.panels[cid]
            matches = [i for i in range(p.cbb_param.count()) if p.cbb_param.itemData(i) == PARAM_RGB_OVERLAY]
            assert len(matches) == 1

        live_maps.set_selector_range(SELECTOR_RED, 370.0, 390.0)
        live_maps.set_selector_range(SELECTOR_BLUE, 500.0, 540.0)
        live_maps.set_selector_range(SELECTOR_GREEN, 650.0, 820.0)
        live_maps.set_selector_active(SELECTOR_RED, True)
        live_maps.set_selector_active(SELECTOR_BLUE, True)

        red = live_maps.panels[SELECTOR_RED]
        red.set_selected_parameter(PARAM_RGB_OVERLAY)
        assert red.is_rgb_overlay_display() is True
        assert red.cbb_palette.isEnabled() is False
        assert red.lbl_range.text() == "R + B"

        live_maps.set_selector_active(SELECTOR_GREEN, True)
        assert red.lbl_range.text() == "R + G + B"

        # Scalar -> RGB drops colorbar and renders (H, W, 4) RGBA
        scalar = np.array([[1.0, 2.0], [3.0, 4.0]])
        live_maps.update_map_data(SELECTOR_RED, scalar, [0.0, 2.0, 0.0, 2.0], 1.0, 4.0, "OK")
        assert red.cbar is not None

        rgba = np.zeros((2, 2, 4), dtype=np.float64)
        rgba[0, 0] = [1.0, 0.0, 0.0, 1.0]
        rgba[0, 1] = [0.0, 1.0, 0.0, 1.0]
        rgba[1, 0] = [0.0, 0.0, 1.0, 1.0]
        rgba[1, 1] = [0.0, 0.0, 0.0, 0.0]
        live_maps.update_map_data(SELECTOR_RED, rgba, [0.0, 2.0, 0.0, 2.0], 0.0, 1.0, "OK")
        assert red.cbar is None
        assert red._is_rgb_image is True
        first_img = red.img
        assert np.asarray(red.img.get_array()).shape == (2, 2, 4)

        # Fast-path in-place update preserves AxesImage artist
        rgba2 = rgba.copy()
        rgba2[0, 0] = [0.5, 0.5, 1.0, 1.0]
        live_maps.update_map_data(SELECTOR_RED, rgba2, [0.0, 2.0, 0.0, 2.0], 0.0, 1.0, "OK")
        assert red.img is first_img

        # Optional RGB channel legend appears when show_legend is toggled on
        live_maps.set_view_options({"show_legend": True}, emit_signal=False)
        assert red._legend is not None
        labels = [t.get_text() for t in red._legend.get_texts()]
        assert len(labels) == 3
        assert "Red" in labels[0] and "Green" in labels[1] and "Blue" in labels[2]

        # Smoothing and reset_view work on RGBA images
        live_maps.set_view_options({"heatmap_smoothing": True}, emit_signal=False)
        assert red.img.get_interpolation() == "bilinear"
        red.reset_view()

        # zscale_changed fires even with emit_signal=False and on reset
        live_maps.set_view_options({"zscale": "log"}, emit_signal=False)
        assert zscales[-1] == "log"
        live_maps.reset_view_options()
        assert zscales[-1] == "linear"

        # Clipboard DataFrame fallback from RGBA grid masks transparent pixels as NaN
        df_rgba = red.build_clipboard_dataframe()
        assert list(df_rgba.columns) == ["X (mm)", "Y (mm)", "R", "G", "B"]
        assert np.isnan(df_rgba["R"].iloc[3])

        # Clipboard DataFrame from multi-channel provider dict
        live_maps.set_2d_data_provider(
            lambda _cid: {
                "x": np.array([1.0, 2.0]),
                "y": np.array([3.0, 4.0]),
                "channels": {
                    SELECTOR_RED: np.array([10.0, 20.0]),
                    SELECTOR_GREEN: np.array([30.0, 40.0]),
                    SELECTOR_BLUE: np.array([50.0, 60.0]),
                },
            }
        )
        df_prov = red.build_clipboard_dataframe()
        assert list(df_prov.columns) == ["X (mm)", "Y (mm)", "Red", "Green", "Blue"]
        np.testing.assert_allclose(df_prov["Green"], [30.0, 40.0])

        # Switching back to scalar restores palette dropdown and colorbar
        red.set_selected_parameter(PARAM_INTEGRATED_INTENSITY)
        assert red.cbb_palette.isEnabled() is True
        live_maps.update_map_data(SELECTOR_RED, scalar, [0.0, 2.0, 0.0, 2.0], 1.0, 4.0, "OK")
        assert red._is_rgb_image is False
        assert red.cbar is not None
    finally:
        live_maps.close()
        live_maps.deleteLater()



