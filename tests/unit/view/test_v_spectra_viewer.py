"""Tests for spectrum-series colors and legend controls."""

from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QGroupBox, QLabel

from spectroview import DEFAULT_COLORS
from spectroview.view.components.common.customized_widgets import CustomizedPalette
from spectroview.view.components.spectra_viewer import (
    FastLine3DCollection,
    LEGEND_EDITOR_MAX_ROWS,
    SPECTRA_COLOR_PALETTES,
    VSpectraViewer,
)


@pytest.fixture
def viewer(qapp):
    widget = VSpectraViewer()
    yield widget
    widget.close()


def _tensor_data(count):
    x = np.linspace(0.0, 1.0, 5)
    return {
        "type": "tensor",
        "x": x,
        "y": np.vstack([x + i for i in range(count)]),
        "x0": x,
        "y0": np.vstack([x + i for i in range(count)]),
        "colors": [None] * count,
        "labels": [f"Series {i + 1}" for i in range(count)],
        "fnames": [f"series_{i + 1}.txt" for i in range(count)],
        "proxies": [],
    }


def test_palette_options_and_legend_default(viewer):
    choices = {
        viewer.cbb_color_palette.itemText(i)
        for i in range(viewer.cbb_color_palette.count())
    }

    assert choices == set(SPECTRA_COLOR_PALETTES)
    assert {
        "DEFAULT_COLORS", "tab20", "tab20b", "tab20c", "Dark2",
        "Paired", "Accent", "viridis", "plasma", "jet",
    } <= choices
    assert {
        "tab10", "Set1", "Set2", "Set3", "Pastel1", "Pastel2",
    }.isdisjoint(choices)
    assert isinstance(viewer.cbb_color_palette, CustomizedPalette)
    assert all(
        not viewer.cbb_color_palette.itemIcon(index).isNull()
        for index in range(viewer.cbb_color_palette.count())
    )
    assert viewer.cbb_color_palette.currentText() == "DEFAULT_COLORS"
    assert viewer.spin_max_legend_items.value() == 15


def test_default_and_discrete_palettes_cycle(viewer):
    assert len(DEFAULT_COLORS) == 20
    assert len(set(DEFAULT_COLORS)) == 20
    assert viewer._get_colors_cycle(22) == [
        DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i in range(22)
    ]

    viewer.cbb_color_palette.setCurrentText("Dark2")
    colors = viewer._get_colors_cycle(10)
    assert len(colors) == 10
    assert len(set(colors[:8])) == 8
    assert colors[8] == colors[0]
    assert colors[9] == colors[1]


def test_default_palette_preview_renders_all_discrete_colors(viewer):
    combo = viewer.cbb_color_palette
    preview = combo._create_colormap_preview("DEFAULT_COLORS").toImage()
    observed = {
        preview.pixelColor(x, combo.icon_height // 2).name().upper()
        for x in range(combo.icon_width)
    }

    assert observed == set(DEFAULT_COLORS)


@pytest.mark.parametrize("palette_name", ["viridis", "plasma", "jet"])
def test_gradient_palettes_are_sampled_across_series(viewer, palette_name):
    viewer.cbb_color_palette.setCurrentText(palette_name)
    colors = viewer._get_colors_cycle(5)
    cmap = mpl.colormaps[palette_name]

    assert len(colors) == 5
    assert len(set(colors)) == 5
    assert colors[0] == mpl.colors.to_hex(cmap(0.0))
    assert colors[-1] == mpl.colors.to_hex(cmap(1.0))


def test_custom_spectrum_color_takes_priority_over_palette(viewer):
    data = _tensor_data(3)
    data["colors"][1] = "#abcdef"
    viewer._tensor_data = data
    viewer.cbb_color_palette.setCurrentText("plasma")
    palette_colors = viewer._get_colors_cycle(3)

    segments = viewer._build_tensor_segments(
        0.0, 0.0, "line", 1.5, "black", palette_colors)

    assert segments["main_colors"] == [
        palette_colors[0], "#abcdef", palette_colors[2]
    ]


def test_legend_item_limit_is_adjustable(viewer):
    viewer.btn_legend.setChecked(True)
    viewer.set_plot_data(_tensor_data(20))

    assert len(viewer.ax.get_legend().get_texts()) == 15

    viewer.spin_max_legend_items.setValue(7)

    assert len(viewer.ax.get_legend().get_texts()) == 7


def test_palette_and_legend_limit_round_trip_through_options_state(viewer):
    viewer.cbb_color_palette.setCurrentText("viridis")
    viewer.spin_max_legend_items.setValue(24)
    state = viewer.get_options_state()

    assert state["color_palette"] == "viridis"
    assert state["max_legend_items"] == 24

    viewer.cbb_color_palette.setCurrentText("DEFAULT_COLORS")
    viewer.spin_max_legend_items.setValue(3)
    viewer.set_options_state(state)

    assert viewer.cbb_color_palette.currentText() == "viridis"
    assert viewer.spin_max_legend_items.value() == 24


def test_legend_editor_lists_all_plotted_spectra_beyond_legend_cap(viewer):
    viewer._tensor_data = _tensor_data(6)
    viewer.spin_max_legend_items.setValue(2)

    dialog = viewer._create_legend_editor_dialog()

    assert dialog.table.rowCount() == 6
    assert dialog.max_items_spin.value() == 2
    assert [edit.text() for edit in dialog.label_edits] == [
        f"Series {index}" for index in range(1, 7)
    ]
    assert all(combo.selected_color() is None
               for combo in dialog.color_combos)
    dialog.close()


@pytest.mark.parametrize("is_map_workspace", [False, True])
def test_legend_editor_caps_rows_in_both_workspaces(
        viewer, is_map_workspace):
    total = LEGEND_EDITOR_MAX_ROWS + 25
    viewer._tensor_data = _tensor_data(total)
    if is_map_workspace:
        viewer._tensor_data["map_name"] = "large_map"
    viewer.cbb_color_palette.setCurrentText("viridis")

    entries = viewer._legend_editor_entries()
    dialog = viewer._create_legend_editor_dialog()
    entries_group = next(
        group for group in dialog.findChildren(QGroupBox)
        if group.title().startswith("Plotted spectra")
    )
    limit_notice = dialog.findChild(QLabel, "legendEditorLimitNotice")

    assert len(entries) == LEGEND_EDITOR_MAX_ROWS
    assert dialog.table.rowCount() == LEGEND_EDITOR_MAX_ROWS
    assert f"showing {LEGEND_EDITOR_MAX_ROWS} of {total}" in (
        entries_group.title().lower())
    assert limit_notice is not None
    assert f"{LEGEND_EDITOR_MAX_ROWS} of {total}" in limit_notice.text()
    expected_last_color = viewer._get_colors_for_palette(
        "viridis", total)[LEGEND_EDITOR_MAX_ROWS - 1]
    assert expected_last_color in dialog.color_combos[-1].itemData(
        0, Qt.ToolTipRole)
    dialog.close()


def test_legend_editor_color_choices_follow_selected_palette(viewer):
    viewer._tensor_data = _tensor_data(3)
    dialog = viewer._create_legend_editor_dialog()

    dialog.palette_combo.setCurrentText("Dark2")
    available = {
        dialog.color_combos[0].itemData(index)
        for index in range(dialog.color_combos[0].count())
    }
    expected = {
        mpl.colors.to_hex(color)
        for color in mpl.colormaps["Dark2"].colors
    }
    automatic_color = viewer._get_colors_for_palette("Dark2", 3)[0]

    assert expected <= available
    assert dialog.color_combos[0].selected_color() is None
    assert automatic_color in dialog.color_combos[0].itemData(
        0, Qt.ToolTipRole)
    dialog.close()


def test_accepted_legend_editor_syncs_view_data_and_spectrum_proxies(
        viewer, monkeypatch):
    data = _tensor_data(3)
    data["colors"] = [None, "#abcdef", None]
    proxies = [
        SimpleNamespace(label=label, color=color)
        for label, color in zip(data["labels"], data["colors"])
    ]
    data["proxies"] = proxies
    viewer._tensor_data = data

    dialog = viewer._create_legend_editor_dialog()
    dialog.palette_combo.setCurrentText("plasma")
    dialog.max_items_spin.setValue(2)
    dialog.label_edits[0].setText("Renamed spectrum")
    dialog.color_combos[0].setCurrentIndex(1)
    selected_color = dialog.color_combos[0].selected_color()
    dialog.color_combos[1].setCurrentIndex(0)  # Restore palette-driven color

    plot_calls = []
    customization_signals = []
    option_signals = []
    monkeypatch.setattr(viewer, "_plot", lambda: plot_calls.append(True))
    viewer.spectrumCustomized.connect(
        lambda: customization_signals.append(True))
    viewer.allOptionsSyncChanged.connect(
        lambda state: option_signals.append(state))

    viewer._apply_legend_editor_values(dialog.values())

    assert viewer.cbb_color_palette.currentText() == "plasma"
    assert viewer.spin_max_legend_items.value() == 2
    assert data["labels"][0] == "Renamed spectrum"
    assert proxies[0].label == "Renamed spectrum"
    assert data["colors"][:2] == [selected_color, None]
    assert proxies[0].color == selected_color
    assert proxies[1].color is None
    assert len(customization_signals) == 1
    assert len(option_signals) == 1
    assert len(plot_calls) == 1
    dialog.close()


def test_cancelled_legend_editor_does_not_change_spectra(
        viewer, monkeypatch):
    data = _tensor_data(2)
    proxy = SimpleNamespace(label="Series 1", color=None)
    data["proxies"] = [proxy]
    viewer._tensor_data = data
    dialog = viewer._create_legend_editor_dialog()
    dialog.label_edits[0].setText("Should not be applied")
    dialog.palette_combo.setCurrentText("jet")
    monkeypatch.setattr(dialog, "exec", lambda: QDialog.Rejected)
    monkeypatch.setattr(
        viewer, "_create_legend_editor_dialog", lambda: dialog)

    viewer._open_legend_editor()

    assert data["labels"][0] == "Series 1"
    assert data["colors"][0] is None
    assert proxy.label == "Series 1"
    assert proxy.color is None
    assert viewer.cbb_color_palette.currentText() == "DEFAULT_COLORS"
    dialog.close()


def test_double_click_anywhere_inside_legend_opens_batch_editor(
        viewer, monkeypatch):
    viewer.btn_legend.setChecked(True)
    viewer.set_plot_data(_tensor_data(3))
    bbox = viewer._legend_bbox
    opened = []
    monkeypatch.setattr(
        viewer, "_open_legend_editor", lambda: opened.append(True))

    inside_event = SimpleNamespace(
        dblclick=True,
        x=(bbox.x0 + bbox.x1) / 2,
        y=(bbox.y0 + bbox.y1) / 2,
        inaxes=viewer.ax,
    )
    outside_event = SimpleNamespace(
        dblclick=True,
        x=bbox.x1 + 20,
        y=bbox.y1 + 20,
        inaxes=viewer.ax,
    )

    viewer._on_legend_double_click(inside_event)
    viewer._on_legend_double_click(outside_event)

    assert opened == [True]


def test_heatmap_toggle_and_controls(viewer):
    viewer.show()
    viewer.set_plot_data(_tensor_data(3))

    # Initially heatmap is off
    assert not viewer._heatmap_mode
    assert not viewer.cbb_heatmap_yaxis.isVisible()
    assert not viewer.le_heatmap_ylabel.isVisible()
    assert not viewer.spin_heatmap_interp.isVisible()
    assert viewer.btn_peak.isVisible()
    assert viewer.btn_baseline.isVisible()
    assert viewer.btn_norm.isVisible()
    assert viewer.norm_xmin.isVisible()
    assert viewer.norm_xmax.isVisible()
    assert viewer.btn_bestfit.isVisible()
    assert viewer.shift_panel.isVisible()

    # Toggle heatmap ON
    viewer.btn_heatmap.setChecked(True)
    assert viewer._heatmap_mode
    assert viewer.cbb_heatmap_yaxis.isVisible()
    assert viewer.le_heatmap_ylabel.isVisible()
    assert viewer.spin_heatmap_interp.isVisible()
    assert not viewer.btn_peak.isVisible()
    assert not viewer.btn_baseline.isVisible()
    assert not viewer.btn_eraser.isVisible()
    assert not viewer.btn_norm.isVisible()
    assert not viewer.norm_xmin.isVisible()
    assert not viewer.norm_xmax.isVisible()
    assert not viewer.btn_bestfit.isVisible()
    assert not viewer.shift_panel.isVisible()
    assert viewer._heatmap_colorbar is not None

    # Toggle heatmap OFF
    viewer.btn_heatmap.setChecked(False)
    assert not viewer._heatmap_mode
    assert not viewer.cbb_heatmap_yaxis.isVisible()
    assert not viewer.le_heatmap_ylabel.isVisible()
    assert not viewer.spin_heatmap_interp.isVisible()
    assert viewer.btn_peak.isVisible()
    assert viewer.btn_baseline.isVisible()
    assert viewer.btn_eraser.isVisible()
    assert viewer.btn_norm.isVisible()
    assert viewer.norm_xmin.isVisible()
    assert viewer.norm_xmax.isVisible()
    assert viewer.btn_bestfit.isVisible()
    assert viewer.shift_panel.isVisible()
    assert viewer._heatmap_colorbar is None


def test_bestfit_button_default_state(viewer):
    assert viewer.btn_bestfit.isCheckable()
    assert viewer.btn_bestfit.isChecked()
    state = viewer.get_options_state()
    assert state["bestfit"] is True


def test_legend_outside_option_default_and_toggle(viewer):
    """Test 'Move legend box outside' action and its effect on axes legend placement."""
    assert viewer.act_legend_outside.isCheckable()
    assert viewer.act_legend_outside.isChecked() is False
    assert viewer.get_options_state()["legend_outside"] is False

    viewer.set_plot_data(_tensor_data(3))
    viewer.btn_legend.setChecked(True)

    # By default, legend is located inside axes at top right corner (loc='upper right', code 1)
    legend = viewer.ax.get_legend()
    assert legend is not None
    assert legend._loc == 1

    # Toggle Move legend box outside ON
    viewer.act_legend_outside.setChecked(True)
    assert viewer.act_legend_outside.isChecked() is True
    assert viewer.get_options_state()["legend_outside"] is True

    # Legend is now placed at center left outside the axes (loc=6, bbox_to_anchor x=1.02, y=0.5)
    legend = viewer.ax.get_legend()
    assert legend is not None
    assert legend._loc == 6
    bbox_anchor = legend.get_bbox_to_anchor()
    assert bbox_anchor._bbox.x0 == 1.02
    assert bbox_anchor._bbox.y0 == 0.5

    # Toggle Move legend box outside OFF
    viewer.act_legend_outside.setChecked(False)
    assert viewer.act_legend_outside.isChecked() is False
    assert viewer.get_options_state()["legend_outside"] is False
    legend = viewer.ax.get_legend()
    assert legend._loc == 1


def test_legend_outside_round_trip_through_options_state(viewer):
    """Test legend_outside preserves state across get_options_state and set_options_state."""
    viewer.act_legend_outside.setChecked(True)
    state = viewer.get_options_state()
    assert state["legend_outside"] is True

    viewer.act_legend_outside.setChecked(False)
    assert viewer.act_legend_outside.isChecked() is False

    viewer.set_options_state(state)
    assert viewer.act_legend_outside.isChecked() is True


def test_zoom_button_toggle_and_range_selector_conflict_resolution(viewer):
    """Test that btn_zoom can be toggled off, and range selector activation turns off zoom."""
    # Initially zoom is checked
    assert viewer.btn_zoom.isChecked() is True
    assert viewer.zoom_pan_active is True

    # Clicking btn_zoom toggles it OFF
    viewer.btn_zoom.click()
    assert viewer.btn_zoom.isChecked() is False
    assert viewer.zoom_pan_active is False

    # Clicking btn_zoom again toggles it ON
    viewer.btn_zoom.click()
    assert viewer.btn_zoom.isChecked() is True
    assert viewer.zoom_pan_active is True

    # Activating a range selector automatically turns off zoom to prevent dual-action conflict
    viewer.btn_range_red.setChecked(True)
    assert viewer.btn_range_red.isChecked() is True
    assert viewer.btn_zoom.isChecked() is False
    assert viewer.zoom_pan_active is False

    # User can re-enable zoom if desired while range selectors are active
    viewer.btn_zoom.click()
    assert viewer.btn_zoom.isChecked() is True
    assert viewer.zoom_pan_active is True


def test_norm_range_edited_updates_view(viewer):
    data = _tensor_data(3)
    viewer.set_plot_data(data)
    viewer.btn_norm.setChecked(True)
    viewer.norm_xmin.setText("0.2")
    viewer.norm_xmax.setText("0.8")
    viewer._on_norm_range_edited()
    assert viewer.ax.get_ylim()[1] > 0


def test_compute_shift_steps_with_precomputed_norm(viewer):
    data = _tensor_data(3)
    viewer.set_plot_data(data)
    viewer.slider_y_shift.setValue(50)
    x = data["x"]
    Y = data["y"]
    Y_norm = viewer._get_normalized_y_tensor(x, Y)
    x_step, y_step = viewer._compute_shift_steps(Y_norm=Y_norm)
    assert x_step == 0.0
    assert y_step > 0.0


def test_vectorized_heatmap_interpolation(viewer):
    data = _tensor_data(5)
    viewer.set_plot_data(data)
    viewer.btn_heatmap.setChecked(True)
    viewer.spin_heatmap_interp.setValue(100)
    viewer._plot_heatmap()
    assert viewer._heatmap_colorbar is not None


def test_filename_token_extraction_with_precompiled_regex(viewer):
    fname = "sample_test_300K_4.5mW_01.txt"
    tokens = viewer._extract_filename_tokens(fname)
    assert len(tokens) >= 3
    # Verify (pos, text, num) tuples
    token_dict = {t[1]: t[2] for t in tokens}
    assert token_dict.get("300K") == 300.0
    assert token_dict.get("4.5mW") == 4.5
    assert token_dict.get("01") == 1.0


def test_control_bar_layout_options_and_copy_on_far_right(viewer):
    """Verify that 'Plot Heatmap', '3D View', 'More view options', and 'Copy' sit on the far right of the control bar, preceded by a separator."""
    from PySide6.QtWidgets import QFrame

    assert viewer.btn_options.width() == 30 and viewer.btn_options.height() == 30
    assert viewer.btn_options.iconSize().width() == 22 and viewer.btn_options.iconSize().height() == 22
    assert "More view options" in viewer.btn_options.toolTip()

    assert viewer.btn_copy.width() == 30 and viewer.btn_copy.height() == 30
    assert viewer.btn_copy.iconSize().width() == 22 and viewer.btn_copy.iconSize().height() == 22
    assert "Copy" in viewer.btn_copy.toolTip()

    layout = viewer.control_bar.layout()
    widgets = []
    has_stretch_before_toolbar = False
    toolbar_index = -1
    for i in range(layout.count()):
        item = layout.itemAt(i)
        w = item.widget()
        if w is not None:
            widgets.append(w)
            if w is viewer.lbl_coordinates:
                toolbar_index = i
        else:
            # Spacer / stretch item
            if toolbar_index == -1:
                has_stretch_before_toolbar = True

    # Check right-end placement: Heatmap, 3D View, Gear (Options), Copy, Export
    assert widgets[-1] is viewer.btn_export
    assert widgets[-2] is viewer.btn_copy
    assert widgets[-3] is viewer.btn_options
    assert widgets[-4] is viewer.btn_3d
    assert widgets[-5] is viewer.btn_heatmap
    # Preceded by vertical separator
    assert isinstance(widgets[-6], QFrame)
    assert widgets[-6].frameShape() == QFrame.VLine
    # Stretch is present to push items across the bar
    assert has_stretch_before_toolbar


def test_built_in_live_coordinates_displayed_and_toolbar_hidden(viewer):
    """Verify that matplotlib's native toolbar is hidden, while built-in
    live coordinate display (lbl_coordinates) remains visible, unclipped,
    and updates on cursor hover."""
    import matplotlib.backend_bases as mbb

    viewer.show()

    # Native matplotlib toolbar widget is hidden
    assert viewer.toolbar.isHidden()

    # Built-in live coordinate label is visible with proper dimensions
    assert not viewer.lbl_coordinates.isHidden()
    assert viewer.lbl_coordinates.minimumWidth() >= 180

    # Live coordinate updates work on hover over axes
    event = mbb.MouseEvent("motion_notify_event", viewer.canvas, 100, 100)
    event.inaxes = viewer.ax
    event.xdata = 520.123
    event.ydata = 145.678
    viewer._on_hover(event)
    assert "520" in viewer.lbl_coordinates.text()
    assert "145" in viewer.lbl_coordinates.text()
    assert "520" in viewer.toolbar.locLabel.text()

    # Matplotlib toolbar mouse_move also synchronizes with lbl_coordinates
    event.xdata = 630.456
    event.ydata = 250.789
    viewer.toolbar.mouse_move(event)
    assert "630" in viewer.lbl_coordinates.text()
    assert "250" in viewer.lbl_coordinates.text()

    # Leaving figure canvas clears live coordinates
    leave_event = mbb.LocationEvent("figure_leave_event", viewer.canvas, 0, 0)
    viewer._on_figure_leave(leave_event)
    assert viewer.lbl_coordinates.text() == ""


def test_x_axis_unit_options_include_energy_kev(viewer):
    """Verify that 'Energy (keV)' is included in X-axis unit dropdown options."""
    items = [viewer.cbb_xaxis.itemText(i) for i in range(viewer.cbb_xaxis.count())]
    assert "Energy (keV)" in items


def test_set_xaxis_label_sync_redraw_and_residual(viewer):
    """set_xaxis_label updates combobox, xlabel (and residual), respects emit_sync, and rejects unknown."""
    emitted = []
    viewer.allOptionsSyncChanged.connect(emitted.append)

    data = _fitted_tensor_data()
    viewer.set_plot_data(data)
    viewer.canvas.draw()

    assert viewer.set_xaxis_label("Emission energy (eV)", emit_sync=True) is True
    assert viewer.cbb_xaxis.currentData() == "Emission energy (eV)"
    assert viewer.ax.get_xlabel() == viewer.cbb_xaxis.currentText()
    assert len(emitted) == 1
    assert emitted[-1]["xaxis"] == "Emission energy (eV)"

    # emit_sync=False updates UI and plot without emitting sync signal
    assert viewer.set_xaxis_label("Wavelength (nm)", emit_sync=False) is True
    assert viewer.cbb_xaxis.currentData() == "Wavelength (nm)"
    assert viewer.ax.get_xlabel() == viewer.cbb_xaxis.currentText()
    assert len(emitted) == 1

    # Residual subplot also receives updated X-axis label
    viewer.act_residual.setChecked(True)
    emitted_before = len(emitted)
    assert viewer.set_xaxis_label(r"$2\theta$ (°)", emit_sync=False) is True
    assert viewer.ax_residual is not None
    assert viewer.ax_residual.get_xlabel() == viewer.cbb_xaxis.currentText()
    assert len(emitted) == emitted_before

    # Unknown label returns False and preserves current selection
    assert viewer.set_xaxis_label("Not A Unit", emit_sync=True) is False
    assert viewer.cbb_xaxis.currentData() == r"$2\theta$ (°)"
    assert len(emitted) == emitted_before


def test_spectra_viewer_copy_feedback(viewer):
    """Verify that clicking copy triggers visual checkmark feedback."""
    assert not viewer.btn_copy.icon().isNull()
    viewer._emit_copy()
    # Check that feedback method sets check icon
    viewer._reset_copy_feedback()
    assert not viewer.btn_copy.icon().isNull()


def test_spectra_viewer_range_drag_blitting_clamping_and_release(viewer):
    """Verify range bracket drag prepares blitting, clamps outside Y, skips peak hover, and restores state on release."""
    import matplotlib.backend_bases as mbb

    x = np.linspace(400.0, 800.0, 41)
    y = np.exp(-((x - 600.0) ** 2) / (2.0 * 25.0 ** 2))
    viewer.resize(640, 400)
    viewer.show()
    viewer.set_plot_data(
        {
            "type": "tensor",
            "x": x,
            "y": y[None, :],
            "x0": x,
            "y0": y[None, :],
            "colors": [None],
            "labels": ["spec_0"],
            "fnames": ["spec_0"],
            "proxies": [],
        }
    )
    viewer._toggle_range_selector("red", True)
    viewer.canvas.draw()

    r_min, _ = viewer.range_manager.get_range("red")

    # Dummy fitted line to ensure _on_hover skips peak hit-testing while dragging
    hover_calls = []

    class _DummyLine:
        figure = viewer.figure

        def contains(self, _ev):
            hover_calls.append(True)
            return False, {}

    viewer._fitted_lines = [(_DummyLine(), {"x0": 600.0, "fwhm": 20.0})]

    finished_signals = []
    viewer.range_drag_finished.connect(finished_signals.append)

    px, py = viewer.ax.transData.transform((r_min, 0.5))
    press = mbb.MouseEvent("button_press_event", viewer.canvas, px, py, button=1)
    press.inaxes = viewer.ax
    press.xdata = r_min
    press.ydata = 0.5
    viewer._on_mouse_click(press)

    assert viewer.range_manager.is_dragging() is True
    assert viewer._range_drag_bg is not None
    assert viewer.figure.get_layout_engine() is None
    assert all(a.get_animated() for a in viewer.range_manager.active_artists())

    # Hover during drag must skip fitted-line contains() scan
    hover = mbb.MouseEvent("motion_notify_event", viewer.canvas, px + 5, py)
    hover.inaxes = viewer.ax
    hover.xdata = r_min + 10.0
    hover.ydata = 0.5
    viewer._on_hover(hover)
    assert hover_calls == []

    # Motion vertically outside axes still clamps and updates dragged boundary
    new_x = r_min + 25.0
    px_out, _ = viewer.ax.transData.transform((new_x, 0.5))
    motion = mbb.MouseEvent("motion_notify_event", viewer.canvas, px_out, -20.0)
    motion.inaxes = None
    motion.xdata = None
    motion.ydata = None
    viewer._on_range_drag_motion(motion)
    updated_min, _ = viewer.range_manager.get_range("red")
    assert updated_min == pytest.approx(new_x, abs=2.0)

    # Release restores normal drawing mode, layout engine, and emits range_drag_finished
    release = mbb.MouseEvent("button_release_event", viewer.canvas, px_out, py, button=1)
    viewer._on_range_drag_release(release)
    assert viewer.range_manager.is_dragging() is False
    assert viewer._range_drag_bg is None
    assert viewer.figure.get_layout_engine() is not None
    assert all(not a.get_animated() for a in viewer.range_manager.active_artists())
    assert finished_signals == ["red"]


def _series_data_from_fnames(fnames, colors=None):
    count = len(fnames)
    x = np.linspace(100.0, 500.0, 10)
    y = np.vstack([np.sin(x / 100.0) + i for i in range(count)])
    return {
        "type": "tensor",
        "x": x,
        "y": y,
        "x0": x,
        "y0": y,
        "colors": [None] * count if colors is None else list(colors),
        "labels": list(fnames),
        "fnames": list(fnames),
        "proxies": [],
    }


def test_legend_colorbar_option_replaces_discrete_legend_with_colorbar(viewer):
    """Test colorbar legend mode extracts token bounds, sets label, and toggles back cleanly."""
    fnames = [
        "LNO550_25°C_down",
        "LNO550_100°C_down",
        "LNO550_300°C_down",
        "LNO550_500°C_down",
    ]
    viewer.set_plot_data(_series_data_from_fnames(fnames))

    cb_items = [
        viewer.cbb_colorbar_param.itemText(i)
        for i in range(viewer.cbb_colorbar_param.count())
    ]
    assert "Index" in cb_items
    assert "25°C" in cb_items

    viewer.cbb_color_palette.setCurrentText("jet")
    viewer.cbb_colorbar_param.setCurrentText("25°C")
    viewer.le_colorbar_label.setText("Temperature (°C)")
    viewer.act_legend_colorbar.setChecked(True)

    assert viewer.btn_legend.isChecked() is True
    assert viewer.ax.get_legend() is None
    assert viewer._heatmap_colorbar is not None
    assert viewer._heatmap_colorbar.norm.vmin == pytest.approx(25.0)
    assert viewer._heatmap_colorbar.norm.vmax == pytest.approx(500.0)
    assert viewer._heatmap_colorbar.ax.get_ylabel() == "Temperature (°C)"

    # Toggling colorbar off removes colorbar and restores discrete legend
    viewer.act_legend_colorbar.setChecked(False)
    assert viewer._heatmap_colorbar is None
    assert viewer.ax.get_legend() is not None


def test_legend_colorbar_maps_non_uniform_and_reversed_token_values_to_colors(viewer):
    """Verify spectrum colors follow extracted token values on gradient palettes while keeping overrides."""
    fnames = [
        "LNO550_500°C_down",
        "LNO550_100°C_down",
        "LNO550_25°C_down",
    ]
    viewer.cbb_color_palette.setCurrentText("jet")
    viewer.set_plot_data(_series_data_from_fnames(fnames))
    viewer.cbb_colorbar_param.setCurrentText("500°C")
    viewer.act_legend_colorbar.setChecked(True)

    cmap = mpl.colormaps["jet"]
    norm = mpl.colors.Normalize(vmin=25.0, vmax=500.0)
    expected_colors = [
        mpl.colors.to_hex(cmap(norm(500.0))),
        mpl.colors.to_hex(cmap(norm(100.0))),
        mpl.colors.to_hex(cmap(norm(25.0))),
    ]
    plotted_colors = [
        mpl.colors.to_hex(c) for c in viewer.ax.collections[0].get_colors()
    ]
    assert plotted_colors == expected_colors

    # Custom per-spectrum override continues to take priority
    viewer.set_plot_data(
        _series_data_from_fnames(fnames, colors=[None, "#abcdef", None])
    )
    plotted_with_override = [
        mpl.colors.to_hex(c) for c in viewer.ax.collections[0].get_colors()
    ]
    assert plotted_with_override == [
        expected_colors[0],
        "#abcdef",
        expected_colors[2],
    ]


def test_legend_colorbar_options_round_trip_and_settings_persistence(viewer, settings):
    """Verify legend_colorbar, colorbar_param, and colorbar_label round-trip in options and QSettings."""
    from spectroview.model.m_settings import MSettings

    viewer.act_legend_colorbar.setChecked(True)
    viewer.cbb_colorbar_param.addItem("25°C")
    viewer.cbb_colorbar_param.setCurrentText("25°C")
    viewer.le_colorbar_label.setText("Temperature (°C)")

    state = viewer.get_options_state()
    assert state["legend_colorbar"] is True
    assert state["colorbar_param"] == "25°C"
    assert state["colorbar_label"] == "Temperature (°C)"

    settings.save_view_options(state)
    loaded = MSettings().load_view_options()
    assert loaded["legend_colorbar"] is True
    assert loaded["colorbar_param"] == "25°C"
    assert loaded["colorbar_label"] == "Temperature (°C)"

    viewer.act_legend_colorbar.setChecked(False)
    viewer.cbb_colorbar_param.clear()
    viewer.cbb_colorbar_param.addItem("Index")
    viewer.le_colorbar_label.setText("")

    viewer.set_options_state(loaded)
    assert viewer.act_legend_colorbar.isChecked() is True
    assert viewer.cbb_colorbar_param.currentText() == "25°C"
    assert viewer.le_colorbar_label.text() == "Temperature (°C)"


def test_filename_token_extraction_without_extension_preserves_decimals(viewer):
    """Verify _extract_filename_tokens preserves decimal points when filenames have no extension."""
    fname = "sample_test_300K_4.5mW_01"
    tokens = viewer._extract_filename_tokens(fname)
    token_dict = {t[1]: t[2] for t in tokens}
    assert token_dict.get("300K") == 300.0
    assert token_dict.get("4.5mW") == 4.5
    assert token_dict.get("01") == 1.0


def test_options_menu_two_column_layout_and_colorbar_controls_visibility(viewer):
    """Verify More view options uses a compact 2-column layout and toggles colorbar sub-options."""
    from PySide6.QtWidgets import QFrame

    menu = viewer.options_menu
    assert len(menu.actions()) == 1
    container = menu.actions()[0].defaultWidget()
    v_lines = [
        f for f in container.findChildren(QFrame)
        if f.frameShape() == QFrame.VLine
    ]
    assert len(v_lines) == 1
    assert container.sizeHint().height() < 360

    # Colorbar parameter and label rows are hidden when colorbar mode is unchecked
    assert viewer.chk_legend_colorbar.isChecked() is False
    assert viewer.row_colorbar_param.isHidden() is True
    assert viewer.cbb_colorbar_param.isHidden() is True
    assert viewer.row_colorbar_label.isHidden() is True
    assert viewer.le_colorbar_label.isHidden() is True

    # Show menu to verify real isVisible() transitions when checkbox toggles
    menu.show()
    viewer.chk_legend_colorbar.setChecked(True)
    assert viewer.act_legend_colorbar.isChecked() is True
    assert viewer.row_colorbar_param.isHidden() is False
    assert viewer.cbb_colorbar_param.isVisible() is True
    assert viewer.row_colorbar_label.isHidden() is False
    assert viewer.le_colorbar_label.isVisible() is True

    viewer.chk_legend_colorbar.setChecked(False)
    assert viewer.act_legend_colorbar.isChecked() is False
    assert viewer.row_colorbar_param.isHidden() is True
    assert viewer.cbb_colorbar_param.isVisible() is False
    assert viewer.row_colorbar_label.isHidden() is True
    assert viewer.le_colorbar_label.isVisible() is False

    # set_options_state syncs menu checkboxes and conditional colorbar rows
    state_on = viewer.get_options_state()
    state_on["legend_colorbar"] = True
    state_on["grid"] = True
    viewer.set_options_state(state_on)
    assert viewer.chk_legend_colorbar.isChecked() is True
    assert viewer.chk_grid.isChecked() is True
    assert viewer.row_colorbar_param.isHidden() is False
    assert viewer.row_colorbar_label.isHidden() is False

    state_off = viewer.get_options_state()
    state_off["legend_colorbar"] = False
    state_off["grid"] = False
    viewer.set_options_state(state_off)
    assert viewer.chk_legend_colorbar.isChecked() is False
    assert viewer.chk_grid.isChecked() is False
    assert viewer.row_colorbar_param.isHidden() is True
    assert viewer.row_colorbar_label.isHidden() is True
    menu.close()


def test_colorbar_parameter_persists_across_dynamic_spectra_list_selections(viewer):
    """Verify selected colorbar parameter token slot/pattern persists across dynamic selection changes."""
    first_batch = [
        "LNO550_206R_incell_0deg_30sx4_500°C_down",
        "LNO550_206R_incell_0deg_30sx4_450°C_down",
        "LNO550_206R_incell_0deg_30sx4_400°C_down",
    ]
    viewer.set_plot_data(_series_data_from_fnames(first_batch))
    viewer.cbb_color_palette.setCurrentText("jet")
    viewer.act_legend_colorbar.setChecked(True)
    viewer.cbb_colorbar_param.setCurrentText("500°C")

    assert viewer._heatmap_colorbar is not None
    assert viewer._heatmap_colorbar.norm.vmin == pytest.approx(400.0)
    assert viewer._heatmap_colorbar.norm.vmax == pytest.approx(500.0)

    # Select a different subset where the first spectrum has 25°C instead of 500°C
    second_batch = [
        "LNO550_206R_incell_0deg_30sx4_25°C_down",
        "LNO550_206R_incell_0deg_30sx4_100°C_down",
        "LNO550_206R_incell_0deg_30sx4_300°C_down",
    ]
    viewer.set_plot_data(_series_data_from_fnames(second_batch))

    assert viewer.cbb_colorbar_param.currentText() == "25°C"
    assert viewer.cbb_colorbar_param.currentData() == 5
    assert viewer._heatmap_colorbar is not None
    assert viewer._heatmap_colorbar.norm.vmin == pytest.approx(25.0)
    assert viewer._heatmap_colorbar.norm.vmax == pytest.approx(300.0)

    # Simulate momentary empty selection before selecting another batch
    viewer.set_plot_data(None)
    third_batch = [
        "LNO550_206R_incell_0deg_30sx4_150°C_down",
        "LNO550_206R_incell_0deg_30sx4_250°C_down",
    ]
    viewer.set_plot_data(_series_data_from_fnames(third_batch))

    assert viewer.cbb_colorbar_param.currentText() == "150°C"
    assert viewer.cbb_colorbar_param.currentData() == 5
    assert viewer._heatmap_colorbar is not None
    assert viewer._heatmap_colorbar.norm.vmin == pytest.approx(150.0)
    assert viewer._heatmap_colorbar.norm.vmax == pytest.approx(250.0)


def test_3d_view_toggle_and_controls(viewer):
    """Verify btn_3d sits next to btn_heatmap and cleanly switches toolbar state and Axes3D."""
    viewer.show()
    viewer.set_plot_data(_tensor_data(3))

    layout = viewer.control_bar.layout()
    widgets = [layout.itemAt(i).widget() for i in range(layout.count()) if layout.itemAt(i).widget() is not None]
    idx_hm = widgets.index(viewer.btn_heatmap)
    assert widgets[idx_hm + 1] is viewer.btn_3d

    # Initially standard 2D mode
    assert not viewer._3d_mode
    assert viewer.ax.name == "rectilinear"
    assert viewer.zoom_pan_active is True
    assert viewer.btn_zoom.isVisible()

    # Toggle 3D mode ON
    viewer.btn_3d.setChecked(True)
    assert viewer._3d_mode is True
    assert viewer.ax.name == "3d"
    assert viewer.zoom_pan_active is False
    assert not viewer.btn_zoom.isChecked()
    assert not viewer.btn_zoom.isVisible()
    assert not viewer.btn_peak.isVisible()
    assert not viewer.btn_baseline.isVisible()
    assert not viewer.btn_eraser.isVisible()
    assert not viewer.shift_panel.isVisible()
    assert viewer.btn_norm.isVisible()
    assert viewer.btn_bestfit.isVisible()
    assert viewer.cbb_heatmap_yaxis.isVisible()
    assert viewer.le_heatmap_ylabel.isVisible()
    assert not viewer.spin_heatmap_interp.isVisible()

    # Toggle 3D mode OFF -> restores Standard 2D mode
    viewer.btn_3d.setChecked(False)
    assert viewer._3d_mode is False
    assert viewer.ax.name == "rectilinear"
    assert viewer.zoom_pan_active is True
    assert viewer.btn_zoom.isChecked()
    assert viewer.btn_zoom.isVisible()
    assert viewer.btn_peak.isVisible()
    assert viewer.btn_baseline.isVisible()
    assert viewer.btn_eraser.isVisible()
    assert viewer.shift_panel.isVisible()
    assert not viewer.cbb_heatmap_yaxis.isVisible()
    assert not viewer.le_heatmap_ylabel.isVisible()


def test_heatmap_and_3d_mode_mutual_exclusivity(viewer):
    """Verify Standard <-> Heatmap <-> 3D transitions keep modes mutually exclusive and clean."""
    viewer.show()
    viewer.set_plot_data(_tensor_data(4))

    # Standard -> Heatmap
    viewer.btn_heatmap.setChecked(True)
    assert viewer._heatmap_mode is True
    assert viewer._3d_mode is False
    assert viewer.btn_heatmap.isChecked()
    assert not viewer.btn_3d.isChecked()
    assert viewer.ax.name == "rectilinear"
    assert viewer._heatmap_colorbar is not None

    # Heatmap -> 3D
    viewer.btn_3d.setChecked(True)
    assert viewer._3d_mode is True
    assert viewer._heatmap_mode is False
    assert viewer.btn_3d.isChecked()
    assert not viewer.btn_heatmap.isChecked()
    assert viewer.ax.name == "3d"
    assert viewer._heatmap_colorbar is None

    # 3D -> Heatmap
    viewer.btn_heatmap.setChecked(True)
    assert viewer._heatmap_mode is True
    assert viewer._3d_mode is False
    assert viewer.btn_heatmap.isChecked()
    assert not viewer.btn_3d.isChecked()
    assert viewer.ax.name == "rectilinear"
    assert viewer._heatmap_colorbar is not None
    assert viewer.btn_zoom.isVisible()
    assert viewer.spin_heatmap_interp.isVisible()

    # Heatmap -> Standard
    viewer.btn_heatmap.setChecked(False)
    assert viewer._heatmap_mode is False
    assert viewer._3d_mode is False
    assert viewer.ax.name == "rectilinear"
    assert viewer._heatmap_colorbar is None
    assert viewer.shift_panel.isVisible()


def test_3d_view_rendering_modes_and_interactive_rotation(viewer):
    """Verify 3D rendering (uniform/ragged, line/dot, norm, tokens, themes), rotation, zoom, rescale, and options round-trip."""
    import matplotlib.backend_bases as mbb

    viewer.resize(640, 420)
    viewer.show()

    fnames = [
        "sample_25°C_run",
        "sample_100°C_run",
        "sample_300°C_run",
    ]
    viewer.set_plot_data(_series_data_from_fnames(fnames))
    viewer.btn_3d.setChecked(True)
    viewer.canvas.draw()

    assert viewer.ax.name == "3d"
    assert any(isinstance(c, FastLine3DCollection) for c in viewer.ax.collections)

    # Filename Y-axis token extraction
    viewer.cbb_heatmap_yaxis.setCurrentText("25°C")
    ylim = viewer.ax.get_ylim3d()
    assert min(ylim) <= 25.0 + 1e-6
    assert max(ylim) >= 300.0 - 1e-6

    # Normalization scales Z max to 1.0
    viewer.btn_norm.setChecked(True)
    viewer.canvas.draw()
    assert viewer.ax.get_zlim3d()[1] == pytest.approx(1.0, rel=1e-2)
    viewer.btn_norm.setChecked(False)

    # Dot plot style and Dark Mode
    from spectroview.i18n import set_combo_by_data_or_text
    viewer.cbb_plotstyle.setCurrentText("dot")
    set_combo_by_data_or_text(viewer.cbb_theme, "Dark Mode")
    viewer.canvas.draw()
    assert len(viewer.ax.collections) >= 1

    # Ragged tensor_list and single-spectrum 3D rendering
    ragged = {
        "type": "tensor_list",
        "x": [np.linspace(100.0, 300.0, 10), np.linspace(150.0, 400.0, 15)],
        "y": [np.ones(10) * 5.0, np.ones(15) * 10.0],
        "x0": [np.linspace(100.0, 300.0, 10), np.linspace(150.0, 400.0, 15)],
        "y0": [np.ones(10) * 5.0, np.ones(15) * 10.0],
        "colors": [None, None],
        "labels": ["Ragged 1", "Ragged 2"],
        "fnames": ["ragged_1.txt", "ragged_2.txt"],
        "proxies": [],
    }
    viewer.cbb_plotstyle.setCurrentText("line")
    viewer.set_plot_data(ragged)
    viewer.canvas.draw()
    assert any(isinstance(c, FastLine3DCollection) for c in viewer.ax.collections)

    viewer.set_plot_data(_tensor_data(1))
    viewer.canvas.draw()
    assert viewer.ax.name == "3d"

    # Interactive mouse drag rotation changes elev / azim
    viewer.set_plot_data(_tensor_data(4))
    viewer.canvas.draw()
    init_elev = viewer.ax.elev
    init_azim = viewer.ax.azim

    press = mbb.MouseEvent("button_press_event", viewer.canvas, 200, 200, button=1)
    press.inaxes = viewer.ax
    press.xdata, press.ydata = 0.0, 0.0
    viewer.canvas.callbacks.process("button_press_event", press)

    move = mbb.MouseEvent("motion_notify_event", viewer.canvas, 270, 240, button=1)
    move.inaxes = viewer.ax
    move.xdata, move.ydata = 0.25, 0.15
    viewer.canvas.callbacks.process("motion_notify_event", move)

    release = mbb.MouseEvent("button_release_event", viewer.canvas, 270, 240, button=1)
    release.inaxes = viewer.ax
    viewer.canvas.callbacks.process("button_release_event", release)

    assert (viewer.ax.elev != init_elev) or (viewer.ax.azim != init_azim)

    # Scroll wheel adjusts zlim
    zlim_before = viewer.ax.get_zlim3d()
    scroll = mbb.MouseEvent("scroll_event", viewer.canvas, 200, 200, step=-1)
    scroll.inaxes = viewer.ax
    viewer._on_scroll(scroll)
    zlim_after = viewer.ax.get_zlim3d()
    assert zlim_after[1] > zlim_before[1]

    # Rescale restores default camera angles and limits
    viewer._rescale()
    assert viewer.ax.elev == pytest.approx(viewer._default_3d_elev)
    assert viewer.ax.azim == pytest.approx(viewer._default_3d_azim)
    assert viewer.ax.get_zlim3d()[1] < zlim_after[1]

    # Options state round-trip
    state_3d = viewer.get_options_state()
    assert state_3d["view_3d"] is True
    assert state_3d["heatmap"] is False

    viewer.btn_3d.setChecked(False)
    assert viewer._3d_mode is False
    assert viewer.ax.name == "rectilinear"

    viewer.set_options_state(state_3d)
    assert viewer.btn_3d.isChecked() is True
    assert viewer._3d_mode is True
    assert viewer.ax.name == "3d"


def test_spectra_viewer_package_exports_and_submodules():
    """Verify spectra_viewer package public exports and submodule availability."""
    from spectroview.view.components import spectra_viewer
    from spectroview.view.components.spectra_viewer import (
        common,
        v_interactions,
        v_plot_1d,
        v_plot_3d,
        v_plot_heatmap,
        v_spectra_legend_editor,
        v_spectra_viewer,
    )

    for name in spectra_viewer.__all__:
        assert hasattr(spectra_viewer, name)

    assert hasattr(common, "get_colors_for_palette")
    assert hasattr(v_plot_1d, "SpectraPlot1DMixin")
    assert hasattr(v_plot_heatmap, "SpectraHeatmapMixin")
    assert hasattr(v_plot_3d, "SpectraPlot3DMixin")
    assert hasattr(v_plot_3d, "FastLine3DCollection")
    assert hasattr(v_spectra_legend_editor, "SpectraLegendEditorDialog")
    assert hasattr(v_spectra_legend_editor, "SpectrumColorComboBox")
    assert hasattr(v_spectra_legend_editor, "SpectraLegendMixin")
    assert hasattr(v_interactions, "SpectraInteractionMixin")
    assert hasattr(v_spectra_viewer, "VSpectraViewer")


def test_peak_toolbar_icon_has_plus_sign(viewer):
    """Verify Peak icon SVG template renders a peak curve with a top-right '+' sign."""
    from spectroview.view.theme.icons_svg import _SVG_TEMPLATES

    peak_svg = _SVG_TEMPLATES["peak"]
    assert '<line x1="19" x2="19" y1="3" y2="9"/>' in peak_svg
    assert '<line x1="16" x2="22" y1="6" y2="6"/>' in peak_svg
    assert not viewer.btn_peak.icon().isNull()
    assert not viewer.btn_peak.icon().pixmap(22, 22).isNull()


def test_cosmic_ray_eraser_flow_erase_undo_and_validate(viewer):
    """Verify cosmic-ray eraser toggles, erases a spike, supports undo, and emits validation signal."""
    import matplotlib.backend_bases as mbb

    x = np.linspace(100.0, 200.0, 21)
    y = np.ones_like(x) * 10.0
    y[10] = 500.0  # Cosmic-ray spike at x = 150.0
    data = {
        "type": "tensor",
        "x": x,
        "y": y[None, :].copy(),
        "x0": x,
        "y0": y[None, :].copy(),
        "colors": [None],
        "labels": ["spec_0"],
        "fnames": ["spec_0.txt"],
        "proxies": [],
    }
    viewer.set_plot_data(data)

    erased_events = []
    validated_events = []
    viewer.cosmicRayErased.connect(lambda idx, arr: erased_events.append((idx, arr.copy())))
    viewer.cosmicRayValidated.connect(lambda: validated_events.append(True))

    viewer.show()
    viewer.btn_eraser.setChecked(True)
    assert viewer._erase_mode is True
    assert viewer.zoom_pan_active is False
    assert viewer.btn_erase_undo.isVisible() is True
    assert viewer.btn_erase_undo.isEnabled() is False
    assert viewer.btn_erase_validate.isVisible() is True

    press = mbb.MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    press.inaxes = viewer.ax
    press.xdata = 145.0
    press.ydata = 10.0
    viewer._erase_on_press(press)
    assert viewer._erase_drag_start_x == 145.0

    motion = mbb.MouseEvent("motion_notify_event", viewer.canvas, 120, 100, button=1)
    motion.inaxes = viewer.ax
    motion.xdata = 155.0
    motion.ydata = 10.0
    viewer._erase_on_motion(motion)
    assert viewer._erase_highlight is not None

    release = mbb.MouseEvent("button_release_event", viewer.canvas, 120, 100, button=1)
    release.inaxes = viewer.ax
    release.xdata = 155.0
    release.ydata = 10.0
    viewer._erase_on_release(release)

    assert viewer._erase_highlight is None
    assert viewer.btn_erase_undo.isEnabled() is True
    assert len(erased_events) == 1
    assert erased_events[0][0] == 0
    assert viewer._tensor_data["y"][0][10] < 50.0

    # Undo restores the spike locally AND emits cosmicRayErased to keep model in sync
    viewer._erase_undo()
    assert viewer.btn_erase_undo.isEnabled() is False
    assert viewer._tensor_data["y"][0][10] == pytest.approx(500.0)
    assert len(erased_events) == 2
    assert erased_events[1][0] == 0
    assert erased_events[1][1][10] == pytest.approx(500.0)

    # Validate clears history, emits cosmicRayValidated, and exits eraser mode
    viewer._erase_validate()
    assert len(validated_events) == 1
    assert viewer._erase_mode is False
    assert viewer.btn_eraser.isChecked() is False
    assert viewer.zoom_pan_active is True


def test_interactive_peak_finding_and_dragging(viewer):
    """Verify _find_peak_at_position, _on_drag_peak, and _on_release_drag emit expected signals."""
    import matplotlib.backend_bases as mbb

    x = np.linspace(400.0, 600.0, 21)
    y = np.exp(-((x - 500.0) ** 2) / (2.0 * 10.0 ** 2)) * 100.0
    data = {
        "type": "tensor",
        "x": x,
        "y": y[None, :],
        "x0": x,
        "y0": y[None, :],
        "colors": [None],
        "labels": ["spec_0"],
        "fnames": ["spec_0.txt"],
        "proxies": [],
        "fit_models": [
            {
                "peak_models": {
                    "0": {
                        "Gaussian": {
                            "x0": {"value": 500.0, "vary": True},
                            "ampli": {"value": 100.0, "vary": True},
                            "fwhm": {"value": 20.0, "vary": True},
                        }
                    }
                },
                "peak_labels": ["Peak1"],
            }
        ],
    }
    viewer.resize(640, 400)
    viewer.show()
    viewer.set_plot_data(data)
    viewer.canvas.draw()

    found = viewer._find_peak_at_position(500.0, 50.0)
    assert found is not None
    assert found[1]["peak_label"] == "Peak1"

    dragged = []
    finished = []
    viewer.peak_dragged.connect(lambda nx, ny: dragged.append((nx, ny)))
    viewer.peak_drag_finished.connect(lambda: finished.append(True))

    viewer.btn_peak.click()
    assert viewer.btn_peak.isChecked() is True
    assert viewer.zoom_pan_active is False

    px, py = viewer.ax.transData.transform((500.0, 80.0))
    press = mbb.MouseEvent("button_press_event", viewer.canvas, px, py, button=1)
    press.inaxes = viewer.ax
    press.xdata = 500.0
    press.ydata = 80.0
    viewer._on_mouse_click(press)
    assert viewer._dragging_peak is not None

    drag = mbb.MouseEvent("motion_notify_event", viewer.canvas, px + 10, py + 5, button=1)
    drag.inaxes = viewer.ax
    drag.xdata = 520.0
    drag.ydata = 120.0
    viewer._on_drag_peak(drag)

    assert dragged == [(520.0, 120.0)]
    pdict = viewer._tensor_data["fit_models"][0]["peak_models"]["0"]["Gaussian"]
    assert pdict["x0"]["value"] == 520.0
    assert pdict["ampli"]["value"] == 120.0

    release = mbb.MouseEvent("button_release_event", viewer.canvas, px + 10, py + 5, button=1)
    viewer._on_release_drag(release)
    assert finished == [True]
    assert viewer._dragging_peak is None


def test_3d_and_1d_log_scale_emit_no_nonpositive_limit_warnings(viewer, recwarn):
    """Verify switching to Log scale in 1D and 3D modes with <=0 data emits no Matplotlib limit UserWarnings."""
    x = np.linspace(100.0, 200.0, 10)
    y = np.vstack([
        np.linspace(-2.0, 10.0, 10),
        np.linspace(0.0, 20.0, 10),
    ])
    data = {
        "type": "tensor",
        "x": x,
        "y": y,
        "x0": x,
        "y0": y,
        "colors": [None, None],
        "labels": ["s1", "s2"],
        "fnames": ["s1.txt", "s2.txt"],
        "proxies": [],
    }

    viewer.resize(640, 420)
    viewer.show()
    viewer.set_plot_data(data)
    viewer.canvas.draw()

    recwarn.clear()
    # 1D Log scale with existing non-positive ylim from Linear mode
    viewer.cbb_yscale.setCurrentText("Log")
    viewer.canvas.draw()
    assert viewer.ax.get_yscale() == "log"

    # Switch to 3D mode while Log scale is active
    viewer.btn_3d.setChecked(True)
    viewer.canvas.draw()
    assert viewer.ax.name == "3d"
    assert viewer.ax.get_zscale() == "log"

    # Toggle Linear -> Log while already in 3D mode
    viewer.cbb_yscale.setCurrentText("Linear")
    viewer.canvas.draw()
    viewer.cbb_yscale.setCurrentText("Log")
    viewer.canvas.draw()
    assert viewer.ax.get_zscale() == "log"

    nonpos_warnings = [
        str(w.message)
        for w in recwarn
        if issubclass(w.category, UserWarning)
        and "Attempt to set non-positive" in str(w.message)
    ]
    assert nonpos_warnings == []


def test_line_width_default_and_step(viewer):
    """Verify Line width spinbox defaults to 0.75 with a 0.25 step size."""
    assert viewer.spin_lw.value() == pytest.approx(0.75)
    assert viewer.spin_lw.singleStep() == pytest.approx(0.25)
    assert viewer.get_options_state()["lw"] == pytest.approx(0.75)


def test_baseline_line_style_color_and_follows_line_width(viewer):
    """Verify baseline renders as a dashed fg_color line matching spin_lw."""
    import matplotlib.colors as mcolors
    from spectroview.i18n import set_combo_by_data_or_text

    data = _tensor_data(1)
    data["y_baseline"] = np.full_like(data["x"], 0.2)[None, :]
    set_combo_by_data_or_text(viewer.cbb_theme, "Light Mode")
    viewer.set_plot_data(data)

    bl_lines = [ln for ln in viewer.ax.get_lines() if ln.get_label() == "baseline"]
    assert len(bl_lines) == 1
    assert bl_lines[0].get_linestyle() == "--"
    assert bl_lines[0].get_linewidth() == pytest.approx(0.75)
    assert mcolors.to_hex(bl_lines[0].get_color()) == "#000000"

    # Changing "Line width" updates the baseline width dynamically
    viewer.spin_lw.setValue(2.0)
    bl_lines = [ln for ln in viewer.ax.get_lines() if ln.get_label() == "baseline"]
    assert len(bl_lines) == 1
    assert bl_lines[0].get_linewidth() == pytest.approx(2.0)

    # Dark Mode uses the light plot foreground so the dashed baseline stays visible
    set_combo_by_data_or_text(viewer.cbb_theme, "Dark Mode")
    bl_lines = [ln for ln in viewer.ax.get_lines() if ln.get_label() == "baseline"]
    assert len(bl_lines) == 1
    assert bl_lines[0].get_linestyle() == "--"
    assert bl_lines[0].get_linewidth() == pytest.approx(2.0)
    r, g, b = mcolors.to_rgb(bl_lines[0].get_color())
    assert (r + g + b) / 3.0 > 0.7


def test_yscale_button_default_and_layout_position(viewer):
    """Verify btn_yscale_log defaults to unchecked (Linear) above btn_average and btn_eraser."""
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    assert viewer.btn_yscale_log.isCheckable()
    assert not viewer.btn_yscale_log.isChecked()
    assert combo_data_or_text(viewer.cbb_yscale) == "Linear"
    assert viewer.get_options_state()["yscale"] == "Linear"

    shift_layout = viewer.shift_panel.layout()
    assert shift_layout.itemAt(0).widget() is viewer.btn_yscale_log
    assert shift_layout.itemAt(1).widget() is viewer.btn_average
    assert shift_layout.itemAt(2).widget() is viewer.btn_eraser


def test_yscale_button_and_combobox_bidirectional_sync(viewer):
    """Verify clicking btn_yscale_log and changing cbb_yscale stay bidirectionally synchronized."""
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    x = np.linspace(100.0, 200.0, 10)
    y = np.vstack([np.linspace(1.0, 10.0, 10), np.linspace(2.0, 20.0, 10)])
    data = {
        "type": "tensor",
        "x": x,
        "y": y,
        "x0": x,
        "y0": y,
        "colors": [None, None],
        "labels": ["s1", "s2"],
        "fnames": ["s1.txt", "s2.txt"],
        "proxies": [],
    }
    viewer.set_plot_data(data)

    emitted = []
    viewer.allOptionsSyncChanged.connect(lambda state: emitted.append(state["yscale"]))

    # Button click -> Log
    viewer.btn_yscale_log.click()
    assert viewer.btn_yscale_log.isChecked() is True
    assert combo_data_or_text(viewer.cbb_yscale) == "Log"
    assert viewer.get_options_state()["yscale"] == "Log"
    assert viewer.ax.get_yscale() == "log"
    assert emitted == ["Log"]

    # Button click -> Linear
    viewer.btn_yscale_log.click()
    assert viewer.btn_yscale_log.isChecked() is False
    assert combo_data_or_text(viewer.cbb_yscale) == "Linear"
    assert viewer.get_options_state()["yscale"] == "Linear"
    assert viewer.ax.get_yscale() == "linear"
    assert emitted == ["Log", "Linear"]

    # Combobox -> Log syncs button without duplicate signal emission
    emitted.clear()
    set_combo_by_data_or_text(viewer.cbb_yscale, "Log")
    assert viewer.btn_yscale_log.isChecked() is True
    assert viewer.ax.get_yscale() == "log"
    assert emitted == ["Log"]

    # Combobox -> Linear syncs button
    set_combo_by_data_or_text(viewer.cbb_yscale, "Linear")
    assert viewer.btn_yscale_log.isChecked() is False
    assert viewer.ax.get_yscale() == "linear"
    assert emitted == ["Log", "Linear"]


def test_yscale_set_options_state_and_cross_viewer_sync(qapp):
    """Verify set_options_state and allOptionsSyncChanged synchronize btn_yscale_log across viewers."""
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    v1 = VSpectraViewer()
    v2 = VSpectraViewer()
    try:
        v1.allOptionsSyncChanged.connect(v2.set_options_state)
        v2.allOptionsSyncChanged.connect(v1.set_options_state)

        v1.btn_yscale_log.click()
        assert v2.btn_yscale_log.isChecked() is True
        assert combo_data_or_text(v2.cbb_yscale) == "Log"

        v2.set_options_state({"yscale": "Linear"})
        assert v2.btn_yscale_log.isChecked() is False
        assert combo_data_or_text(v2.cbb_yscale) == "Linear"

        v2.btn_yscale_log.click()
        assert v1.btn_yscale_log.isChecked() is True
        assert combo_data_or_text(v1.cbb_yscale) == "Log"
    finally:
        v1.close()
        v2.close()


def test_yscale_sync_under_translated_language(viewer):
    """Verify Y-scale button and combobox remain synced under non-English i18n (e.g. zh)."""
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text, get_language, set_language

    prev_lang = get_language()
    try:
        set_language("zh", persist=False)
        viewer.btn_yscale_log.setChecked(True)
        assert combo_data_or_text(viewer.cbb_yscale) == "Log"
        assert viewer.get_options_state()["yscale"] == "Log"

        idx_linear = viewer.cbb_yscale.findData("Linear")
        assert idx_linear >= 0
        viewer.cbb_yscale.setCurrentIndex(idx_linear)
        assert viewer.btn_yscale_log.isChecked() is False
        assert viewer.get_options_state()["yscale"] == "Linear"
    finally:
        set_language(prev_lang, persist=False)


def test_yscale_button_mode_visibility_and_theme(viewer):
    """Verify btn_yscale_log visibility in Heatmap/3D modes and icon refresh on theme changes."""
    viewer.show()
    viewer.set_plot_data(_tensor_data(3))

    assert viewer.btn_yscale_log.isVisible()

    viewer.btn_heatmap.setChecked(True)
    assert not viewer.btn_yscale_log.isVisible()

    viewer.btn_heatmap.setChecked(False)
    assert viewer.btn_yscale_log.isVisible()

    viewer.btn_3d.setChecked(True)
    assert not viewer.btn_yscale_log.isVisible()

    viewer.btn_3d.setChecked(False)
    assert viewer.btn_yscale_log.isVisible()

    viewer.apply_global_theme("light")
    assert not viewer.btn_yscale_log.icon().isNull()
    viewer.apply_global_theme("dark")
    assert not viewer.btn_yscale_log.icon().isNull()


def _ragged_tensor_list(count):
    xs = [np.linspace(10.0, 20.0 + i, 5 + i) for i in range(count)]
    ys = [np.linspace(1.0, 2.0, 5 + i) + i for i in range(count)]
    return {
        "type": "tensor_list",
        "x": xs,
        "y": ys,
        "x0": [arr.copy() for arr in xs],
        "y0": [arr.copy() + 0.5 for arr in ys],
        "colors": [None] * count,
        "labels": [f"Ragged {i + 1}" for i in range(count)],
        "fnames": [f"ragged_{i + 1}.txt" for i in range(count)],
        "proxies": [],
    }


@pytest.mark.parametrize("data_kind", ["tensor", "tensor_list"])
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("plot_style", ["line", "dot"])
def test_xy_shift_sliders_shift_all_spectra_including_first(
    viewer, data_kind, count, plot_style
):
    """Verify X/Y sliders apply 1-based (i + 1) * step offsets to all spectra, raw overlays, and dot/line styles."""
    from spectroview.i18n import set_combo_by_data_or_text

    data = _tensor_data(count) if data_kind == "tensor" else _ragged_tensor_list(count)
    viewer.act_raw.setChecked(True)
    set_combo_by_data_or_text(viewer.cbb_plotstyle, plot_style)
    viewer.set_plot_data(data)

    x_orig = [
        data["x"][i] if data_kind == "tensor_list" else data["x"]
        for i in range(count)
    ]
    y_orig = [data["y"][i] for i in range(count)]
    x0_orig = [
        data["x0"][i] if data_kind == "tensor_list" else data["x0"]
        for i in range(count)
    ]
    y0_orig = [data["y0"][i] for i in range(count)]

    viewer.slider_y_shift.setValue(40)
    viewer.slider_x_shift.setValue(25)
    x_step, y_step = viewer._compute_shift_steps()
    assert x_step > 0.0
    assert y_step > 0.0

    if plot_style == "line":
        main_segs = viewer.ax.collections[0].get_segments()
        raw_segs = viewer.ax.collections[1].get_segments()
        assert len(main_segs) == count
        assert len(raw_segs) == count
        for i in range(count):
            np.testing.assert_allclose(main_segs[i][:, 0], x_orig[i] + (i + 1) * x_step)
            np.testing.assert_allclose(main_segs[i][:, 1], y_orig[i] + (i + 1) * y_step)
            np.testing.assert_allclose(raw_segs[i][:, 0], x0_orig[i] + (i + 1) * x_step)
            np.testing.assert_allclose(raw_segs[i][:, 1], y0_orig[i] + (i + 1) * y_step)
    else:
        offsets = viewer.ax.collections[0].get_offsets()
        cursor = 0
        for i in range(count):
            n_pts = len(x_orig[i])
            pts = offsets[cursor : cursor + n_pts]
            np.testing.assert_allclose(pts[:, 0], x_orig[i] + (i + 1) * x_step)
            np.testing.assert_allclose(pts[:, 1], y_orig[i] + (i + 1) * y_step)
            cursor += n_pts
        raw_segs = viewer.ax.collections[1].get_segments()
        assert len(raw_segs) == count
        for i in range(count):
            np.testing.assert_allclose(raw_segs[i][:, 0], x0_orig[i] + (i + 1) * x_step)
            np.testing.assert_allclose(raw_segs[i][:, 1], y0_orig[i] + (i + 1) * y_step)

    # Resetting sliders to 0 restores original coordinates
    viewer.slider_y_shift.setValue(0)
    viewer.slider_x_shift.setValue(0)
    if plot_style == "line":
        restored_segs = viewer.ax.collections[0].get_segments()
        for i in range(count):
            np.testing.assert_allclose(restored_segs[i][:, 0], x_orig[i])
            np.testing.assert_allclose(restored_segs[i][:, 1], y_orig[i])
    else:
        restored_offsets = viewer.ax.collections[0].get_offsets()
        cursor = 0
        for i in range(count):
            n_pts = len(x_orig[i])
            pts = restored_offsets[cursor : cursor + n_pts]
            np.testing.assert_allclose(pts[:, 0], x_orig[i])
            np.testing.assert_allclose(pts[:, 1], y_orig[i])
            cursor += n_pts


def test_xy_shift_sliders_align_first_spectrum_overlays(viewer):
    """Verify baseline, bestfit, and residual overlays on spectrum 0 shift by +1 * step."""
    data = _tensor_data(3)
    x = data["x"]
    y_base = np.vstack([np.full_like(x, 0.2 + 0.1 * i) for i in range(3)])
    y_bestfit = np.vstack([x + i + 0.5 for i in range(3)])
    data["y_baseline"] = y_base
    data["y_bestfit"] = y_bestfit

    viewer.btn_bestfit.setChecked(True)
    viewer.act_residual.setChecked(True)
    viewer.set_plot_data(data)

    viewer.slider_x_shift.setValue(30)
    viewer.slider_y_shift.setValue(50)
    x_step, y_step = viewer._compute_shift_steps()
    assert x_step > 0.0
    assert y_step > 0.0

    # Exclude empty legend proxy Line2D artists; main axes overlays per spectrum: baseline, bestfit
    lines = [ln for ln in viewer.ax.get_lines() if len(ln.get_xdata()) > 0]
    assert len(lines) == 6  # 2 overlays * 3 spectra (residual moved to ax_residual)

    # Spectrum 0 overlays (indices 0, 1) must match (+1 * x_step, +1 * y_step)
    np.testing.assert_allclose(lines[0].get_xdata(), x + x_step)
    np.testing.assert_allclose(lines[0].get_ydata(), y_base[0] + y_step)
    np.testing.assert_allclose(lines[1].get_xdata(), x + x_step)
    np.testing.assert_allclose(lines[1].get_ydata(), y_bestfit[0] + y_step)

    # Dedicated residual axes carries horizontal X-shift but stays centered at Y = 0
    assert viewer.ax_residual is not None
    res_lines = [ln for ln in viewer.ax_residual.get_lines() if ln.get_zorder() == 2]
    assert len(res_lines) == 3
    for i in range(3):
        np.testing.assert_allclose(res_lines[i].get_xdata(), x + (i + 1) * x_step)
        np.testing.assert_allclose(res_lines[i].get_ydata(), data["y"][i] - y_bestfit[i])


def test_xy_shift_sliders_auto_rescale_and_preserve_zoom_on_other_redraws(viewer):
    """Verify X/Y sliders auto-rescale axes (including log scale) while other redraws keep zoom."""
    import warnings

    data = _tensor_data(3)
    # Use strictly positive values so log scale test is valid
    data["y"] = data["y"] + 1.0
    data["y0"] = data["y0"] + 1.0
    viewer.set_plot_data(data)

    orig_xlim = viewer.ax.get_xlim()
    orig_ylim = viewer.ax.get_ylim()

    # Moving Y slider expands ylim to enclose both first and last shifted spectra
    viewer.slider_y_shift.setValue(60)
    x_step, y_step = viewer._compute_shift_steps()
    assert x_step == 0.0
    assert y_step > 0.0
    shifted_ylim = viewer.ax.get_ylim()
    expected_y_min = float(np.min(data["y"][0])) + y_step
    expected_y_max = float(np.max(data["y"][-1])) + 3 * y_step
    assert shifted_ylim[0] <= expected_y_min
    assert shifted_ylim[1] >= expected_y_max
    assert shifted_ylim[1] > orig_ylim[1]

    # Moving X slider expands xlim to enclose both first and last shifted spectra
    viewer.slider_x_shift.setValue(50)
    x_step, y_step = viewer._compute_shift_steps()
    assert x_step > 0.0
    shifted_xlim = viewer.ax.get_xlim()
    expected_x_min = float(np.min(data["x"])) + x_step
    expected_x_max = float(np.max(data["x"])) + 3 * x_step
    assert shifted_xlim[0] <= expected_x_min
    assert shifted_xlim[1] >= expected_x_max
    assert shifted_xlim[1] > orig_xlim[1]

    # Log Y-scale mode rescales cleanly without Matplotlib warnings
    viewer.btn_yscale_log.setChecked(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        viewer.slider_y_shift.setValue(80)
    nonpos_warnings = [
        w for w in caught if "non-positive" in str(w.message)
    ]
    assert nonpos_warnings == []
    assert viewer.ax.get_yscale() == "log"
    assert viewer.ax.get_ylim()[0] > 0

    # Resetting sliders back to 0 shrinks limits back to original linear bounds
    viewer.btn_yscale_log.setChecked(False)
    viewer.slider_y_shift.setValue(0)
    viewer.slider_x_shift.setValue(0)
    assert viewer.ax.get_xlim() == pytest.approx(orig_xlim)
    assert viewer.ax.get_ylim() == pytest.approx(orig_ylim)

    # Non-slider redraws (e.g. toggling Grid) must still preserve custom zoom limits
    custom_xlim = (0.25, 0.75)
    custom_ylim = (1.5, 2.5)
    viewer.ax.set_xlim(custom_xlim)
    viewer.ax.set_ylim(custom_ylim)
    viewer.act_grid.setChecked(True)
    assert viewer.ax.get_xlim() == pytest.approx(custom_xlim)
    assert viewer.ax.get_ylim() == pytest.approx(custom_ylim)


def test_shift_panel_elements_fit_without_clipping_or_overlap(qapp):
    """Verify right-side shift_panel controls fit inside bounds without clipping or overlap in a QSplitter."""
    from PySide6.QtWidgets import QSplitter, QWidget

    splitter = QSplitter(Qt.Vertical)
    viewer = VSpectraViewer()
    viewer.setMinimumHeight(200)
    bottom = QWidget()
    bottom.setMinimumHeight(150)
    splitter.addWidget(viewer)
    splitter.addWidget(bottom)

    try:
        splitter.show()
        cases = [
            (320, False),
            (374, False),
            (374, True),
            (530, False),
            (530, True),
        ]
        for top_height, eraser_active in cases:
            viewer.btn_eraser.setChecked(eraser_active)
            splitter.resize(800, top_height + 250)
            splitter.setSizes([top_height, 250])
            qapp.processEvents()

            panel = viewer.shift_panel
            panel_rect = panel.contentsRect()
            lay = panel.layout()
            for idx in range(lay.count()):
                w = lay.itemAt(idx).widget()
                if w is not None and w.isVisible():
                    geo = w.geometry()
                    assert geo.top() >= panel_rect.top()
                    assert geo.bottom() <= panel_rect.bottom()

            sy_geo = viewer.slider_y_shift.geometry()
            sx_geo = viewer.slider_x_shift.geometry()
            assert sy_geo.bottom() < sx_geo.top()
            assert 24 <= sy_geo.height() <= 120
            assert 24 <= sx_geo.height() <= 120
            if top_height == 530:
                min_expected = 100 if eraser_active else 120
                assert sy_geo.height() >= min_expected
                assert sx_geo.height() >= min_expected
    finally:
        splitter.close()


def _two_peak_fit_data(with_fit_models: bool = True):
    """Build single-spectrum payload with two Gaussian peaks for fill_peak_area tests."""
    x = np.linspace(400.0, 600.0, 51)
    p1 = 80.0 * np.exp(-((x - 470.0) ** 2) / (2.0 * 10.0 ** 2))
    p2 = 50.0 * np.exp(-((x - 530.0) ** 2) / (2.0 * 12.0 ** 2))
    y = p1 + p2 + 5.0
    data = {
        "type": "tensor",
        "x": x,
        "y": y[None, :].copy(),
        "x0": x,
        "y0": y[None, :].copy(),
        "colors": [None],
        "labels": ["spec_0"],
        "fnames": ["spec_0.txt"],
        "proxies": [],
        "y_bestfit": (p1 + p2)[None, :],
    }
    if with_fit_models:
        data["fit_models"] = [
            {
                "peak_models": {
                    "0": {
                        "Gaussian": {
                            "x0": {"value": 470.0, "vary": True},
                            "ampli": {"value": 80.0, "vary": True},
                            "fwhm": {"value": 23.548, "vary": True},
                        }
                    },
                    "1": {
                        "Gaussian": {
                            "x0": {"value": 530.0, "vary": True},
                            "ampli": {"value": 50.0, "vary": True},
                            "fwhm": {"value": 28.258, "vary": True},
                        }
                    },
                },
                "peak_labels": ["Peak1", "Peak2"],
            }
        ]
    else:
        data["y_peaks"] = [p1[None, :], p2[None, :]]
    return data


def test_fill_peak_area_default_and_menu_height(viewer):
    """Verify Bestfit curve colorful and Fill peak area default to checked and keep the menu compact."""
    assert viewer.act_bestfit_colorful.isChecked() is True
    assert viewer.chk_bestfit_colorful.isChecked() is True
    assert viewer.act_fill_peak_area.isChecked() is True
    assert viewer.chk_fill_peak_area.isChecked() is True
    state = viewer.get_options_state()
    assert state["bestfit_colorful"] is True
    assert state["fill_peak_area"] is True
    container = viewer.options_menu.actions()[0].defaultWidget()
    assert container.sizeHint().height() < 360


@pytest.mark.parametrize("with_fit_models", [True, False])
def test_fill_peak_area_1d_rendering_colors_shift_and_log(viewer, with_fit_models, recwarn):
    """Verify 1D filled peak areas render cleanly for smooth and discrete peaks, monochrome, bestfit off, shifts, and log scale."""
    import matplotlib.collections as mcoll
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from spectroview import PLOT_POLICY_LIGHT

    data = _two_peak_fit_data(with_fit_models=with_fit_models)
    viewer.set_plot_data(data)

    # On by default: draws 2 matching PolyCollections immediately
    polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
    assert len(polys) == 2

    # Toggle checkbox OFF -> syncs action and clears PolyCollections
    viewer.chk_fill_peak_area.setChecked(False)
    assert viewer.act_fill_peak_area.isChecked() is False
    polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
    assert polys == []

    # Toggle checkbox ON -> syncs action and draws 2 matching PolyCollections
    viewer.chk_fill_peak_area.setChecked(True)
    assert viewer.act_fill_peak_area.isChecked() is True
    polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
    assert len(polys) == 2

    peak_lines = [line for line, _info in viewer._fitted_lines]
    assert len(peak_lines) == 2
    with plt.style.context(PLOT_POLICY_LIGHT):
        for poly, line in zip(polys, peak_lines):
            assert poly.get_alpha() == pytest.approx(0.25)
            assert poly.get_linewidth()[0] == pytest.approx(0.0)
            assert poly.get_zorder() == 1
            expected_rgba = mcolors.to_rgba(line.get_color(), alpha=0.25)
            np.testing.assert_allclose(poly.get_facecolor()[0], expected_rgba, atol=1e-6)

        # Monochrome mode when Bestfit curve colorful is unchecked
        viewer.act_bestfit_colorful.setChecked(False)
        polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
        assert len(polys) == 2
        fg_rgba = mcolors.to_rgba(plt.rcParams.get("axes.labelcolor", "black"), alpha=0.25)
        for poly in polys:
            np.testing.assert_allclose(poly.get_facecolor()[0], fg_rgba, atol=1e-6)
        viewer.act_bestfit_colorful.setChecked(True)

    # Waterfall X/Y shift aligns fill polygon vertices with peak curve
    viewer.slider_x_shift.setValue(20)
    viewer.slider_y_shift.setValue(30)
    x_step, y_step = viewer._compute_shift_steps()
    assert x_step > 0.0 and y_step > 0.0
    polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
    assert len(polys) == 2
    verts0 = polys[0].get_paths()[0].vertices
    np.testing.assert_allclose(verts0[:, 0].min(), data["x"].min() + x_step, atol=1e-6)
    np.testing.assert_allclose(verts0[:, 1].min(), y_step, atol=1e-3)
    viewer.slider_x_shift.setValue(0)
    viewer.slider_y_shift.setValue(0)

    # Log Y-scale produces no non-positive limit warnings
    recwarn.clear()
    viewer.cbb_yscale.setCurrentText("Log")
    viewer.canvas.draw()
    nonpos_warnings = [
        str(w.message)
        for w in recwarn
        if issubclass(w.category, UserWarning)
        and "Attempt to set non-positive" in str(w.message)
    ]
    assert nonpos_warnings == []
    viewer.cbb_yscale.setCurrentText("Linear")

    # Hiding bestfit hides both peak lines and fills
    viewer.btn_bestfit.setChecked(False)
    polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
    assert polys == []


def test_fill_peak_area_3d_rendering_and_log_scale(viewer, recwarn):
    """Verify 3D mode renders Poly3DCollection peak ribbons when fill_peak_area is enabled."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    viewer.resize(640, 420)
    viewer.show()
    viewer.set_plot_data(_two_peak_fit_data(with_fit_models=True))
    viewer.btn_3d.setChecked(True)
    viewer.canvas.draw()

    # On by default: Poly3DCollection drawn immediately
    polys_default = [c for c in viewer.ax.collections if isinstance(c, Poly3DCollection)]
    assert len(polys_default) == 1
    assert polys_default[0].get_alpha() == pytest.approx(0.25)

    viewer.act_fill_peak_area.setChecked(False)
    viewer.canvas.draw()
    polys_off = [c for c in viewer.ax.collections if isinstance(c, Poly3DCollection)]
    assert polys_off == []

    viewer.act_fill_peak_area.setChecked(True)
    viewer.canvas.draw()
    polys_on = [c for c in viewer.ax.collections if isinstance(c, Poly3DCollection)]
    assert len(polys_on) == 1
    assert polys_on[0].get_alpha() == pytest.approx(0.25)

    # Log Z-scale produces no non-positive limit warnings
    recwarn.clear()
    viewer.cbb_yscale.setCurrentText("Log")
    viewer.canvas.draw()
    nonpos_warnings = [
        str(w.message)
        for w in recwarn
        if issubclass(w.category, UserWarning)
        and "Attempt to set non-positive" in str(w.message)
    ]
    assert nonpos_warnings == []


def test_fill_peak_area_persistence_and_cross_viewer_sync(qapp, settings):
    """Verify fill_peak_area persists via MSettings and syncs across VSpectraViewer instances."""
    from spectroview.model.m_settings import MSettings

    v1 = VSpectraViewer()
    v2 = VSpectraViewer()
    try:
        v1.allOptionsSyncChanged.connect(v2.set_options_state)
        v2.allOptionsSyncChanged.connect(v1.set_options_state)

        v1.chk_fill_peak_area.setChecked(False)
        assert v2.act_fill_peak_area.isChecked() is False
        assert v2.chk_fill_peak_area.isChecked() is False

        state = v1.get_options_state()
        assert state["fill_peak_area"] is False
        settings.save_view_options(state)
        reloaded = MSettings().load_view_options()
        assert reloaded["fill_peak_area"] is False

        v2.act_fill_peak_area.setChecked(True)
        assert v1.act_fill_peak_area.isChecked() is True
        assert v1.chk_fill_peak_area.isChecked() is True

        v1.set_options_state(reloaded)
        assert v1.act_fill_peak_area.isChecked() is False
        assert v1.chk_fill_peak_area.isChecked() is False
    finally:
        v1.close()
        v2.close()


def test_spectra_viewer_export_button(viewer):
    """Verify btn_export initialization, empty warning, dialog launch, retheme round-trip, and theme icons."""
    from unittest.mock import MagicMock, patch
    from PySide6.QtWidgets import QDialog
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    assert hasattr(viewer, "btn_export")
    assert not viewer.btn_export.icon().isNull()
    assert not viewer.btn_export.isCheckable()
    assert viewer.btn_export.width() == 30 and viewer.btn_export.height() == 30

    # No data -> warning notification, no dialog
    viewer._tensor_data = None
    with patch(
        "spectroview.view.components.spectra_viewer.v_spectra_viewer.show_notification"
    ) as mock_notify, patch(
        "spectroview.view.components.spectra_viewer.v_spectra_viewer.VFigureExportDialog"
    ) as mock_dialog_cls:
        viewer.btn_export.click()
        mock_notify.assert_called_once()
        mock_dialog_cls.assert_not_called()

    # With data -> launches VFigureExportDialog with expected stem & retheme callback
    data = _tensor_data(1)
    data["fnames"] = ["sample_01.txt"]
    viewer.set_plot_data(data)

    mock_dialog = MagicMock()
    mock_dialog.exec.return_value = QDialog.DialogCode.Accepted
    with patch(
        "spectroview.view.components.spectra_viewer.v_spectra_viewer.VFigureExportDialog",
        return_value=mock_dialog,
    ) as mock_dialog_cls:
        viewer.btn_export.click()
        mock_dialog_cls.assert_called_once()
        kwargs = mock_dialog_cls.call_args.kwargs
        assert kwargs["default_filename_stem"] == "sample_01"
        assert kwargs["title_key"] == "Export Figure"
        retheme_cb = kwargs["retheme_callback"]
        mock_dialog.exec.assert_called_once()

    # Retheme callback toggles cleanly and clears _is_copying
    orig_theme = combo_data_or_text(viewer.cbb_theme)
    retheme_cb("dark")
    assert combo_data_or_text(viewer.cbb_theme) == "Dark Mode"
    assert viewer._is_copying is False
    retheme_cb("light")
    assert combo_data_or_text(viewer.cbb_theme) == "Light Mode"
    assert viewer._is_copying is False
    set_combo_by_data_or_text(viewer.cbb_theme, orig_theme)

    # Heatmap and 3D stems
    data_multi = _tensor_data(2)
    data_multi["map_name"] = "wafer_map.wdf"
    viewer.set_plot_data(data_multi)
    viewer._heatmap_mode = True
    with patch(
        "spectroview.view.components.spectra_viewer.v_spectra_viewer.VFigureExportDialog",
        return_value=mock_dialog,
    ) as mock_dialog_cls:
        viewer.btn_export.click()
        assert mock_dialog_cls.call_args.kwargs["default_filename_stem"] == "wafer_map_heatmap"
    viewer._heatmap_mode = False
    viewer._3d_mode = True
    with patch(
        "spectroview.view.components.spectra_viewer.v_spectra_viewer.VFigureExportDialog",
        return_value=mock_dialog,
    ) as mock_dialog_cls:
        viewer.btn_export.click()
        assert mock_dialog_cls.call_args.kwargs["default_filename_stem"] == "wafer_map_3d"
    viewer._3d_mode = False

    viewer._reset_export_feedback()
    viewer.apply_global_theme("dark")
    assert not viewer.btn_export.icon().isNull()
    viewer.apply_global_theme("light")
    assert not viewer.btn_export.icon().isNull()


def test_cosmic_ray_eraser_cancel_escape_and_tool_restoration(viewer):
    """Unvalidated exit (uncheck or Escape) rolls back erasures and restores exact prior tool state."""
    import matplotlib.backend_bases as mbb
    from PySide6.QtGui import QKeyEvent

    x = np.linspace(100.0, 200.0, 21)
    y = np.ones_like(x) * 10.0
    y[10] = 500.0
    viewer.set_plot_data({
        "type": "tensor",
        "x": x,
        "y": y[None, :].copy(),
        "x0": x,
        "y0": y[None, :].copy(),
        "colors": [None],
        "labels": ["spec_0"],
        "fnames": ["spec_0.txt"],
        "proxies": [],
    })

    erased_events = []
    cancelled_events = []
    viewer.cosmicRayErased.connect(lambda idx, arr: erased_events.append((idx, arr.copy())))
    viewer.cosmicRayCancelled.connect(lambda: cancelled_events.append(True))

    # Start with NO tool checked (user toggled Zoom off)
    viewer.btn_zoom.click()
    assert not viewer.btn_zoom.isChecked()
    assert viewer.zoom_pan_active is False

    viewer.btn_eraser.setChecked(True)
    press = mbb.MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    press.inaxes = viewer.ax
    press.xdata = 145.0
    press.ydata = 10.0
    viewer._erase_on_press(press)

    # Escape mid-drag cancels only the active drag, keeping erase mode active
    esc_event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    viewer.keyPressEvent(esc_event)
    assert viewer._erase_mode is True
    assert viewer._erase_drag_start_x is None

    # Perform an erasure, test Ctrl+Z undo, then perform another erasure and exit without validating
    viewer._erase_on_press(press)
    release = mbb.MouseEvent("button_release_event", viewer.canvas, 120, 100, button=1)
    release.inaxes = viewer.ax
    release.xdata = 155.0
    release.ydata = 10.0
    viewer._erase_on_release(release)
    assert viewer._tensor_data["y"][0][10] == pytest.approx(10.0)

    undo_key = mbb.KeyEvent("key_press_event", viewer.canvas, "ctrl+z")
    viewer._erase_on_key_press(undo_key)
    assert viewer._tensor_data["y"][0][10] == pytest.approx(500.0)

    # Erase again and press Escape with no active drag -> rolls back and exits erase mode
    viewer._erase_on_press(press)
    viewer._erase_on_release(release)
    assert viewer._tensor_data["y"][0][10] == pytest.approx(10.0)

    viewer.keyPressEvent(esc_event)
    assert viewer._erase_mode is False
    assert viewer.btn_eraser.isChecked() is False
    assert viewer._tensor_data["y"][0][10] == pytest.approx(500.0)
    assert len(cancelled_events) == 1
    assert erased_events[-1][1][10] == pytest.approx(500.0)
    # Prior "no tool checked" state is preserved (Zoom is NOT forced back on)
    assert not viewer.btn_zoom.isChecked()
    assert viewer.zoom_pan_active is False


def test_cosmic_ray_eraser_exclusivity_with_tools_and_range_brackets(viewer):
    """Eraser is mutually exclusive with Peak/Baseline/Zoom buttons and blocks range-bracket drags."""
    import matplotlib.backend_bases as mbb

    x = np.linspace(100.0, 200.0, 21)
    y = np.ones_like(x) * 10.0
    y[10] = 500.0
    viewer.set_plot_data({
        "type": "tensor",
        "x": x,
        "y": y[None, :].copy(),
        "x0": x,
        "y0": y[None, :].copy(),
        "colors": [None],
        "labels": ["spec_0"],
        "fnames": ["spec_0.txt"],
        "proxies": [],
    })

    # 1) Peak active -> entering Eraser visually unchecks Peak; exiting restores Peak
    viewer.btn_peak.click()
    assert viewer.btn_peak.isChecked()
    viewer.btn_eraser.setChecked(True)
    assert not viewer.btn_peak.isChecked()
    viewer.btn_eraser.setChecked(False)
    assert viewer.btn_peak.isChecked()
    assert viewer.zoom_pan_active is False

    # 2) Clicking Zoom while Eraser is active cleanly exits Eraser and enables Zoom
    viewer.btn_eraser.setChecked(True)
    assert viewer._erase_mode is True
    viewer.btn_zoom.click()
    assert viewer._erase_mode is False
    assert not viewer.btn_eraser.isChecked()
    assert viewer.btn_zoom.isChecked()
    assert viewer.zoom_pan_active is True

    # 3) Active RGB range bracket cannot hijack clicks/cursor during Erase mode
    viewer.btn_range_red.setChecked(True)
    viewer.btn_eraser.setChecked(True)
    assert viewer._erase_mode is True
    press = mbb.MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    press.inaxes = viewer.ax
    press.xdata = float(viewer.range_manager.selectors["red"].x_min)
    press.ydata = 10.0
    assert viewer._handle_range_mouse_press(press) is False
    assert viewer._handle_range_hover(press) is False

    # Toggling another range selector on while erasing deactivates the eraser
    viewer.btn_range_blue.setChecked(True)
    assert viewer._erase_mode is False
    assert not viewer.btn_eraser.isChecked()


def test_cosmic_ray_eraser_colorbar_axes_edge_spikes_xshift_and_multispectrum(viewer):
    """Verify secondary-axes release clamping, boundary/sub-sample spikes, X-shift, and multi-spectrum target."""
    import matplotlib.backend_bases as mbb

    # 1) Boundary spikes (index 0 and index N-1) + sub-sample narrow click + colorbar release clamping
    x = np.linspace(100.0, 200.0, 21)  # step = 5.0
    y = np.ones_like(x) * 10.0
    y[0] = 400.0   # Left-edge spike at 100.0
    y[10] = 450.0  # Interior spike at 150.0
    y[-1] = 500.0  # Right-edge spike at 200.0

    viewer.act_legend_colorbar.setChecked(True)
    viewer.btn_legend.setChecked(True)
    viewer.set_plot_data({
        "type": "tensor",
        "x": x,
        "y": y[None, :].copy(),
        "x0": x,
        "y0": y[None, :].copy(),
        "colors": [None],
        "labels": ["spec_0"],
        "fnames": ["spec_0.txt"],
        "proxies": [],
    })
    viewer.canvas.draw()
    assert viewer._heatmap_colorbar is not None
    cbar_ax = viewer._heatmap_colorbar.ax

    viewer.btn_eraser.setChecked(True)

    # Left-edge spike at index 0 (100.0)
    p0 = mbb.MouseEvent("button_press_event", viewer.canvas, 10, 10, button=1)
    p0.inaxes, p0.xdata, p0.ydata = viewer.ax, 99.0, 10.0
    r0 = mbb.MouseEvent("button_release_event", viewer.canvas, 12, 10, button=1)
    r0.inaxes, r0.xdata, r0.ydata = viewer.ax, 101.0, 10.0
    viewer._erase_on_press(p0)
    viewer._erase_on_release(r0)
    assert viewer._tensor_data["y"][0][0] == pytest.approx(10.0)

    # Sub-sample narrow click near 150.0 (between 149.2 and 149.4, no sample inside [149.2, 149.4] -> snaps to 150.0)
    ps = mbb.MouseEvent("button_press_event", viewer.canvas, 50, 50, button=1)
    ps.inaxes, ps.xdata, ps.ydata = viewer.ax, 149.2, 10.0
    rs = mbb.MouseEvent("button_release_event", viewer.canvas, 51, 50, button=1)
    rs.inaxes, rs.xdata, rs.ydata = viewer.ax, 149.4, 10.0
    viewer._erase_on_press(ps)
    viewer._erase_on_release(rs)
    assert viewer._tensor_data["y"][0][10] == pytest.approx(10.0)

    # Drag starting at 198.0 inside main ax and releasing over the colorbar axes (xdata=0.3 on cbar_ax)
    cbar_bbox = cbar_ax.get_window_extent(viewer.canvas.get_renderer())
    cbar_px = float(0.5 * (cbar_bbox.x0 + cbar_bbox.x1))
    cbar_py = float(0.5 * (cbar_bbox.y0 + cbar_bbox.y1))
    pc = mbb.MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    pc.inaxes, pc.xdata, pc.ydata = viewer.ax, 198.0, 10.0
    rc = mbb.MouseEvent("button_release_event", viewer.canvas, cbar_px, cbar_py, button=1)
    rc.inaxes, rc.xdata, rc.ydata = cbar_ax, 0.3, 0.5
    viewer._erase_on_press(pc)
    viewer._erase_on_release(rc)
    # Right-edge spike at 200.0 is erased cleanly, and interior points (e.g. 120.0..190.0) were NOT wiped!
    assert viewer._tensor_data["y"][0][-1] == pytest.approx(10.0)
    np.testing.assert_allclose(viewer._tensor_data["y"][0], 10.0)
    viewer._erase_validate()

    # 2) Multi-spectrum + X-shift: spec_0 is flat (10.0), spec_1 has spike (600.0 at x=150.0)
    y0 = np.ones_like(x) * 10.0
    y1 = np.ones_like(x) * 20.0
    y1[10] = 600.0
    viewer.slider_x_shift.setValue(20)  # +20% of range (100.0) = +20.0 per slot -> slot 1 shifted by +40.0 (spike at 190.0)
    viewer.set_plot_data({
        "type": "tensor_list",
        "x": [x.copy(), x.copy()],
        "y": [y0.copy(), y1.copy()],
        "x0": [x.copy(), x.copy()],
        "y0": [y0.copy(), y1.copy()],
        "colors": [None, None],
        "labels": ["s0", "s1"],
        "fnames": ["s0.txt", "s1.txt"],
        "proxies": [],
    })

    erased_slots = []
    viewer.cosmicRayErased.connect(lambda idx, arr: erased_slots.append((idx, arr.copy())))
    viewer.btn_eraser.setChecked(True)

    # Drag across visually shifted spike of slot 1 at x_axes = 190.0 (150.0 + 2 * 20.0)
    pm = mbb.MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    pm.inaxes, pm.xdata, pm.ydata = viewer.ax, 186.0, 300.0
    rm = mbb.MouseEvent("button_release_event", viewer.canvas, 110, 100, button=1)
    rm.inaxes, rm.xdata, rm.ydata = viewer.ax, 194.0, 300.0
    viewer._erase_on_press(pm)
    viewer._erase_on_release(rm)

    assert len(erased_slots) == 1
    assert erased_slots[0][0] == 1  # Slot 1 targeted, slot 0 untouched
    np.testing.assert_allclose(viewer._tensor_data["y"][0], 10.0)
    assert viewer._tensor_data["y"][1][10] == pytest.approx(20.0)

    # Switching plot data clears history so Undo cannot apply s1's array onto a new spectrum
    y_new = np.ones(15) * 5.0
    viewer.set_plot_data({
        "type": "tensor",
        "x": np.linspace(50.0, 120.0, 15),
        "y": y_new[None, :].copy(),
        "x0": np.linspace(50.0, 120.0, 15),
        "y0": y_new[None, :].copy(),
        "colors": [None],
        "labels": ["new"],
        "fnames": ["new.txt"],
        "proxies": [],
    })
    assert viewer._erase_history == []
    assert viewer.btn_erase_undo.isEnabled() is False
    viewer._erase_undo()
    np.testing.assert_allclose(viewer._tensor_data["y"][0], 5.0)


def test_average_button_properties_visibility_and_theme(viewer):
    """Verify btn_average defaults, placement, mode visibility, auto-reset, and theme refresh."""
    viewer.show()
    viewer.set_plot_data(_tensor_data(3))

    assert viewer.btn_average.isCheckable()
    assert not viewer.btn_average.isChecked()
    assert viewer.btn_average.toolTip() == "Average selected spectra"
    assert viewer.btn_average.isVisible()

    # Entering Heatmap auto-unchecks and hides btn_average
    viewer.btn_average.setChecked(True)
    assert viewer._average_mode is True
    viewer.btn_heatmap.setChecked(True)
    assert not viewer.btn_average.isVisible()
    assert not viewer.btn_average.isChecked()
    assert viewer._average_mode is False

    viewer.btn_heatmap.setChecked(False)
    assert viewer.btn_average.isVisible()

    # Entering 3D view auto-unchecks and hides btn_average
    viewer.btn_average.setChecked(True)
    assert viewer._average_mode is True
    viewer.btn_3d.setChecked(True)
    assert not viewer.btn_average.isVisible()
    assert not viewer.btn_average.isChecked()
    assert viewer._average_mode is False

    viewer.btn_3d.setChecked(False)
    assert viewer.btn_average.isVisible()

    viewer.apply_global_theme("light")
    assert not viewer.btn_average.icon().isNull()
    viewer.apply_global_theme("dark")
    assert not viewer.btn_average.icon().isNull()


def test_average_spectrum_tensor_and_tensor_list_math(viewer):
    """Verify exact mean, min/max contours/fill, norm scaling, log clamping, N=1, reversed X, and NaNs."""
    from spectroview.viewmodel.common.spectral_utils import (
        compute_average_spectrum_minmax,
        compute_average_spectrum_stats,
    )

    # Uniform 2D tensor with 2, 3, and 10 spectra
    x = np.linspace(100.0, 500.0, 21)
    for count in (2, 3, 10):
        Y = np.vstack([(i + 1) * np.sin(x / 100.0) + 0.5 * i for i in range(count)])
        viewer.set_plot_data({
            "type": "tensor",
            "x": x.copy(),
            "y": Y.copy(),
            "x0": x.copy(),
            "y0": Y.copy(),
            "colors": [None] * count,
            "labels": [f"S{i}" for i in range(count)],
            "fnames": [f"s{i}.txt" for i in range(count)],
            "proxies": [],
        })
        if not viewer.btn_average.isChecked():
            viewer.btn_average.setChecked(True)

        mean_expected = np.mean(Y, axis=0, dtype=np.float64)
        min_expected = np.min(Y, axis=0)
        max_expected = np.max(Y, axis=0)

        assert len(viewer.ax.lines) == 3
        assert len(viewer.ax.collections) == 1
        assert viewer.ax.collections[0].get_alpha() == pytest.approx(0.20)
        line_mean, line_upper, line_lower = viewer.ax.lines
        np.testing.assert_allclose(line_mean.get_xdata(), x)
        np.testing.assert_allclose(line_mean.get_ydata(), mean_expected)
        np.testing.assert_allclose(line_upper.get_ydata(), max_expected)
        np.testing.assert_allclose(line_lower.get_ydata(), min_expected)
        assert line_upper.get_linestyle() == "-"
        assert line_lower.get_linestyle() == "-"
        assert line_upper.get_linewidth() == pytest.approx(0.75)
        assert line_lower.get_linewidth() == pytest.approx(0.75)
        assert line_mean.get_color().upper() == "#0066CC"
        assert line_mean.get_linewidth() >= 1.5
        legend = viewer.ax.get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == [
            f"Average Spectrum (n={count})",
            "Min–Max envelope",
        ]
        assert not viewer.btn_legend.isChecked()

    # Normalization scales mean, min, and max contours by the same divisor
    Y_norm_test = np.vstack([np.linspace(10.0, 20.0, 21), np.linspace(30.0, 60.0, 21)])
    viewer.set_plot_data({
        "type": "tensor",
        "x": x.copy(),
        "y": Y_norm_test.copy(),
        "x0": x.copy(),
        "y0": Y_norm_test.copy(),
        "colors": [None, None],
        "labels": ["A", "B"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    viewer.btn_norm.setChecked(True)
    mean_raw = np.mean(Y_norm_test, axis=0)
    min_raw = np.min(Y_norm_test, axis=0)
    max_raw = np.max(Y_norm_test, axis=0)
    scale = 1.0 / float(np.max(mean_raw))
    np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), mean_raw * scale)
    np.testing.assert_allclose(viewer.ax.lines[1].get_ydata(), max_raw * scale)
    np.testing.assert_allclose(viewer.ax.lines[2].get_ydata(), min_raw * scale)
    viewer.btn_norm.setChecked(False)

    # Log Y-scale clamps non-positive lower contour safely
    Y_log_test = np.vstack([np.full(21, -2.0), np.full(21, 10.0)])
    viewer.set_plot_data({
        "type": "tensor",
        "x": x.copy(),
        "y": Y_log_test.copy(),
        "x0": x.copy(),
        "y0": Y_log_test.copy(),
        "colors": [None, None],
        "labels": ["A", "B"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    viewer.btn_yscale_log.setChecked(True)
    assert viewer.ax.get_yscale() == "log"
    assert np.all(viewer.ax.lines[2].get_ydata() > 0.0)
    viewer.btn_yscale_log.setChecked(False)

    # Single spectrum (N=1) draws only the curve without contours or fill band
    y_single = np.linspace(2.0, 12.0, 21)
    viewer.set_plot_data({
        "type": "tensor_list",
        "x": [x.copy()],
        "y": [y_single.copy()],
        "x0": [x.copy()],
        "y0": [y_single.copy()],
        "colors": [None],
        "labels": ["Only"],
        "fnames": ["only.txt"],
        "proxies": [],
    })
    assert len(viewer.ax.lines) == 1
    assert len(viewer.ax.collections) == 0
    np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), y_single)
    assert [t.get_text() for t in viewer.ax.get_legend().get_texts()] == [
        "Average Spectrum (n=1)"
    ]

    # Reversed X-axis alignment & NaN handling in min/max and stats helpers
    y_a = np.array([1.0, 2.0, np.nan, 4.0])
    y_b = np.array([3.0, 4.0, 6.0, 8.0])
    x_a = np.array([10.0, 20.0, 30.0, 40.0])
    x_b_rev = x_a[::-1].copy()
    x_mm, y_mm_avg, y_min, y_max, n_mm, err_mm = compute_average_spectrum_minmax(
        [x_a, x_b_rev], [y_a, y_b[::-1]]
    )
    assert err_mm is None
    assert n_mm == 2
    np.testing.assert_allclose(x_mm, x_a)
    np.testing.assert_allclose(y_mm_avg, np.array([2.0, 3.0, 6.0, 6.0]))
    np.testing.assert_allclose(y_min, np.array([1.0, 2.0, 6.0, 4.0]))
    np.testing.assert_allclose(y_max, np.array([3.0, 4.0, 6.0, 8.0]))

    x_avg, y_avg, y_std, n_cnt, err = compute_average_spectrum_stats(
        [x_a, x_b_rev], [y_a, y_b[::-1]]
    )
    assert err is None
    assert n_cnt == 2
    np.testing.assert_allclose(x_avg, x_a)
    np.testing.assert_allclose(y_avg, np.array([2.0, 3.0, 6.0, 6.0]))
    np.testing.assert_allclose(y_std, np.array([1.0, 1.0, 0.0, 2.0]))


def test_average_spectrum_edge_cases_empty_and_incompatible_axes(viewer, monkeypatch):
    """Verify graceful handling of empty, mismatched-length, and shifted spectral axes."""
    import spectroview.view.components.spectra_viewer.v_plot_1d as plot_1d_mod
    import spectroview.view.components.spectra_viewer.v_spectra_viewer as viewer_mod

    notices = []
    monkeypatch.setattr(
        viewer_mod, "show_notification", lambda msg, **kw: notices.append(msg)
    )
    monkeypatch.setattr(
        plot_1d_mod, "show_notification", lambda msg, **kw: notices.append(msg)
    )

    # Empty selection (None)
    viewer.set_plot_data(None)
    viewer.btn_average.setChecked(True)
    assert len(viewer.ax.lines) == 0
    assert any("No spectra selected" in m for m in notices)

    # Empty list payload
    viewer.set_plot_data([])
    assert len(viewer.ax.lines) == 0

    # Mismatched point counts
    viewer.set_plot_data({
        "type": "tensor_list",
        "x": [np.linspace(100, 500, 5), np.linspace(100, 500, 8)],
        "y": [np.ones(5), np.ones(8)],
        "x0": [np.linspace(100, 500, 5), np.linspace(100, 500, 8)],
        "y0": [np.ones(5), np.ones(8)],
        "colors": [None, None],
        "labels": ["a", "b"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    assert len(viewer.ax.lines) == 0
    assert "incompatible" in viewer.ax.get_title().lower()

    # Mismatched len(x) != len(y)
    viewer.set_plot_data({
        "type": "tensor",
        "x": np.linspace(100, 500, 5),
        "y": np.ones((2, 6)),
        "x0": np.linspace(100, 500, 5),
        "y0": np.ones((2, 6)),
        "colors": [None, None],
        "labels": ["a", "b"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    assert len(viewer.ax.lines) == 0
    assert "incompatible" in viewer.ax.get_title().lower()

    # Disjoint spectral axes
    viewer.set_plot_data({
        "type": "tensor_list",
        "x": [np.linspace(100, 500, 5), np.linspace(600, 1000, 5)],
        "y": [np.ones(5), np.ones(5) * 2.0],
        "x0": [np.linspace(100, 500, 5), np.linspace(600, 1000, 5)],
        "y0": [np.ones(5), np.ones(5) * 2.0],
        "colors": [None, None],
        "labels": ["a", "b"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    assert len(viewer.ax.lines) == 0
    assert "incompatible" in viewer.ax.get_title().lower()

    # Same-length shifted spectral axes
    viewer.set_plot_data({
        "type": "tensor_list",
        "x": [np.linspace(100, 500, 5), np.linspace(200, 600, 5)],
        "y": [np.ones(5), np.ones(5) * 2.0],
        "x0": [np.linspace(100, 500, 5), np.linspace(200, 600, 5)],
        "y0": [np.ones(5), np.ones(5) * 2.0],
        "colors": [None, None],
        "labels": ["a", "b"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    assert len(viewer.ax.lines) == 0
    assert "incompatible" in viewer.ax.get_title().lower()

    # Recovery when compatible spectra are selected again
    x_ok = np.linspace(100, 500, 5)
    viewer.set_plot_data({
        "type": "tensor_list",
        "x": [x_ok, x_ok.copy()],
        "y": [np.ones(5), np.ones(5) * 3.0],
        "x0": [x_ok, x_ok.copy()],
        "y0": [np.ones(5), np.ones(5) * 3.0],
        "colors": [None, None],
        "labels": ["a", "b"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    assert viewer.ax.get_title() == ""
    assert len(viewer.ax.lines) == 3
    assert len(viewer.ax.collections) == 1
    np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), np.full(5, 2.0))
    np.testing.assert_allclose(viewer.ax.lines[1].get_ydata(), np.full(5, 3.0))
    np.testing.assert_allclose(viewer.ax.lines[2].get_ydata(), np.full(5, 1.0))


def test_average_spectrum_preserves_original_data_and_restores_state(viewer, monkeypatch):
    """Verify Average Mode is non-destructive, guards conflicting tools, and restores state."""
    import matplotlib.backend_bases as mbb
    import spectroview.view.components.spectra_viewer.v_interactions as inter_mod

    notices = []
    monkeypatch.setattr(
        inter_mod, "show_notification", lambda msg, **kw: notices.append(msg)
    )

    x = np.linspace(100.0, 200.0, 10)
    y_mat = np.vstack([np.full(10, 10.0), np.full(10, 30.0)])
    data = {
        "type": "tensor",
        "x": x.copy(),
        "y": y_mat.copy(),
        "x0": x.copy(),
        "y0": y_mat.copy(),
        "colors": ["#112233", "#445566"],
        "labels": ["Custom A", "Custom B"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [
            SimpleNamespace(
                label="Custom A",
                color="#112233",
                baseline=SimpleNamespace(is_subtracted=False),
            ),
            SimpleNamespace(
                label="Custom B",
                color="#445566",
                baseline=SimpleNamespace(is_subtracted=False),
            ),
        ],
    }
    viewer.slider_y_shift.setValue(25)
    viewer.slider_x_shift.setValue(10)
    viewer.set_plot_data(data)

    # Activate Average Mode
    viewer.btn_average.setChecked(True)
    assert viewer._average_mode is True
    assert viewer.slider_y_shift.value() == 25
    assert viewer.slider_x_shift.value() == 10
    np.testing.assert_allclose(viewer.ax.lines[0].get_xdata(), x)
    np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), np.full(10, 20.0))

    # Source buffers and custom metadata remain strictly untouched
    np.testing.assert_array_equal(data["x"], x)
    np.testing.assert_array_equal(data["y"], y_mat)
    np.testing.assert_array_equal(data["x0"], x)
    np.testing.assert_array_equal(data["y0"], y_mat)
    assert data["colors"] == ["#112233", "#445566"]
    assert data["labels"] == ["Custom A", "Custom B"]

    # Peak/Baseline clicks are blocked while Average Mode is active
    peak_reqs, base_reqs = [], []
    viewer.peak_add_requested.connect(peak_reqs.append)
    viewer.baseline_add_requested.connect(lambda px, py: base_reqs.append((px, py)))
    viewer.btn_zoom.setChecked(False)
    viewer.zoom_pan_active = False
    viewer.btn_peak.setChecked(True)
    ev = mbb.MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    ev.inaxes, ev.xdata, ev.ydata = viewer.ax, 150.0, 20.0
    viewer._on_mouse_click(ev)
    assert peak_reqs == []
    assert any("Average" in m for m in notices)

    viewer.btn_peak.setChecked(False)
    viewer.btn_baseline.setChecked(True)
    viewer._on_mouse_click(ev)
    assert base_reqs == []

    # Legend double-click editor is ignored in Average Mode
    opened = []
    monkeypatch.setattr(viewer, "_create_legend_editor_dialog", lambda: opened.append(True))
    viewer._open_legend_editor()
    assert opened == []

    # Mutual exclusivity with Cosmic Ray Eraser
    viewer.btn_eraser.setChecked(True)
    assert viewer._erase_mode is True
    assert viewer._average_mode is False
    assert viewer.btn_average.isChecked() is False

    # Switching Average ON exits Cosmic Ray Eraser cleanly
    viewer.btn_average.setChecked(True)
    assert viewer._average_mode is True
    assert viewer._erase_mode is False
    assert viewer.btn_eraser.isChecked() is False

    # Deactivating Average Mode restores multi-spectrum LineCollection and colors
    viewer.btn_average.setChecked(False)
    assert viewer._average_mode is False
    assert len(viewer.ax.collections) == 1
    assert viewer.slider_y_shift.value() == 25
    assert viewer.slider_x_shift.value() == 10
    np.testing.assert_array_equal(data["y"], y_mat)


def test_average_envelope_option_toggle_persistence_and_sync(qapp, settings):
    """Verify 'Show average min/max envelope' defaults on, stays compact, toggles contours, persists, and syncs."""
    from spectroview.view.components.spectra_viewer.v_spectra_viewer import VSpectraViewer

    viewer1 = VSpectraViewer()
    viewer2 = VSpectraViewer()
    try:
        assert viewer1.act_average_envelope.isChecked() is True
        assert viewer1.chk_average_envelope.isChecked() is True
        assert viewer1.get_options_state()["average_envelope"] is True
        container = viewer1.options_menu.actions()[0].defaultWidget()
        assert container.sizeHint().height() < 360

        viewer1.allOptionsSyncChanged.connect(viewer2.set_options_state)

        x = np.linspace(100.0, 500.0, 21)
        Y = np.vstack([np.full(21, 10.0), np.full(21, 30.0), np.full(21, 50.0)])
        payload = {
            "type": "tensor",
            "x": x.copy(),
            "y": Y.copy(),
            "x0": x.copy(),
            "y0": Y.copy(),
            "colors": [None, None, None],
            "labels": ["A", "B", "C"],
            "fnames": ["a.txt", "b.txt", "c.txt"],
            "proxies": [],
        }
        viewer1.set_plot_data(payload)
        viewer2.set_plot_data(payload)
        viewer1.btn_average.setChecked(True)
        viewer2.btn_average.setChecked(True)

        # Default ON: mean + solid 0.75 upper/lower contours + shaded fill
        assert len(viewer1.ax.lines) == 3
        assert len(viewer1.ax.collections) == 1
        assert viewer1.ax.lines[1].get_linestyle() == "-"
        assert viewer1.ax.lines[2].get_linestyle() == "-"
        assert viewer1.ax.lines[1].get_linewidth() == pytest.approx(0.75)
        assert viewer1.ax.lines[2].get_linewidth() == pytest.approx(0.75)

        # Uncheck -> hides contours/fill, updates legend, syncs to viewer2
        viewer1.chk_average_envelope.setChecked(False)
        assert viewer1.act_average_envelope.isChecked() is False
        assert len(viewer1.ax.lines) == 1
        assert len(viewer1.ax.collections) == 0
        assert [t.get_text() for t in viewer1.ax.get_legend().get_texts()] == [
            "Average Spectrum (n=3)"
        ]
        assert viewer2.act_average_envelope.isChecked() is False
        assert viewer2.chk_average_envelope.isChecked() is False
        assert len(viewer2.ax.lines) == 1
        assert len(viewer2.ax.collections) == 0

        # Persist through MSettings
        settings.save_view_options(viewer1.get_options_state())
        reloaded = settings.load_view_options()
        assert reloaded["average_envelope"] is False

        # Re-check -> restores solid 0.75 contours, shaded fill, and syncs to viewer2
        viewer1.chk_average_envelope.setChecked(True)
        assert viewer1.act_average_envelope.isChecked() is True
        assert len(viewer1.ax.lines) == 3
        assert len(viewer1.ax.collections) == 1
        assert viewer1.ax.lines[1].get_linestyle() == "-"
        assert viewer1.ax.lines[2].get_linestyle() == "-"
        assert viewer1.ax.lines[1].get_linewidth() == pytest.approx(0.75)
        assert viewer1.ax.lines[2].get_linewidth() == pytest.approx(0.75)
        assert viewer2.act_average_envelope.isChecked() is True
        assert len(viewer2.ax.lines) == 3
        assert len(viewer2.ax.collections) == 1
    finally:
        viewer1.close()
        viewer2.close()


def test_average_ctrl_click_copy_exports_min_max_columns(viewer, monkeypatch):
    """Verify Ctrl+Click Copy in Average Mode exports X, Average Y, Min Y, and Max Y columns."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    import spectroview.view.components.spectra_viewer.v_spectra_viewer as viewer_mod

    captured = []
    monkeypatch.setattr(viewer_mod, "copy_df_to_clb", lambda df: captured.append(df))
    monkeypatch.setattr(
        QApplication, "keyboardModifiers", staticmethod(lambda: Qt.ControlModifier)
    )

    x = np.array([100.0, 200.0, 300.0])
    Y = np.array([[10.0, 20.0, 30.0], [30.0, 60.0, 50.0]])
    viewer.set_plot_data({
        "type": "tensor",
        "x": x,
        "y": Y,
        "x0": x.copy(),
        "y0": Y.copy(),
        "colors": [None, None],
        "labels": ["A", "B"],
        "fnames": ["a.txt", "b.txt"],
        "proxies": [],
    })
    viewer.btn_average.setChecked(True)
    viewer._emit_copy()

    assert len(captured) == 1
    df = captured[0]
    assert list(df.columns) == [
        "X values",
        "Average Y values",
        "Min Y values",
        "Max Y values",
    ]
    np.testing.assert_allclose(df["X values"].to_numpy(), x)
    np.testing.assert_allclose(df["Average Y values"].to_numpy(), [20.0, 40.0, 40.0])
    np.testing.assert_allclose(df["Min Y values"].to_numpy(), [10.0, 20.0, 30.0])
    np.testing.assert_allclose(df["Max Y values"].to_numpy(), [30.0, 60.0, 50.0])


# ─────────────────────────────────────────────────────────────────────────────
# Dedicated Residual Subplot Tests
# ─────────────────────────────────────────────────────────────────────────────


def _fitted_tensor_data(x=None, residual_curve=None, *, peak_center=520.0, ampli=500.0):
    """Build a single-spectrum fitted tensor payload with controllable residual."""
    if x is None:
        x = np.linspace(100.0, 1000.0, 200)
    else:
        x = np.asarray(x, dtype=float)
    y_base = np.full_like(x, 20.0)
    y_peak = ampli / (1.0 + ((x - peak_center) / 15.0) ** 2)
    y_bestfit = y_base + y_peak
    if residual_curve is None:
        residual_curve = 12.0 * np.sin(x / 30.0)
    else:
        residual_curve = np.asarray(residual_curve, dtype=float)
    y = y_bestfit + residual_curve
    return {
        "type": "tensor",
        "x": x,
        "y": y[None, :],
        "x0": x.copy(),
        "y0": y[None, :],
        "y_baseline": y_base[None, :],
        "y_bestfit": y_bestfit[None, :],
        "y_peaks": [y_peak[None, :]],
        "baseline_config": [{"mode": "Linear", "points": [[100.0, 1000.0], [20.0, 20.0]]}],
        "fit_models": [
            {
                "peak_labels": ["Si"],
                "peak_models": {
                    "0": {
                        "Lorentzian": {
                            "x0": {"value": float(peak_center), "min": float(x.min()), "max": float(x.max()), "vary": True},
                            "ampli": {"value": float(ampli), "min": 0.0, "max": 1e9, "vary": True},
                            "fwhm": {"value": 30.0, "min": 1.0, "max": 300.0, "vary": True},
                        }
                    }
                },
            }
        ],
        "fit_r2": np.array([0.992]),
        "colors": [None],
        "labels": ["Sample"],
        "fnames": ["sample_520.txt"],
        "proxies": [],
    }


def _residual_data_lines(ax_res):
    return [ln for ln in ax_res.get_lines() if ln.get_zorder() == 2]


def _zero_ref_lines(ax_res):
    return [
        ln for ln in ax_res.get_lines()
        if ln.get_zorder() == 1 and len(ln.get_ydata()) >= 2
        and np.allclose(ln.get_ydata(), 0.0)
    ]


def test_residual_disabled_preserves_single_canvas_layout(viewer):
    """When Residual is unchecked, only the single main axes is present and styled as before."""
    assert not viewer.act_residual.isChecked()
    assert not viewer.chk_residual.isChecked()
    assert viewer.ax_residual is None
    assert len(viewer.figure.axes) == 1

    data = _fitted_tensor_data()
    viewer.btn_legend.setChecked(True)
    viewer.set_plot_data(data)
    viewer.canvas.draw()

    assert viewer.ax_residual is None
    assert len(viewer.figure.axes) == 1
    assert viewer.ax.get_xlabel() == viewer.cbb_xaxis.currentText()
    assert viewer.ax.xaxis.get_tick_params()["labelbottom"] is True
    legend_texts = [t.get_text() for t in viewer.ax.get_legend().get_texts()]
    assert all("residual" not in txt.lower() for txt in legend_texts)


def test_residual_enabled_creates_dedicated_lower_canvas_and_removes_from_main(viewer):
    """Enabling Residual adds a dedicated lower axes, hides residual from main plot, and keeps Y=0 ref line."""
    from spectroview.i18n import tr

    data = _fitted_tensor_data()
    viewer.btn_legend.setChecked(True)
    viewer.set_plot_data(data)
    viewer.act_residual.setChecked(True)
    viewer.canvas.draw()

    assert viewer.ax_residual is not None
    assert viewer.ax_residual in viewer.figure.axes
    assert len(viewer.figure.axes) == 2

    top_pos = viewer.ax.get_position()
    bot_pos = viewer.ax_residual.get_position()
    assert top_pos.y0 > bot_pos.y1
    assert top_pos.height / bot_pos.height == pytest.approx(3.2, rel=0.05)

    # Main plot & legend must not contain residual curve or label
    legend_texts = [t.get_text() for t in viewer.ax.get_legend().get_texts()]
    assert all("residual" not in txt.lower() for txt in legend_texts)
    assert all(
        "residual" not in (ln.get_label() or "").lower()
        for ln in viewer.ax.get_lines()
    )

    # X label / bottom ticks move to lower residual panel
    assert viewer.ax.get_xlabel() == ""
    assert viewer.ax.xaxis.get_tick_params()["labelbottom"] is False
    assert viewer.ax_residual.get_xlabel() == viewer.cbb_xaxis.currentText()
    assert viewer.ax_residual.get_ylabel() == tr("Residual")
    assert viewer.ax_residual.xaxis.get_tick_params()["labelbottom"] is True

    # Y = 0 dashed reference line + exact residual curve
    ref_lines = _zero_ref_lines(viewer.ax_residual)
    assert len(ref_lines) == 1
    assert ref_lines[0].get_linestyle() == "--"

    res_lines = _residual_data_lines(viewer.ax_residual)
    assert len(res_lines) == 1
    expected_res = data["y"][0] - data["y_bestfit"][0]
    np.testing.assert_allclose(res_lines[0].get_xdata(), data["x"])
    np.testing.assert_allclose(res_lines[0].get_ydata(), expected_res)

    r_lo, r_hi = viewer.ax_residual.get_ylim()
    assert r_lo < 0.0 < r_hi
    assert r_lo <= float(np.min(expected_res))
    assert r_hi >= float(np.max(expected_res))


def test_residual_repeated_toggle_reuses_and_cleans_up_without_leaks(viewer):
    """Repeatedly toggling Residual reuses axes on redraw and releases removed Axes without leaks."""
    import gc
    import weakref

    data = _fitted_tensor_data()
    viewer.set_plot_data(data)
    main_ax = viewer.ax

    # Repeated redraws while enabled reuse the exact same ax_residual without duplicate lines
    viewer.chk_residual.setChecked(True)
    res_ax_first = viewer.ax_residual
    for _ in range(4):
        viewer._plot()
    assert viewer.ax_residual is res_ax_first
    assert len(_residual_data_lines(viewer.ax_residual)) == 1
    assert len(_zero_ref_lines(viewer.ax_residual)) == 1

    # Repeated toggle cycles via act_residual, chk_residual, and set_options_state leak zero Axes
    refs = [weakref.ref(res_ax_first)]
    del res_ax_first
    viewer.chk_residual.setChecked(False)
    for i in range(10):
        if i % 3 == 0:
            viewer.act_residual.setChecked(True)
        elif i % 3 == 1:
            viewer.chk_residual.setChecked(True)
        else:
            st = viewer.get_options_state()
            st["residual"] = True
            viewer.set_options_state(st)
        assert viewer.ax_residual is not None
        refs.append(weakref.ref(viewer.ax_residual))
        viewer.canvas.draw()

        if i % 3 == 2:
            st = viewer.get_options_state()
            st["residual"] = False
            viewer.set_options_state(st)
        else:
            viewer.act_residual.setChecked(False)
        assert viewer.ax_residual is None
        assert viewer.ax is main_ax
        assert len(viewer.figure.axes) == 1

    gc.collect()
    assert sum(1 for r in refs if r() is not None) == 0
    assert len(list(viewer.ax.get_shared_x_axes().get_siblings(viewer.ax))) == 1
    assert len(list(viewer.figure._align_label_groups["y"].get_siblings(viewer.ax))) == 1


def test_residual_bidirectional_xaxis_zoom_pan_scroll_and_rescale_sync(viewer):
    """Box zoom, set_xlim, mouse-wheel scroll, and rescale keep X synchronized and Y independent."""
    from types import SimpleNamespace
    from matplotlib.backend_bases import MouseEvent

    data = _fitted_tensor_data()
    viewer.set_plot_data(data)
    viewer.act_residual.setChecked(True)
    viewer.canvas.resize(800, 500)
    viewer.figure.set_size_inches(10.0, 6.25)
    viewer.canvas.draw()

    full_xlim = viewer.ax.get_xlim()
    assert viewer.ax_residual.get_xlim() == pytest.approx(full_xlim)

    # Box zoom initiated on main axes updates residual axes X limits
    p1 = viewer.ax.transData.transform((250.0, 10.0))
    p2 = viewer.ax.transData.transform((650.0, 450.0))
    viewer.canvas.callbacks.process(
        "button_press_event", MouseEvent("button_press_event", viewer.canvas, p1[0], p1[1], button=1)
    )
    viewer.canvas.callbacks.process(
        "motion_notify_event", MouseEvent("motion_notify_event", viewer.canvas, p2[0], p2[1], button=1)
    )
    viewer.canvas.callbacks.process(
        "button_release_event", MouseEvent("button_release_event", viewer.canvas, p2[0], p2[1], button=1)
    )
    xlim_after_main_zoom = viewer.ax.get_xlim()
    assert xlim_after_main_zoom[0] > 200.0
    assert xlim_after_main_zoom[1] < 700.0
    assert viewer.ax_residual.get_xlim() == pytest.approx(xlim_after_main_zoom)

    # Box zoom initiated on residual axes updates main axes X limits
    r1 = viewer.ax_residual.transData.transform((350.0, -5.0))
    r2 = viewer.ax_residual.transData.transform((550.0, 5.0))
    viewer.canvas.callbacks.process(
        "button_press_event", MouseEvent("button_press_event", viewer.canvas, r1[0], r1[1], button=1)
    )
    viewer.canvas.callbacks.process(
        "motion_notify_event", MouseEvent("motion_notify_event", viewer.canvas, r2[0], r2[1], button=1)
    )
    viewer.canvas.callbacks.process(
        "button_release_event", MouseEvent("button_release_event", viewer.canvas, r2[0], r2[1], button=1)
    )
    xlim_after_res_zoom = viewer.ax_residual.get_xlim()
    assert xlim_after_res_zoom[0] > 300.0
    assert xlim_after_res_zoom[1] < 600.0
    assert viewer.ax.get_xlim() == pytest.approx(xlim_after_res_zoom)

    # Programmatic pan / set_xlim propagates both directions
    viewer.ax.set_xlim(400.0, 580.0)
    assert viewer.ax_residual.get_xlim() == pytest.approx((400.0, 580.0))
    viewer.ax_residual.set_xlim(180.0, 820.0)
    assert viewer.ax.get_xlim() == pytest.approx((180.0, 820.0))

    # Scroll on residual axes scales only residual Y around 0
    main_ylim_before = viewer.ax.get_ylim()
    res_ylim_before = viewer.ax_residual.get_ylim()
    viewer._on_scroll(SimpleNamespace(inaxes=viewer.ax_residual, step=-1))
    res_ylim_out = viewer.ax_residual.get_ylim()
    assert res_ylim_out[0] < res_ylim_before[0]
    assert res_ylim_out[1] > res_ylim_before[1]
    assert viewer.ax.get_ylim() == pytest.approx(main_ylim_before)

    # Rescale restores full X range on both and fits residual Y
    viewer._rescale()
    assert viewer.ax.get_xlim() == pytest.approx(full_xlim, rel=0.05)
    assert viewer.ax_residual.get_xlim() == pytest.approx(viewer.ax.get_xlim())


def test_residual_updates_on_spectrum_change_unfitted_data_and_multispectrum_colors(viewer):
    """Switching spectra, viewing unfitted data, or overlaying multiple spectra updates residuals correctly."""
    viewer.act_residual.setChecked(True)
    x = np.linspace(100.0, 1000.0, 120)

    # Spectrum A (fitted)
    data_a = _fitted_tensor_data(x=x, residual_curve=8.0 * np.sin(x / 40.0))
    viewer.set_plot_data(data_a)
    lines_a = _residual_data_lines(viewer.ax_residual)
    assert len(lines_a) == 1
    np.testing.assert_allclose(lines_a[0].get_ydata(), data_a["y"][0] - data_a["y_bestfit"][0])

    # Unfitted spectrum B (no y_bestfit, no fit_models, no y_peaks)
    y_unfit = 50.0 + 100.0 * np.exp(-((x - 500.0) / 25.0) ** 2)
    viewer.set_plot_data({
        "type": "tensor",
        "x": x,
        "y": y_unfit[None, :],
        "x0": x.copy(),
        "y0": y_unfit[None, :],
        "colors": [None],
        "labels": ["Unfitted"],
        "fnames": ["unfitted.txt"],
        "proxies": [],
    })
    assert _residual_data_lines(viewer.ax_residual) == []
    assert len(_zero_ref_lines(viewer.ax_residual)) == 1
    assert viewer.ax_residual.get_ylim() == pytest.approx((-1.0, 1.0))

    # Multi-spectrum selection: residual colors must match main spectrum series colors
    y_bf_0 = 20.0 + 300.0 / (1.0 + ((x - 450.0) / 20.0) ** 2)
    y_bf_1 = 20.0 + 250.0 / (1.0 + ((x - 600.0) / 25.0) ** 2)
    r0 = 5.0 * np.sin(x / 20.0)
    r1 = -10.0 * np.cos(x / 35.0)
    viewer.set_plot_data({
        "type": "tensor",
        "x": x,
        "y": np.vstack([y_bf_0 + r0, y_bf_1 + r1]),
        "x0": x.copy(),
        "y0": np.vstack([y_bf_0 + r0, y_bf_1 + r1]),
        "y_bestfit": np.vstack([y_bf_0, y_bf_1]),
        "colors": ["#e31a1c", "#1f78b4"],
        "labels": ["S1", "S2"],
        "fnames": ["s1.txt", "s2.txt"],
        "proxies": [],
    })
    multi_lines = _residual_data_lines(viewer.ax_residual)
    assert len(multi_lines) == 2
    assert mpl.colors.to_hex(multi_lines[0].get_color()) == "#e31a1c"
    assert mpl.colors.to_hex(multi_lines[1].get_color()) == "#1f78b4"
    np.testing.assert_allclose(multi_lines[0].get_ydata(), r0)
    np.testing.assert_allclose(multi_lines[1].get_ydata(), r1)


def test_residual_refreshes_on_fit_model_edit_peak_drag_and_refit(viewer):
    """Residual reflects initial model preview (y_bestfit=None), live peak drag, and refit convergence."""
    from types import SimpleNamespace
    from spectroview.fit_engine.evaluator import eval_peak_initial

    viewer.act_residual.setChecked(True)
    x = np.linspace(400.0, 650.0, 100)
    data = _fitted_tensor_data(x=x, residual_curve=250.0 * np.sin(x / 10.0), peak_center=520.0, ampli=500.0)
    # Remove y_bestfit to simulate un-fitted / edited model state
    data["y_bestfit"] = None
    data["y_baseline"] = None
    data["baseline_config"] = [None]
    viewer.set_plot_data(data)

    p_model = data["fit_models"][0]["peak_models"]["0"]
    expected_preview_res = data["y"][0] - eval_peak_initial(x, p_model)
    preview_lines = _residual_data_lines(viewer.ax_residual)
    assert len(preview_lines) == 1
    np.testing.assert_allclose(preview_lines[0].get_ydata(), expected_preview_res)
    wide_ylim = viewer.ax_residual.get_ylim()
    assert (wide_ylim[1] - wide_ylim[0]) > 400.0

    # Simulate dragging the peak center/amplitude -> residual curve refreshes live
    assert viewer._fitted_lines
    viewer._dragging_peak = viewer._fitted_lines[0]
    try:
        viewer._on_drag_peak(SimpleNamespace(xdata=540.0, ydata=300.0))
    finally:
        viewer._dragging_peak = None
    dragged_res = _residual_data_lines(viewer.ax_residual)[0].get_ydata()
    assert not np.allclose(dragged_res, expected_preview_res)

    # Refit converges to a tight ±5 residual -> Y-scale shrinks automatically
    tight_data = _fitted_tensor_data(x=x, residual_curve=5.0 * np.cos(x / 12.0), peak_center=520.0, ampli=500.0)
    viewer.set_plot_data(tight_data)
    tight_ylim = viewer.ax_residual.get_ylim()
    assert (tight_ylim[1] - tight_ylim[0]) < 20.0
    assert tight_ylim[0] < 0.0 < tight_ylim[1]


def test_residual_layout_resize_alignment_themes_colorbar_log_and_modes(viewer, recwarn):
    """Verify resize alignment, outside legend/colorbar alignment, log scale, themes, and mode switching."""
    from spectroview.i18n import set_combo_by_data_or_text

    x = np.linspace(100.0, 1000.0, 150)
    y_bf_0 = 100.0 + 20000.0 / (1.0 + ((x - 520.0) / 15.0) ** 2)
    y_bf_1 = 100.0 + 18000.0 / (1.0 + ((x - 525.0) / 15.0) ** 2)
    r0 = 15.0 * np.sin(x / 20.0)
    r1 = -12.0 * np.cos(x / 25.0)
    data = {
        "type": "tensor",
        "x": x,
        "y": np.vstack([y_bf_0 + r0, y_bf_1 + r1]),
        "x0": x.copy(),
        "y0": np.vstack([y_bf_0 + r0, y_bf_1 + r1]),
        "y_bestfit": np.vstack([y_bf_0, y_bf_1]),
        "colors": [None, None],
        "labels": ["A", "B"],
        "fnames": ["sample_25C.txt", "sample_100C.txt"],
        "proxies": [],
    }
    viewer.act_residual.setChecked(True)
    viewer.set_plot_data(data)

    # Check alignment across resize geometries
    for w, h in ((500, 240), (800, 480), (1200, 720)):
        viewer.canvas.resize(w, h)
        viewer.figure.set_size_inches(w / viewer.figure.dpi, h / viewer.figure.dpi)
        viewer.canvas.draw()
        top = viewer.ax.get_position()
        bot = viewer.ax_residual.get_position()
        assert top.x0 == pytest.approx(bot.x0, abs=1e-4)
        assert top.width == pytest.approx(bot.width, abs=1e-4)
        assert top.y0 > bot.y1

    # Outside legend alignment
    viewer.btn_legend.setChecked(True)
    viewer.act_legend_outside.setChecked(True)
    viewer.canvas.draw()
    assert viewer.ax.get_position().x0 == pytest.approx(viewer.ax_residual.get_position().x0, abs=1e-4)
    assert viewer.ax.get_position().width == pytest.approx(viewer.ax_residual.get_position().width, abs=1e-4)

    # Colorbar mode alignment
    viewer.act_legend_outside.setChecked(False)
    viewer.act_legend_colorbar.setChecked(True)
    viewer.canvas.draw()
    assert viewer.ax.get_position().x0 == pytest.approx(viewer.ax_residual.get_position().x0, abs=1e-4)
    assert viewer.ax.get_position().width == pytest.approx(viewer.ax_residual.get_position().width, abs=1e-4)
    viewer.act_legend_colorbar.setChecked(False)

    # Log Y-scale on main plot keeps residual plot linear without warnings
    recwarn.clear()
    set_combo_by_data_or_text(viewer.cbb_yscale, "Log")
    viewer.canvas.draw()
    assert viewer.ax.get_yscale() == "log"
    assert viewer.ax_residual.get_yscale() == "linear"
    nonpos_warnings = [w for w in recwarn if "non-positive" in str(w.message)]
    assert nonpos_warnings == []
    set_combo_by_data_or_text(viewer.cbb_yscale, "Linear")

    # Dark Mode & Light Mode style both axes consistently
    set_combo_by_data_or_text(viewer.cbb_theme, "Dark Mode")
    viewer.canvas.draw()
    assert viewer.ax_residual.get_facecolor() == pytest.approx(viewer.ax.get_facecolor())
    set_combo_by_data_or_text(viewer.cbb_theme, "Light Mode")
    viewer.canvas.draw()
    assert viewer.ax_residual.get_facecolor() == pytest.approx(viewer.ax.get_facecolor())

    # Incompatible modes hide residual subplot; returning to 1D restores it
    viewer.btn_heatmap.setChecked(True)
    assert viewer.ax_residual is None
    viewer.btn_heatmap.setChecked(False)
    assert viewer.ax_residual is not None

    viewer.btn_3d.setChecked(True)
    assert viewer.ax_residual is None
    viewer.btn_3d.setChecked(False)
    assert viewer.ax_residual is not None

    viewer.btn_average.setChecked(True)
    assert viewer.ax_residual is None
    viewer.btn_average.setChecked(False)
    assert viewer.ax_residual is not None


def test_residual_across_disjoint_spectral_ranges_models_and_amplitudes(viewer):
    """Disjoint X ranges auto-rescale both axes; sub-unit, asymmetric, and zero residuals scale cleanly."""
    viewer.act_residual.setChecked(True)

    # Range 1: 100..1000 cm^-1, Lorentzian, ±20 residual
    x1 = np.linspace(100.0, 1000.0, 100)
    viewer.set_plot_data(_fitted_tensor_data(x=x1, residual_curve=20.0 * np.sin(x1 / 25.0), peak_center=520.0))
    assert viewer.ax.get_xlim()[0] <= 100.0
    assert viewer.ax.get_xlim()[1] >= 1000.0
    assert viewer.ax_residual.get_xlim() == pytest.approx(viewer.ax.get_xlim())

    # Range 2: 1200..3000 cm^-1 (disjoint), Gaussian model, sub-unit ±0.003 residual
    x2 = np.linspace(1200.0, 3000.0, 100)
    small_res = 0.003 * np.sin(x2 / 60.0)
    y_gauss = 0.1 + 1.0 * np.exp(-((x2 - 2000.0) / 80.0) ** 2)
    data_small = {
        "type": "tensor",
        "x": x2,
        "y": (y_gauss + small_res)[None, :],
        "x0": x2.copy(),
        "y0": (y_gauss + small_res)[None, :],
        "y_bestfit": y_gauss[None, :],
        "colors": [None],
        "labels": ["GaussSmall"],
        "fnames": ["gauss_small.txt"],
        "proxies": [],
    }
    viewer.set_plot_data(data_small)
    assert viewer.ax.get_xlim()[0] >= 1100.0
    assert viewer.ax.get_xlim()[1] >= 3000.0
    assert viewer.ax_residual.get_xlim() == pytest.approx(viewer.ax.get_xlim())
    s_lo, s_hi = viewer.ax_residual.get_ylim()
    assert s_lo < -0.003 and s_hi > 0.003 and (s_hi - s_lo) < 0.02

    # Asymmetric residual [-4, +180]: Y = 0 stays enclosed with negative headroom
    asym_res = np.linspace(-4.0, 180.0, len(x2))
    data_asym = dict(data_small, y=(y_gauss + asym_res)[None, :], y0=(y_gauss + asym_res)[None, :])
    viewer.set_plot_data(data_asym)
    a_lo, a_hi = viewer.ax_residual.get_ylim()
    assert a_lo < -4.0 and a_hi > 180.0

    # Exact zero residual falls back cleanly to (-1.0, 1.0)
    data_zero = dict(data_small, y=y_gauss[None, :], y0=y_gauss[None, :])
    viewer.set_plot_data(data_zero)
    assert viewer.ax_residual.get_ylim() == pytest.approx((-1.0, 1.0))


def test_gray_plot_background_1d_residual_average_3d_heatmap_and_export(viewer):
    """Gray Mode applies #454545 background and dark-family contrast across 1D, residual, average, 3D, heatmap, and export."""
    from matplotlib.colors import to_hex
    from PySide6.QtWidgets import QDialog
    from unittest.mock import MagicMock, patch
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    # 1D + residual subplot
    viewer.act_residual.setChecked(True)
    x = np.linspace(100.0, 500.0, 80)
    viewer.set_plot_data(_fitted_tensor_data(x=x, residual_curve=5.0 * np.sin(x / 20.0), peak_center=300.0))
    set_combo_by_data_or_text(viewer.cbb_theme, "Gray Mode")
    viewer.canvas.draw()
    assert combo_data_or_text(viewer.cbb_theme) == "Gray Mode"
    assert viewer.cbb_theme.currentText() == "Gray"
    assert to_hex(viewer.figure.patch.get_facecolor()) == "#454545"
    assert to_hex(viewer.ax.get_facecolor()) == "#454545"
    assert to_hex(viewer.ax_residual.get_facecolor()) == "#454545"
    assert viewer.ax_residual.lines[0].get_color().lower() == "#38bdf8"
    viewer.act_residual.setChecked(False)

    # Average mode uses high-contrast #38BDF8 curve on Gray background
    viewer.btn_average.setChecked(True)
    viewer.canvas.draw()
    assert viewer.ax.lines[0].get_color().lower() == "#38bdf8"
    viewer.btn_average.setChecked(False)

    # 3D mode applies gray panes & #454545 axes facecolor
    viewer.set_plot_data(_tensor_data(2))
    viewer.btn_3d.setChecked(True)
    viewer.canvas.draw()
    assert to_hex(viewer.ax.get_facecolor()) == "#454545"
    assert viewer.ax.xaxis.pane.get_facecolor()[:3] == pytest.approx((0.32, 0.32, 0.34), abs=1e-2)
    viewer.btn_3d.setChecked(False)

    # Heatmap mode applies #454545 figure/axes facecolor
    viewer.btn_heatmap.setChecked(True)
    viewer.canvas.draw()
    assert to_hex(viewer.figure.patch.get_facecolor()) == "#454545"
    assert to_hex(viewer.ax.get_facecolor()) == "#454545"
    viewer.btn_heatmap.setChecked(False)

    # Export dialog preserves Gray Mode across retheme callback
    mock_dialog = MagicMock()
    mock_dialog.exec.return_value = QDialog.DialogCode.Accepted
    with patch(
        "spectroview.view.components.spectra_viewer.v_spectra_viewer.VFigureExportDialog",
        return_value=mock_dialog,
    ) as mock_cls:
        viewer.btn_export.click()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["current_theme_key"] == "gray"
        retheme_cb = kwargs["retheme_callback"]
        retheme_cb("dark")
        assert combo_data_or_text(viewer.cbb_theme) == "Dark Mode"
        retheme_cb("gray")
        assert combo_data_or_text(viewer.cbb_theme) == "Gray Mode"


def test_copy_figure_background_gray_swap_and_restore(viewer, monkeypatch):
    """_emit_copy renders with #454545 when Copied figure background is Gray and restores Light."""
    from matplotlib.colors import to_hex
    from spectroview.i18n import set_combo_by_data_or_text
    import spectroview.view.components.spectra_viewer.v_spectra_viewer as sv_mod

    viewer.set_plot_data(_tensor_data(1))
    set_combo_by_data_or_text(viewer.cbb_theme, "Light Mode")
    set_combo_by_data_or_text(viewer.cbb_copy_theme, "Gray Mode")
    assert viewer.cbb_copy_theme.currentText() == "Gray"
    assert to_hex(viewer.figure.patch.get_facecolor()) == "#ffffff"

    captured_bg = []

    def _fake_copy(canvas, size_ratio=None):
        captured_bg.append(to_hex(canvas.figure.patch.get_facecolor()))

    monkeypatch.setattr(sv_mod, "copy_fig_to_clb", _fake_copy)
    viewer._emit_copy()

    assert captured_bg == ["#454545"]
    assert to_hex(viewer.figure.patch.get_facecolor()) == "#ffffff"
    assert viewer.cbb_theme.currentText() == "Light"


