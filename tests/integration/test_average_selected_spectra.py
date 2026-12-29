"""Integration tests for Average Selected Spectra across Spectra and Maps workspaces."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spectroview.view.workspaces.v_workspace_maps import VWorkspaceMaps
from spectroview.view.workspaces.v_workspace_spectra import VWorkspaceSpectra


def _populate_spectra_workspace(ws: VWorkspaceSpectra):
    x = np.linspace(400.0, 600.0, 21)
    y1 = 10.0 + 5.0 * np.exp(-((x - 520.0) ** 2) / 200.0)
    y2 = 20.0 + 15.0 * np.exp(-((x - 520.0) ** 2) / 200.0)
    y3 = 30.0 + 10.0 * np.exp(-((x - 520.0) ** 2) / 200.0)
    x_incompat = np.linspace(700.0, 900.0, 21)
    y_incompat = np.full(21, 42.0)

    for name, x_arr, y_arr in (
        ("spec_1", x, y1),
        ("spec_2", x, y2),
        ("spec_3", x, y3),
        ("spec_shifted", x_incompat, y_incompat),
    ):
        ws.vm.store.add_map(
            name=name,
            x0=x_arr.copy(),
            Y0=np.asarray(y_arr, dtype=np.float32).reshape(1, -1),
            coords=np.array([[0.0, 0.0]], dtype=np.float64),
            fnames=[name],
            is_active=np.array([True], dtype=bool),
        )
    ws.vm._emit_list_update()
    return x, y1.astype(np.float32), y2.astype(np.float32), y3.astype(np.float32)


def _populate_maps_workspace(ws: VWorkspaceMaps):
    x = np.linspace(400.0, 600.0, 15)
    rows = []
    expected = {}
    for idx, (cx, cy) in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))):
        y = (idx + 1) * 5.0 + (idx + 1) * np.sin(x / 40.0)
        row = {"X": cx, "Y": cy}
        for w, val in zip(x, y):
            row[float(w)] = float(val)
        rows.append(row)
        expected[(cx, cy)] = y.astype(np.float32)

    df = pd.DataFrame(rows)
    map_name = "test_map"
    ws.vm.maps[map_name] = df
    ws.vm.maps_metadata[map_name] = {}
    ws.vm._extract_spectra_from_map(map_name, df)
    ws.vm.select_map(map_name)
    return map_name, x, expected


def test_average_selected_spectra_spectra_workspace(qapp):
    ws = VWorkspaceSpectra()
    try:
        x, y1, y2, y3 = _populate_spectra_workspace(ws)
        viewer = ws.v_spectra_viewer

        # Select 2 spectra and activate Average Mode
        ws.vm.set_selected_fnames(["spec_1", "spec_2"])
        viewer.btn_average.setChecked(True)

        stack_12 = np.vstack([y1, y2])
        mean_12 = np.mean(stack_12, axis=0, dtype=np.float64)
        min_12 = np.min(stack_12, axis=0)
        max_12 = np.max(stack_12, axis=0)
        assert len(viewer.ax.lines) == 3
        assert len(viewer.ax.collections) == 1
        np.testing.assert_allclose(viewer.ax.lines[0].get_xdata(), x)
        np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), mean_12, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[1].get_ydata(), max_12, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[2].get_ydata(), min_12, rtol=1e-5, atol=1e-5)
        assert [t.get_text() for t in viewer.ax.get_legend().get_texts()] == [
            "Average Spectrum (n=2)",
            "Min–Max envelope",
        ]

        # Dynamically update selection to 3 spectra
        ws.vm.set_selected_fnames(["spec_1", "spec_2", "spec_3"])
        stack_123 = np.vstack([y1, y2, y3])
        mean_123 = np.mean(stack_123, axis=0, dtype=np.float64)
        min_123 = np.min(stack_123, axis=0)
        max_123 = np.max(stack_123, axis=0)
        assert len(viewer.ax.lines) == 3
        assert len(viewer.ax.collections) == 1
        np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), mean_123, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[1].get_ydata(), max_123, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[2].get_ydata(), min_123, rtol=1e-5, atol=1e-5)
        assert [t.get_text() for t in viewer.ax.get_legend().get_texts()] == [
            "Average Spectrum (n=3)",
            "Min–Max envelope",
        ]

        # Single spectrum selection draws no contours or fill band
        ws.vm.set_selected_fnames(["spec_2"])
        assert len(viewer.ax.lines) == 1
        assert len(viewer.ax.collections) == 0
        np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), y2, rtol=1e-5, atol=1e-5)
        assert [t.get_text() for t in viewer.ax.get_legend().get_texts()] == [
            "Average Spectrum (n=1)"
        ]

        # Incompatible axis selection handled gracefully
        ws.vm.set_selected_fnames(["spec_1", "spec_shifted"])
        assert len(viewer.ax.lines) == 0
        assert "incompatible" in viewer.ax.get_title().lower()

        # Empty selection handled gracefully
        ws.vm.set_selected_fnames([])
        assert len(viewer.ax.lines) == 0

        # Restore compatible selection and deactivate Average Mode
        ws.vm.set_selected_fnames(["spec_1", "spec_2", "spec_3"])
        viewer.btn_average.setChecked(False)
        assert ws.vm.selected_fnames == ["spec_1", "spec_2", "spec_3"]
        assert len(viewer.ax.collections) == 1
        assert len(viewer.ax.collections[0].get_segments()) == 3

        # Original SpectraStore arrays remain unmodified
        np.testing.assert_array_equal(ws.vm.store.get_map_data("spec_1").Y0[0], y1)
        np.testing.assert_array_equal(ws.vm.store.get_map_data("spec_2").Y0[0], y2)
        np.testing.assert_array_equal(ws.vm.store.get_map_data("spec_3").Y0[0], y3)
    finally:
        ws.close()
        ws.deleteLater()


def test_average_selected_spectra_maps_workspace(qapp):
    ws = VWorkspaceMaps()
    try:
        map_name, x, expected = _populate_maps_workspace(ws)
        viewer = ws.v_spectra_viewer
        md = ws.vm.store.get_map_data(map_name)
        y0_snapshot = md.Y0.copy()
        x0_snapshot = md.x0.copy()

        # Select 2 map pixels and activate Average Mode
        ws._on_map_viewer_selection([(0.0, 0.0), (1.0, 0.0)])
        viewer.btn_average.setChecked(True)

        stack_2 = np.vstack([expected[(0.0, 0.0)], expected[(1.0, 0.0)]])
        mean_2 = np.mean(stack_2, axis=0, dtype=np.float64)
        min_2 = np.min(stack_2, axis=0)
        max_2 = np.max(stack_2, axis=0)
        assert len(viewer.ax.lines) == 3
        assert len(viewer.ax.collections) == 1
        np.testing.assert_allclose(viewer.ax.lines[0].get_xdata(), x)
        np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), mean_2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[1].get_ydata(), max_2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[2].get_ydata(), min_2, rtol=1e-5, atol=1e-5)
        assert [t.get_text() for t in viewer.ax.get_legend().get_texts()] == [
            "Average Spectrum (n=2)",
            "Min–Max envelope",
        ]

        # Select all spectra in the map while Average Mode is active
        ws._on_select_all_spectra()
        mean_4 = np.mean(y0_snapshot, axis=0, dtype=np.float64)
        min_4 = np.min(y0_snapshot, axis=0)
        max_4 = np.max(y0_snapshot, axis=0)
        assert len(viewer.ax.lines) == 3
        assert len(viewer.ax.collections) == 1
        np.testing.assert_allclose(viewer.ax.lines[0].get_ydata(), mean_4, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[1].get_ydata(), max_4, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(viewer.ax.lines[2].get_ydata(), min_4, rtol=1e-5, atol=1e-5)
        assert [t.get_text() for t in viewer.ax.get_legend().get_texts()] == [
            "Average Spectrum (n=4)",
            "Min–Max envelope",
        ]

        # Deactivate Average Mode -> restores individual curves and keeps selection intact
        selected_before = list(ws.vm.selected_fnames)
        viewer.btn_average.setChecked(False)
        assert ws.vm.selected_fnames == selected_before
        assert len(viewer.ax.collections) == 1
        assert len(viewer.ax.collections[0].get_segments()) == 4

        # Original MapData remains unmodified
        np.testing.assert_array_equal(md.x0, x0_snapshot)
        np.testing.assert_array_equal(md.Y0, y0_snapshot)
    finally:
        ws.close()
        ws.deleteLater()
