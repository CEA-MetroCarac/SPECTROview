"""Integration tests for VDataframeDialog / VDataframeTable across Maps, Spectra, and Graphs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QEvent, Qt

from spectroview.view.components.lists.v_dataframe_table import TableEditPolicy


@pytest.fixture(scope="module")
def _shared_editor_window(qapp):
    import spectroview.main as main_mod

    original_prewarm = getattr(main_mod.Main, "_prewarm_ai_chat", None)
    main_mod.Main._prewarm_ai_chat = lambda self: None
    window = main_mod.Main()
    yield window
    window.close()
    window.deleteLater()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()
    if original_prewarm:
        main_mod.Main._prewarm_ai_chat = original_prewarm


@pytest.fixture
def main_window(_shared_editor_window, qapp):
    _shared_editor_window.v_spectra_workspace.clear_workspace()
    _shared_editor_window.v_maps_workspace.clear_workspace()
    _shared_editor_window.v_graphs_workspace.clear_workspace()
    qapp.processEvents()
    return _shared_editor_window


class TestMapsMapViewerIntegration:
    def test_full_scale_map_dialog_raw_processed_and_locate(self, main_window, qapp):
        ws = main_window.v_maps_workspace
        vm = ws.vm

        # Build a map larger than the legacy 50x50 cap (60 rows x 65 wavenumbers)
        n_rows, n_cols = 60, 65
        x0 = np.linspace(400.0, 1040.0, n_cols)
        Y0 = np.arange(n_rows * n_cols, dtype=np.float32).reshape(n_rows, n_cols)
        Y0_snapshot = Y0.copy()
        coords = np.column_stack(
            [np.arange(n_rows, dtype=np.float64), np.zeros(n_rows, dtype=np.float64)]
        )
        fnames = [f"bigmap_({c[0]:.1f}, {c[1]:.1f})" for c in coords]

        vm.store.add_map(
            name="bigmap",
            x0=x0,
            Y0=Y0,
            coords=coords,
            fnames=fnames,
            is_active=np.ones(n_rows, dtype=bool),
        )
        md = vm.store.get_map_data("bigmap")
        md.Y = (Y0 + 100.0).astype(np.float32)
        md.x = x0.copy()
        vm.maps["bigmap"] = vm._build_map_df_from_md(md)
        vm.current_map_name = "bigmap"

        dlg = ws._on_view_map_requested()
        assert dlg is not None
        assert not dlg.isModal()
        assert dlg.df_table.model.policy.mode == "read_only"
        # Legacy 50x50 truncation is GONE: full 60 x (65 + 2) table shown
        assert dlg.df_table.model.rowCount() == n_rows
        assert dlg.df_table.model.columnCount() == n_cols + 2
        assert dlg.df_table.table_view.frozen_column_count == 2

        # Processed view shows Y0 + 100; switching to Raw shows immutable Y0
        assert float(dlg.df_table.model.data(dlg.df_table.model.index(0, 2), Qt.DisplayRole)) == 100.0
        dlg._mode_combo.setCurrentIndex(1)  # Raw
        qapp.processEvents()
        assert float(dlg.df_table.model.data(dlg.df_table.model.index(0, 2), Qt.DisplayRole)) == 0.0
        assert np.array_equal(md.Y0, Y0_snapshot)

        # Clicking View again reuses same window instead of duplicating
        dlg2 = ws._on_view_map_requested()
        assert dlg2 is dlg

        # Locate row selects spectrum in VM
        dlg.df_table.locate_rows_requested.emit([5])
        assert vm.selected_fnames == [fnames[5]]

        # Clearing workspace closes open map dialog
        ws.clear_workspace()
        assert len(ws._map_df_dialogs) == 0


class TestFitResultsIntegration:
    def test_fit_results_edit_sync_and_locate_spectra(self, main_window, qapp):
        ws = main_window.v_spectra_workspace
        vm = ws.vm

        x = np.linspace(400, 600, 20)
        for name in ("s1", "s2"):
            vm.store.add_map(
                name=name,
                x0=x,
                Y0=np.ones((1, 20), dtype=np.float32),
                coords=np.array([[0.0, 0.0]]),
                fnames=[name],
                is_active=np.array([True]),
            )

        df = pd.DataFrame(
            {
                "Filename": ["s1", "s2"],
                "x0_P1": [520.0, 521.0],
                "R2": [0.99, 0.98],
                "SampleTag": ["A", "B"],
            }
        )
        vm.df_fit_results = df
        vm.fit_results_updated.emit(df)
        qapp.processEvents()

        tbl = ws.v_fit_results.df_table
        assert tbl.model.policy.mode == "schema_protected"
        assert not tbl.model.can_edit_column(0)  # Filename locked
        assert not tbl.model.can_edit_column(1)  # x0_P1 protected
        assert tbl.model.can_edit_column(3)  # SampleTag editable

        assert tbl.model.setData(tbl.model.index(0, 3), "annealed", Qt.EditRole)
        qapp.processEvents()
        assert vm.df_fit_results.iloc[0]["SampleTag"] == "annealed"

        # Locate row selects spectrum
        ws.v_fit_results.locate_spectra_requested.emit([1])
        assert vm.selected_fnames == ["s2"]

        ws.clear_workspace()


class TestGraphsDataFrameEditorIntegration:
    def test_filtered_edit_and_column_rename_sync_graphs(self, main_window, qapp):
        ws = main_window.v_graphs_workspace
        vm = ws.vm

        df = pd.DataFrame(
            {
                "X": [1.0, 2.0, 3.0, 4.0],
                "Signal": [10.0, 20.0, 30.0, 40.0],
                "Group": ["A", "B", "A", "B"],
            }
        )
        vm.add_dataframe("sample_data", df)
        qapp.processEvents()
        # _update_df_list selects row 0 when populated; confirm selection explicitly
        ws.df_listbox.setCurrentRow(0)
        qapp.processEvents()
        ws.v_data_filter.add_filter("X >= 3", state=True)

        created = ws.create_plot_from_config(
            "sample_data",
            {"df_name": "sample_data", "plot_style": "scatter", "x": "X", "y": ["Signal"]},
        )
        assert created
        gid = vm.get_graph_ids()[0]
        # Ensure sample_data item stays selected before calling _on_view_df()
        items = ws.df_listbox.findItems("sample_data", Qt.MatchExactly)
        assert items
        ws.df_listbox.setCurrentItem(items[0])

        dlg = ws._on_view_df()
        assert dlg is not None
        assert not dlg.isModal()
        assert dlg.df_table.model.policy.mode == TableEditPolicy.full_edit().mode
        # Canonical DataFrame stays intact with active filter applied only as view mask!
        assert dlg.df_table.model.rowCount() == 2
        assert dlg.df_table.model.source_row_count() == 4

        # Editing visible row updates canonical VM DataFrame without dropping filtered rows
        assert dlg.df_table.model.setData(
            dlg.df_table.model.index(0, 1), "300.0", Qt.EditRole
        )
        qapp.processEvents()
        assert vm.get_dataframe("sample_data").iloc[2]["Signal"] == 300.0
        assert len(vm.get_dataframe("sample_data")) == 4

        # Renaming a column migrates dependent MGraph axis references cleanly!
        ok, err = dlg.df_table.model.rename_column(1, "Intensity")
        assert ok and err == ""
        qapp.processEvents()
        assert vm.get_graph(gid).y == ["Intensity"]
        assert "Intensity" in vm.get_dataframe("sample_data").columns

        ws.clear_workspace()
        assert len(ws._df_editor_dialogs) == 0
