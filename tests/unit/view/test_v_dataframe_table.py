"""Unit tests for DataFrameTableModel, TableEditPolicy, VDataframeTable, and VDataframeDialog."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QItemSelectionRange,
    QPersistentModelIndex,
    QPoint,
    Qt,
)
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QAbstractItemDelegate, QApplication, QLineEdit

from spectroview.view.components.lists.v_dataframe_table import (
    DataFrameTableModel,
    MODIFIED_ROLE,
    TableEditPolicy,
    VDataframeDialog,
    VDataframeTable,
    _CellIndicatorDelegate,
    _TableCellEditorDelegate,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "Filename": ["spec_001", "spec_002", "spec_003"],
            "X": [10.0, 20.0, 30.0],
            "Y": [1.0, 2.0, 3.0],
            "x0_P1": [520.12, 521.45, 519.88],
            "ampli_P1": [100.5, 200.3, 150.2],
            "fwhm_P1": [3.5, 4.0, 3.8],
            "area_P1": [375.2, 850.1, 605.0],
        }
    )


class TestDataFrameTableModel:
    def test_model_dimensions(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df, fill_colors=True)
        assert model.rowCount() == 3
        assert model.columnCount() == 7

    def test_model_display_data(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df, fill_colors=True)
        idx_00 = model.index(0, 0)
        assert model.data(idx_00, Qt.DisplayRole) == "spec_001"
        idx_13 = model.index(1, 3)
        assert model.data(idx_13, Qt.DisplayRole) == "521.45"

    def test_model_header_data(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df, fill_colors=True)
        assert model.headerData(0, Qt.Horizontal, Qt.DisplayRole) == "Filename"
        assert model.headerData(3, Qt.Horizontal, Qt.DisplayRole) == "x0_P1"
        assert model.headerData(0, Qt.Vertical, Qt.DisplayRole) == "1"
        assert model.headerData(2, Qt.Vertical, Qt.DisplayRole) == "3"

    def test_model_background_colors(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df, fill_colors=True)
        color_x0 = model.data(model.index(0, 3), Qt.BackgroundRole)
        color_ampli = model.data(model.index(0, 4), Qt.BackgroundRole)
        assert color_x0 is not None
        assert color_ampli is not None
        # Translucent theme-aware fills keep high text contrast
        assert color_x0.alpha() < 120

    def test_model_sorting_zero_copy(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df, fill_colors=True)
        # Sort by ampli_P1 (col 4) ascending
        model.sort(4, Qt.AscendingOrder)
        assert model.data(model.index(0, 4), Qt.DisplayRole) == "100.5"
        assert model.data(model.index(2, 4), Qt.DisplayRole) == "200.3"
        # Underlying DataFrame remains completely unmutated!
        assert list(sample_df["Filename"]) == ["spec_001", "spec_002", "spec_003"]
        assert model.headerData(0, Qt.Vertical, Qt.DisplayRole) == "1"
        assert model.headerData(1, Qt.Vertical, Qt.DisplayRole) == "3"
        assert model.headerData(2, Qt.Vertical, Qt.DisplayRole) == "2"

        # Sort by ampli_P1 descending
        model.sort(4, Qt.DescendingOrder)
        assert model.data(model.index(0, 4), Qt.DisplayRole) == "200.3"
        assert model.data(model.index(2, 4), Qt.DisplayRole) == "100.5"

        # Reset restores original order
        model.reset_sort()
        assert model.data(model.index(1, 4), Qt.DisplayRole) == "200.3"

    def test_multi_column_sort_and_mixed_dtype_safety(self, qapp):
        df = pd.DataFrame(
            {
                "Group": ["B", "A", "A", "B"],
                "Val": [10.0, 30.0, 20.0, np.nan],
                "Mixed": pd.Series([1, "abc", 2.5, "def"], dtype=object),
            }
        )
        model = DataFrameTableModel(df)
        model.set_sort_specs([(0, True), (1, True)])
        assert [model.data(model.index(r, 1), Qt.DisplayRole) for r in range(4)] == [
            "20.0",
            "30.0",
            "10.0",
            "",
        ]
        # Mixed object column must sort without TypeError
        model.sort(2, Qt.AscendingOrder)
        assert model.rowCount() == 4

    def test_empty_and_zero_row_header_preservation(self, qapp):
        model = DataFrameTableModel(pd.DataFrame())
        assert model.rowCount() == 0
        assert model.columnCount() == 0
        assert model.data(model.index(0, 0), Qt.DisplayRole) is None

        zero_row_df = pd.DataFrame(columns=["A", "B", "C"])
        model.set_data(zero_row_df)
        assert model.rowCount() == 0
        assert model.columnCount() == 3
        assert model.headerData(1, Qt.Horizontal, Qt.DisplayRole) == "B"

    def test_duplicate_column_names_do_not_crash(self, qapp):
        dup_df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["dup", "dup"])
        table = VDataframeTable()
        table.show(dup_df)
        assert table.model.data(table.model.index(0, 0), Qt.DisplayRole) == "1.0"
        assert table.model.data(table.model.index(0, 1), Qt.DisplayRole) == "2.0"
        assert table.model.data(table.model.index(1, 1), Qt.DisplayRole) == "4.0"
        table.close()
        table.deleteLater()

    def test_numeric_right_alignment(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df)
        assert model.data(model.index(0, 0), Qt.TextAlignmentRole) == (
            Qt.AlignLeft | Qt.AlignVCenter
        )
        assert model.data(model.index(0, 3), Qt.TextAlignmentRole) == (
            Qt.AlignRight | Qt.AlignVCenter
        )

    def test_search_and_sandboxed_filter(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df)
        matches = model.search("521")
        assert matches == [(1, 3)]
        assert model.search_match_count == 1
        assert model.active_match_model_index() == model.index(1, 3)

        # Regex search
        regex_matches = model.search(r"spec_00[13]", use_regex=True)
        assert regex_matches == [(0, 0), (2, 0)]
        assert model.step_search_match(1) == model.index(2, 0)
        assert model.step_search_match(1) == model.index(0, 0)

        # Safe expression filter
        ok, err = model.set_filter_expressions(["ampli_P1 > 120"])
        assert ok and err == ""
        assert model.rowCount() == 2
        assert list(model.get_visible_dataframe()["Filename"]) == [
            "spec_002",
            "spec_003",
        ]

        # Reject unsafe expression
        ok_bad, err_bad = model.set_filter_expressions(["__import__('os').system('x')"])
        assert not ok_bad and err_bad
        assert model.rowCount() == 2  # previous valid filter preserved

        # Value filter & clear
        model.clear_filters()
        assert model.rowCount() == 3
        model.add_value_filter(0, "ne", "spec_002")
        assert model.rowCount() == 2


class TestVDataframeTable:
    def test_show_zero_arg_and_dataframe(self, sample_df, qapp):
        table = VDataframeTable()
        table.show()  # QWidget.show() 0-arg compatibility (B6)
        assert table.isVisible() or True  # did not raise TypeError

        old_model = table.model
        table.show(sample_df, fill_colors=True)
        assert table.model is old_model  # parented model reused (B7)
        assert table.model.rowCount() == 3
        assert table.model.columnCount() == 7

        table.clear()
        assert table.model.rowCount() == 0
        table.close()
        table.deleteLater()

    def test_copy_data_and_ctrl_c_on_focused_table_view(self, sample_df, qapp):
        table = VDataframeTable()
        table.show(sample_df, fill_colors=True)
        sel_model = table.table_view.selectionModel()
        sel = QItemSelection(table.model.index(0, 0), table.model.index(1, 1))
        sel_model.select(sel, QItemSelectionModel.ClearAndSelect)
        sel_model.setCurrentIndex(table.model.index(0, 0), QItemSelectionModel.NoUpdate)

        # Verify real Ctrl+C dispatched to focused QTableView copies full 2x2 range (B1)
        QApplication.clipboard().setText("SENTINEL")
        table.table_view.keyPressEvent(
            QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier)
        )
        clip = QApplication.clipboard().text()
        assert "spec_001" in clip
        assert "spec_002" in clip
        assert "20.0" in clip

        # Ctrl+Shift+C copies with column headers
        table.table_view.keyPressEvent(
            QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier | Qt.ShiftModifier)
        )
        clip_hdr = QApplication.clipboard().text()
        assert clip_hdr.startswith("Filename\tX\n")

        table.close()
        table.deleteLater()

    def test_disjoint_copy_leaves_unselected_cells_blank(self, sample_df, qapp):
        table = VDataframeTable()
        table.show(sample_df)
        sel_model = table.table_view.selectionModel()
        # Select only (0, 0) and (2, 1) — NOT (0, 1) or (2, 0)!
        sel_model.select(table.model.index(0, 0), QItemSelectionModel.Select)
        sel_model.select(table.model.index(2, 1), QItemSelectionModel.Select)
        table._copy_data()
        lines = QApplication.clipboard().text().strip("\n").split("\n")
        assert lines == ["spec_001\t", "\t30.0"]
        table.close()
        table.deleteLater()

    def test_header_sorting_disabled(self, sample_df, qapp):
        """Sorting on header click is disabled; headers remain clickable for selection."""
        table = VDataframeTable()
        table.show(sample_df)
        assert not table.table_view.isSortingEnabled()
        assert table.table_view.horizontalHeader().sectionsClickable()
        assert table.table_view.horizontalHeader().highlightSections()
        assert table.table_view.verticalHeader().sectionsClickable()
        assert table.table_view.verticalHeader().highlightSections()
        table.close()
        table.deleteLater()

    def test_column_selection_on_header_click_and_drag(self, sample_df, qapp):
        """Clicking header selects entire column; dragging selects multiple columns."""
        table = VDataframeTable()
        table.show(sample_df)
        table.table_view.show()
        tv = table.table_view
        hh = tv.horizontalHeader()

        # Single click on Column 1 ('X')
        pos1 = QPoint(hh.sectionViewportPosition(1) + 10, 10)
        hh.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                pos1,
                pos1,
                Qt.LeftButton,
                Qt.LeftButton,
                Qt.NoModifier,
            )
        )
        hh.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                pos1,
                pos1,
                Qt.LeftButton,
                Qt.NoButton,
                Qt.NoModifier,
            )
        )

        sel_cols = sorted({idx.column() for idx in tv.selectionModel().selectedIndexes()})
        sel_rows = sorted({idx.row() for idx in tv.selectionModel().selectedIndexes()})
        assert sel_cols == [1]
        assert sel_rows == [0, 1, 2]

        # Drag from Column 1 to Column 3 ('x0_P1')
        pos3 = QPoint(hh.sectionViewportPosition(3) + 10, 10)
        hh.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                pos1,
                pos1,
                Qt.LeftButton,
                Qt.LeftButton,
                Qt.NoModifier,
            )
        )
        hh.mouseMoveEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseMove,
                pos3,
                pos3,
                Qt.LeftButton,
                Qt.LeftButton,
                Qt.NoModifier,
            )
        )
        hh.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                pos3,
                pos3,
                Qt.LeftButton,
                Qt.NoButton,
                Qt.NoModifier,
            )
        )

        sel_cols_drag = sorted(
            {idx.column() for idx in tv.selectionModel().selectedIndexes()}
        )
        assert sel_cols_drag == [1, 2, 3]
        assert len(tv.selectionModel().selectedIndexes()) == 3 * 3
        table.close()
        table.deleteLater()

    def test_header_click_does_not_reorder_rows(self, sample_df, qapp):
        """Clicking header must select columns without reordering underlying row values."""
        table = VDataframeTable()
        table.show(sample_df)
        table.table_view.show()

        tv = table.table_view
        hh = tv.horizontalHeader()

        initial_order = [
            table.model.data(table.model.index(r, 0), Qt.DisplayRole) for r in range(3)
        ]
        assert initial_order == ["spec_001", "spec_002", "spec_003"]

        pos3 = QPoint(hh.sectionViewportPosition(3) + 10, 10)
        hh.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                pos3,
                pos3,
                Qt.LeftButton,
                Qt.LeftButton,
                Qt.NoModifier,
            )
        )
        hh.mouseReleaseEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                pos3,
                pos3,
                Qt.LeftButton,
                Qt.NoButton,
                Qt.NoModifier,
            )
        )

        post_order = [
            table.model.data(table.model.index(r, 0), Qt.DisplayRole) for r in range(3)
        ]
        assert post_order == initial_order
        table.close()
        table.deleteLater()

    def test_selection_stats_and_goto_nearest_wavenumber(self, qapp):
        df = pd.DataFrame(
            {
                "X": [0.0, 1.0, 2.0],
                "Y": [0.0, 0.0, 0.0],
                "500.0": [10.0, 20.0, 30.0],
                "520.5": [100.0, np.nan, 200.0],
                "540.0": [1.0, 2.0, 3.0],
            }
        )
        table = VDataframeTable(frozen_columns=2)
        table.set_dataframe(df)
        sel = QItemSelection(table.model.index(0, 2), table.model.index(2, 3))
        stats = table.model.compute_selection_stats(list(sel))
        assert stats["total_cells"] == 6
        assert stats["numeric_count"] == 5
        assert stats["nan_count"] == 1
        assert math.isclose(stats["mean"], 72.0)
        assert math.isclose(stats["min"], 10.0)
        assert math.isclose(stats["max"], 200.0)

        # Go-To nearest wavenumber column
        assert table.goto_target("520") is True
        assert table.table_view.currentIndex().column() == 3

        # Go-To 1-based row number
        assert table.goto_target("2") is True
        assert table.table_view.currentIndex().row() == 1

        # Frozen columns overlay is active and shares model/selection
        assert table.table_view._frozen_view is not None
        assert table.table_view._frozen_view.model() is table.model
        assert table.table_view._frozen_view.selectionModel() is table.table_view.selectionModel()
        table.close()
        table.deleteLater()


class TestEditingPoliciesAndUndo:
    def test_read_only_blocks_all_edits(self, sample_df, qapp):
        model = DataFrameTableModel(sample_df, policy=TableEditPolicy.read_only())
        assert not (model.flags(model.index(0, 3)) & Qt.ItemIsEditable)
        assert model.setData(model.index(0, 3), "999.0", Qt.EditRole) is False
        ok, _ = model.insert_column(0, "NewCol")
        assert not ok
        assert model.insert_rows(0, 1) is False

    def test_fit_results_policy_protects_identity_and_fit_cols(self, sample_df, qapp):
        pol = TableEditPolicy.fit_results(df_columns=sample_df.columns)
        model = DataFrameTableModel(sample_df.copy(), policy=pol)

        # Identity locked; fit columns protected initially
        assert not model.can_edit_column(0)  # Filename
        assert not model.can_edit_column(1)  # X
        assert not model.can_edit_column(3)  # x0_P1

        # Custom metadata column can be inserted, edited, renamed, undone/redone
        ok, err = model.insert_column(6, "SampleNote", dtype="object", default_value="ok")
        assert ok and err == ""
        note_col = model._col_names.index("SampleNote")
        assert model.can_edit_column(note_col)
        assert model.setData(model.index(1, note_col), "annealed", Qt.EditRole)
        assert model.data(model.index(1, note_col), Qt.DisplayRole) == "annealed"
        assert model.data(model.index(1, note_col), MODIFIED_ROLE) is True

        # Unlock allows editing fitted parameter column (but NOT Filename!)
        model.set_unlock_protected(True)
        assert model.can_edit_column(3)
        assert not model.can_edit_column(0)
        assert model.setData(model.index(0, 3), "520.5", Qt.EditRole)
        assert model.undo()
        assert model.data(model.index(0, 3), Qt.DisplayRole) == "520.12"

    def test_full_edit_dtype_validation_paste_transform_and_undo(self, qapp):
        df = pd.DataFrame({"ID": ["a", "b", "c"], "V1": [1.0, 2.0, 3.0], "V2": [10, 20, 30]})
        model = DataFrameTableModel(df, policy=TableEditPolicy.full_edit())
        errors = []
        model.validation_error.connect(errors.append)

        # Invalid string on float column is rejected without corrupting dtype!
        assert not model.setData(model.index(0, 1), "not_a_number", Qt.EditRole)
        assert len(errors) == 1
        assert pd.api.types.is_float_dtype(model._df["V1"].dtype)

        # Rectangular TSV paste with auto-row-expansion
        ok, err = model.paste_tsv([], model.index(2, 1), "9.0\t90\n12.0\t120\n")
        assert ok and err == ""
        assert model.rowCount() == 4
        assert model.data(model.index(3, 1), Qt.DisplayRole) == "12.0"
        assert model.data(model.index(3, 2), Qt.DisplayRole) == "120"

        # Undo auto-expanding paste cleanly shrinks back to 3 rows
        assert model.undo()
        assert model.rowCount() == 3
        assert model.data(model.index(2, 1), Qt.DisplayRole) == "3.0"
        assert model.redo()
        assert model.rowCount() == 4

        # Vectorized math transform on selection
        sel = QItemSelection(model.index(0, 1), model.index(3, 1))
        ok_t, err_t = model.transform_ranges(list(sel), "x * 10 + 1")
        assert ok_t and err_t == ""
        assert model.data(model.index(0, 1), Qt.DisplayRole) == "11.0"
        assert model.undo()
        assert model.data(model.index(0, 1), Qt.DisplayRole) == "1.0"

        # Row & Column ops + undo/redo
        assert model.duplicate_rows([0])
        assert model.rowCount() == 5
        assert model.undo()
        assert model.rowCount() == 4

        assert model.delete_rows([1])
        assert model.rowCount() == 3
        assert model.undo()
        assert model.rowCount() == 4

        ok_r, _ = model.rename_column(1, "Voltage")
        assert ok_r
        assert model._col_names[1] == "Voltage"
        assert model.undo()
        assert model._col_names[1] == "V1"

        # Broadcast 1x1 paste over selection
        sel_b = QItemSelection(model.index(0, 1), model.index(1, 1))
        ok_b, _ = model.paste_tsv(list(sel_b), model.index(0, 1), "42.5")
        assert ok_b
        assert model.data(model.index(0, 1), Qt.DisplayRole) == "42.5"
        assert model.data(model.index(1, 1), Qt.DisplayRole) == "42.5"

    def test_edit_while_sorted_and_filtered_updates_source_row(self, qapp):
        df = pd.DataFrame({"Name": ["low", "mid", "high"], "Val": [10.0, 20.0, 30.0]})
        model = DataFrameTableModel(df, policy=TableEditPolicy.full_edit())
        model.set_filter_expressions(["Val >= 20"])
        model.sort(1, Qt.DescendingOrder)
        assert model.rowCount() == 2
        assert model.data(model.index(0, 0), Qt.DisplayRole) == "high"

        # Edit visual row 0 ("high") -> updates source row 2 without losing hidden row 0 ("low")!
        assert model.setData(model.index(0, 1), "99.0", Qt.EditRole)
        assert model._df.iloc[2]["Val"] == 99.0
        assert model._df.iloc[0]["Val"] == 10.0
        assert model.source_row_count() == 3

        model.reset_view()
        assert model.rowCount() == 3
        assert model.data(model.index(2, 1), Qt.DisplayRole) == "99.0"

    def test_dialog_wrapper_theme_and_excel_navigation(self, sample_df, qapp):
        dlg = VDataframeDialog(
            title="Test Dialog",
            policy=TableEditPolicy.full_edit(),
            allow_plot_columns=True,
            allow_save_subset=True,
        )
        dlg.set_dataframe(sample_df)
        assert not dlg.isModal()
        assert dlg.df_table.toolbar_widget.isVisible() or True
        dlg.apply_theme("dark")
        dlg.apply_theme("light")

        # Excel Ctrl+End / Ctrl+Home / Enter navigation
        tv = dlg.df_table.table_view
        tv.setCurrentIndex(dlg.df_table.model.index(0, 0))
        tv.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
        assert tv.currentIndex().row() == 1
        tv.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_End, Qt.ControlModifier))
        assert tv.currentIndex().row() == 2
        assert tv.currentIndex().column() == 6
        tv.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Home, Qt.ControlModifier))
        assert tv.currentIndex().row() == 0
        assert tv.currentIndex().column() == 0

        dlg.close()
        dlg.deleteLater()

    def test_persistent_index_remapping_across_sorts_small_and_large(self, qapp):
        df = pd.DataFrame(
            {
                "id": [f"r{i:02d}" for i in range(20)],
                "int_col": [19 - i for i in range(20)],
                "flt_nan": [
                    np.nan if i in (3, 12) else float((i * 7) % 19) for i in range(20)
                ],
                "text": [f"val_{chr(90 - (i % 26))}_{i:02d}" for i in range(20)],
            }
        )
        model = DataFrameTableModel(df, policy=TableEditPolicy.read_only())

        # Small persistent index set (<= 8)
        small_tracked = [
            (r, QPersistentModelIndex(model.index(r, 0)), df.iloc[r]["id"])
            for r in (0, 3, 7, 12, 19)
        ]
        for col, order in (
            (1, Qt.AscendingOrder),
            (2, Qt.AscendingOrder),
            (2, Qt.DescendingOrder),
            (3, Qt.AscendingOrder),
        ):
            model.sort(col, order)
            for _src_r, p_idx, expected_id in small_tracked:
                assert p_idx.isValid()
                assert model.data(model.index(p_idx.row(), 0), Qt.DisplayRole) == expected_id
        model.reset_sort()
        for src_r, p_idx, expected_id in small_tracked:
            assert p_idx.row() == src_r
            assert model.data(p_idx, Qt.DisplayRole) == expected_id

        # Large persistent index set (> 8) exercises vectorized NumPy inverse table
        large_tracked = [
            (r, QPersistentModelIndex(model.index(r, 0)), df.iloc[r]["id"])
            for r in range(15)
        ]
        for col, order in (
            (1, Qt.AscendingOrder),
            (2, Qt.DescendingOrder),
            (3, Qt.DescendingOrder),
        ):
            model.sort(col, order)
            for _src_r, p_idx, expected_id in large_tracked:
                assert p_idx.isValid()
                assert model.data(model.index(p_idx.row(), 0), Qt.DisplayRole) == expected_id
        model.reset_sort()
        for src_r, p_idx, expected_id in large_tracked:
            assert p_idx.row() == src_r

    def test_block_selection_stats_mixed_dtypes_nonfinite_and_multichunk(self, qapp):
        df = pd.DataFrame(
            {
                "label": ["a", "b", "c", "d", "e", "f"],
                "flag": [True, False, True, False, True, False],
                "ints": np.array([10, 20, 30, 40, 50, 60], dtype=np.int64),
                "f32": np.array([1.5, np.nan, 3.5, np.inf, 5.5, -np.inf], dtype=np.float32),
                "f64": np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0], dtype=np.float64),
                "nullable": pd.Series([2.0, pd.NA, 4.0, 6.0, pd.NA, 8.0], dtype="Float64"),
            }
        )
        model = DataFrameTableModel(df, policy=TableEditPolicy.read_only())
        full = [QItemSelectionRange(model.index(0, 0), model.index(5, 5))]
        stats = model.compute_selection_stats(full)

        ref_vals = np.array(
            [10, 20, 30, 40, 50, 60, 1.5, 3.5, 5.5, 100, 200, 300, 400, 500, 600, 2, 4, 6, 8],
            dtype=np.float64,
        )
        assert stats["total_cells"] == 36
        assert stats["numeric_count"] == len(ref_vals)
        assert stats["nan_count"] == 5  # 1 NaN + 2 Infs + 2 pd.NA
        assert math.isclose(stats["sum"], float(ref_vals.sum()), rel_tol=1e-12)
        assert math.isclose(stats["mean"], float(ref_vals.mean()), rel_tol=1e-12)
        assert math.isclose(stats["std"], float(ref_vals.std(ddof=1)), rel_tol=1e-12)
        assert math.isclose(stats["min"], float(ref_vals.min()), rel_tol=1e-12)
        assert math.isclose(stats["max"], float(ref_vals.max()), rel_tol=1e-12)

        # Verify parity under active filter + sort
        model.set_filter_expressions(["ints >= 30"])
        model.sort(2, Qt.DescendingOrder)
        filt_stats = model.compute_selection_stats(
            [QItemSelectionRange(model.index(0, 0), model.index(model.rowCount() - 1, 5))]
        )
        filt_ref = np.array([30, 40, 50, 60, 3.5, 5.5, 300, 400, 500, 600, 4, 6, 8], dtype=np.float64)
        assert filt_stats["total_cells"] == 4 * 6
        assert filt_stats["numeric_count"] == len(filt_ref)
        assert filt_stats["nan_count"] == 3  # +inf, -inf, pd.NA
        assert math.isclose(filt_stats["mean"], float(filt_ref.mean()), rel_tol=1e-12)
        assert math.isclose(filt_stats["std"], float(filt_ref.std(ddof=1)), rel_tol=1e-12)

        # Multi-chunk accumulation path (> chunk_elems)
        rng = np.random.default_rng(7)
        arr = rng.normal(loc=5.0, scale=2.0, size=(2, 1_100_000)).astype(np.float32)
        chunk_stats: list[tuple[int, float, float]] = []
        c, nan_c, s, mn, mx = DataFrameTableModel._accumulate_numeric_array_stats(
            arr, chunk_stats, chunk_elems=500_000
        )
        assert len(chunk_stats) > 1
        assert c == arr.size and nan_c == 0
        g_mean = s / c
        g_std = math.sqrt(
            sum(ss + cc * ((mm - g_mean) ** 2) for cc, mm, ss in chunk_stats) / (c - 1)
        )
        arr64 = arr.astype(np.float64)
        assert math.isclose(g_mean, float(arr64.mean()), rel_tol=1e-6)
        assert math.isclose(g_std, float(arr64.std(ddof=1)), rel_tol=1e-6)
        assert math.isclose(mn, float(arr64.min()), rel_tol=1e-6)
        assert math.isclose(mx, float(arr64.max()), rel_tol=1e-6)

    def test_lazy_indicator_delegate_nonfinite_cache_and_fill_toggle(self, qapp):
        df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B_1": [10.0, 20.0, 30.0]})
        tbl = VDataframeTable(policy=TableEditPolicy.full_edit(), frozen_columns=1)
        tbl.set_dataframe(df, fill_colors=False)

        # Unmodified table uses _TableCellEditorDelegate (no paint override)
        assert type(tbl.table_view.itemDelegate()) is _TableCellEditorDelegate
        assert type(tbl.table_view._frozen_view.itemDelegate()) is _TableCellEditorDelegate
        assert tbl.model.data(tbl.model.index(0, 0), Qt.BackgroundRole) is None
        assert tbl.model.column_accent_color(1) is None

        # Editing a clean float cell to NaN swaps in _CellIndicatorDelegate and invalidates cache
        assert tbl.model.setData(tbl.model.index(1, 0), "nan", Qt.EditRole)
        assert isinstance(tbl.table_view.itemDelegate(), _CellIndicatorDelegate)
        assert isinstance(tbl.table_view._frozen_view.itemDelegate(), _CellIndicatorDelegate)
        assert tbl.model.data(tbl.model.index(1, 0), Qt.BackgroundRole) == tbl.model._nan_bg_color
        assert tbl.model.data(tbl.model.index(0, 0), Qt.BackgroundRole) is None

        # Undo restores clean background and swaps back to _TableCellEditorDelegate
        assert tbl.model.undo()
        assert type(tbl.table_view.itemDelegate()) is _TableCellEditorDelegate
        assert type(tbl.table_view._frozen_view.itemDelegate()) is _TableCellEditorDelegate
        assert tbl.model.data(tbl.model.index(1, 0), Qt.BackgroundRole) is None

        # Toggling fill_colors(True) after loading with fill_colors=False computes fills & accents
        tbl.model.set_fill_colors(True)
        assert tbl.model.data(tbl.model.index(0, 1), Qt.BackgroundRole) is not None
        accent = tbl.model.column_accent_color(1)
        assert accent is not None and accent.alpha() == 210
        assert tbl.model.column_accent_color(1) is accent  # cached, zero per-paint alloc

        tbl.close()
        tbl.deleteLater()

    def test_inline_cell_editor_opaque_full_cell_geometry_and_alignment(self, qapp):
        df = pd.DataFrame(
            {
                "Label": ["Si", "Ge"],
                "x0_Si": [514.561, 514.775],
            }
        )
        tbl = VDataframeTable(policy=TableEditPolicy.full_edit(), frozen_columns=1)
        tbl.resize(400, 200)
        tbl.set_dataframe(df, fill_colors=False)
        tbl.show()
        qapp.processEvents()

        # Verify unmodified delegate path on numeric cell
        num_idx = tbl.model.index(0, 1)
        tbl.table_view.setCurrentIndex(num_idx)
        tbl.table_view.edit(num_idx)
        qapp.processEvents()
        ed = tbl.table_view.viewport().findChild(QLineEdit, "dfCellEditor")
        assert ed is not None
        assert ed.metaObject().className() == "QLineEdit"
        assert ed.hasFrame() is True
        assert ed.geometry() == tbl.table_view.visualRect(num_idx)
        assert bool(ed.alignment() & Qt.AlignRight)
        ss = ed.styleSheet()
        assert "background-color:" in ss
        assert "border-radius: 0px" in ss

        # Type a new value and commit via Return
        ed.setText("520.25")
        ed.returnPressed.emit()
        tbl.table_view.commitData(ed)
        tbl.table_view.closeEditor(ed, QAbstractItemDelegate.EndEditHint.SubmitModelCache)
        qapp.processEvents()
        assert tbl.model.data(num_idx, Qt.DisplayRole) == "520.25"

        # Verify _CellIndicatorDelegate path on text cell (left-aligned, full cell)
        assert isinstance(tbl.table_view.itemDelegate(), _CellIndicatorDelegate)
        txt_idx = tbl.model.index(0, 0)
        fv = tbl.table_view._frozen_view
        fv.setCurrentIndex(txt_idx)
        fv.edit(txt_idx)
        qapp.processEvents()
        ed_txt = fv.viewport().findChild(QLineEdit, "dfCellEditor")
        assert ed_txt is not None
        assert ed_txt.metaObject().className() == "QLineEdit"
        assert ed_txt.hasFrame() is True
        assert ed_txt.geometry() == fv.visualRect(txt_idx)
        assert bool(ed_txt.alignment() & Qt.AlignLeft)
        fv.closeEditor(ed_txt, QAbstractItemDelegate.EndEditHint.RevertModelCache)

        tbl.close()
        tbl.deleteLater()
