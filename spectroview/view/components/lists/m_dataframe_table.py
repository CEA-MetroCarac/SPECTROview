"""Virtualized, policy-controlled DataFrame table model with zero-copy sort/filter and delta undo."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import (
    QAbstractTableModel,
    QItemSelectionRange,
    QModelIndex,
    QObject,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor

from spectroview.i18n import tr

# Custom item data roles for delegate rendering and view inspection
MODIFIED_ROLE = int(Qt.UserRole) + 10
LOCKED_ROLE = int(Qt.UserRole) + 11
SEARCH_MATCH_ROLE = int(Qt.UserRole) + 12
ACTIVE_MATCH_ROLE = int(Qt.UserRole) + 13
NUMERIC_ROLE = int(Qt.UserRole) + 14

# Plain-int role constants and precomputed Qt enum values for hot paint paths
_ROLE_DISPLAY = int(Qt.DisplayRole)
_ROLE_EDIT = int(Qt.EditRole)
_ROLE_ALIGN = int(Qt.TextAlignmentRole)
_ROLE_BG = int(Qt.BackgroundRole)
_HANDLED_ROLES = frozenset(
    (
        _ROLE_DISPLAY,
        _ROLE_BG,
        _ROLE_ALIGN,
        _ROLE_EDIT,
        MODIFIED_ROLE,
        NUMERIC_ROLE,
        LOCKED_ROLE,
        SEARCH_MATCH_ROLE,
        ACTIVE_MATCH_ROLE,
    )
)
_ALIGN_RIGHT = Qt.AlignRight | Qt.AlignVCenter
_ALIGN_LEFT = Qt.AlignLeft | Qt.AlignVCenter
_FLAGS_NONE = Qt.NoItemFlags
_FLAGS_RO = Qt.ItemIsEnabled | Qt.ItemIsSelectable
_FLAGS_RW = _FLAGS_RO | Qt.ItemIsEditable

DEFAULT_FIT_IDENTITY_COLUMNS: frozenset[str] = frozenset(
    {"Filename", "X", "Y", "Quadrant", "Zone"}
)
FIT_PARAM_PREFIXES: tuple[str, ...] = (
    "x0_",
    "fwhm_",
    "fwhm_l_",
    "fwhm_r_",
    "ampli_",
    "area_",
    "sigma_",
    "gamma_",
    "fraction_",
    "height_",
    "alpha_",
    "q_",
    "tau_",
    "tau1_",
    "tau2_",
    "A_",
    "A1_",
    "A2_",
    "B_",
    "CLS_",
)
FIT_METRIC_COLUMNS: frozenset[str] = frozenset({"R2", "r2", "R^2", "Chi2", "chi2"})

_NA_STRINGS = frozenset({"", "nan", "na", "null", "none"})
_TRUE_STRINGS = frozenset({"true", "1", "yes"})
_FALSE_STRINGS = frozenset({"false", "0", "no"})


def _is_fit_parameter_column(col_name: str) -> bool:
    name = str(col_name)
    return name in FIT_METRIC_COLUMNS or name.startswith(FIT_PARAM_PREFIXES)


def _is_scalar_na(val: Any) -> bool:
    """Fast scalar NA check that tolerates non-scalar objects gracefully."""
    if val is None or val is pd.NA or val is pd.NaT:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(float(val))
    try:
        res = pd.isna(val)
        return bool(res) if np.ndim(res) == 0 else False
    except Exception:
        return False


def _is_scalar_nonfinite(val: Any) -> bool:
    if isinstance(val, (float, np.floating)):
        return not math.isfinite(float(val))
    return _is_scalar_na(val)


@dataclass
class TableEditPolicy:
    """Declarative capability policy controlling mutability in each workspace context."""

    mode: str = "read_only"  # "read_only" | "schema_protected" | "full_edit"
    allow_cell_edit: bool = False
    allow_row_ops: bool = False
    allow_col_ops: bool = False
    allow_rename_columns: bool = False
    locked_columns: frozenset[str] = frozenset()
    protected_columns: frozenset[str] = frozenset()
    unlock_protected: bool = False
    allow_auto_expand_on_paste: bool = False

    @classmethod
    def read_only(cls) -> TableEditPolicy:
        """Read-only inspection policy (used for raw/processed hyperspectral maps)."""
        return cls(
            mode="read_only",
            allow_cell_edit=False,
            allow_row_ops=False,
            allow_col_ops=False,
            allow_rename_columns=False,
            allow_auto_expand_on_paste=False,
        )

    @classmethod
    def fit_results(
        cls,
        df_columns: Any = (),
        *,
        locked_columns: frozenset[str] | None = None,
        protected_columns: frozenset[str] | None = None,
        unlock_protected: bool = False,
    ) -> TableEditPolicy:
        """Schema-protected policy for Fit Results tables in Spectra and Maps workspaces."""
        locked = (
            DEFAULT_FIT_IDENTITY_COLUMNS
            if locked_columns is None
            else frozenset(str(c) for c in locked_columns)
        )
        if protected_columns is None:
            protected = frozenset(
                str(c) for c in df_columns if _is_fit_parameter_column(str(c))
            )
        else:
            protected = frozenset(str(c) for c in protected_columns)
        return cls(
            mode="schema_protected",
            allow_cell_edit=True,
            allow_row_ops=False,
            allow_col_ops=True,
            allow_rename_columns=True,
            locked_columns=locked,
            protected_columns=protected,
            unlock_protected=unlock_protected,
            allow_auto_expand_on_paste=False,
        )

    @classmethod
    def full_edit(cls) -> TableEditPolicy:
        """Full Excel-like editing policy (used for Graphs workspace DataFrames)."""
        return cls(
            mode="full_edit",
            allow_cell_edit=True,
            allow_row_ops=True,
            allow_col_ops=True,
            allow_rename_columns=True,
            allow_auto_expand_on_paste=True,
        )

    def is_column_locked(self, col_name: str) -> bool:
        """Return True if *col_name* is permanently locked by this policy."""
        return str(col_name) in self.locked_columns

    def is_column_protected(self, col_name: str) -> bool:
        """Return True if *col_name* is protected and not currently unlocked."""
        if self.unlock_protected:
            return False
        name = str(col_name)
        return name in self.protected_columns

    def can_edit_column(self, col_name: str) -> bool:
        """Return True if cell values in *col_name* may currently be edited."""
        if not self.allow_cell_edit:
            return False
        if self.is_column_locked(col_name) or self.is_column_protected(col_name):
            return False
        return True

    def can_delete_or_rename_column(self, col_name: str) -> bool:
        """Return True if *col_name* may be deleted or renamed."""
        if self.mode == "read_only":
            return False
        if self.is_column_locked(col_name) or self.is_column_protected(col_name):
            return False
        return self.allow_col_ops or self.allow_rename_columns


# ─────────────────────────────────────────────────────────────────────────────
# Delta Undo/Redo Commands
# ─────────────────────────────────────────────────────────────────────────────

class _BaseUndoCommand:
    description: str = ""

    def undo(self, model: DataFrameTableModel) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def redo(self, model: DataFrameTableModel) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass
class CellPatchCommand(_BaseUndoCommand):
    """Stores only the old and new values of modified cells in one or more columns."""

    source_rows: np.ndarray
    col_indices: list[int]
    old_values: list[np.ndarray]
    new_values: list[np.ndarray]
    old_dtypes: list[Any]
    new_dtypes: list[Any] | None = None
    description: str = "Edit cells"
    # Optional rows appended during auto-expanding paste (removed on undo, re-appended on redo)
    appended_rows: int = 0
    appended_columns: list[tuple[int, str, pd.Series]] | None = None
    prev_modified: list[tuple[tuple[int, int], bool]] | None = None

    def _apply_patch(
        self,
        model: DataFrameTableModel,
        values_list: list[np.ndarray],
        dtypes_list: list[Any] | None,
        *,
        is_undo: bool,
    ) -> None:
        if is_undo:
            # Write values back before dropping appended rows/columns so source_rows stay valid
            if self.appended_rows > 0:
                model._apply_cell_values_raw(
                    self.source_rows[self.source_rows < (len(model._df) - self.appended_rows)],
                    self.col_indices,
                    [
                        vals[self.source_rows < (len(model._df) - self.appended_rows)]
                        for vals in values_list
                    ],
                    dtypes_list,
                )
                model._truncate_rows_raw(len(model._df) - self.appended_rows)
            else:
                model._apply_cell_values_raw(
                    self.source_rows, self.col_indices, values_list, dtypes_list
                )
            if self.appended_columns:
                model._drop_columns_raw([entry[0] for entry in self.appended_columns])
        else:
            if self.appended_columns:
                for pos, cname, ser in sorted(self.appended_columns, key=lambda e: e[0]):
                    model._insert_column_raw(pos, cname, ser)
            if self.appended_rows > 0:
                model._append_blank_rows_raw(self.appended_rows)
            model._apply_cell_values_raw(
                self.source_rows, self.col_indices, values_list, dtypes_list
            )

        if self.prev_modified:
            for key, had_flag in self.prev_modified:
                if is_undo:
                    if had_flag:
                        model._modified_cells.add(key)
                    else:
                        model._modified_cells.discard(key)
                else:
                    model._modified_cells.add(key)

        model._on_post_cell_patch(
            self.col_indices,
            structural=bool(self.appended_rows or self.appended_columns),
        )

    def undo(self, model: DataFrameTableModel) -> None:
        self._apply_patch(model, self.old_values, self.old_dtypes, is_undo=True)

    def redo(self, model: DataFrameTableModel) -> None:
        self._apply_patch(model, self.new_values, self.new_dtypes, is_undo=False)


@dataclass
class RowInsertCommand(_BaseUndoCommand):
    """Stores positional insert point and inserted row DataFrame."""

    insert_pos: int
    row_df: pd.DataFrame
    description: str = "Insert rows"

    def undo(self, model: DataFrameTableModel) -> None:
        rows = list(range(self.insert_pos, self.insert_pos + len(self.row_df)))
        model._delete_rows_raw(rows)

    def redo(self, model: DataFrameTableModel) -> None:
        model._insert_rows_raw(self.insert_pos, self.row_df)


@dataclass
class RowDeleteCommand(_BaseUndoCommand):
    """Stores sorted source row indices and the removed slice for exact restoration."""

    source_rows: list[int]
    removed_df: pd.DataFrame
    description: str = "Delete rows"

    def undo(self, model: DataFrameTableModel) -> None:
        model._restore_rows_raw(self.source_rows, self.removed_df)

    def redo(self, model: DataFrameTableModel) -> None:
        model._delete_rows_raw(self.source_rows)


@dataclass
class ColumnInsertCommand(_BaseUndoCommand):
    """Stores inserted column position, name, and Series values."""

    col_pos: int
    col_name: str
    values: pd.Series
    description: str = "Insert column"

    def undo(self, model: DataFrameTableModel) -> None:
        model._drop_columns_raw([self.col_pos])
        model._on_post_schema_change("delete_column")

    def redo(self, model: DataFrameTableModel) -> None:
        model._insert_column_raw(self.col_pos, self.col_name, self.values)
        model._on_post_schema_change("insert_column")


@dataclass
class ColumnDeleteCommand(_BaseUndoCommand):
    """Stores deleted columns as ``(col_pos, col_name, Series)`` sorted ascending."""

    col_entries: list[tuple[int, str, pd.Series]]
    description: str = "Delete columns"

    def undo(self, model: DataFrameTableModel) -> None:
        for pos, name, ser in sorted(self.col_entries, key=lambda e: e[0]):
            model._insert_column_raw(pos, name, ser)
        model._on_post_schema_change("restore_columns")

    def redo(self, model: DataFrameTableModel) -> None:
        model._drop_columns_raw([entry[0] for entry in self.col_entries])
        model._on_post_schema_change("delete_columns")


@dataclass
class ColumnRenameCommand(_BaseUndoCommand):
    """Stores O(1) column header rename metadata."""

    col_pos: int
    old_name: str
    new_name: str
    description: str = "Rename column"

    def undo(self, model: DataFrameTableModel) -> None:
        model._rename_column_raw(self.col_pos, self.new_name, self.old_name)

    def redo(self, model: DataFrameTableModel) -> None:
        model._rename_column_raw(self.col_pos, self.old_name, self.new_name)


class DataFrameUndoStack:
    """Bounded command-delta undo/redo stack for DataFrameTableModel."""

    def __init__(self, max_depth: int = 100):
        self._max_depth = max(1, int(max_depth))
        self._undo_stack: list[_BaseUndoCommand] = []
        self._redo_stack: list[_BaseUndoCommand] = []

    def push(self, command: _BaseUndoCommand) -> None:
        self._undo_stack.append(command)
        if len(self._undo_stack) > self._max_depth:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def undo(self, model: DataFrameTableModel) -> bool:
        if not self._undo_stack:
            return False
        cmd = self._undo_stack.pop()
        cmd.undo(model)
        self._redo_stack.append(cmd)
        model.undo_state_changed.emit()
        return True

    def redo(self, model: DataFrameTableModel) -> bool:
        if not self._redo_stack:
            return False
        cmd = self._redo_stack.pop()
        cmd.redo(model)
        self._undo_stack.append(cmd)
        model.undo_state_changed.emit()
        return True

    def clear(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    @property
    def undo_count(self) -> int:
        return len(self._undo_stack)

    @property
    def redo_count(self) -> int:
        return len(self._redo_stack)


# ─────────────────────────────────────────────────────────────────────────────
# Virtualized DataFrame Table Model
# ─────────────────────────────────────────────────────────────────────────────

class DataFrameTableModel(QAbstractTableModel):
    """Virtualized Qt table model backed by a pandas DataFrame.

    Features:
    - Lazy positional column array cache (O(1) init even on 1,000+ columns,
      immune to duplicate column labels)
    - Zero-copy index permutation layer (``_view_rows``) for sorting & filtering
    - Strict dtype-preserving inline editing, TSV paste, math transforms, and
      bounded command-delta undo/redo
    - Fast ``QItemSelectionRange``-based clipboard export and vectorized stats
    """

    DEFAULT_PALETTE = [
        "#bda16d",
        "#a27ba0",
        "#cb5b12",
        "#23993b",
        "#008281",
        "#147ce4",
    ]

    data_modified = Signal()
    schema_modified = Signal(dict)
    dataframe_replaced = Signal(object)
    undo_state_changed = Signal()
    view_state_changed = Signal()
    validation_error = Signal(str)

    def __init__(
        self,
        df: pd.DataFrame | None = None,
        fill_colors: bool = True,
        palette: list[str] | None = None,
        policy: TableEditPolicy | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self._palette = palette or list(self.DEFAULT_PALETTE)
        self._fill_colors = fill_colors
        self._policy = policy if policy is not None else TableEditPolicy.read_only()
        self._df: pd.DataFrame = pd.DataFrame()
        self._col_cache: dict[int, np.ndarray] = {}
        self._col_names: list[str] = []
        self._n_rows: int = 0
        self._n_cols: int = 0
        self._col_is_numeric: list[bool] = []
        self._col_is_numpy_float: list[bool] = []
        self._col_is_numpy_int: list[bool] = []
        self._col_editable: list[bool] = []
        self._all_read_only: bool = self._policy.mode == "read_only"
        self._col_has_nonfinite: dict[int, bool] = {}
        self._col_colors: list[QColor] = []
        self._col_accent_colors: list[QColor] = []
        self._prefix_colors: dict[str, QColor] = {}
        self._view_rows: np.ndarray | None = None  # None = identity 0..len(_df)-1
        self._sort_specs: list[tuple[int, bool]] = []  # (col_idx, ascending)
        self._filter_expressions: list[str] = []
        self._value_filters: list[tuple[int, str, Any]] = []  # (col_idx, op, val)
        self._modified_cells: set[tuple[int, int]] = set()
        self._search_matches: list[tuple[int, int]] = []
        self._search_match_set: set[tuple[int, int]] = set()
        self._active_match_idx: int = -1
        self._display_decimals: int | None = None
        self._scientific_notation: bool = False
        self._highlight_nans: bool = True
        self._nan_bg_color: QColor = QColor(245, 194, 122, 38)
        self._match_bg_color: QColor = QColor(91, 140, 255, 70)
        self._active_match_bg_color: QColor = QColor(91, 140, 255, 130)
        self.undo_stack = DataFrameUndoStack(max_depth=100)
        self._refresh_theme_palette_cache()
        self.set_data(df)

    # ── Theme helpers ─────────────────────────────────────────────────────

    def _refresh_theme_palette_cache(self) -> None:
        try:
            from spectroview.view.theme import current_tokens

            tok = current_tokens()
            is_dark = tok.is_dark
            accent = QColor(tok.accent)
            warning = QColor(tok.warning)
        except Exception:
            is_dark = True
            accent = QColor("#5B8CFF")
            warning = QColor("#F5C27A")

        self._alpha = 52 if is_dark else 36
        self._nan_bg_color = QColor(warning)
        self._nan_bg_color.setAlpha(38 if is_dark else 42)
        self._match_bg_color = QColor(accent)
        self._match_bg_color.setAlpha(72 if is_dark else 58)
        self._active_match_bg_color = QColor(accent)
        self._active_match_bg_color.setAlpha(135 if is_dark else 110)

    def _compute_column_colors(self, columns: Any) -> list[QColor]:
        prefix_colors: dict[str, QColor] = {}
        prefix_accents: dict[str, QColor] = {}
        col_colors: list[QColor] = []
        col_accents: list[QColor] = []
        alpha = getattr(self, "_alpha", 52)
        for col_name in columns:
            name_str = str(col_name)
            prefix = name_str.split("_")[0] if "_" in name_str else name_str
            if prefix not in prefix_colors:
                color_index = len(prefix_colors) % len(self._palette)
                base_hex = self._palette[color_index]
                c = QColor(base_hex)
                c.setAlpha(alpha)
                prefix_colors[prefix] = c
                accent = QColor(base_hex)
                accent.setAlpha(210)
                prefix_accents[prefix] = accent
            col_colors.append(prefix_colors[prefix])
            col_accents.append(prefix_accents[prefix])
        self._prefix_colors = prefix_colors
        self._col_accent_colors = col_accents
        return col_colors

    def column_accent_color(self, col: int) -> QColor | None:
        """Return a cached opaque prefix accent color suitable for a thin header stripe."""
        if not self._fill_colors or col < 0 or col >= len(self._col_accent_colors):
            return None
        return self._col_accent_colors[col]

    def refresh_theme_colors(self) -> None:
        """Recompute translucent theme-aware fills and notify views."""
        self._refresh_theme_palette_cache()
        if self._fill_colors:
            self._col_colors = self._compute_column_colors(self._col_names)
        else:
            self._col_colors = []
            self._col_accent_colors = []
            self._prefix_colors = {}
        if self.rowCount() > 0 and self.columnCount() > 0:
            tl = self.index(0, 0)
            br = self.index(self.rowCount() - 1, self.columnCount() - 1)
            self.dataChanged.emit(tl, br, [Qt.BackgroundRole])

    # ── Metadata & policy accessors ───────────────────────────────────────

    def _set_view_rows(self, view_rows: np.ndarray | None) -> None:
        self._view_rows = view_rows
        self._n_rows = int(len(view_rows)) if view_rows is not None else len(self._df)

    def _sync_editability_cache(self) -> None:
        self._all_read_only = self._policy.mode == "read_only"
        if self._all_read_only:
            self._col_editable = [False] * self._n_cols
        else:
            self._col_editable = [
                self._policy.can_edit_column(name) for name in self._col_names
            ]

    @property
    def policy(self) -> TableEditPolicy:
        return self._policy

    def set_policy(self, policy: TableEditPolicy) -> None:
        self._policy = policy
        self._sync_editability_cache()
        if self.columnCount() > 0:
            self.headerDataChanged.emit(Qt.Horizontal, 0, self.columnCount() - 1)
        self.view_state_changed.emit()

    def set_unlock_protected(self, unlocked: bool) -> None:
        self._policy.unlock_protected = bool(unlocked)
        self._sync_editability_cache()
        if self.columnCount() > 0:
            self.headerDataChanged.emit(Qt.Horizontal, 0, self.columnCount() - 1)
        self.view_state_changed.emit()

    @property
    def fill_colors(self) -> bool:
        return self._fill_colors

    def set_fill_colors(self, fill: bool) -> None:
        self._fill_colors = bool(fill)
        if self._fill_colors and len(self._col_colors) != self._n_cols:
            self._col_colors = self._compute_column_colors(self._col_names)
        if self.rowCount() > 0 and self.columnCount() > 0:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self.rowCount() - 1, self.columnCount() - 1),
                [Qt.BackgroundRole],
            )

    def can_edit_column(self, col_idx: int) -> bool:
        return 0 <= col_idx < self._n_cols and self._col_editable[col_idx]

    def can_delete_or_rename_column(self, col_idx: int) -> bool:
        if col_idx < 0 or col_idx >= len(self._col_names):
            return False
        return self._policy.can_delete_or_rename_column(self._col_names[col_idx])

    @property
    def has_modifications(self) -> bool:
        return bool(self._modified_cells) or self.undo_stack.can_undo

    @property
    def sort_specs(self) -> list[tuple[int, bool]]:
        return list(self._sort_specs)

    @property
    def filter_expressions(self) -> list[str]:
        return list(self._filter_expressions)

    @property
    def value_filters(self) -> list[tuple[int, str, Any]]:
        return list(self._value_filters)

    @property
    def is_filtered(self) -> bool:
        return bool(self._filter_expressions or self._value_filters)

    @property
    def is_sorted(self) -> bool:
        return bool(self._sort_specs)

    def source_row_count(self) -> int:
        return len(self._df)

    def set_display_format(
        self, *, decimals: int | None = None, scientific: bool = False
    ) -> None:
        """Configure non-destructive display formatting for floating-point columns."""
        self._display_decimals = decimals
        self._scientific_notation = bool(scientific)
        if self.rowCount() > 0 and self.columnCount() > 0:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self.rowCount() - 1, self.columnCount() - 1),
                [Qt.DisplayRole],
            )

    # ── Data loading & positional column cache ────────────────────────────

    def _sync_column_metadata(self) -> None:
        self._col_names = [str(c) for c in self._df.columns]
        self._n_cols = len(self._col_names)
        self._n_rows = (
            int(len(self._view_rows)) if self._view_rows is not None else len(self._df)
        )
        dtype_cache: dict[Any, tuple[bool, bool, bool]] = {}
        is_num: list[bool] = []
        is_np_float: list[bool] = []
        is_np_int: list[bool] = []
        for dt in self._df.dtypes._values:
            info = dtype_cache.get(dt)
            if info is None:
                np_f = isinstance(dt, np.dtype) and bool(np.issubdtype(dt, np.floating))
                np_i = isinstance(dt, np.dtype) and bool(np.issubdtype(dt, np.integer))
                num = np_f or np_i or bool(pd.api.types.is_numeric_dtype(dt))
                info = (num, np_f, np_i)
                dtype_cache[dt] = info
            is_num.append(info[0])
            is_np_float.append(info[1])
            is_np_int.append(info[2])
        self._col_is_numeric = is_num
        self._col_is_numpy_float = is_np_float
        self._col_is_numpy_int = is_np_int
        if self._fill_colors:
            self._col_colors = self._compute_column_colors(self._col_names)
        else:
            self._col_colors = []
            self._col_accent_colors = []
            self._prefix_colors = {}
        self._col_cache.clear()
        self._col_has_nonfinite.clear()
        self._sync_editability_cache()

    def set_data(
        self,
        df: pd.DataFrame | None,
        *,
        fill_colors: bool | None = None,
        policy: TableEditPolicy | None = None,
        preserve_view_state: bool = False,
    ) -> None:
        """Replace underlying DataFrame and reset model cleanly.

        Preserves column headers for ``0 × K`` DataFrames (only coercing
        ``None`` to a ``0 × 0`` DataFrame).
        """
        old_cols = list(self._col_names)
        old_sort_specs = list(self._sort_specs)
        old_exprs = list(self._filter_expressions)
        old_val_filters = list(self._value_filters)

        self.beginResetModel()
        if fill_colors is not None:
            self._fill_colors = bool(fill_colors)
        if policy is not None:
            self._policy = policy

        self._df = df if df is not None else pd.DataFrame()
        if not preserve_view_state:
            self._view_rows = None
        self._sync_column_metadata()

        if not preserve_view_state:
            self._set_view_rows(None)
            self._sort_specs = []
            self._filter_expressions = []
            self._value_filters = []
            self._modified_cells.clear()
            self._search_matches.clear()
            self._search_match_set.clear()
            self._active_match_idx = -1
            self.undo_stack.clear()
        else:
            # Retain only sorts/filters whose column positions remain valid
            n_cols = len(self._col_names)
            if self._col_names == old_cols:
                self._sort_specs = [
                    (c, asc) for c, asc in old_sort_specs if 0 <= c < n_cols
                ]
                self._value_filters = [
                    vf for vf in old_val_filters if 0 <= vf[0] < n_cols
                ]
            else:
                self._sort_specs = []
                self._value_filters = []
            self._filter_expressions = old_exprs
            self._set_view_rows(self._compute_view_rows_array())
            self._search_matches.clear()
            self._search_match_set.clear()
            self._active_match_idx = -1

        self.endResetModel()
        self.undo_state_changed.emit()
        self.view_state_changed.emit()

    def _get_col_array(self, col: int) -> np.ndarray:
        """Lazily return positional 1D column backing array (duplicate-column safe)."""
        arr = self._col_cache.get(col)
        if arr is None:
            arr = self._df.iloc[:, col]._values
            self._col_cache[col] = arr
        return arr

    def source_row(self, visual_row: int) -> int:
        if self._view_rows is not None:
            return int(self._view_rows[visual_row])
        return visual_row

    def visual_row_for_source(self, src_row: int) -> int | None:
        if self._view_rows is None:
            return src_row if 0 <= src_row < len(self._df) else None
        matches = np.nonzero(self._view_rows == src_row)[0]
        return int(matches[0]) if len(matches) > 0 else None

    def _column_has_nonfinite(self, col: int) -> bool:
        """Lazily detect whether *col* holds any NaN or ±Inf value (cached until edit)."""
        cached = self._col_has_nonfinite.get(col)
        if cached is not None:
            return cached
        if self._col_is_numpy_int[col]:
            has_nf = False
        elif self._col_is_numpy_float[col]:
            arr = self._get_col_array(col)
            if arr.size == 0:
                has_nf = False
            else:
                has_nf = not (
                    math.isfinite(float(arr.min())) and math.isfinite(float(arr.max()))
                )
        else:
            has_nf = bool(pd.isna(self._get_col_array(col)).any())
        self._col_has_nonfinite[col] = has_nf
        return has_nf

    # ── QAbstractTableModel overrides ─────────────────────────────────────

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return self._n_rows

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return self._n_cols

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return _FLAGS_NONE
        if self._all_read_only:
            return _FLAGS_RO
        col = index.column()
        if 0 <= col < self._n_cols and self._col_editable[col]:
            return _FLAGS_RW
        return _FLAGS_RO

    def _format_display_value(self, val: Any, is_numeric: bool) -> str:
        if _is_scalar_na(val):
            return ""
        if is_numeric and isinstance(val, (float, np.floating)):
            fval = float(val)
            if not math.isfinite(fval):
                return str(fval)
            if self._scientific_notation:
                prec = 3 if self._display_decimals is None else self._display_decimals
                return f"{fval:.{prec}e}"
            if self._display_decimals is not None:
                return f"{fval:.{self._display_decimals}f}"
        return str(val)

    def data(self, index: QModelIndex, role: int = _ROLE_DISPLAY):
        if role not in _HANDLED_ROLES:
            return None
        if not index.isValid():
            return None

        vrow = index.row()
        col = index.column()
        if col < 0 or col >= self._n_cols or vrow < 0 or vrow >= self._n_rows:
            return None

        if role == _ROLE_DISPLAY:
            view_rows = self._view_rows
            src_row = int(view_rows[vrow]) if view_rows is not None else vrow
            arr = self._col_cache.get(col)
            if arr is None:
                arr = self._df.iloc[:, col]._values
                self._col_cache[col] = arr
            val = arr[src_row]
            if self._col_is_numpy_float[col]:
                if val != val:
                    return ""
                if self._display_decimals is None and not self._scientific_notation:
                    return str(val)
                fval = float(val)
                if not math.isfinite(fval):
                    return str(fval)
                if self._scientific_notation:
                    prec = 3 if self._display_decimals is None else self._display_decimals
                    return f"{fval:.{prec}e}"
                return f"{fval:.{self._display_decimals}f}"
            if self._col_is_numpy_int[col]:
                return str(val)
            return self._format_display_value(val, self._col_is_numeric[col])

        if role == _ROLE_ALIGN:
            return _ALIGN_RIGHT if self._col_is_numeric[col] else _ALIGN_LEFT

        if role == _ROLE_BG:
            if self._search_match_set and (vrow, col) in self._search_match_set:
                if (
                    0 <= self._active_match_idx < len(self._search_matches)
                    and self._search_matches[self._active_match_idx] == (vrow, col)
                ):
                    return self._active_match_bg_color
                return self._match_bg_color
            if self._highlight_nans and self._column_has_nonfinite(col):
                view_rows = self._view_rows
                src_row = int(view_rows[vrow]) if view_rows is not None else vrow
                arr = self._col_cache.get(col)
                if arr is None:
                    arr = self._df.iloc[:, col]._values
                    self._col_cache[col] = arr
                val = arr[src_row]
                if self._col_is_numpy_float[col]:
                    if not math.isfinite(float(val)):
                        return self._nan_bg_color
                elif self._col_is_numeric[col]:
                    if _is_scalar_nonfinite(val):
                        return self._nan_bg_color
                elif _is_scalar_na(val):
                    return self._nan_bg_color
            if self._fill_colors and col < len(self._col_colors):
                return self._col_colors[col]
            return None

        if role == NUMERIC_ROLE:
            return self._col_is_numeric[col]

        if role == LOCKED_ROLE:
            return not self._all_read_only and not self._col_editable[col]

        if role == MODIFIED_ROLE:
            if not self._modified_cells:
                return False
            view_rows = self._view_rows
            src_row = int(view_rows[vrow]) if view_rows is not None else vrow
            return (src_row, col) in self._modified_cells

        if role == SEARCH_MATCH_ROLE:
            return (
                bool(self._search_match_set)
                and (vrow, col) in self._search_match_set
            )

        if role == ACTIVE_MATCH_ROLE:
            return (
                0 <= self._active_match_idx < len(self._search_matches)
                and self._search_matches[self._active_match_idx] == (vrow, col)
            )

        if role == _ROLE_EDIT:
            view_rows = self._view_rows
            src_row = int(view_rows[vrow]) if view_rows is not None else vrow
            arr = self._col_cache.get(col)
            if arr is None:
                arr = self._df.iloc[:, col]._values
                self._col_cache[col] = arr
            val = arr[src_row]
            if _is_scalar_na(val):
                return ""
            return str(val)

        return None

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.DisplayRole,
    ):
        if orientation == Qt.Horizontal:
            if section < 0 or section >= len(self._col_names):
                return None
            col_name = self._col_names[section]
            if role == Qt.DisplayRole:
                suffix = ""
                for rank, (scol, asc) in enumerate(self._sort_specs):
                    if scol == section:
                        arrow = "▲" if asc else "▼"
                        suffix = (
                            f" {arrow}{rank + 1}"
                            if len(self._sort_specs) > 1
                            else f" {arrow}"
                        )
                        break
                if (
                    self._policy.mode == "schema_protected"
                    and not self.can_edit_column(section)
                ):
                    return f"🔒 {col_name}{suffix}"
                return f"{col_name}{suffix}"
            if role == Qt.ToolTipRole:
                dtype_str = str(self._df.dtypes.iloc[section])
                non_null = int(self._df.iloc[:, section].notna().sum())
                status = ""
                if self._policy.is_column_locked(col_name):
                    status = tr("Locked (identity column)")
                elif self._policy.is_column_protected(col_name):
                    status = tr("Protected (unlock to edit)")
                elif self._policy.can_edit_column(col_name):
                    status = tr("Editable")
                else:
                    status = tr("Read-only")
                return f"{col_name}\n{dtype_str} | {non_null:,}/{len(self._df):,} non-null\n{status}"
        elif orientation == Qt.Vertical and role == Qt.DisplayRole:
            if 0 <= section < self.rowCount():
                return str(self.source_row(section) + 1)
        return None

    # ── Zero-Copy Sorting & Filtering ─────────────────────────────────────

    def _evaluate_filter_mask(self) -> tuple[np.ndarray | None, str]:
        """Compute boolean mask over ``self._df`` rows without copying ``_df``."""
        n = len(self._df)
        if n == 0 or (not self._filter_expressions and not self._value_filters):
            return None, ""

        mask = np.ones(n, dtype=bool)
        if self._filter_expressions:
            from spectroview.ai_features.utils.safe_eval import safe_dataframe_query

            for expr in self._filter_expressions:
                expr_clean = expr.strip()
                if not expr_clean:
                    continue
                try:
                    # Query only evaluates matching index positions on the current active subset
                    sub_pos = np.nonzero(mask)[0]
                    if len(sub_pos) == 0:
                        break
                    # Build minimal column-sliced frame only when needed; safe_dataframe_query
                    # preserves original integer positions via RangeIndex replacement.
                    tmp_index = np.arange(n)
                    if mask.all():
                        matched_df = safe_dataframe_query(
                            self._df.set_axis(tmp_index, axis=0), expr_clean
                        )
                        new_mask = np.zeros(n, dtype=bool)
                        new_mask[matched_df.index.to_numpy(dtype=np.int64)] = True
                        mask = new_mask
                    else:
                        sub_df = self._df.iloc[sub_pos].set_axis(sub_pos, axis=0)
                        matched_df = safe_dataframe_query(sub_df, expr_clean)
                        new_mask = np.zeros(n, dtype=bool)
                        new_mask[matched_df.index.to_numpy(dtype=np.int64)] = True
                        mask = new_mask
                except Exception as exc:
                    return None, str(exc)

        for col_idx, op, val in self._value_filters:
            if col_idx < 0 or col_idx >= len(self._col_names):
                continue
            arr = self._get_col_array(col_idx)
            if op == "notna":
                mask &= ~pd.isna(arr)
            elif op == "isna":
                mask &= pd.isna(arr)
            elif op == "eq":
                if _is_scalar_na(val):
                    mask &= pd.isna(arr)
                else:
                    mask &= np.asarray(arr == val, dtype=bool)
            elif op == "ne":
                if _is_scalar_na(val):
                    mask &= ~pd.isna(arr)
                else:
                    eq_mask = np.asarray(arr == val, dtype=bool)
                    mask &= ~eq_mask

        return mask, ""

    def _compute_sort_order(self, base_rows: np.ndarray | None) -> np.ndarray:
        """Compute stable index permutation over *base_rows* for ``self._sort_specs``."""
        n = len(self._df) if base_rows is None else len(base_rows)
        if not self._sort_specs or n <= 1:
            return np.arange(len(self._df), dtype=np.int64) if base_rows is None else base_rows

        order: np.ndarray | None = None if base_rows is None else base_rows.copy()
        # Apply stable argsort from least-significant to most-significant key
        for col_idx, ascending in reversed(self._sort_specs):
            if col_idx < 0 or col_idx >= self._n_cols:
                continue
            raw_col = self._get_col_array(col_idx)
            keys = raw_col if order is None else raw_col[order]
            if isinstance(keys, np.ndarray) and np.issubdtype(keys.dtype, np.integer):
                local = np.argsort(keys, kind="mergesort")
                if not ascending:
                    local = local[::-1]
                order = (
                    np.ascontiguousarray(local, dtype=np.int64)
                    if order is None
                    else order[local]
                )
                continue
            if isinstance(keys, np.ndarray) and np.issubdtype(keys.dtype, np.floating):
                na_mask = np.isnan(keys)
                if not na_mask.any():
                    local = np.argsort(keys, kind="mergesort")
                    if not ascending:
                        local = local[::-1]
                    order = (
                        np.ascontiguousarray(local, dtype=np.int64)
                        if order is None
                        else order[local]
                    )
                    continue
            else:
                na_mask = np.asarray(pd.isna(keys), dtype=bool)
            non_na_idx = np.nonzero(~na_mask)[0]
            na_idx = np.nonzero(na_mask)[0]
            if len(non_na_idx) > 0:
                valid_keys = keys[non_na_idx]
                try:
                    local = np.argsort(valid_keys, kind="mergesort")
                except TypeError:
                    # Safe fallback for mixed str/float object columns
                    str_keys = np.array([str(v) for v in valid_keys], dtype=object)
                    local = np.argsort(str_keys, kind="mergesort")
                if not ascending:
                    local = local[::-1]
                sorted_idx = non_na_idx[local]
                sorted_non_na = (
                    sorted_idx if order is None else order[sorted_idx]
                )
            else:
                sorted_non_na = np.empty(0, dtype=np.int64)
            na_rows = na_idx if order is None else order[na_idx]
            # Always keep NaNs at the bottom, matching Excel/pandas convention
            order = np.concatenate([sorted_non_na, na_rows]).astype(np.int64, copy=False)
        return order if order is not None else np.arange(len(self._df), dtype=np.int64)

    def _compute_view_rows_array(self) -> np.ndarray | None:
        mask, _ = self._evaluate_filter_mask()
        if mask is None and not self._sort_specs:
            return None
        if mask is None:
            return self._compute_sort_order(None)
        base = np.nonzero(mask)[0].astype(np.int64, copy=False)
        if self._sort_specs:
            return self._compute_sort_order(base)
        return base

    def _rebuild_view_rows(self) -> None:
        """Rebuild ``_view_rows`` while remapping persistent QModelIndexes."""
        old_view = self._view_rows
        persistent = self.persistentIndexList()
        # Capture (source_row, col) only when persistent indexes actually exist
        src_map = (
            [
                (
                    int(old_view[idx.row()]) if old_view is not None else idx.row(),
                    idx.column(),
                )
                for idx in persistent
            ]
            if persistent
            else []
        )

        self.layoutAboutToBeChanged.emit()
        self._set_view_rows(self._compute_view_rows_array())

        if persistent:
            new_view = self._view_rows
            n = len(self._df)
            if new_view is None:
                new_indexes = [
                    self.index(sr, sc) if 0 <= sr < n else QModelIndex()
                    for sr, sc in src_map
                ]
            elif len(persistent) <= 8:
                sr_cache: dict[int, int] = {}
                new_indexes = []
                for sr, sc in src_map:
                    vr = sr_cache.get(sr)
                    if vr is None:
                        hits = np.nonzero(new_view == sr)[0]
                        vr = int(hits[0]) if len(hits) > 0 else -1
                        sr_cache[sr] = vr
                    new_indexes.append(self.index(vr, sc) if vr >= 0 else QModelIndex())
            else:
                inv_arr = np.full(n, -1, dtype=np.int64)
                inv_arr[new_view] = np.arange(len(new_view), dtype=np.int64)
                new_indexes = [
                    self.index(int(inv_arr[sr]), sc)
                    if 0 <= sr < n and inv_arr[sr] >= 0
                    else QModelIndex()
                    for sr, sc in src_map
                ]
            self.changePersistentIndexList(persistent, new_indexes)

        self._search_matches.clear()
        self._search_match_set.clear()
        self._active_match_idx = -1
        self.layoutChanged.emit()
        if self.columnCount() > 0:
            self.headerDataChanged.emit(Qt.Horizontal, 0, self.columnCount() - 1)
        self.view_state_changed.emit()

    def sort(self, column: int, order: Qt.SortOrder = Qt.AscendingOrder) -> None:
        """Sort view zero-copy by a single column without mutating ``self._df``."""
        if self._df.empty or column < 0 or column >= len(self._col_names):
            return
        self.set_sort_specs([(column, order == Qt.AscendingOrder)])

    def set_sort_specs(self, specs: list[tuple[int, bool]]) -> None:
        valid = [
            (int(c), bool(asc))
            for c, asc in specs
            if 0 <= int(c) < len(self._col_names)
        ]
        self._sort_specs = valid
        self._rebuild_view_rows()

    def add_or_toggle_sort(
        self, column: int, ascending: bool, *, append: bool = False
    ) -> None:
        if column < 0 or column >= len(self._col_names):
            return
        if append:
            new_specs = [(c, a) for c, a in self._sort_specs if c != column]
            new_specs.append((column, ascending))
        else:
            new_specs = [(column, ascending)]
        self.set_sort_specs(new_specs)

    def reset_sort(self) -> None:
        if self._sort_specs:
            self.set_sort_specs([])

    def set_filter_expressions(self, expressions: list[str]) -> tuple[bool, str]:
        """Apply sandboxed pandas query expressions as a non-destructive view mask."""
        cleaned = [str(e).strip() for e in expressions if str(e).strip()]
        old_exprs = self._filter_expressions
        self._filter_expressions = cleaned
        mask, err = self._evaluate_filter_mask()
        if err:
            self._filter_expressions = old_exprs
            self.validation_error.emit(tr("Filter error: {error}", error=err))
            return False, err
        self._rebuild_view_rows()
        return True, ""

    def add_value_filter(self, col_idx: int, op: str, value: Any = None) -> None:
        if col_idx < 0 or col_idx >= len(self._col_names):
            return
        self._value_filters.append((col_idx, op, value))
        self._rebuild_view_rows()

    def clear_filters(self) -> None:
        if self._filter_expressions or self._value_filters:
            self._filter_expressions = []
            self._value_filters = []
            self._rebuild_view_rows()

    def reset_view(self) -> None:
        """Clear both sorting and filtering to restore original DataFrame order."""
        if self._sort_specs or self._filter_expressions or self._value_filters:
            self._sort_specs = []
            self._filter_expressions = []
            self._value_filters = []
            self._rebuild_view_rows()

    # ── Vectorized Search ─────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
        use_regex: bool = False,
        max_matches: int = 10_000,
    ) -> list[tuple[int, int]]:
        """Find matching ``(visual_row, col)`` pairs using vectorized column scans."""
        old_set = self._search_match_set
        self._search_matches = []
        self._search_match_set = set()
        self._active_match_idx = -1

        q = str(query)
        if not q or self.rowCount() == 0 or self.columnCount() == 0:
            if old_set:
                self._emit_all_bg_changed()
            return []

        if use_regex:
            try:
                re.compile(q)
            except re.error as exc:
                self.validation_error.emit(tr("Invalid regex: {error}", error=exc))
                if old_set:
                    self._emit_all_bg_changed()
                return []

        matches: list[tuple[int, int]] = []
        view_rows = self._view_rows
        for col_idx in range(len(self._col_names)):
            if len(matches) >= max_matches:
                break
            col_arr = self._get_col_array(col_idx)
            active_arr = col_arr[view_rows] if view_rows is not None else col_arr
            ser = pd.Series(active_arr)
            if use_regex:
                str_ser = ser.astype(str)
                hit_mask = str_ser.str.contains(
                    q, case=case_sensitive, regex=True, na=False
                ).to_numpy(dtype=bool)
            elif self._col_is_numeric[col_idx]:
                # Exact numeric match fallback + substring match on stringified values
                str_ser = ser.astype(str)
                hit_mask = str_ser.str.contains(
                    q, case=case_sensitive, regex=False, na=False
                ).to_numpy(dtype=bool)
            else:
                str_ser = ser.astype(str)
                hit_mask = str_ser.str.contains(
                    q, case=case_sensitive, regex=False, na=False
                ).to_numpy(dtype=bool)
            # Exclude NaN cells unless user literally searched for "nan" (copy=True for pandas 3 CoW)
            if q.lower() != "nan":
                hit_mask = hit_mask & ~np.asarray(pd.isna(active_arr), dtype=bool)
            hit_rows = np.nonzero(hit_mask)[0]
            remaining = max_matches - len(matches)
            for vr in hit_rows[:remaining]:
                matches.append((int(vr), col_idx))

        matches.sort()
        self._search_matches = matches
        self._search_match_set = set(matches)
        self._active_match_idx = 0 if matches else -1
        self._emit_all_bg_changed()
        return list(matches)

    def _emit_all_bg_changed(self) -> None:
        if self.rowCount() > 0 and self.columnCount() > 0:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(self.rowCount() - 1, self.columnCount() - 1),
                [Qt.BackgroundRole],
            )

    @property
    def search_match_count(self) -> int:
        return len(self._search_matches)

    @property
    def active_match_index(self) -> int:
        return self._active_match_idx

    def active_match_model_index(self) -> QModelIndex:
        if 0 <= self._active_match_idx < len(self._search_matches):
            vr, col = self._search_matches[self._active_match_idx]
            return self.index(vr, col)
        return QModelIndex()

    def step_search_match(self, delta: int) -> QModelIndex:
        if not self._search_matches:
            return QModelIndex()
        prev_idx = self._active_match_idx
        self._active_match_idx = (self._active_match_idx + delta) % len(
            self._search_matches
        )
        if 0 <= prev_idx < len(self._search_matches):
            pr, pc = self._search_matches[prev_idx]
            idx_prev = self.index(pr, pc)
            self.dataChanged.emit(idx_prev, idx_prev, [Qt.BackgroundRole])
        nr, nc = self._search_matches[self._active_match_idx]
        idx_next = self.index(nr, nc)
        self.dataChanged.emit(idx_next, idx_next, [Qt.BackgroundRole])
        return idx_next

    def clear_search(self) -> None:
        if self._search_matches or self._active_match_idx != -1:
            self._search_matches.clear()
            self._search_match_set.clear()
            self._active_match_idx = -1
            self._emit_all_bg_changed()

    # ── Dtype-Safe Coercion ───────────────────────────────────────────────

    def _coerce_scalar(self, col_idx: int, raw: Any) -> tuple[bool, Any, str]:
        """Validate and coerce *raw* to preserve the column's dtype cleanly."""
        dtype = self._df.dtypes.iloc[col_idx]
        col_name = self._col_names[col_idx]

        if isinstance(raw, str):
            stripped = raw.strip()
            low = stripped.lower()
        else:
            stripped = None
            low = None

        if pd.api.types.is_bool_dtype(dtype):
            if isinstance(raw, (bool, np.bool_)):
                return True, bool(raw), ""
            if low in _TRUE_STRINGS:
                return True, True, ""
            if low in _FALSE_STRINGS:
                return True, False, ""
            return (
                False,
                None,
                tr(
                    "Invalid boolean value '{val}' for column '{col}'.",
                    val=raw,
                    col=col_name,
                ),
            )

        if pd.api.types.is_numeric_dtype(dtype):
            if raw is None or (low is not None and low in _NA_STRINGS):
                return True, np.nan, ""
            if isinstance(raw, (int, float, np.integer, np.floating)):
                return True, float(raw) if pd.api.types.is_float_dtype(dtype) else raw, ""
            try:
                num = float(stripped if stripped is not None else raw)
                if pd.api.types.is_integer_dtype(dtype) and math.isfinite(num) and num.is_integer():
                    return True, int(num), ""
                return True, num, ""
            except (TypeError, ValueError):
                return (
                    False,
                    None,
                    tr(
                        "Invalid numeric value '{val}' for column '{col}'.",
                        val=raw,
                        col=col_name,
                    ),
                )

        # String / object / categorical columns
        if raw is None:
            return True, "", ""
        return True, str(raw), ""

    # ── Low-Level Internal Mutation Helpers (used by Undo/Redo) ───────────

    def _apply_cell_values_raw(
        self,
        source_rows: np.ndarray,
        col_indices: list[int],
        values_list: list[np.ndarray],
        dtypes_list: list[Any] | None = None,
    ) -> None:
        if len(source_rows) == 0:
            return
        for pos, col_idx in enumerate(col_indices):
            if col_idx < 0 or col_idx >= len(self._df.columns):
                continue
            vals = values_list[pos]
            col_label = self._df.columns[col_idx]
            target_dtype = dtypes_list[pos] if dtypes_list is not None else None
            # Check if integer column needs promotion to float64 for NaN/float values
            cur_dtype = self._df.dtypes.iloc[col_idx]
            if pd.api.types.is_integer_dtype(cur_dtype):
                if target_dtype is not None and pd.api.types.is_integer_dtype(target_dtype):
                    ser = self._df.iloc[:, col_idx].to_numpy(copy=True)
                    ser[source_rows] = vals.astype(target_dtype)
                    self._assign_col_array(col_idx, col_label, ser, target_dtype)
                    continue
                if np.issubdtype(np.asarray(vals).dtype, np.floating) or any(
                    _is_scalar_na(v) or isinstance(v, (float, np.floating))
                    for v in vals
                ):
                    ser = self._df.iloc[:, col_idx].to_numpy(dtype=np.float64, copy=True)
                    ser[source_rows] = np.asarray(vals, dtype=np.float64)
                    self._assign_col_array(col_idx, col_label, ser, np.float64)
                    continue
                ser = self._df.iloc[:, col_idx].to_numpy(copy=True)
                ser[source_rows] = np.asarray(vals, dtype=cur_dtype)
                self._assign_col_array(col_idx, col_label, ser, cur_dtype)
                continue
            if pd.api.types.is_float_dtype(cur_dtype):
                target_dt = (
                    target_dtype
                    if target_dtype is not None and pd.api.types.is_float_dtype(target_dtype)
                    else cur_dtype
                )
                ser = self._df.iloc[:, col_idx].to_numpy(dtype=target_dt, copy=True)
                ser[source_rows] = np.asarray(vals, dtype=target_dt)
                self._assign_col_array(col_idx, col_label, ser, target_dt)
                continue
            # Write directly via iloc for object / bool / string / categorical columns
            for r_pos, r_idx in enumerate(source_rows):
                self._df.iat[int(r_idx), col_idx] = vals[r_pos]
            if target_dtype is not None and self._df.dtypes.iloc[col_idx] != target_dtype:
                try:
                    self._df.isetitem(
                        col_idx, self._df.iloc[:, col_idx].astype(target_dtype)
                    )
                except Exception:
                    pass
            self._col_cache.pop(col_idx, None)
            self._col_has_nonfinite.pop(col_idx, None)

    def _assign_col_array(
        self, col_idx: int, col_label: Any, arr: np.ndarray, dtype: Any
    ) -> None:
        ser = pd.Series(arr, index=self._df.index, name=col_label, dtype=dtype)
        self._df.isetitem(col_idx, ser)
        self._col_cache.pop(col_idx, None)
        self._col_has_nonfinite.pop(col_idx, None)
        actual_dt = self._df.dtypes.iloc[col_idx]
        np_f = isinstance(actual_dt, np.dtype) and bool(np.issubdtype(actual_dt, np.floating))
        np_i = isinstance(actual_dt, np.dtype) and bool(np.issubdtype(actual_dt, np.integer))
        self._col_is_numpy_float[col_idx] = np_f
        self._col_is_numpy_int[col_idx] = np_i
        self._col_is_numeric[col_idx] = np_f or np_i or bool(
            pd.api.types.is_numeric_dtype(actual_dt)
        )

    def _append_blank_rows_raw(self, count: int) -> None:
        if count <= 0:
            return
        blank = {
            i: pd.Series(
                [np.nan if self._col_is_numeric[i] else "" for _ in range(count)],
                dtype=(
                    np.float64
                    if pd.api.types.is_integer_dtype(self._df.dtypes.iloc[i])
                    else self._df.dtypes.iloc[i]
                ),
            )
            for i in range(len(self._df.columns))
        }
        new_rows_df = pd.DataFrame(blank)
        new_rows_df.columns = self._df.columns
        self._df = pd.concat([self._df, new_rows_df], ignore_index=True)
        self._sync_column_metadata()

    def _truncate_rows_raw(self, new_len: int) -> None:
        self._df = self._df.iloc[:new_len].reset_index(drop=True)
        self._sync_column_metadata()

    def _on_post_cell_patch(self, col_indices: list[int], *, structural: bool = False) -> None:
        if structural:
            self.beginResetModel()
            self._set_view_rows(self._compute_view_rows_array())
            self.endResetModel()
            self.dataframe_replaced.emit(self._df)
        else:
            if self._sort_specs or self._filter_expressions or self._value_filters:
                self._rebuild_view_rows()
            if self.rowCount() > 0 and col_indices:
                c0, c1 = min(col_indices), max(col_indices)
                tl = self.index(0, c0)
                br = self.index(self.rowCount() - 1, c1)
                self.dataChanged.emit(
                    tl,
                    br,
                    [Qt.DisplayRole, Qt.EditRole, Qt.BackgroundRole, MODIFIED_ROLE],
                )
        self.data_modified.emit()

    def _insert_rows_raw(self, insert_pos: int, row_df: pd.DataFrame) -> None:
        self.beginResetModel()
        top = self._df.iloc[:insert_pos]
        bot = self._df.iloc[insert_pos:]
        self._df = pd.concat([top, row_df, bot], ignore_index=True)
        self._sync_column_metadata()
        self._set_view_rows(self._compute_view_rows_array())
        # Shift modified cell row indices below insert_pos
        n_ins = len(row_df)
        self._modified_cells = {
            (r + n_ins if r >= insert_pos else r, c)
            for r, c in self._modified_cells
        }
        self.endResetModel()
        self.dataframe_replaced.emit(self._df)
        self.data_modified.emit()
        self.view_state_changed.emit()

    def _restore_rows_raw(self, source_rows: list[int], removed_df: pd.DataFrame) -> None:
        self.beginResetModel()
        # Interleave surviving rows and restored rows in exact original positions
        orig_len = len(self._df) + len(source_rows)
        removed_set = set(source_rows)
        keep_positions = [i for i in range(orig_len) if i not in removed_set]
        cur_with_idx = self._df.copy()
        cur_with_idx.index = pd.Index(keep_positions)
        rest_with_idx = removed_df.copy()
        rest_with_idx.index = pd.Index(source_rows)
        self._df = (
            pd.concat([cur_with_idx, rest_with_idx], axis=0)
            .sort_index()
            .reset_index(drop=True)
        )
        self._sync_column_metadata()
        self._set_view_rows(self._compute_view_rows_array())
        self.endResetModel()
        self.dataframe_replaced.emit(self._df)
        self.data_modified.emit()
        self.view_state_changed.emit()

    def _delete_rows_raw(self, source_rows: list[int]) -> None:
        self.beginResetModel()
        drop_set = set(source_rows)
        keep_mask = np.ones(len(self._df), dtype=bool)
        for r in source_rows:
            if 0 <= r < len(self._df):
                keep_mask[r] = False
        self._df = self._df.iloc[keep_mask].reset_index(drop=True)
        self._sync_column_metadata()
        self._set_view_rows(self._compute_view_rows_array())
        self._modified_cells = {
            (r, c) for r, c in self._modified_cells if r not in drop_set
        }
        self.endResetModel()
        self.dataframe_replaced.emit(self._df)
        self.data_modified.emit()
        self.view_state_changed.emit()

    def _insert_column_raw(self, col_pos: int, col_name: str, values: pd.Series) -> None:
        self.beginResetModel()
        pos = max(0, min(col_pos, len(self._df.columns)))
        # Work on a copy of the column block layout cleanly without breaking unique positions
        vals = values.reset_index(drop=True) if isinstance(values, pd.Series) else values
        self._df.insert(pos, col_name, vals, allow_duplicates=True)
        self._sync_column_metadata()
        self._sort_specs = [
            (c + 1 if c >= pos else c, asc) for c, asc in self._sort_specs
        ]
        self._value_filters = [
            (c + 1 if c >= pos else c, op, v) for c, op, v in self._value_filters
        ]
        self._modified_cells = {
            (r, c + 1 if c >= pos else c) for r, c in self._modified_cells
        }
        self._set_view_rows(self._compute_view_rows_array())
        self.endResetModel()

    def _drop_columns_raw(self, col_indices: list[int]) -> None:
        self.beginResetModel()
        drop_set = {int(c) for c in col_indices if 0 <= int(c) < len(self._df.columns)}
        keep_indices = [i for i in range(len(self._df.columns)) if i not in drop_set]
        self._df = self._df.iloc[:, keep_indices].copy()
        self._sync_column_metadata()
        self._sort_specs = []
        self._value_filters = []
        self._modified_cells = set()
        self._set_view_rows(self._compute_view_rows_array())
        self.endResetModel()

    def _rename_column_raw(self, col_pos: int, old_name: str, new_name: str) -> None:
        cols = list(self._df.columns)
        cols[col_pos] = new_name
        self._df.columns = cols
        self._col_names[col_pos] = str(new_name)
        self._sync_editability_cache()
        if self._fill_colors:
            self._col_colors = self._compute_column_colors(self._col_names)
        self.headerDataChanged.emit(Qt.Horizontal, col_pos, col_pos)
        if self._fill_colors and self.rowCount() > 0:
            self.dataChanged.emit(
                self.index(0, col_pos),
                self.index(self.rowCount() - 1, col_pos),
                [Qt.BackgroundRole],
            )
        self.dataframe_replaced.emit(self._df)
        self.schema_modified.emit(
            {
                "action": "rename_column",
                "renamed": {str(old_name): str(new_name)},
                "columns": list(self._col_names),
            }
        )

    def _on_post_schema_change(self, action: str) -> None:
        self.dataframe_replaced.emit(self._df)
        self.schema_modified.emit(
            {
                "action": action,
                "renamed": {},
                "columns": list(self._col_names),
            }
        )
        self.view_state_changed.emit()

    # ── Selection Range Helpers (Zero selectedIndexes()) ──────────────────

    @staticmethod
    def _normalize_ranges(
        ranges: list[QItemSelectionRange],
    ) -> list[tuple[int, int, int, int]]:
        """Return ``[(r0, r1_incl, c0, c1_incl), ...]`` for valid ranges."""
        out: list[tuple[int, int, int, int]] = []
        for rng in ranges:
            if rng.isValid():
                out.append((rng.top(), rng.bottom(), rng.left(), rng.right()))
        return out

    def _expand_source_rows_and_cols(
        self, ranges: list[QItemSelectionRange]
    ) -> tuple[np.ndarray, list[int]]:
        """Return sorted unique source rows and column indices covered by *ranges*."""
        boxes = self._normalize_ranges(ranges)
        if not boxes:
            return np.empty(0, dtype=np.int64), []
        vrows_set: set[int] = set()
        cols_set: set[int] = set()
        for r0, r1, c0, c1 in boxes:
            cols_set.update(range(c0, c1 + 1))
            if r0 == 0 and r1 == self.rowCount() - 1:
                vrows_set.update(range(self.rowCount()))
            else:
                vrows_set.update(range(r0, r1 + 1))
        vrows_arr = np.array(sorted(vrows_set), dtype=np.int64)
        src_rows = (
            self._view_rows[vrows_arr] if self._view_rows is not None else vrows_arr
        )
        return src_rows, sorted(cols_set)

    # ── Public Editing API ────────────────────────────────────────────────

    def setData(
        self, index: QModelIndex, value: Any, role: int = Qt.EditRole
    ) -> bool:
        if role != Qt.EditRole or not index.isValid():
            return False
        vrow = index.row()
        col = index.column()
        if not self.can_edit_column(col):
            return False

        ok, coerced, err = self._coerce_scalar(col, value)
        if not ok:
            self.validation_error.emit(err)
            return False

        src_row = self.source_row(vrow)
        old_arr = self._get_col_array(col)
        old_val = old_arr[src_row]
        old_dtype = self._df.dtypes.iloc[col]

        # Skip no-op edits
        if _is_scalar_na(old_val) and _is_scalar_na(coerced):
            return False
        if not _is_scalar_na(old_val) and not _is_scalar_na(coerced):
            try:
                if old_val == coerced:
                    return False
            except Exception:
                pass

        src_rows_arr = np.array([src_row], dtype=np.int64)
        # pandas 3 StringDtype/ExtensionDtype is not a NumPy dtype; fall back to object
        try:
            old_np_dt = (
                object
                if (_is_scalar_na(old_val) and pd.api.types.is_integer_dtype(old_dtype))
                else np.dtype(old_dtype)
            )
        except TypeError:
            old_np_dt = object
        old_vals_arr = np.array([old_val], dtype=old_np_dt)
        new_vals_arr = np.array(
            [coerced],
            dtype=(
                object
                if (
                    old_np_dt is object
                    or (_is_scalar_na(coerced) and pd.api.types.is_integer_dtype(old_dtype))
                )
                else None
            ),
        )

        prev_mod = [((src_row, col), (src_row, col) in self._modified_cells)]
        self._apply_cell_values_raw(src_rows_arr, [col], [new_vals_arr], None)
        new_dtype = self._df.dtypes.iloc[col]
        self._modified_cells.add((src_row, col))

        self.undo_stack.push(
            CellPatchCommand(
                source_rows=src_rows_arr,
                col_indices=[col],
                old_values=[old_vals_arr],
                new_values=[new_vals_arr],
                old_dtypes=[old_dtype],
                new_dtypes=[new_dtype],
                description=tr("Edit cell"),
                prev_modified=prev_mod,
            )
        )
        self.undo_state_changed.emit()

        if self._sort_specs or self._filter_expressions or self._value_filters:
            self._rebuild_view_rows()
        else:
            self.dataChanged.emit(
                index,
                index,
                [Qt.DisplayRole, Qt.EditRole, Qt.BackgroundRole, MODIFIED_ROLE],
            )
        self.data_modified.emit()
        return True

    def fill_ranges(
        self, ranges: list[QItemSelectionRange], raw_value: Any
    ) -> tuple[bool, str]:
        """Fill all editable cells in *ranges* with *raw_value* as one undo step."""
        boxes = self._normalize_ranges(ranges)
        if not boxes:
            return False, ""
        if not self._policy.allow_cell_edit:
            return False, tr("Editing is disabled in Read-Only mode.")

        # Collect per-column target visual rows (supports disjoint selections accurately)
        col_to_vrows: dict[int, set[int]] = {}
        for r0, r1, c0, c1 in boxes:
            for c in range(c0, c1 + 1):
                if not self.can_edit_column(c):
                    continue
                col_to_vrows.setdefault(c, set()).update(range(r0, r1 + 1))

        if not col_to_vrows:
            err = tr("Selected column(s) are locked or protected.")
            self.validation_error.emit(err)
            return False, err

        # Validate coercion for every target column BEFORE mutating anything
        coerced_by_col: dict[int, Any] = {}
        for c in sorted(col_to_vrows):
            ok, coerced, err = self._coerce_scalar(c, raw_value)
            if not ok:
                self.validation_error.emit(err)
                return False, err
            coerced_by_col[c] = coerced

        # Common rectangular fast path when all columns share the exact same row set
        sorted_cols = sorted(col_to_vrows)
        first_set = col_to_vrows[sorted_cols[0]]
        all_same = all(col_to_vrows[c] == first_set for c in sorted_cols)

        if all_same:
            vrows_arr = np.array(sorted(first_set), dtype=np.int64)
            src_rows = (
                self._view_rows[vrows_arr] if self._view_rows is not None else vrows_arr
            )
            old_vals, new_vals, old_dts, new_dts = [], [], [], []
            prev_mod: list[tuple[tuple[int, int], bool]] = []
            for c in sorted_cols:
                old_dt = self._df.dtypes.iloc[c]
                old_dts.append(old_dt)
                col_arr = self._get_col_array(c)
                old_vals.append(col_arr[src_rows].copy())
                val = coerced_by_col[c]
                if pd.api.types.is_numeric_dtype(old_dt):
                    arr_dt = (
                        np.float64
                        if (pd.api.types.is_integer_dtype(old_dt) and _is_scalar_na(val))
                        else old_dt
                    )
                    new_vals.append(np.full(len(src_rows), val, dtype=arr_dt))
                else:
                    new_vals.append(np.full(len(src_rows), val, dtype=object))
                if len(src_rows) * len(sorted_cols) <= 5000:
                    for sr in src_rows:
                        key = (int(sr), c)
                        prev_mod.append((key, key in self._modified_cells))
                        self._modified_cells.add(key)

            self._apply_cell_values_raw(src_rows, sorted_cols, new_vals, None)
            new_dts = [self._df.dtypes.iloc[c] for c in sorted_cols]
            self.undo_stack.push(
                CellPatchCommand(
                    source_rows=src_rows,
                    col_indices=sorted_cols,
                    old_values=old_vals,
                    new_values=new_vals,
                    old_dtypes=old_dts,
                    new_dtypes=new_dts,
                    description=tr("Fill cells"),
                    prev_modified=prev_mod or None,
                )
            )
            self.undo_state_changed.emit()
            self._on_post_cell_patch(sorted_cols)
            return True, ""

        # Disjoint columns with differing row sets: union rows & preserve untouched cells
        union_vrows = sorted(set().union(*col_to_vrows.values()))
        vrows_arr = np.array(union_vrows, dtype=np.int64)
        src_rows = (
            self._view_rows[vrows_arr] if self._view_rows is not None else vrows_arr
        )
        vrow_to_pos = {vr: i for i, vr in enumerate(union_vrows)}
        old_vals, new_vals, old_dts = [], [], []
        prev_mod = []
        for c in sorted_cols:
            old_dt = self._df.dtypes.iloc[c]
            old_dts.append(old_dt)
            col_arr = self._get_col_array(c)
            old_slice = col_arr[src_rows].copy()
            new_slice = old_slice.copy()
            val = coerced_by_col[c]
            if pd.api.types.is_integer_dtype(old_dt) and _is_scalar_na(val):
                new_slice = new_slice.astype(np.float64)
            target_positions = [vrow_to_pos[vr] for vr in col_to_vrows[c]]
            new_slice[target_positions] = val
            old_vals.append(old_slice)
            new_vals.append(new_slice)
            if len(target_positions) <= 5000:
                for p in target_positions:
                    key = (int(src_rows[p]), c)
                    prev_mod.append((key, key in self._modified_cells))
                    self._modified_cells.add(key)

        self._apply_cell_values_raw(src_rows, sorted_cols, new_vals, None)
        new_dts = [self._df.dtypes.iloc[c] for c in sorted_cols]
        self.undo_stack.push(
            CellPatchCommand(
                source_rows=src_rows,
                col_indices=sorted_cols,
                old_values=old_vals,
                new_values=new_vals,
                old_dtypes=old_dts,
                new_dtypes=new_dts,
                description=tr("Fill cells"),
                prev_modified=prev_mod or None,
            )
        )
        self.undo_state_changed.emit()
        self._on_post_cell_patch(sorted_cols)
        return True, ""

    def clear_ranges(self, ranges: list[QItemSelectionRange]) -> tuple[bool, str]:
        """Clear editable cells in *ranges* to ``NaN`` (numeric) or ``""`` (text)."""
        return self.fill_ranges(ranges, "")

    def transform_ranges(
        self, ranges: list[QItemSelectionRange], expr: str
    ) -> tuple[bool, str]:
        """Apply a sandboxed vectorized expression (using ``x`` / ``val``) to selected numeric cells."""
        from spectroview.ai_features.utils.safe_eval import evaluate_pandas_expression

        expr_clean = str(expr).strip()
        if not expr_clean:
            return False, tr("Please enter a mathematical expression.")
        if not self._policy.allow_cell_edit:
            return False, tr("Editing is disabled in Read-Only mode.")

        src_rows, cols = self._expand_source_rows_and_cols(ranges)
        target_cols = [
            c for c in cols if self.can_edit_column(c) and self._col_is_numeric[c]
        ]
        if len(src_rows) == 0 or not target_cols:
            err = tr("Select editable numeric cells to transform.")
            self.validation_error.emit(err)
            return False, err

        old_vals, new_vals, old_dts = [], [], []
        prev_mod: list[tuple[tuple[int, int], bool]] = []
        for c in target_cols:
            old_dt = self._df.dtypes.iloc[c]
            arr = self._get_col_array(c)[src_rows].astype(np.float64, copy=True)
            tmp_df = pd.DataFrame({"x": arr, "val": arr})
            res, err = evaluate_pandas_expression(tmp_df, expr_clean)
            if err is not None:
                msg = tr("Transform error: {error}", error=err)
                self.validation_error.emit(msg)
                return False, msg
            res_arr = np.asarray(res, dtype=np.float64)
            if res_arr.ndim == 0:
                res_arr = np.full(len(src_rows), float(res_arr), dtype=np.float64)
            elif res_arr.shape != (len(src_rows),):
                msg = tr("Expression must produce a scalar or same-length result.")
                self.validation_error.emit(msg)
                return False, msg
            old_dts.append(old_dt)
            old_vals.append(self._get_col_array(c)[src_rows].copy())
            new_vals.append(res_arr)
            if len(src_rows) * len(target_cols) <= 5000:
                for sr in src_rows:
                    key = (int(sr), c)
                    prev_mod.append((key, key in self._modified_cells))
                    self._modified_cells.add(key)

        self._apply_cell_values_raw(src_rows, target_cols, new_vals, None)
        new_dts = [self._df.dtypes.iloc[c] for c in target_cols]
        self.undo_stack.push(
            CellPatchCommand(
                source_rows=src_rows,
                col_indices=target_cols,
                old_values=old_vals,
                new_values=new_vals,
                old_dtypes=old_dts,
                new_dtypes=new_dts,
                description=tr("Transform cells"),
                prev_modified=prev_mod or None,
            )
        )
        self.undo_state_changed.emit()
        self._on_post_cell_patch(target_cols)
        return True, ""

    def paste_tsv(
        self,
        target_ranges: list[QItemSelectionRange],
        anchor: QModelIndex,
        tsv_text: str,
    ) -> tuple[bool, str]:
        """Paste Excel/TSV text starting at *anchor* (or broadcast 1×1 over *target_ranges*)."""
        if not self._policy.allow_cell_edit:
            return False, tr("Editing is disabled in Read-Only mode.")
        if not tsv_text:
            return False, ""

        # Parse TSV rows cleanly (stripping trailing empty Excel newline only)
        cleaned = tsv_text.replace("\r\n", "\n").replace("\r", "\n")
        if cleaned.endswith("\n"):
            cleaned = cleaned[:-1]
        if not cleaned:
            return False, ""

        parsed_rows = list(csv.reader(StringIO(cleaned), delimiter="\t"))
        if not parsed_rows:
            return False, ""
        n_paste_rows = len(parsed_rows)
        n_paste_cols = max(len(r) for r in parsed_rows)
        if n_paste_cols == 0:
            return False, ""
        # Pad jagged lines
        for r in parsed_rows:
            if len(r) < n_paste_cols:
                r.extend([""] * (n_paste_cols - len(r)))

        # Single-cell broadcast paste over an entire selected range
        if n_paste_rows == 1 and n_paste_cols == 1 and target_ranges:
            boxes = self._normalize_ranges(target_ranges)
            if len(boxes) > 1 or (
                boxes
                and (boxes[0][1] > boxes[0][0] or boxes[0][3] > boxes[0][2])
            ):
                return self.fill_ranges(target_ranges, parsed_rows[0][0])

        # Determine top-left anchor
        if anchor.isValid():
            start_vrow, start_col = anchor.row(), anchor.column()
        elif target_ranges and target_ranges[0].isValid():
            start_vrow, start_col = target_ranges[0].top(), target_ranges[0].left()
        else:
            start_vrow, start_col = 0, 0

        # Auto-expand or clip to table bounds
        cur_rows = self.rowCount()
        cur_cols = len(self._col_names)
        appended_rows = 0
        appended_cols: list[tuple[int, str, pd.Series]] = []

        if start_vrow + n_paste_rows > cur_rows:
            if self._policy.allow_auto_expand_on_paste and not self.is_filtered:
                appended_rows = start_vrow + n_paste_rows - cur_rows
            else:
                n_paste_rows = max(0, cur_rows - start_vrow)
        if start_col + n_paste_cols > cur_cols:
            if self._policy.allow_auto_expand_on_paste:
                extra_cols = start_col + n_paste_cols - cur_cols
                for off in range(extra_cols):
                    pos = cur_cols + off
                    cname = self._unique_column_name(f"Col_{pos + 1}")
                    col_vals = [parsed_rows[r][cur_cols - start_col + off] for r in range(n_paste_rows)]
                    num_vals = pd.to_numeric(pd.Series(col_vals), errors="coerce")
                    is_all_num = num_vals.notna().sum() == sum(1 for v in col_vals if v.strip().lower() not in _NA_STRINGS)
                    ser = pd.Series(
                        [np.nan if is_all_num else ""] * (len(self._df) + appended_rows),
                        dtype=(np.float64 if is_all_num else object),
                    )
                    appended_cols.append((pos, cname, ser))
            else:
                n_paste_cols = max(0, cur_cols - start_col)

        if n_paste_rows == 0 or n_paste_cols == 0:
            return False, ""

        # Check all existing target columns for editability and validate values BEFORE mutating
        target_cols = list(range(start_col, start_col + n_paste_cols))
        existing_editable = [
            c for c in target_cols if c >= cur_cols or self.can_edit_column(c)
        ]
        if not existing_editable:
            err = tr("Target column(s) are locked or protected.")
            self.validation_error.emit(err)
            return False, err

        # Preserve original dtypes before any blank-row expansion widens ints to float64
        orig_dtypes_before_expand = {
            c: self._df.dtypes.iloc[c] for c in existing_editable if c < cur_cols
        }

        # Apply structural auto-expansion before computing source_rows
        if appended_cols:
            for pos, cname, ser in appended_cols:
                self._insert_column_raw(pos, cname, ser)
        if appended_rows > 0:
            self._append_blank_rows_raw(appended_rows)
            self._set_view_rows(self._compute_view_rows_array())

        # Map visual rows to source rows (newly appended rows occupy the tail)
        vrows_list = list(range(start_vrow, start_vrow + n_paste_rows))
        src_rows = np.array(
            [
                self.source_row(vr) if vr < cur_rows else (len(self._df) - appended_rows + (vr - cur_rows))
                for vr in vrows_list
            ],
            dtype=np.int64,
        )

        # Coerce column by column
        coerced_cols: list[np.ndarray] = []
        old_vals: list[np.ndarray] = []
        old_dts: list[Any] = []
        for c in existing_editable:
            pcol = c - start_col
            old_dt = self._df.dtypes.iloc[c]
            orig_dt = orig_dtypes_before_expand.get(c, old_dt)
            coerced_list = []
            for r in range(n_paste_rows):
                ok, coerced, err = self._coerce_scalar(c, parsed_rows[r][pcol])
                if not ok:
                    if appended_rows > 0:
                        self._truncate_rows_raw(len(self._df) - appended_rows)
                    if appended_cols:
                        self._drop_columns_raw([e[0] for e in appended_cols])
                    self._set_view_rows(self._compute_view_rows_array())
                    self.validation_error.emit(err)
                    return False, err
                coerced_list.append(coerced)
            old_dts.append(orig_dt)
            old_vals.append(self._get_col_array(c)[src_rows].copy())
            if pd.api.types.is_numeric_dtype(old_dt):
                if pd.api.types.is_integer_dtype(old_dt) and any(
                    _is_scalar_na(v) or isinstance(v, (float, np.floating))
                    for v in coerced_list
                ):
                    coerced_cols.append(np.array(coerced_list, dtype=np.float64))
                else:
                    coerced_cols.append(np.array(coerced_list, dtype=old_dt))
            else:
                coerced_cols.append(np.array(coerced_list, dtype=object))

        prev_mod: list[tuple[tuple[int, int], bool]] = []
        if len(src_rows) * len(existing_editable) <= 5000:
            for c in existing_editable:
                for sr in src_rows:
                    key = (int(sr), c)
                    prev_mod.append((key, key in self._modified_cells))
                    self._modified_cells.add(key)

        self._apply_cell_values_raw(src_rows, existing_editable, coerced_cols, None)
        # Restore integer dtype when auto-expanding paste filled every blank cell with integers
        for c in existing_editable:
            orig_dt = orig_dtypes_before_expand.get(c)
            if orig_dt is not None and pd.api.types.is_integer_dtype(orig_dt):
                col_ser = self._df.iloc[:, c]
                if not col_ser.isna().any():
                    vals_f = col_ser.to_numpy(dtype=np.float64, copy=False)
                    if np.all(np.isfinite(vals_f)) and np.all(np.floor(vals_f) == vals_f):
                        self._assign_col_array(c, self._df.columns[c], vals_f.astype(orig_dt), orig_dt)
        new_dts = [self._df.dtypes.iloc[c] for c in existing_editable]
        self.undo_stack.push(
            CellPatchCommand(
                source_rows=src_rows,
                col_indices=existing_editable,
                old_values=old_vals,
                new_values=coerced_cols,
                old_dtypes=old_dts,
                new_dtypes=new_dts,
                description=tr("Paste cells"),
                appended_rows=appended_rows,
                appended_columns=appended_cols or None,
                prev_modified=prev_mod or None,
            )
        )
        self.undo_state_changed.emit()
        self._on_post_cell_patch(
            existing_editable, structural=bool(appended_rows or appended_cols)
        )
        return True, ""

    # ── Row Operations ────────────────────────────────────────────────────

    def insert_rows(
        self, visual_row: int, count: int = 1, *, above: bool = True
    ) -> bool:
        if not self._policy.allow_row_ops or count <= 0:
            return False
        if len(self._df) == 0:
            insert_pos = 0
        else:
            vr = max(0, min(visual_row, self.rowCount() - 1))
            src = self.source_row(vr)
            insert_pos = src if above else src + 1

        data = {
            i: pd.Series(
                [np.nan if self._col_is_numeric[i] else "" for _ in range(count)],
                dtype=(
                    np.float64
                    if pd.api.types.is_integer_dtype(self._df.dtypes.iloc[i])
                    else self._df.dtypes.iloc[i]
                ),
            )
            for i in range(len(self._df.columns))
        }
        row_df = pd.DataFrame(data)
        row_df.columns = self._df.columns
        self._insert_rows_raw(insert_pos, row_df)
        self.undo_stack.push(RowInsertCommand(insert_pos, row_df))
        self.undo_state_changed.emit()
        return True

    def delete_rows(self, visual_rows: list[int]) -> bool:
        if not self._policy.allow_row_ops or not visual_rows:
            return False
        n_vis = self.rowCount()
        src_rows = sorted(
            {self.source_row(vr) for vr in visual_rows if 0 <= vr < n_vis}
        )
        if not src_rows:
            return False
        removed_df = self._df.iloc[src_rows].copy().reset_index(drop=True)
        self._delete_rows_raw(src_rows)
        self.undo_stack.push(RowDeleteCommand(src_rows, removed_df))
        self.undo_state_changed.emit()
        return True

    def duplicate_rows(self, visual_rows: list[int]) -> bool:
        if not self._policy.allow_row_ops or not visual_rows:
            return False
        n_vis = self.rowCount()
        src_rows = sorted(
            {self.source_row(vr) for vr in visual_rows if 0 <= vr < n_vis}
        )
        if not src_rows:
            return False
        dup_df = self._df.iloc[src_rows].copy().reset_index(drop=True)
        insert_pos = src_rows[-1] + 1
        self._insert_rows_raw(insert_pos, dup_df)
        self.undo_stack.push(
            RowInsertCommand(insert_pos, dup_df, description=tr("Duplicate rows"))
        )
        self.undo_state_changed.emit()
        return True

    # ── Column Operations ─────────────────────────────────────────────────

    def _unique_column_name(self, base: str) -> str:
        existing = set(self._col_names)
        if base not in existing:
            return base
        idx = 2
        while f"{base}_{idx}" in existing:
            idx += 1
        return f"{base}_{idx}"

    def insert_column(
        self,
        col_idx: int,
        name: str,
        *,
        dtype: str = "float64",
        default_value: Any = np.nan,
        right: bool = True,
    ) -> tuple[bool, str]:
        if not self._policy.allow_col_ops:
            return False, tr("Column operations are disabled.")
        clean_name = str(name).strip()
        if not clean_name:
            return False, tr("Column name cannot be empty.")
        if clean_name in self._col_names:
            return False, tr("Column '{name}' already exists.", name=clean_name)

        pos = max(0, min((col_idx + 1 if right else col_idx), len(self._col_names)))
        n = len(self._df)
        if dtype == "float64":
            val = np.nan if _is_scalar_na(default_value) or str(default_value).strip().lower() in _NA_STRINGS else float(default_value)
            ser = pd.Series(np.full(n, val, dtype=np.float64), name=clean_name)
        elif dtype == "int64":
            if _is_scalar_na(default_value) or str(default_value).strip().lower() in _NA_STRINGS:
                ser = pd.Series(np.full(n, np.nan, dtype=np.float64), name=clean_name)
            else:
                ser = pd.Series(np.full(n, int(default_value), dtype=np.int64), name=clean_name)
        else:
            val = "" if default_value is None or _is_scalar_na(default_value) else str(default_value)
            ser = pd.Series([val] * n, dtype=object, name=clean_name)

        self._insert_column_raw(pos, clean_name, ser)
        self.undo_stack.push(ColumnInsertCommand(pos, clean_name, ser))
        self.undo_state_changed.emit()
        self._on_post_schema_change("insert_column")
        return True, ""

    def delete_columns(self, col_indices: list[int]) -> tuple[bool, str]:
        if not self._policy.allow_col_ops:
            return False, tr("Column operations are disabled.")
        targets = sorted(
            {
                int(c)
                for c in col_indices
                if 0 <= int(c) < len(self._col_names)
                and self.can_delete_or_rename_column(int(c))
            }
        )
        if not targets:
            err = tr("Selected column(s) are locked or protected.")
            self.validation_error.emit(err)
            return False, err

        entries = [
            (c, self._col_names[c], self._df.iloc[:, c].copy()) for c in targets
        ]
        self._drop_columns_raw(targets)
        self.undo_stack.push(ColumnDeleteCommand(entries))
        self.undo_state_changed.emit()
        self._on_post_schema_change("delete_columns")
        return True, ""

    def duplicate_columns(self, col_indices: list[int]) -> tuple[bool, str]:
        if not self._policy.allow_col_ops or not col_indices:
            return False, tr("Column operations are disabled.")
        last_col = max(int(c) for c in col_indices if 0 <= int(c) < len(self._col_names))
        src_col = int(col_indices[0])
        new_name = self._unique_column_name(f"{self._col_names[src_col]}_copy")
        ser = self._df.iloc[:, src_col].copy()
        ser.name = new_name
        pos = last_col + 1
        self._insert_column_raw(pos, new_name, ser)
        self.undo_stack.push(
            ColumnInsertCommand(pos, new_name, ser, description=tr("Duplicate column"))
        )
        self.undo_state_changed.emit()
        self._on_post_schema_change("duplicate_column")
        return True, ""

    def rename_column(self, col_idx: int, new_name: str) -> tuple[bool, str]:
        if not self._policy.allow_rename_columns:
            return False, tr("Column renaming is disabled.")
        if col_idx < 0 or col_idx >= len(self._col_names):
            return False, tr("Invalid column index.")
        if not self.can_delete_or_rename_column(col_idx):
            err = tr("This column is locked or protected.")
            self.validation_error.emit(err)
            return False, err
        clean_name = str(new_name).strip()
        old_name = self._col_names[col_idx]
        if not clean_name:
            return False, tr("Column name cannot be empty.")
        if clean_name == old_name:
            return True, ""
        if clean_name in self._col_names:
            return False, tr("Column '{name}' already exists.", name=clean_name)

        self._rename_column_raw(col_idx, old_name, clean_name)
        self.undo_stack.push(ColumnRenameCommand(col_idx, old_name, clean_name))
        self.undo_state_changed.emit()
        return True, ""

    # ── Undo / Redo Dispatch ──────────────────────────────────────────────

    def undo(self) -> bool:
        return self.undo_stack.undo(self)

    def redo(self) -> bool:
        return self.undo_stack.redo(self)

    # ── Range-Based Clipboard Export & Vectorized Statistics ──────────────

    def ranges_to_tsv(
        self,
        ranges: list[QItemSelectionRange],
        *,
        include_headers: bool = False,
    ) -> str:
        """Serialize selected ranges to TSV in O(selected cells) without selectedIndexes()."""
        boxes = self._normalize_ranges(ranges)
        if not boxes or len(self._col_names) == 0 or self.rowCount() == 0:
            return ""

        # Fast path: single contiguous rectangular selection
        if len(boxes) == 1:
            r0, r1, c0, c1 = boxes[0]
            if self._view_rows is None:
                sub_df = self._df.iloc[r0 : r1 + 1, c0 : c1 + 1]
            else:
                src_rows = self._view_rows[r0 : r1 + 1]
                sub_df = self._df.iloc[src_rows, c0 : c1 + 1]
            return sub_df.to_csv(
                sep="\t", index=False, header=include_headers, lineterminator="\n"
            )

        # Disjoint selection path: leave unselected intersection cells blank (fixes B4)
        vrows_set: set[int] = set()
        cols_set: set[int] = set()
        for r0, r1, c0, c1 in boxes:
            vrows_set.update(range(r0, r1 + 1))
            cols_set.update(range(c0, c1 + 1))
        vrows_sorted = sorted(vrows_set)
        cols_sorted = sorted(cols_set)

        lines: list[str] = []
        if include_headers:
            lines.append("\t".join(self._col_names[c] for c in cols_sorted))

        def _is_selected(vr: int, col: int) -> bool:
            return any(r0 <= vr <= r1 and c0 <= col <= c1 for r0, r1, c0, c1 in boxes)

        col_arrays = {c: self._get_col_array(c) for c in cols_sorted}
        for vr in vrows_sorted:
            sr = self.source_row(vr)
            parts: list[str] = []
            for c in cols_sorted:
                if _is_selected(vr, c):
                    val = col_arrays[c][sr]
                    parts.append("" if _is_scalar_na(val) else str(val))
                else:
                    parts.append("")
            lines.append("\t".join(parts))
        return "\n".join(lines) + "\n"

    @staticmethod
    def _accumulate_numeric_array_stats(
        arr: np.ndarray,
        chunk_stats: list[tuple[int, float, float]],
        chunk_elems: int = 2_000_000,
    ) -> tuple[int, int, float, float, float]:
        """Accumulate exact count/nan/sum/min/max and per-chunk (count, mean, ss)."""
        if arr.size == 0:
            return 0, 0, 0.0, math.inf, -math.inf

        is_int = bool(np.issubdtype(arr.dtype, np.integer))
        chunks: list[np.ndarray] = []
        if arr.size <= chunk_elems:
            chunks.append(arr)
        elif arr.ndim == 1 or arr.flags.c_contiguous or arr.flags.f_contiguous:
            flat = arr.ravel(order="K")
            for start in range(0, flat.size, chunk_elems):
                chunks.append(flat[start : start + chunk_elems])
        else:
            axis = int(np.argmax(arr.shape))
            other = max(1, arr.size // max(1, arr.shape[axis]))
            step = max(1, chunk_elems // other)
            for start in range(0, arr.shape[axis], step):
                chunks.append(
                    arr[start : start + step] if axis == 0 else arr[:, start : start + step]
                )

        total_c = 0
        total_nan = 0
        total_sum = 0.0
        vmin = math.inf
        vmax = -math.inf
        for ch in chunks:
            if ch.size == 0:
                continue
            if is_int:
                c = int(ch.size)
                mn = float(np.min(ch))
                mx = float(np.max(ch))
                s = float(np.sum(ch, dtype=np.float64))
                m = s / c
                ss = float(np.var(ch, ddof=0, dtype=np.float64)) * c
                chunk_stats.append((c, m, ss))
                total_c += c
                total_sum += s
                if mn < vmin:
                    vmin = mn
                if mx > vmax:
                    vmax = mx
                continue

            mn_raw = float(np.min(ch))
            mx_raw = float(np.max(ch))
            if math.isfinite(mn_raw) and math.isfinite(mx_raw):
                c = int(ch.size)
                s = float(np.sum(ch, dtype=np.float64))
                m = s / c
                ss = float(np.var(ch, ddof=0, dtype=np.float64)) * c
                chunk_stats.append((c, m, ss))
                total_c += c
                total_sum += s
                if mn_raw < vmin:
                    vmin = mn_raw
                if mx_raw > vmax:
                    vmax = mx_raw
            else:
                ch64 = np.asarray(ch, dtype=np.float64)
                fin_mask = np.isfinite(ch64)
                c = int(np.count_nonzero(fin_mask))
                total_nan += int(ch.size) - c
                if c > 0:
                    fin = ch64[fin_mask]
                    s = float(np.sum(fin))
                    m = s / c
                    diff = fin - m
                    ss = float(np.dot(diff, diff))
                    chunk_stats.append((c, m, ss))
                    total_c += c
                    total_sum += s
                    mn_f = float(np.min(fin))
                    mx_f = float(np.max(fin))
                    if mn_f < vmin:
                        vmin = mn_f
                    if mx_f > vmax:
                        vmax = mx_f
        return total_c, total_nan, total_sum, vmin, vmax

    def compute_selection_stats(
        self, ranges: list[QItemSelectionRange]
    ) -> dict[str, Any]:
        """Compute exact summary statistics across *ranges* using vectorized 2D reductions."""
        boxes = self._normalize_ranges(ranges)
        empty_stats: dict[str, Any] = {
            "total_cells": 0,
            "numeric_count": 0,
            "nan_count": 0,
            "sum": None,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }
        if not boxes or len(self._col_names) == 0 or self.rowCount() == 0:
            return empty_stats

        # Single full-range or contiguous box uses 2D block-level chunked NumPy reduction
        if len(boxes) == 1:
            r0, r1, c0, c1 = boxes[0]
            total_cells = (r1 - r0 + 1) * (c1 - c0 + 1)
            if self._view_rows is None:
                sub = self._df.iloc[r0 : r1 + 1, c0 : c1 + 1]
            else:
                sub = self._df.iloc[self._view_rows[r0 : r1 + 1], c0 : c1 + 1]

            numeric_arrays: list[np.ndarray] = []
            mgr = getattr(sub, "_mgr", None)
            if mgr is not None and hasattr(mgr, "blocks"):
                for blk in mgr.blocks:
                    vals = blk.values
                    if isinstance(vals, np.ndarray):
                        if np.issubdtype(vals.dtype, np.integer) or np.issubdtype(
                            vals.dtype, np.floating
                        ):
                            numeric_arrays.append(vals)
                    elif pd.api.types.is_numeric_dtype(
                        blk.dtype
                    ) and not pd.api.types.is_bool_dtype(blk.dtype):
                        numeric_arrays.append(
                            np.asarray(vals.to_numpy(dtype=np.float64, na_value=np.nan))
                        )
            else:
                for j in range(sub.shape[1]):
                    dt = sub.dtypes.iloc[j]
                    if pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt):
                        vals = sub.iloc[:, j]._values
                        if isinstance(vals, np.ndarray):
                            numeric_arrays.append(vals)
                        else:
                            numeric_arrays.append(
                                np.asarray(vals.to_numpy(dtype=np.float64, na_value=np.nan))
                            )

            if not numeric_arrays:
                return {**empty_stats, "total_cells": total_cells}

            total_c = 0
            total_nan = 0
            total_sum = 0.0
            vmin = math.inf
            vmax = -math.inf
            chunk_stats: list[tuple[int, float, float]] = []
            for arr in numeric_arrays:
                c_b, nan_b, s_b, mn_b, mx_b = self._accumulate_numeric_array_stats(
                    arr, chunk_stats
                )
                total_c += c_b
                total_nan += nan_b
                total_sum += s_b
                if mn_b < vmin:
                    vmin = mn_b
                if mx_b > vmax:
                    vmax = mx_b

            if total_c == 0:
                return {**empty_stats, "total_cells": total_cells, "nan_count": total_nan}

            # Accumulate in float64 with exact parallel Chan/Welford variance pooling
            mean_val = total_sum / total_c
            std_val: float | None = None
            if total_c > 1:
                g_ss = sum(ss + c * ((m - mean_val) ** 2) for c, m, ss in chunk_stats)
                std_val = math.sqrt(max(0.0, g_ss) / (total_c - 1))

            return {
                "total_cells": total_cells,
                "numeric_count": total_c,
                "nan_count": total_nan,
                "sum": total_sum,
                "mean": mean_val,
                "std": std_val,
                "min": vmin,
                "max": vmax,
            }

        # Multiple (possibly overlapping) ranges: deduplicate cleanly per column
        col_to_vrows: dict[int, set[int]] = {}
        total_cells = 0
        # For disjoint non-full selections keep exact deduplication
        for r0, r1, c0, c1 in boxes:
            for c in range(c0, c1 + 1):
                col_to_vrows.setdefault(c, set()).update(range(r0, r1 + 1))

        num_count = 0
        nan_count = 0
        sum_val = 0.0
        sum_sq = 0.0
        vmin = math.inf
        vmax = -math.inf
        shift_ref: float | None = None

        for c, vrow_set in col_to_vrows.items():
            total_cells += len(vrow_set)
            if not self._col_is_numeric[c]:
                continue
            vr_arr = np.array(sorted(vrow_set), dtype=np.int64)
            sr_arr = self._view_rows[vr_arr] if self._view_rows is not None else vr_arr
            arr = self._get_col_array(c)[sr_arr]
            arr_f = np.asarray(arr, dtype=np.float64)
            finite_mask = np.isfinite(arr_f)
            nan_count += int(len(arr_f) - np.count_nonzero(finite_mask))
            finite = arr_f[finite_mask]
            if finite.size == 0:
                continue
            if shift_ref is None:
                shift_ref = float(finite[0])
            shifted = finite - shift_ref
            num_count += int(finite.size)
            sum_val += float(np.sum(shifted))
            sum_sq += float(np.dot(shifted, shifted))
            vmin = min(vmin, float(np.min(finite)))
            vmax = max(vmax, float(np.max(finite)))

        if num_count == 0 or shift_ref is None:
            return {**empty_stats, "total_cells": total_cells, "nan_count": nan_count}

        mean_shifted = sum_val / num_count
        total_sum = sum_val + shift_ref * num_count
        mean_val = mean_shifted + shift_ref
        std_val = None
        if num_count > 1:
            var_num = max(0.0, sum_sq - num_count * (mean_shifted ** 2))
            std_val = math.sqrt(var_num / (num_count - 1))

        return {
            "total_cells": total_cells,
            "numeric_count": num_count,
            "nan_count": nan_count,
            "sum": total_sum,
            "mean": mean_val,
            "std": std_val,
            "min": vmin,
            "max": vmax,
        }

    def get_visible_dataframe(self) -> pd.DataFrame:
        """Return an independent copy of the currently filtered and sorted view."""
        if self._view_rows is None:
            return self._df.copy()
        return self._df.iloc[self._view_rows].copy().reset_index(drop=True)
