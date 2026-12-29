"""High-performance virtualized DataFrame viewer and Excel-like interactive editor."""

from __future__ import annotations

import math

import pandas as pd
from PySide6.QtCore import (
    QItemSelectionModel,
    QModelIndex,
    QPoint,
    QRect,
    QSize,
    QStringListModel,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QKeySequence,
    QPainter,
    QPolygon,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import (
    bind_combo_items,
    bind_placeholder,
    bind_text,
    bind_tooltip,
    combo_data_or_text,
    on_language_changed,
    tr,
)
from spectroview.view.components.common.customized_widgets import ExpressionLineEdit
from spectroview.view.components.lists.m_dataframe_table import (
    ACTIVE_MATCH_ROLE,
    DataFrameTableModel,
    DataFrameUndoStack,
    LOCKED_ROLE,
    MODIFIED_ROLE,
    NUMERIC_ROLE,
    SEARCH_MATCH_ROLE,
    TableEditPolicy,
)
from spectroview.view.theme import Icons, current_tokens

__all__ = [
    "ACTIVE_MATCH_ROLE",
    "DataFrameTableModel",
    "DataFrameUndoStack",
    "LOCKED_ROLE",
    "MODIFIED_ROLE",
    "NUMERIC_ROLE",
    "SEARCH_MATCH_ROLE",
    "TableEditPolicy",
    "VDataframeDialog",
    "VDataframeTable",
]


def _fmt_stat(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    abs_v = abs(val)
    if abs_v != 0.0 and (abs_v >= 1e5 or abs_v < 1e-3):
        return f"{val:.3e}"
    return f"{val:.4g}"


class _TableCellEditorDelegate(QStyledItemDelegate):
    """Inline editor delegate giving table cells an opaque, full-rect, aligned QLineEdit.

    Intentionally does NOT override ``paint()`` so unmodified tables incur zero
    Python per-cell paint overhead.
    """

    def createEditor(
        self,
        parent: QWidget,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> QWidget:
        editor = QLineEdit(parent)
        editor.setObjectName("dfCellEditor")
        editor.setFrame(True)
        editor.setFont(option.font)
        try:
            tok = current_tokens()
            input_bg = tok.input_bg
            text_primary = tok.text_primary
            accent = tok.accent
        except Exception:
            input_bg = "#292929"
            text_primary = "#EBEBEB"
            accent = "#5B8CFF"
        editor.setStyleSheet(
            "QLineEdit#dfCellEditor {"
            f"  background-color: {input_bg};"
            f"  color: {text_primary};"
            f"  border: 1px solid {accent};"
            "  border-radius: 0px;"
            "  padding: 0px 4px;"
            "  margin: 0px;"
            f"  selection-background-color: {accent};"
            "  selection-color: #FFFFFF;"
            "}"
        )
        align = index.data(Qt.TextAlignmentRole)
        if align is not None:
            editor.setAlignment(Qt.Alignment(align))
        return editor

    def updateEditorGeometry(
        self,
        editor: QWidget,
        option: QStyleOptionViewItem,
        _index: QModelIndex,
    ) -> None:
        editor.setGeometry(option.rect)


class _CellIndicatorDelegate(_TableCellEditorDelegate):
    """Lightweight delegate drawing a subtle accent corner triangle on modified cells."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._accent_color = self._load_accent_color()

    @staticmethod
    def _load_accent_color() -> QColor:
        try:
            return QColor(current_tokens().accent)
        except Exception:
            return QColor("#5B8CFF")

    def refresh_theme(self) -> None:
        self._accent_color = self._load_accent_color()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        super().paint(painter, option, index)
        model = index.model()
        modified = getattr(model, "_modified_cells", None)
        if not modified:
            return
        view_rows = getattr(model, "_view_rows", None)
        vrow = index.row()
        src_row = int(view_rows[vrow]) if view_rows is not None else vrow
        if (src_row, index.column()) in modified:
            r = option.rect
            tri = QPolygon(
                [
                    QPoint(r.right() - 5, r.top() + 1),
                    QPoint(r.right(), r.top() + 1),
                    QPoint(r.right(), r.top() + 6),
                ]
            )
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, False)
            painter.setPen(Qt.NoPen)
            painter.setBrush(self._accent_color)
            painter.drawPolygon(tri)
            painter.restore()


class _ColorStripeHeaderView(QHeaderView):
    """Horizontal header painting a thin prefix-group accent stripe along the top edge."""

    def paintSection(
        self, painter: QPainter, rect: QRect, logicalIndex: int
    ) -> None:
        super().paintSection(painter, rect, logicalIndex)
        model = self.model()
        if model is None or not getattr(model, "_fill_colors", False):
            return
        if not hasattr(model, "column_accent_color"):
            return
        accent = model.column_accent_color(logicalIndex)
        if accent is not None:
            painter.save()
            painter.fillRect(QRect(rect.left(), rect.top(), rect.width(), 3), accent)
            painter.restore()


class _InteractiveTableView(QTableView):
    """QTableView with Excel-like keyboard navigation, shortcut handling, and frozen columns."""

    copy_requested = Signal(bool)  # include_headers
    paste_requested = Signal()
    undo_requested = Signal()
    redo_requested = Signal()
    clear_requested = Signal()
    find_requested = Signal()
    goto_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._frozen_count = 0
        self._frozen_view: QTableView | None = None
        self._syncing_scroll = False
        self._move_down_on_commit = False

        self.setHorizontalHeader(_ColorStripeHeaderView(Qt.Horizontal, self))
        self._default_delegate = _TableCellEditorDelegate(self)
        self._indicator_delegate: _CellIndicatorDelegate | None = None
        self._frozen_default_delegate: _TableCellEditorDelegate | None = None
        self._frozen_indicator_delegate: _CellIndicatorDelegate | None = None
        self._using_indicator_delegate = False
        self.setItemDelegate(self._default_delegate)
        self.setSortingEnabled(False)
        self.setAlternatingRowColors(False)
        self.setSelectionBehavior(QTableView.SelectItems)
        self.setSelectionMode(QTableView.ExtendedSelection)
        self.setEditTriggers(
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.AnyKeyPressed
        )
        hh = self.horizontalHeader()
        hh.setStretchLastSection(False)
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setDefaultSectionSize(84)
        hh.setSectionsClickable(True)
        hh.setHighlightSections(True)
        vh = self.verticalHeader()
        vh.setSectionResizeMode(QHeaderView.Fixed)
        vh.setDefaultSectionSize(24)
        vh.setSectionsClickable(True)
        vh.setHighlightSections(True)

        hh.sectionResized.connect(self._on_main_section_resized)
        vh.sectionResized.connect(self._on_vertical_section_resized)

    # ── Excel-like commit-and-move-down ───────────────────────────────────

    def closeEditor(self, editor, hint) -> None:
        should_move_down = hint == QAbstractItemDelegate_SubmitModelCache
        super().closeEditor(editor, hint)
        if should_move_down and self.model() is not None:
            cur = self.currentIndex()
            if cur.isValid() and cur.row() + 1 < self.model().rowCount():
                next_idx = self.model().index(cur.row() + 1, cur.column())
                self.setCurrentIndex(next_idx)

    # ── Keyboard handling (fixes B1: Ctrl+C on focused QTableView) ────────

    def _jump_boundary(self, direction: tuple[int, int], extend: bool) -> None:
        model = self.model()
        if model is None or model.rowCount() == 0 or model.columnCount() == 0:
            return
        cur = self.currentIndex()
        if not cur.isValid():
            cur = model.index(0, 0)
        dr, dc = direction
        r, c = cur.row(), cur.column()
        max_r = model.rowCount() - 1
        max_c = model.columnCount() - 1

        def _is_empty(rr: int, cc: int) -> bool:
            txt = model.data(model.index(rr, cc), Qt.DisplayRole)
            return txt is None or txt == ""

        # For huge tables cap scan steps so Ctrl+Arrow stays instant
        max_steps = 5000
        steps = 0
        nr, nc = r + dr, c + dc
        if not (0 <= nr <= max_r and 0 <= nc <= max_c):
            return
        cur_empty = _is_empty(r, c)
        next_empty = _is_empty(nr, nc)
        if cur_empty or next_empty:
            while 0 <= nr <= max_r and 0 <= nc <= max_c and steps < max_steps:
                if not _is_empty(nr, nc):
                    r, c = nr, nc
                    break
                r, c = nr, nc
                nr += dr
                nc += dc
                steps += 1
        else:
            while 0 <= nr <= max_r and 0 <= nc <= max_c and steps < max_steps:
                if _is_empty(nr, nc):
                    break
                r, c = nr, nc
                nr += dr
                nc += dc
                steps += 1

        self._move_current_to(r, c, extend)

    def _move_current_to(self, row: int, col: int, extend: bool) -> None:
        model = self.model()
        if model is None or model.rowCount() == 0 or model.columnCount() == 0:
            return
        row = max(0, min(row, model.rowCount() - 1))
        col = max(0, min(col, model.columnCount() - 1))
        target = model.index(row, col)
        sel = self.selectionModel()
        if sel is not None:
            if extend:
                anchor = sel.currentIndex() if sel.currentIndex().isValid() else target
                sel.select(
                    target,
                    QItemSelectionModel.SelectCurrent,
                )
                self.setCurrentIndex(target)
                from PySide6.QtCore import QItemSelection

                sel.select(
                    QItemSelection(anchor, target),
                    QItemSelectionModel.ClearAndSelect,
                )
                sel.setCurrentIndex(target, QItemSelectionModel.NoUpdate)
            else:
                sel.setCurrentIndex(target, QItemSelectionModel.ClearAndSelect)
        self.scrollTo(target)

    def keyPressEvent(self, event) -> None:
        # Leave native inline QLineEdit editing shortcuts untouched
        if self.state() == QAbstractItemView.EditingState:
            super().keyPressEvent(event)
            return

        mods = event.modifiers()
        key = event.key()
        has_ctrl = bool(mods & Qt.ControlModifier)
        has_shift = bool(mods & Qt.ShiftModifier)

        if has_ctrl and has_shift and key == Qt.Key_C:
            self.copy_requested.emit(True)
            event.accept()
            return
        if event.matches(QKeySequence.Copy):
            self.copy_requested.emit(False)
            event.accept()
            return
        if event.matches(QKeySequence.Paste):
            self.paste_requested.emit()
            event.accept()
            return
        if event.matches(QKeySequence.Redo) or (has_ctrl and has_shift and key == Qt.Key_Z) or (has_ctrl and key == Qt.Key_Y):
            self.redo_requested.emit()
            event.accept()
            return
        if event.matches(QKeySequence.Undo):
            self.undo_requested.emit()
            event.accept()
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and not has_ctrl:
            self.clear_requested.emit()
            event.accept()
            return
        if has_ctrl and key == Qt.Key_F:
            self.find_requested.emit()
            event.accept()
            return
        if has_ctrl and key == Qt.Key_G:
            self.goto_requested.emit()
            event.accept()
            return
        if key == Qt.Key_F2:
            cur = self.currentIndex()
            if cur.isValid() and (self.model().flags(cur) & Qt.ItemIsEditable):
                self.edit(cur)
                event.accept()
                return
        if has_ctrl and key == Qt.Key_Home:
            self._move_current_to(0, 0, has_shift)
            event.accept()
            return
        if has_ctrl and key == Qt.Key_End:
            model = self.model()
            if model is not None:
                self._move_current_to(
                    model.rowCount() - 1, model.columnCount() - 1, has_shift
                )
                event.accept()
                return
        if has_ctrl and key in (Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right):
            direction = {
                Qt.Key_Up: (-1, 0),
                Qt.Key_Down: (1, 0),
                Qt.Key_Left: (0, -1),
                Qt.Key_Right: (0, 1),
            }[key]
            self._jump_boundary(direction, has_shift)
            event.accept()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter) and not has_ctrl:
            cur = self.currentIndex()
            model = self.model()
            if cur.isValid() and model is not None and model.rowCount() > 0:
                delta = -1 if has_shift else 1
                self._move_current_to(cur.row() + delta, cur.column(), False)
                event.accept()
                return

        super().keyPressEvent(event)

    # ── Optional Frozen Left Columns (Qt Frozen Column Pattern) ───────────

    @property
    def frozen_column_count(self) -> int:
        return self._frozen_count

    def _ensure_frozen_view(self) -> QTableView:
        if self._frozen_view is not None:
            return self._frozen_view
        fv = QTableView(self)
        fv.setFocusPolicy(Qt.NoFocus)
        fv.verticalHeader().hide()
        fv.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        fv.horizontalHeader().setSectionsClickable(True)
        fv.horizontalHeader().setHighlightSections(True)
        fv.setHorizontalHeader(_ColorStripeHeaderView(Qt.Horizontal, fv))
        self._frozen_default_delegate = _TableCellEditorDelegate(fv)
        if self._using_indicator_delegate:
            self._frozen_indicator_delegate = _CellIndicatorDelegate(fv)
            fv.setItemDelegate(self._frozen_indicator_delegate)
        else:
            fv.setItemDelegate(self._frozen_default_delegate)
        fv.setSelectionBehavior(QTableView.SelectItems)
        fv.setSelectionMode(QTableView.ExtendedSelection)
        fv.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        fv.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        fv.setStyleSheet("QTableView { border: none; border-right: 2px solid palette(mid); }")
        fv.setVerticalScrollMode(self.verticalScrollMode())
        fv.setHorizontalScrollMode(self.horizontalScrollMode())
        fv.setContextMenuPolicy(Qt.CustomContextMenu)
        fv.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
        fv.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        fv.verticalHeader().setDefaultSectionSize(self.verticalHeader().defaultSectionSize())
        fv.horizontalHeader().sectionResized.connect(self._on_frozen_section_resized)
        fv.verticalScrollBar().valueChanged.connect(self._sync_scroll_from_frozen)
        self.verticalScrollBar().valueChanged.connect(self._sync_scroll_from_main)
        self.viewport().stackUnder(fv)
        self._frozen_view = fv
        return fv

    def _sync_scroll_from_main(self, value: int) -> None:
        if self._frozen_view is None or self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self._frozen_view.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False

    def _sync_scroll_from_frozen(self, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False

    def _on_main_section_resized(
        self, logical_index: int, _old_size: int, new_size: int
    ) -> None:
        if self._frozen_view is not None and logical_index < self._frozen_count:
            self._frozen_view.setColumnWidth(logical_index, new_size)
            self._update_frozen_geometry()

    def _on_frozen_section_resized(
        self, logical_index: int, _old_size: int, new_size: int
    ) -> None:
        if logical_index < self._frozen_count:
            self.setColumnWidth(logical_index, new_size)
            self._update_frozen_geometry()

    def _on_vertical_section_resized(
        self, _logical_index: int, _old_size: int, new_size: int
    ) -> None:
        if self._frozen_view is not None:
            self._frozen_view.verticalHeader().setDefaultSectionSize(new_size)

    def setModel(self, model) -> None:
        super().setModel(model)
        if self._frozen_view is not None:
            self._frozen_view.setModel(model)
            if self.selectionModel() is not None:
                self._frozen_view.setSelectionModel(self.selectionModel())
            self._apply_frozen_columns()

    def set_frozen_column_count(self, count: int) -> None:
        self._frozen_count = max(0, int(count))
        if self._frozen_count == 0:
            if self._frozen_view is not None:
                self._frozen_view.hide()
            return
        fv = self._ensure_frozen_view()
        if self.model() is not None:
            fv.setModel(self.model())
            if self.selectionModel() is not None:
                fv.setSelectionModel(self.selectionModel())
        self._apply_frozen_columns()

    def set_show_modified_indicators(self, enabled: bool) -> None:
        """Lazily swap between C++ QStyledItemDelegate and Python indicator delegate."""
        want = bool(enabled)
        if want == self._using_indicator_delegate:
            return
        self._using_indicator_delegate = want
        if want:
            if self._indicator_delegate is None:
                self._indicator_delegate = _CellIndicatorDelegate(self)
            self.setItemDelegate(self._indicator_delegate)
            if self._frozen_view is not None:
                if self._frozen_indicator_delegate is None:
                    self._frozen_indicator_delegate = _CellIndicatorDelegate(
                        self._frozen_view
                    )
                self._frozen_view.setItemDelegate(self._frozen_indicator_delegate)
        else:
            self.setItemDelegate(self._default_delegate)
            if (
                self._frozen_view is not None
                and self._frozen_default_delegate is not None
            ):
                self._frozen_view.setItemDelegate(self._frozen_default_delegate)

    def refresh_indicator_theme(self) -> None:
        if self._indicator_delegate is not None:
            self._indicator_delegate.refresh_theme()
        if self._frozen_indicator_delegate is not None:
            self._frozen_indicator_delegate.refresh_theme()

    def _apply_frozen_columns(self) -> None:
        if self._frozen_view is None:
            return
        model = self.model()
        if model is None or model.columnCount() == 0 or self._frozen_count <= 0:
            self._frozen_view.hide()
            return
        n_cols = model.columnCount()
        effective = min(self._frozen_count, n_cols)
        self._frozen_view.setUpdatesEnabled(False)
        try:
            for col in range(n_cols):
                self._frozen_view.setColumnHidden(col, col >= effective)
                if col < effective:
                    self._frozen_view.setColumnWidth(col, self.columnWidth(col))
        finally:
            self._frozen_view.setUpdatesEnabled(True)
        self._update_frozen_geometry()
        self._frozen_view.show()

    def _update_frozen_geometry(self) -> None:
        if self._frozen_view is None or self._frozen_count <= 0:
            return
        model = self.model()
        if model is None or model.columnCount() == 0:
            self._frozen_view.hide()
            return
        effective = min(self._frozen_count, model.columnCount())
        width = sum(self.columnWidth(c) for c in range(effective))
        vh_w = self.verticalHeader().width() if self.verticalHeader().isVisible() else 0
        hh_h = self.horizontalHeader().height() if self.horizontalHeader().isVisible() else 0
        frame = self.frameWidth()
        self._frozen_view.setGeometry(
            vh_w + frame,
            frame,
            width,
            self.viewport().height() + hh_h,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_frozen_geometry()

    def updateGeometries(self) -> None:
        super().updateGeometries()
        self._update_frozen_geometry()


# Resolve Qt6 SubmitModelCache enum value portably without runtime AttributeError
QAbstractItemDelegate_SubmitModelCache = getattr(
    getattr(QStyledItemDelegate, "EndEditHint", None),
    "SubmitModelCache",
    2,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helper Dialogs
# ─────────────────────────────────────────────────────────────────────────────

class _MultiSortDialog(QDialog):
    """Up to 3-level multi-column sort dialog."""

    def __init__(
        self,
        col_names: list[str],
        current_specs: list[tuple[int, bool]],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(tr("Multi-Column Sort"))
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._rows: list[tuple[QComboBox, QComboBox]] = []

        for level in range(3):
            col_cb = QComboBox(self)
            col_cb.addItem(tr("(None)"), -1)
            for i, cname in enumerate(col_names):
                col_cb.addItem(cname, i)
            order_cb = QComboBox(self)
            bind_combo_items(
                order_cb,
                [(tr("Ascending"), "asc"), (tr("Descending"), "desc")],
            )
            if level < len(current_specs):
                scol, asc = current_specs[level]
                col_cb.setCurrentIndex(scol + 1)
                order_cb.setCurrentIndex(0 if asc else 1)
            row_w = QWidget(self)
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.addWidget(col_cb, 2)
            rl.addWidget(order_cb, 1)
            label = tr("Then by:") if level > 0 else tr("Sort by:")
            form.addRow(label, row_w)
            self._rows.append((col_cb, order_cb))

        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_specs(self) -> list[tuple[int, bool]]:
        specs: list[tuple[int, bool]] = []
        seen: set[int] = set()
        for col_cb, order_cb in self._rows:
            c = col_cb.currentData()
            if c is not None and int(c) >= 0 and int(c) not in seen:
                seen.add(int(c))
                specs.append((int(c), combo_data_or_text(order_cb) == "asc"))
        return specs


class _InsertColumnDialog(QDialog):
    """Dialog to insert a new typed column left or right of the selected column."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("Insert Column"))
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.ed_name = QLineEdit(self)
        bind_placeholder(self.ed_name, "Column name")
        self.cb_dtype = QComboBox(self)
        bind_combo_items(
            self.cb_dtype,
            [
                (tr("Float (float64)"), "float64"),
                (tr("Integer (int64)"), "int64"),
                (tr("Text (string)"), "object"),
            ],
        )
        self.ed_default = QLineEdit(self)
        bind_placeholder(self.ed_default, "Leave blank for NaN / empty")

        form.addRow(tr("Column name:"), self.ed_name)
        form.addRow(tr("Data type:"), self.cb_dtype)
        form.addRow(tr("Default value:"), self.ed_default)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_values(self) -> tuple[str, str, str]:
        return (
            self.ed_name.text().strip(),
            combo_data_or_text(self.cb_dtype),
            self.ed_default.text().strip(),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main Reusable Widget: VDataframeTable
# ─────────────────────────────────────────────────────────────────────────────

class VDataframeTable(QWidget):
    """High-performance virtualized DataFrame viewer and optional Excel-like editor.

    Preserves backward compatibility with legacy callers (``VDataframeTable()``,
    ``VDataframeTable(external_layout)``, ``table.show(df, fill_colors=...)``,
    ``table.table_view``, ``table.table_widget``, ``table.model._df``,
    ``table.clear()``, and ``table._copy_data()``) while supporting:
    - Policy-controlled editing (``READ_ONLY``, ``SCHEMA_PROTECTED``, ``FULL_EDIT``)
    - Zero-copy multi-column sort, sandboxed expression filtering, and regex search
    - Bounded command-delta undo/redo
    - Live vectorized selection statistics bar
    - Frozen left columns and Excel-like keyboard navigation
    """

    data_modified = Signal()
    schema_modified = Signal(dict)
    dataframe_replaced = Signal(object)
    locate_rows_requested = Signal(list)  # source row indices
    plot_columns_requested = Signal(list)  # column names
    save_subset_requested = Signal(object)  # pd.DataFrame
    status_message = Signal(str)

    def __init__(
        self,
        layout=None,
        parent: QWidget | None = None,
        *,
        policy: TableEditPolicy | None = None,
        show_toolbar: bool = False,
        show_status_bar: bool = True,
        frozen_columns: int = 0,
        allow_locate_rows: bool = False,
        allow_plot_columns: bool = False,
        allow_save_subset: bool = False,
    ):
        super().__init__(parent)
        self.external_layout = layout
        self._default_policy = (
            policy if policy is not None else TableEditPolicy.read_only()
        )
        self._show_toolbar_default = bool(show_toolbar)
        self._show_status_bar = bool(show_status_bar)
        self._initial_frozen_columns = max(0, int(frozen_columns))
        self._allow_locate_rows = bool(allow_locate_rows)
        self._allow_plot_columns = bool(allow_plot_columns)
        self._allow_save_subset = bool(allow_save_subset)
        self._last_measured_columns: tuple[str, ...] = ()

        self.model: DataFrameTableModel | None = None
        self._init_ui()
        on_language_changed(self, self._refresh_dynamic_labels)

    def _init_ui(self) -> None:
        if self.external_layout:
            while self.external_layout.count():
                item = self.external_layout.takeAt(0)
                widget = item.widget()
                if widget:
                    widget.deleteLater()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        # ── Optional Compact Top Toolbar ──
        self.toolbar_widget = QWidget(self)
        tb_layout = QHBoxLayout(self.toolbar_widget)
        tb_layout.setContentsMargins(2, 2, 2, 2)
        tb_layout.setSpacing(4)

        self.lbl_mode_badge = QLabel(self.toolbar_widget)
        self.lbl_mode_badge.setObjectName("dfModeBadge")
        tb_layout.addWidget(self.lbl_mode_badge)

        self.btn_unlock_protected = QToolButton(self.toolbar_widget)
        self.btn_unlock_protected.setCheckable(True)
        self.btn_unlock_protected.setIcon(Icons.edit())
        self.btn_unlock_protected.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        bind_tooltip(
            self.btn_unlock_protected,
            "Toggle editing for fitted parameter columns",
        )
        self.btn_unlock_protected.toggled.connect(self._on_unlock_toggled)
        tb_layout.addWidget(self.btn_unlock_protected)

        self.btn_undo = QToolButton(self.toolbar_widget)
        self.btn_undo.setIcon(Icons.undo())
        self.btn_undo.setEnabled(False)
        bind_tooltip(self.btn_undo, "Undo (Ctrl+Z)")
        self.btn_undo.clicked.connect(self._on_undo)
        tb_layout.addWidget(self.btn_undo)

        self.btn_redo = QToolButton(self.toolbar_widget)
        self.btn_redo.setIcon(Icons.redo())
        self.btn_redo.setEnabled(False)
        bind_tooltip(self.btn_redo, "Redo (Ctrl+Y)")
        self.btn_redo.clicked.connect(self._on_redo)
        tb_layout.addWidget(self.btn_redo)

        self.btn_find = QToolButton(self.toolbar_widget)
        self.btn_find.setIcon(Icons.search())
        self.btn_find.setCheckable(True)
        bind_tooltip(self.btn_find, "Find in table (Ctrl+F)")
        self.btn_find.toggled.connect(self._toggle_search_bar)
        tb_layout.addWidget(self.btn_find)

        self.btn_filter = QToolButton(self.toolbar_widget)
        self.btn_filter.setIcon(Icons.filter())
        self.btn_filter.setCheckable(True)
        bind_tooltip(self.btn_filter, "Filter rows by expression")
        self.btn_filter.toggled.connect(self._toggle_filter_bar)
        tb_layout.addWidget(self.btn_filter)

        self.btn_reset_view = QToolButton(self.toolbar_widget)
        self.btn_reset_view.setIcon(Icons.refresh())
        bind_text(self.btn_reset_view, "Reset View")
        self.btn_reset_view.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        bind_tooltip(self.btn_reset_view, "Clear sorting and active table filters")
        self.btn_reset_view.clicked.connect(self._on_reset_view)
        self.btn_reset_view.setVisible(False)
        tb_layout.addWidget(self.btn_reset_view)

        self.btn_freeze = QToolButton(self.toolbar_widget)
        self.btn_freeze.setCheckable(True)
        bind_text(self.btn_freeze, "Freeze")
        bind_tooltip(
            self.btn_freeze, "Freeze leading identifier columns while scrolling"
        )
        self.btn_freeze.setChecked(self._initial_frozen_columns > 0)
        self.btn_freeze.toggled.connect(self._on_freeze_toggled)
        tb_layout.addWidget(self.btn_freeze)

        self.cbb_precision = QComboBox(self.toolbar_widget)
        self.cbb_precision.setMaximumWidth(95)
        bind_combo_items(
            self.cbb_precision,
            [
                (tr("Auto"), "auto"),
                (tr("2 dec"), "2"),
                (tr("3 dec"), "3"),
                (tr("4 dec"), "4"),
                (tr("6 dec"), "6"),
                (tr("Sci (3e)"), "sci3"),
                (tr("Sci (4e)"), "sci4"),
            ],
        )
        bind_tooltip(
            self.cbb_precision, "Display precision for floating-point values"
        )
        self.cbb_precision.currentIndexChanged.connect(self._on_precision_changed)
        tb_layout.addWidget(self.cbb_precision)

        # Extension slot for workspace-specific controls (e.g. Processed/Raw, Auto-update plots)
        self.toolbar_extra_layout = QHBoxLayout()
        self.toolbar_extra_layout.setContentsMargins(0, 0, 0, 0)
        self.toolbar_extra_layout.setSpacing(4)
        tb_layout.addLayout(self.toolbar_extra_layout)

        tb_layout.addStretch(1)
        self.toolbar_widget.setVisible(self._show_toolbar_default)
        root.addWidget(self.toolbar_widget)

        # ── Collapsible Search Bar (Ctrl+F) ──
        self.search_bar = QWidget(self)
        s_layout = QHBoxLayout(self.search_bar)
        s_layout.setContentsMargins(2, 1, 2, 1)
        s_layout.setSpacing(4)

        self.ed_search = QLineEdit(self.search_bar)
        bind_placeholder(self.ed_search, "Find value...")
        self.ed_search.textChanged.connect(self._schedule_search)
        self.ed_search.returnPressed.connect(lambda: self._step_search(1))
        s_layout.addWidget(self.ed_search, 1)

        self.cb_search_case = QCheckBox(self.search_bar)
        bind_text(self.cb_search_case, "Case")
        self.cb_search_case.toggled.connect(self._run_search_now)
        s_layout.addWidget(self.cb_search_case)

        self.cb_search_regex = QCheckBox(self.search_bar)
        bind_text(self.cb_search_regex, "Regex")
        self.cb_search_regex.toggled.connect(self._run_search_now)
        s_layout.addWidget(self.cb_search_regex)

        self.lbl_search_count = QLabel(self.search_bar)
        self.lbl_search_count.setMinimumWidth(52)
        s_layout.addWidget(self.lbl_search_count)

        self.btn_search_prev = QToolButton(self.search_bar)
        self.btn_search_prev.setText("▲")
        bind_tooltip(self.btn_search_prev, "Previous match")
        self.btn_search_prev.clicked.connect(lambda: self._step_search(-1))
        s_layout.addWidget(self.btn_search_prev)

        self.btn_search_next = QToolButton(self.search_bar)
        self.btn_search_next.setText("▼")
        bind_tooltip(self.btn_search_next, "Next match")
        self.btn_search_next.clicked.connect(lambda: self._step_search(1))
        s_layout.addWidget(self.btn_search_next)

        self.btn_search_close = QToolButton(self.search_bar)
        self.btn_search_close.setIcon(Icons.close())
        self.btn_search_close.clicked.connect(lambda: self.btn_find.setChecked(False))
        s_layout.addWidget(self.btn_search_close)

        self.search_bar.setVisible(False)
        root.addWidget(self.search_bar)

        # ── Collapsible Expression Filter Bar ──
        self.filter_bar = QWidget(self)
        f_layout = QHBoxLayout(self.filter_bar)
        f_layout.setContentsMargins(2, 1, 2, 1)
        f_layout.setSpacing(4)

        self.ed_filter = ExpressionLineEdit(self.filter_bar)
        bind_placeholder(self.ed_filter, "Filter expression (e.g., R2 > 0.95)...")
        self._filter_completer_model = QStringListModel(self)
        self._filter_completer = QCompleter(self._filter_completer_model, self)
        self._filter_completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.ed_filter.setCompleter(self._filter_completer)
        self.ed_filter.returnPressed.connect(self._on_apply_filter_bar)
        f_layout.addWidget(self.ed_filter, 1)

        self.btn_filter_apply = QPushButton(self.filter_bar)
        bind_text(self.btn_filter_apply, "Apply")
        self.btn_filter_apply.clicked.connect(self._on_apply_filter_bar)
        f_layout.addWidget(self.btn_filter_apply)

        self.btn_filter_clear = QPushButton(self.filter_bar)
        bind_text(self.btn_filter_clear, "Clear")
        self.btn_filter_clear.clicked.connect(self._on_clear_filters)
        f_layout.addWidget(self.btn_filter_clear)

        self.filter_bar.setVisible(False)
        root.addWidget(self.filter_bar)

        # ── Virtualized Table View ──
        self.table_view = _InteractiveTableView(self)
        self.table_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table_view.customContextMenuRequested.connect(self._show_context_menu)
        self.table_view.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
        self.table_view.horizontalHeader().customContextMenuRequested.connect(
            self._show_header_context_menu
        )
        self.table_view.horizontalHeader().sectionDoubleClicked.connect(
            self._on_header_double_clicked
        )
        self.table_view.horizontalHeader().sectionHandleDoubleClicked.connect(
            self._auto_fit_single_column
        )
        self.table_view.copy_requested.connect(
            lambda with_headers: self._copy_data(include_headers=with_headers)
        )
        self.table_view.paste_requested.connect(self._paste_data)
        self.table_view.undo_requested.connect(self._on_undo)
        self.table_view.redo_requested.connect(self._on_redo)
        self.table_view.clear_requested.connect(self._clear_selection)
        self.table_view.find_requested.connect(self._open_search_bar)
        self.table_view.goto_requested.connect(self._open_goto_dialog)

        # Backward-compatible alias & copy action
        self.table_widget = self.table_view
        self.copy_action = QAction(self)
        bind_text(self.copy_action, "Copy")
        self.copy_action.triggered.connect(lambda: self._copy_data(include_headers=False))

        root.addWidget(self.table_view, 1)

        # ── Compact Bottom Status & Selection Statistics Strip ──
        self.status_bar = QWidget(self)
        self.status_bar.setFixedHeight(22)
        st_layout = QHBoxLayout(self.status_bar)
        st_layout.setContentsMargins(4, 0, 4, 0)
        st_layout.setSpacing(6)

        self.lbl_shape_status = QLabel(self.status_bar)
        st_layout.addWidget(self.lbl_shape_status)

        self.btn_toggle_toolbar = QToolButton(self.status_bar)
        self.btn_toggle_toolbar.setIcon(Icons.search())
        self.btn_toggle_toolbar.setIconSize(QSize(13, 13))
        self.btn_toggle_toolbar.setFixedSize(18, 18)
        self.btn_toggle_toolbar.setCheckable(True)
        self.btn_toggle_toolbar.setChecked(self._show_toolbar_default)
        bind_tooltip(self.btn_toggle_toolbar, "Show/hide table toolbar")
        self.btn_toggle_toolbar.toggled.connect(self.toolbar_widget.setVisible)
        st_layout.addWidget(self.btn_toggle_toolbar)

        st_layout.addStretch(1)

        self.lbl_stats = QLabel(self.status_bar)
        st_layout.addWidget(self.lbl_stats)

        self.status_bar.setVisible(self._show_status_bar)
        root.addWidget(self.status_bar)

        # ── Parented Debounce Timers ──
        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(40)
        self._stats_timer.timeout.connect(self._update_selection_stats)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(120)
        self._search_timer.timeout.connect(self._run_search_now)

        # Create reusable parented model upfront so signals stay wired
        self._ensure_model(self._default_policy)
        self._update_policy_ui()
        self.apply_theme("")

        if self.external_layout:
            self.external_layout.addWidget(self)

    # ── Model Lifecycle & Public API ──────────────────────────────────────

    def _ensure_model(self, policy: TableEditPolicy | None = None) -> DataFrameTableModel:
        if self.model is not None:
            if policy is not None:
                self.model.set_policy(policy)
            return self.model
        m = DataFrameTableModel(
            df=None,
            fill_colors=True,
            policy=policy or self._default_policy,
            parent=self,
        )
        m.data_modified.connect(self.data_modified.emit)
        m.data_modified.connect(self._schedule_stats_update)
        m.data_modified.connect(self._sync_modified_indicator_delegate)
        m.schema_modified.connect(self._on_model_schema_modified)
        m.dataframe_replaced.connect(self.dataframe_replaced.emit)
        m.undo_state_changed.connect(self._sync_undo_buttons)
        m.view_state_changed.connect(self._sync_view_state_ui)
        m.validation_error.connect(self._on_validation_error)
        self.model = m
        self.table_view.setModel(m)
        sel_model = self.table_view.selectionModel()
        if sel_model is not None:
            sel_model.selectionChanged.connect(self._schedule_stats_update)
        if self._initial_frozen_columns > 0:
            self.table_view.set_frozen_column_count(self._initial_frozen_columns)
        return m

    def show(self, df: pd.DataFrame | None = None, fill_colors: bool = True) -> None:
        """Display *df* in the table, or show the Qt widget when called with no args."""
        if df is None:
            super().show()
            return
        self.set_dataframe(df, fill_colors=fill_colors)

    def set_dataframe(
        self,
        df: pd.DataFrame | None,
        *,
        fill_colors: bool | None = None,
        policy: TableEditPolicy | None = None,
        preserve_view_state: bool = False,
    ) -> None:
        """Load *df* into the existing parented model without leaking selection models."""
        m = self._ensure_model(policy)
        old_cols = tuple(m._col_names)
        m.set_data(
            df,
            fill_colors=fill_colors,
            policy=policy,
            preserve_view_state=preserve_view_state,
        )
        new_cols = tuple(m._col_names)
        self._filter_completer_model.setStringList(list(new_cols))
        if df is not None and not new_cols == old_cols:
            self._resize_columns_smart(df)
            self._last_measured_columns = new_cols
        elif df is not None and new_cols != self._last_measured_columns:
            self._resize_columns_smart(df)
            self._last_measured_columns = new_cols
        if self.table_view.frozen_column_count > 0:
            self.table_view._apply_frozen_columns()
        self._update_policy_ui()
        self._sync_undo_buttons()
        self._sync_modified_indicator_delegate()
        self._sync_view_state_ui()
        self._schedule_stats_update()

    def clear(self) -> None:
        """Clear all data, search highlights, and active filters."""
        if self.model is not None:
            self.model.set_data(None)
        self._last_measured_columns = ()
        self._filter_completer_model.setStringList([])
        self.ed_search.clear()
        self.ed_filter.clear()
        self.lbl_search_count.clear()
        self._sync_undo_buttons()
        self._sync_modified_indicator_delegate()
        self._sync_view_state_ui()
        self._update_selection_stats()

    def has_modifications(self) -> bool:
        return bool(self.model is not None and self.model.has_modifications)

    def set_filter_expressions(self, expressions: list[str]) -> tuple[bool, str]:
        if self.model is None:
            return False, ""
        ok, err = self.model.set_filter_expressions(expressions)
        if ok and expressions:
            self.ed_filter.setText(" and ".join(f"({e})" for e in expressions if e.strip()))
        return ok, err

    def set_frozen_column_count(self, count: int) -> None:
        self._initial_frozen_columns = max(0, int(count))
        self.btn_freeze.blockSignals(True)
        self.btn_freeze.setChecked(self._initial_frozen_columns > 0)
        self.btn_freeze.blockSignals(False)
        self.table_view.set_frozen_column_count(self._initial_frozen_columns)

    # ── Fast Column Sizing ────────────────────────────────────────────────

    def _resize_columns_smart(self, df: pd.DataFrame) -> None:
        """Bound initial width measurement to first 32 columns × 30 rows for O(1) load."""
        if df is None or len(df.columns) == 0 or self.model is None:
            return
        fm = self.table_view.fontMetrics()
        max_cols = min(32, len(df.columns))
        sample_n = min(30, len(df))
        hh = self.table_view.horizontalHeader()
        hh.blockSignals(True)
        try:
            for col_idx in range(max_cols):
                col_name = self.model._col_names[col_idx]
                w = fm.horizontalAdvance(col_name) + 28
                if sample_n > 0:
                    arr = self.model._get_col_array(col_idx)[:sample_n]
                    for val in arr:
                        if val is not None and not pd.isna(val):
                            s = str(val)
                            if len(s) < 30:
                                w = max(w, fm.horizontalAdvance(s) + 18)
                self.table_view.setColumnWidth(col_idx, max(60, min(w, 240)))
        finally:
            hh.blockSignals(False)

    def _auto_fit_single_column(self, col_idx: int) -> None:
        if self.model is None or col_idx < 0 or col_idx >= self.model.columnCount():
            return
        fm = self.table_view.fontMetrics()
        w = fm.horizontalAdvance(self.model._col_names[col_idx]) + 28
        arr = self.model._get_col_array(col_idx)
        step = max(1, len(arr) // 500)
        for val in arr[::step]:
            if val is not None and not pd.isna(val):
                s = str(val)
                if len(s) < 60:
                    w = max(w, fm.horizontalAdvance(s) + 18)
        self.table_view.setColumnWidth(col_idx, max(60, min(w, 420)))

    def _get_column_colors(self, columns) -> list[QColor]:
        """Legacy helper retained for backward compatibility."""
        palette = DataFrameTableModel.DEFAULT_PALETTE
        prefix_colors: dict[str, QColor] = {}
        column_colors: list[QColor] = []
        for col_name in columns:
            s = str(col_name)
            prefix = s.split("_")[0] if "_" in s else s
            if prefix not in prefix_colors:
                prefix_colors[prefix] = QColor(
                    palette[len(prefix_colors) % len(palette)]
                )
            column_colors.append(prefix_colors[prefix])
        return column_colors

    # ── Clipboard & Selection Actions ─────────────────────────────────────

    def _selection_ranges(self) -> list:
        sel = self.table_view.selectionModel()
        if sel is None or not sel.hasSelection():
            return []
        return list(sel.selection())

    def _copy_data(self, *, include_headers: bool = False) -> None:
        """Copy selected range(s) to clipboard as TSV without selectedIndexes()."""
        if self.model is None or self.model.rowCount() == 0:
            return
        ranges = self._selection_ranges()
        if not ranges:
            cur = self.table_view.currentIndex()
            if not cur.isValid():
                return
            from PySide6.QtCore import QItemSelectionRange

            ranges = [QItemSelectionRange(cur)]
        tsv = self.model.ranges_to_tsv(ranges, include_headers=include_headers)
        if tsv:
            QApplication.clipboard().setText(tsv)

    def _paste_data(self) -> None:
        if self.model is None:
            return
        text = QApplication.clipboard().text()
        if not text:
            return
        ok, _ = self.model.paste_tsv(
            self._selection_ranges(), self.table_view.currentIndex(), text
        )
        if ok:
            self._schedule_stats_update()

    def _clear_selection(self) -> None:
        if self.model is None or not self.model.policy.allow_cell_edit:
            return
        ranges = self._selection_ranges()
        if ranges:
            self.model.clear_ranges(ranges)

    def _on_undo(self) -> None:
        if self.model is not None and self.model.undo():
            self._schedule_stats_update()

    def _on_redo(self) -> None:
        if self.model is not None and self.model.redo():
            self._schedule_stats_update()

    def _fill_selection_dialog(self) -> None:
        if self.model is None:
            return
        ranges = self._selection_ranges()
        if not ranges:
            return
        value, ok = QInputDialog.getText(
            self,
            tr("Fill Selected Cells"),
            tr("Value (leave blank to clear):"),
        )
        if ok:
            self.model.fill_ranges(ranges, value)

    def _transform_selection_dialog(self) -> None:
        if self.model is None:
            return
        ranges = self._selection_ranges()
        if not ranges:
            return
        expr, ok = QInputDialog.getText(
            self,
            tr("Transform Selected Cells"),
            tr("Expression using x (e.g., x * 1000, np.log10(x), x - x.mean()):"),
        )
        if ok and expr.strip():
            self.model.transform_ranges(ranges, expr)

    def _selected_visual_rows_and_cols(self) -> tuple[list[int], list[int]]:
        ranges = self._selection_ranges()
        rows: set[int] = set()
        cols: set[int] = set()
        for rng in ranges:
            if rng.isValid():
                cols.update(range(rng.left(), rng.right() + 1))
                # Avoid exploding memory when all rows are selected
                if rng.bottom() - rng.top() < 50000:
                    rows.update(range(rng.top(), rng.bottom() + 1))
                else:
                    rows.update([rng.top(), rng.bottom()])
        if not rows and self.table_view.currentIndex().isValid():
            cur = self.table_view.currentIndex()
            rows.add(cur.row())
            cols.add(cur.column())
        return sorted(rows), sorted(cols)

    # ── UI Sync & Slots ───────────────────────────────────────────────────

    def _refresh_dynamic_labels(self) -> None:
        self._update_policy_ui()
        self._sync_view_state_ui()
        self._update_selection_stats()

    def _update_policy_ui(self) -> None:
        if self.model is None:
            return
        pol = self.model.policy
        tok = current_tokens()
        if pol.mode == "read_only":
            self.lbl_mode_badge.setText(tr("Read-Only"))
            self.lbl_mode_badge.setStyleSheet(
                f"color: {tok.text_secondary}; background: {tok.surface_elevated}; "
                f"border: 1px solid {tok.border}; border-radius: 4px; padding: 1px 6px;"
            )
            self.btn_unlock_protected.setVisible(False)
            self.btn_undo.setVisible(False)
            self.btn_redo.setVisible(False)
        elif pol.mode == "schema_protected":
            self.lbl_mode_badge.setText(tr("Protected"))
            self.lbl_mode_badge.setStyleSheet(
                f"color: {tok.warning}; background: {tok.warning_tint}; "
                f"border: 1px solid {tok.warning}; border-radius: 4px; padding: 1px 6px;"
            )
            self.btn_unlock_protected.setVisible(True)
            self.btn_unlock_protected.setText(
                tr("Lock Fit Values") if pol.unlock_protected else tr("Unlock Fit Values")
            )
            self.btn_undo.setVisible(True)
            self.btn_redo.setVisible(True)
        else:
            self.lbl_mode_badge.setText(tr("Editable"))
            self.lbl_mode_badge.setStyleSheet(
                f"color: {tok.success}; background: {tok.success_tint}; "
                f"border: 1px solid {tok.success}; border-radius: 4px; padding: 1px 6px;"
            )
            self.btn_unlock_protected.setVisible(False)
            self.btn_undo.setVisible(True)
            self.btn_redo.setVisible(True)

    def _on_unlock_toggled(self, checked: bool) -> None:
        if self.model is not None:
            self.model.set_unlock_protected(checked)
            self._update_policy_ui()

    def _sync_modified_indicator_delegate(self) -> None:
        self.table_view.set_show_modified_indicators(
            bool(self.model is not None and self.model._modified_cells)
        )

    def _sync_undo_buttons(self) -> None:
        if self.model is None:
            self.btn_undo.setEnabled(False)
            self.btn_redo.setEnabled(False)
            self._sync_modified_indicator_delegate()
            return
        self.btn_undo.setEnabled(self.model.undo_stack.can_undo)
        self.btn_redo.setEnabled(self.model.undo_stack.can_redo)
        self._sync_modified_indicator_delegate()

    def _sync_view_state_ui(self) -> None:
        if self.model is None:
            self.lbl_shape_status.setText("")
            self.btn_reset_view.setVisible(False)
            return
        shown = self.model.rowCount()
        total = self.model.source_row_count()
        cols = self.model.columnCount()
        if self.model.is_filtered:
            self.lbl_shape_status.setText(
                tr(
                    "{shown:,} / {total:,} rows × {cols:,} cols",
                    shown=shown,
                    total=total,
                    cols=cols,
                )
            )
        else:
            self.lbl_shape_status.setText(
                tr("{rows:,} × {cols:,}", rows=total, cols=cols)
            )
        self.btn_reset_view.setVisible(
            self.model.is_filtered or self.model.is_sorted
        )

    def _on_model_schema_modified(self, info: dict) -> None:
        self._filter_completer_model.setStringList(info.get("columns", []))
        self._last_measured_columns = tuple(info.get("columns", []))
        if self.table_view.frozen_column_count > 0:
            self.table_view._apply_frozen_columns()
        self.schema_modified.emit(info)

    def _on_validation_error(self, message: str) -> None:
        self.status_message.emit(message)
        try:
            from spectroview.view.components.common.v_notification import (
                show_notification,
            )

            show_notification(message=message, notification_type="warning", parent=self)
        except Exception:
            pass

    def _on_precision_changed(self) -> None:
        if self.model is None:
            return
        mode = combo_data_or_text(self.cbb_precision)
        if mode == "auto":
            self.model.set_display_format(decimals=None, scientific=False)
        elif mode.startswith("sci"):
            self.model.set_display_format(decimals=int(mode[3:]), scientific=True)
        else:
            self.model.set_display_format(decimals=int(mode), scientific=False)

    def _on_freeze_toggled(self, checked: bool) -> None:
        if not checked:
            self.table_view.set_frozen_column_count(0)
            return
        count = self._initial_frozen_columns
        if count <= 0 and self.model is not None:
            cols = self.model._col_names
            if len(cols) >= 2 and cols[0] == "X" and cols[1] == "Y":
                count = 2
            elif cols:
                count = 1
        self.table_view.set_frozen_column_count(count)

    # ── Search, Filter, Sort & Go-To ──────────────────────────────────────

    def _open_search_bar(self) -> None:
        self.toolbar_widget.setVisible(True)
        self.btn_toggle_toolbar.blockSignals(True)
        self.btn_toggle_toolbar.setChecked(True)
        self.btn_toggle_toolbar.blockSignals(False)
        self.btn_find.setChecked(True)
        self.ed_search.setFocus()
        self.ed_search.selectAll()

    def _toggle_search_bar(self, checked: bool) -> None:
        self.search_bar.setVisible(checked)
        if checked:
            self.ed_search.setFocus()
            self.ed_search.selectAll()
        elif self.model is not None:
            self.model.clear_search()
            self.lbl_search_count.clear()

    def _toggle_filter_bar(self, checked: bool) -> None:
        self.filter_bar.setVisible(checked)
        if checked:
            self.ed_filter.setFocus()

    def _schedule_search(self) -> None:
        self._search_timer.start()

    def _run_search_now(self) -> None:
        if self.model is None:
            return
        q = self.ed_search.text()
        if not q:
            self.model.clear_search()
            self.lbl_search_count.clear()
            return
        matches = self.model.search(
            q,
            case_sensitive=self.cb_search_case.isChecked(),
            use_regex=self.cb_search_regex.isChecked(),
        )
        if matches:
            self.lbl_search_count.setText(f"1 / {len(matches):,}")
            idx = self.model.active_match_model_index()
            if idx.isValid():
                self.table_view.setCurrentIndex(idx)
                self.table_view.scrollTo(idx)
        else:
            self.lbl_search_count.setText(tr("0 matches"))

    def _step_search(self, delta: int) -> None:
        if self.model is None or self.model.search_match_count == 0:
            self._run_search_now()
            return
        idx = self.model.step_search_match(delta)
        pos = self.model.active_match_index + 1
        total = self.model.search_match_count
        self.lbl_search_count.setText(f"{pos:,} / {total:,}")
        if idx.isValid():
            self.table_view.setCurrentIndex(idx)
            self.table_view.scrollTo(idx)

    def _on_apply_filter_bar(self) -> None:
        if self.model is None:
            return
        expr = self.ed_filter.text().strip()
        if not expr:
            self.model.clear_filters()
            return
        self.model.set_filter_expressions([expr])

    def _on_clear_filters(self) -> None:
        if self.model is None:
            return
        self.ed_filter.clear()
        self.model.clear_filters()

    def _on_reset_view(self) -> None:
        if self.model is None:
            return
        self.ed_filter.clear()
        self.model.reset_view()

    def _open_multi_sort_dialog(self) -> None:
        if self.model is None or self.model.columnCount() == 0:
            return
        dlg = _MultiSortDialog(
            self.model._col_names, self.model.sort_specs, self
        )
        if dlg.exec() == QDialog.Accepted:
            self.model.set_sort_specs(dlg.get_specs())

    def _open_goto_dialog(self) -> None:
        if self.model is None or self.model.rowCount() == 0:
            return
        text, ok = QInputDialog.getText(
            self,
            tr("Go to Row / Column"),
            tr("Enter 1-based row number, column name, or wavenumber (e.g., 520):"),
        )
        if not ok or not text.strip():
            return
        self.goto_target(text.strip())

    def goto_target(self, target: str) -> bool:
        """Jump to a 1-based row number, exact column name, or nearest numeric column."""
        if self.model is None or self.model.columnCount() == 0:
            return False
        t = target.strip()
        cur = self.table_view.currentIndex()
        cur_r = cur.row() if cur.isValid() else 0
        cur_c = cur.column() if cur.isValid() else 0

        # 1. Exact column name match
        if t in self.model._col_names:
            c_idx = self.model._col_names.index(t)
            self.table_view._move_current_to(cur_r, c_idx, False)
            return True

        # 2. Integer row number vs numeric wavenumber column
        try:
            num = float(t)
        except ValueError:
            # Case-insensitive substring column match
            low = t.lower()
            for i, cname in enumerate(self.model._col_names):
                if low in cname.lower():
                    self.table_view._move_current_to(cur_r, i, False)
                    return True
            return False

        if num.is_integer() and 1 <= int(num) <= self.model.rowCount():
            self.table_view._move_current_to(int(num) - 1, cur_c, False)
            return True

        # Nearest numeric header (ideal for hyperspectral wavenumber columns)
        best_col = -1
        best_dist = math.inf
        for i, cname in enumerate(self.model._col_names):
            try:
                cv = float(cname)
            except ValueError:
                continue
            d = abs(cv - num)
            if d < best_dist:
                best_dist = d
                best_col = i
        if best_col >= 0:
            self.table_view._move_current_to(cur_r, best_col, False)
            return True
        return False

    # ── Selection Statistics Bar (Debounced, Vectorized) ──────────────────

    def _schedule_stats_update(self) -> None:
        if self._show_status_bar:
            self._stats_timer.start()

    def _update_selection_stats(self) -> None:
        if not self._show_status_bar or self.model is None:
            return
        ranges = self._selection_ranges()
        if not ranges:
            self.lbl_stats.setText("")
            return
        stats = self.model.compute_selection_stats(ranges)
        total = stats["total_cells"]
        if total == 0:
            self.lbl_stats.setText("")
            return
        parts = [tr("Selected: {count:,}", count=total)]
        if stats["numeric_count"] > 0:
            parts.append(tr("Mean: {val}", val=_fmt_stat(stats["mean"])))
            if stats["std"] is not None:
                parts.append(tr("SD: {val}", val=_fmt_stat(stats["std"])))
            parts.append(tr("Min: {val}", val=_fmt_stat(stats["min"])))
            parts.append(tr("Max: {val}", val=_fmt_stat(stats["max"])))
        if stats["nan_count"] > 0:
            parts.append(tr("NaN: {count:,}", count=stats["nan_count"]))
        self.lbl_stats.setText("  |  ".join(parts))

    # ── Context Menus & Header Double-Click ───────────────────────────────

    def _on_header_double_clicked(self, col_idx: int) -> None:
        if self.model is not None and self.model.can_delete_or_rename_column(col_idx):
            self._prompt_rename_column(col_idx)

    def _prompt_rename_column(self, col_idx: int) -> None:
        if self.model is None or col_idx < 0 or col_idx >= self.model.columnCount():
            return
        old_name = self.model._col_names[col_idx]
        new_name, ok = QInputDialog.getText(
            self,
            tr("Rename Column"),
            tr("New column name:"),
            text=old_name,
        )
        if ok and new_name.strip() and new_name.strip() != old_name:
            success, err = self.model.rename_column(col_idx, new_name.strip())
            if not success and err:
                self._on_validation_error(err)

    def _prompt_insert_column(self, col_idx: int, *, right: bool) -> None:
        if self.model is None:
            return
        dlg = _InsertColumnDialog(self)
        if dlg.exec() == QDialog.Accepted:
            cname, dtype, default_val = dlg.get_values()
            if not cname:
                return
            ok, err = self.model.insert_column(
                col_idx,
                cname,
                dtype=dtype,
                default_value=default_val,
                right=right,
            )
            if not ok and err:
                self._on_validation_error(err)

    def _show_header_context_menu(self, pos: QPoint) -> None:
        if self.model is None or self.model.columnCount() == 0:
            return
        hh = self.table_view.horizontalHeader()
        col_idx = hh.logicalIndexAt(pos)
        if col_idx < 0:
            return
        menu = QMenu(self)
        pol = self.model.policy

        menu.addAction(
            tr("Sort Ascending"),
            lambda: self.model.add_or_toggle_sort(col_idx, True),
        )
        menu.addAction(
            tr("Sort Descending"),
            lambda: self.model.add_or_toggle_sort(col_idx, False),
        )
        menu.addAction(tr("Multi-Column Sort..."), self._open_multi_sort_dialog)
        if self.model.is_sorted:
            menu.addAction(tr("Reset Original Order"), self.model.reset_sort)
        menu.addSeparator()
        menu.addAction(
            tr("Auto-fit Column"), lambda: self._auto_fit_single_column(col_idx)
        )
        menu.addAction(
            tr("Hide Rows with NaN in Column"),
            lambda: self.model.add_value_filter(col_idx, "notna"),
        )
        if self.model.is_filtered:
            menu.addAction(tr("Clear All Filters"), self._on_clear_filters)

        if pol.allow_col_ops or pol.allow_rename_columns:
            menu.addSeparator()
            if pol.allow_rename_columns and self.model.can_delete_or_rename_column(col_idx):
                menu.addAction(
                    tr("Rename Column..."),
                    lambda: self._prompt_rename_column(col_idx),
                )
            if pol.allow_col_ops:
                menu.addAction(
                    tr("Insert Column Left..."),
                    lambda: self._prompt_insert_column(col_idx, right=False),
                )
                menu.addAction(
                    tr("Insert Column Right..."),
                    lambda: self._prompt_insert_column(col_idx, right=True),
                )
                menu.addAction(
                    tr("Duplicate Column"),
                    lambda: self.model.duplicate_columns([col_idx]),
                )
                if self.model.can_delete_or_rename_column(col_idx):
                    menu.addAction(
                        tr("Delete Column"),
                        lambda: self.model.delete_columns([col_idx]),
                    )

        menu.exec(hh.mapToGlobal(pos))

    def _show_context_menu(self, pos: QPoint) -> None:
        if self.model is None or self.model.columnCount() == 0:
            return
        idx = self.table_view.indexAt(pos)
        menu = QMenu(self)
        pol = self.model.policy

        # Clipboard
        act_copy = menu.addAction(Icons.copy(), tr("Copy (Ctrl+C)"))
        act_copy.triggered.connect(lambda: self._copy_data(include_headers=False))
        act_copy_hdr = menu.addAction(tr("Copy with Headers (Ctrl+Shift+C)"))
        act_copy_hdr.triggered.connect(lambda: self._copy_data(include_headers=True))
        if pol.allow_cell_edit:
            act_paste = menu.addAction(Icons.paste(), tr("Paste (Ctrl+V)"))
            act_paste.triggered.connect(self._paste_data)
            menu.addAction(tr("Clear Values (Del)"), self._clear_selection)
            menu.addAction(tr("Fill Selected Cells..."), self._fill_selection_dialog)
            menu.addAction(
                tr("Transform Selected Cells..."), self._transform_selection_dialog
            )

        # Navigation & View
        menu.addSeparator()
        menu.addAction(Icons.search(), tr("Find... (Ctrl+F)"), self._open_search_bar)
        menu.addAction(tr("Go to Row / Column... (Ctrl+G)"), self._open_goto_dialog)

        if idx.isValid():
            col_idx = idx.column()
            src_row = self.model.source_row(idx.row())
            raw_val = self.model._get_col_array(col_idx)[src_row]
            menu.addSeparator()
            menu.addAction(
                tr("Sort Ascending"),
                lambda: self.model.add_or_toggle_sort(col_idx, True),
            )
            menu.addAction(
                tr("Sort Descending"),
                lambda: self.model.add_or_toggle_sort(col_idx, False),
            )
            menu.addAction(tr("Multi-Column Sort..."), self._open_multi_sort_dialog)
            if self.model.is_sorted:
                menu.addAction(tr("Reset Original Order"), self.model.reset_sort)
            menu.addAction(
                tr("Filter by Selected Value"),
                lambda: self.model.add_value_filter(col_idx, "eq", raw_val),
            )
            menu.addAction(
                tr("Exclude Selected Value"),
                lambda: self.model.add_value_filter(col_idx, "ne", raw_val),
            )
            menu.addAction(
                tr("Hide Rows with NaN in Column"),
                lambda: self.model.add_value_filter(col_idx, "notna"),
            )
            if self.model.is_filtered:
                menu.addAction(tr("Clear All Filters"), self._on_clear_filters)

        # Row & Column Structural Ops
        vis_rows, sel_cols = self._selected_visual_rows_and_cols()
        if pol.allow_row_ops or pol.allow_col_ops:
            menu.addSeparator()
            if pol.allow_row_ops and idx.isValid():
                cur_vr = idx.row()
                menu.addAction(
                    tr("Insert Row Above"),
                    lambda: self.model.insert_rows(cur_vr, 1, above=True),
                )
                menu.addAction(
                    tr("Insert Row Below"),
                    lambda: self.model.insert_rows(cur_vr, 1, above=False),
                )
                menu.addAction(
                    tr("Duplicate Selected Rows"),
                    lambda: self.model.duplicate_rows(vis_rows),
                )
                menu.addAction(
                    tr("Delete Selected Rows"),
                    lambda: self.model.delete_rows(vis_rows),
                )
            if pol.allow_col_ops and idx.isValid():
                col_idx = idx.column()
                menu.addAction(
                    tr("Insert Column Left..."),
                    lambda: self._prompt_insert_column(col_idx, right=False),
                )
                menu.addAction(
                    tr("Insert Column Right..."),
                    lambda: self._prompt_insert_column(col_idx, right=True),
                )
                menu.addAction(
                    tr("Duplicate Column"),
                    lambda: self.model.duplicate_columns([col_idx]),
                )
                if pol.allow_rename_columns and self.model.can_delete_or_rename_column(col_idx):
                    menu.addAction(
                        tr("Rename Column..."),
                        lambda: self._prompt_rename_column(col_idx),
                    )
                deletable = [
                    c for c in sel_cols if self.model.can_delete_or_rename_column(c)
                ]
                if deletable:
                    menu.addAction(
                        tr("Delete Selected Columns"),
                        lambda: self.model.delete_columns(deletable),
                    )

        # Scientific Cross-Workspace Hooks
        if self._allow_locate_rows or self._allow_plot_columns or self._allow_save_subset:
            menu.addSeparator()
            if self._allow_locate_rows and vis_rows:
                src_rows = sorted(
                    {self.model.source_row(vr) for vr in vis_rows if 0 <= vr < self.model.rowCount()}
                )
                if src_rows:
                    menu.addAction(
                        tr("Select Spectrum in Viewer"),
                        lambda: self.locate_rows_requested.emit(src_rows),
                    )
            if self._allow_plot_columns and sel_cols:
                col_names = [
                    self.model._col_names[c]
                    for c in sel_cols
                    if 0 <= c < self.model.columnCount()
                ]
                if col_names:
                    menu.addAction(
                        tr("Plot Selected Columns in Graphs"),
                        lambda: self.plot_columns_requested.emit(col_names),
                    )
            if self._allow_save_subset and self.model.rowCount() > 0:
                menu.addAction(
                    tr("Save View as New DataFrame..."),
                    lambda: self.save_subset_requested.emit(
                        self.model.get_visible_dataframe()
                    ),
                )

        menu.exec(self.table_view.viewport().mapToGlobal(pos))

    # ── Theme Synchronization ─────────────────────────────────────────────

    def apply_theme(self, _theme: str) -> None:
        """Update toolbar icons and translucent column fills for the active theme."""
        tok = current_tokens()
        c = tok.text_primary
        self.btn_unlock_protected.setIcon(Icons.edit(color=c))
        self.btn_undo.setIcon(Icons.undo(color=c))
        self.btn_redo.setIcon(Icons.redo(color=c))
        self.btn_find.setIcon(Icons.search(color=c))
        self.btn_filter.setIcon(Icons.filter(color=c))
        self.btn_reset_view.setIcon(Icons.refresh(color=c))
        self.btn_search_close.setIcon(Icons.close(color=c))
        self.btn_toggle_toolbar.setIcon(Icons.search(color=c))
        self.lbl_stats.setStyleSheet(f"color: {tok.text_secondary}; font-size: 11px;")
        self.lbl_shape_status.setStyleSheet(
            f"color: {tok.text_muted}; font-size: 11px;"
        )
        self._update_policy_ui()
        self.table_view.refresh_indicator_theme()
        if self.model is not None:
            self.model.refresh_theme_colors()

    def keyPressEvent(self, event) -> None:
        """Fallback handler when VDataframeTable itself (not table_view) has focus."""
        if event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_C:
            self._copy_data(include_headers=bool(event.modifiers() & Qt.ShiftModifier))
        else:
            super().keyPressEvent(event)


# ─────────────────────────────────────────────────────────────────────────────
# Reusable Non-Modal Dialog Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class VDataframeDialog(QDialog):
    """Non-modal top-level window hosting a ``VDataframeTable`` with full toolbar."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str = "",
        policy: TableEditPolicy | None = None,
        frozen_columns: int = 0,
        allow_locate_rows: bool = False,
        allow_plot_columns: bool = False,
        allow_save_subset: bool = False,
        fill_colors: bool = False,
    ):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowTitleHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.setModal(False)
        if title:
            self.setWindowTitle(title)
        self.resize(960, 620)
        self._fill_colors = fill_colors

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.df_table = VDataframeTable(
            layout=layout,
            parent=self,
            policy=policy,
            show_toolbar=True,
            show_status_bar=True,
            frozen_columns=frozen_columns,
            allow_locate_rows=allow_locate_rows,
            allow_plot_columns=allow_plot_columns,
            allow_save_subset=allow_save_subset,
        )

    def set_dataframe(
        self,
        df: pd.DataFrame | None,
        *,
        fill_colors: bool | None = None,
        policy: TableEditPolicy | None = None,
        preserve_view_state: bool = False,
    ) -> None:
        self.df_table.set_dataframe(
            df,
            fill_colors=self._fill_colors if fill_colors is None else fill_colors,
            policy=policy,
            preserve_view_state=preserve_view_state,
        )

    def apply_theme(self, theme: str) -> None:
        self.df_table.apply_theme(theme)
