"""Multi-panel figure composer for the Graph Workspace: combine several
currently-open graphs into one exported figure (a grid of subplots), reusing
the export machinery already built for single/batch export.

Each panel is rendered by temporarily repointing its source VGraph onto the
composed figure's subplot Axes and calling the graph's own normal plot()
method, so a panel looks exactly like the live graph (legend, secondary
axes, annotations, inset -- everything). The source widget's real .ax/
.figure are restored and it is replotted immediately afterward, so the live
workspace is never left mutated -- the same swap-render-restore shape
export_with_theme_override() already uses for a theme override.
"""
import io
import math
import string
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from spectroview import PLOT_POLICY_DARK, PLOT_POLICY_LIGHT
from spectroview.i18n import (
    bind_text,
    bind_tooltip,
    bind_window_title,
    on_language_changed,
    tr,
    tr_plural,
)
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.graphs.v_export_dialog import (
    _ExportSettingsPanel,
    _MM_PER_INCH,
    _configure_combo,
    gw_display_name,
)
from spectroview.view.theme import Icons, current_tokens
from spectroview.viewmodel.common.export_utils import export_figure_to_file

_LABEL_STYLES = ["a, b, c, ...", "A, B, C, ...", "i, ii, iii, ...", "1, 2, 3, ..."]

_THEME_STYLE_MAP = {
    "light": PLOT_POLICY_LIGHT,
    "dark": PLOT_POLICY_DARK,
}

_PREVIEW_DEBOUNCE_MS = 180
_PREVIEW_TARGET_PX = 960.0

_MISSING = object()
_SAVED_GRAPH_ATTRS = (
    "ax",
    "figure",
    "figure_theme",
    "ax2",
    "ax3",
    "ax_x2",
    "inset_ax",
    "_subtitle_artist",
    "canvas",
    "_auto_limits",
    "legend_properties",
    "trendline_equations",
)


class _NoOpCanvas:
    """Stub canvas used during offscreen composition so live MDI canvases are never repainted."""

    def draw_idle(self):
        pass

    def draw(self):
        pass


def _normalize_theme_key(theme_key) -> str | None:
    """Normalize a theme string to 'light', 'dark', or None."""
    if not theme_key:
        return None
    norm = str(theme_key).strip().lower()
    if norm in ("dark", "soft_dark"):
        return "dark"
    if norm == "light":
        return "light"
    return None


def _compute_preview_dpi(width_mm: float, height_mm: float) -> int:
    """Compute a crisp, bounded DPI so the preview's longest edge is ~960px."""
    max_inch = max(float(width_mm), float(height_mm), 10.0) / _MM_PER_INCH
    return int(max(50, min(140, round(_PREVIEW_TARGET_PX / max_inch))))


def _render_figure_to_pixmap(fig: Figure, *, dpi: int, transparent: bool) -> QPixmap:
    """Render a matplotlib Figure to a QPixmap using offscreen Agg (no native widget allocation)."""
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=int(dpi), transparent=bool(transparent), bbox_inches="tight")
    qimage = QImage.fromData(buf.getvalue(), "PNG")
    return QPixmap.fromImage(qimage)


class _MultiPanelPreviewCanvas(QWidget):
    """Aspect-ratio-preserving preview widget with optional transparency checkerboard."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._message: str = ""
        self._transparent: bool = False
        self._dark_figure: bool = False

        self.setMinimumSize(360, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_preview(self, pixmap: QPixmap, *, transparent: bool, dark_figure: bool) -> None:
        self._pixmap = pixmap
        self._message = ""
        self._transparent = bool(transparent)
        self._dark_figure = bool(dark_figure)
        self.update()

    def set_message(self, text: str) -> None:
        self._pixmap = None
        self._message = text
        self.update()

    def _paint_checkerboard(self, painter: QPainter, rect: QRect) -> None:
        cell = 8
        if self._dark_figure:
            c1, c2 = QColor("#383C44"), QColor("#2B2F36")
        else:
            c1, c2 = QColor("#E2E4E8"), QColor("#CBD0D6")

        painter.save()
        painter.setClipRect(rect)
        y0, x0 = rect.top(), rect.left()
        y_end, x_end = rect.bottom() + 1, rect.right() + 1
        row = 0
        for y in range(y0, y_end, cell):
            col = 0
            for x in range(x0, x_end, cell):
                painter.fillRect(x, y, cell, cell, c1 if (row + col) % 2 == 0 else c2)
                col += 1
            row += 1
        painter.restore()

    def paintEvent(self, event):  # noqa: N802
        tok = current_tokens()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            outer = self.rect().adjusted(0, 0, -1, -1)
            painter.setBrush(QColor(tok.surface_sunken))
            painter.setPen(QPen(QColor(tok.border), 1))
            painter.drawRoundedRect(outer, 6, 6)

            if self._pixmap is None or self._pixmap.isNull():
                painter.setPen(QColor(tok.text_muted))
                painter.drawText(
                    self.rect().adjusted(20, 20, -20, -20),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    self._message,
                )
                return

            avail = self.rect().adjusted(12, 12, -12, -12)
            if avail.width() <= 0 or avail.height() <= 0:
                return

            scaled_size = self._pixmap.size().scaled(avail.size(), Qt.AspectRatioMode.KeepAspectRatio)
            x = avail.x() + (avail.width() - scaled_size.width()) // 2
            y = avail.y() + (avail.height() - scaled_size.height()) // 2
            target = QRect(x, y, scaled_size.width(), scaled_size.height())

            if self._transparent:
                self._paint_checkerboard(painter, target)

            painter.drawPixmap(target, self._pixmap)

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(tok.border), 1))
            painter.drawRect(target.adjusted(0, 0, -1, -1))
        finally:
            painter.end()

_ROMAN_TABLE = [
    (1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'),
    (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),
    (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'),
]


def _to_roman(n: int) -> str:
    """Minimal roman-numeral converter -- panel counts realistically never
    exceed a few dozen, so no need for a full-range implementation."""
    result = []
    for value, symbol in _ROMAN_TABLE:
        count, n = divmod(n, value)
        result.append(symbol * count)
    return ''.join(result)


def panel_label(style: str, index: int) -> str:
    """0-indexed panel label text for `style` (one of _LABEL_STYLES).
    Falls back past single letters (index >= 26) as a1/a2/... rather than
    raising -- unlikely in practice but shouldn't crash a large grid."""
    if style == "A, B, C, ...":
        return string.ascii_uppercase[index] if index < 26 else f"A{index - 25}"
    if style == "i, ii, iii, ...":
        return _to_roman(index + 1).lower()
    if style == "1, 2, 3, ...":
        return str(index + 1)
    return string.ascii_lowercase[index] if index < 26 else f"a{index - 25}"


def suggest_grid(n: int) -> tuple:
    """Suggest a roughly-square (rows, cols) grid that fits `n` panels,
    preferring slightly wider-than-tall (cols >= rows) -- the common shape
    for a multi-panel figure."""
    if n <= 0:
        return 1, 1
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    return rows, cols


def _render_graph_onto(gw, target_ax, theme_key=None):
    """Temporarily repoint `gw` at `target_ax` (and its parent figure)
    and render it without mutating the live widget's real Axes/Figure/
    canvas or triggering a redundant repair replot.

    A graph with an active broken axis is composed as a single
    simplified (unbroken) panel via _render_series_on(): a broken axis
    needs two Axes but a grid cell is only one, and reusing the live
    graph's own two-panel layout would corrupt the on-screen graph.
    """
    import matplotlib.pyplot as plt

    saved = {}
    for attr in _SAVED_GRAPH_ATTRS:
        if hasattr(gw, attr):
            val = getattr(gw, attr)
            if attr in ("legend_properties", "trendline_equations") and isinstance(val, list):
                saved[attr] = val
                setattr(gw, attr, [dict(x) if isinstance(x, dict) else x for x in val])
            else:
                saved[attr] = val
        else:
            saved[attr] = _MISSING

    norm_theme = _normalize_theme_key(theme_key)
    original_theme = saved["figure_theme"]
    effective_theme = (
        norm_theme
        or _normalize_theme_key(None if original_theme is _MISSING else original_theme)
        or "light"
    )
    has_break = bool(gw.axis_breaks.get('x') or gw.axis_breaks.get('y'))

    gw.ax = target_ax
    gw.figure = target_ax.figure
    if hasattr(gw, "ax2"):
        gw.ax2 = None
    if hasattr(gw, "ax3"):
        gw.ax3 = None
    if hasattr(gw, "ax_x2"):
        gw.ax_x2 = None
    if hasattr(gw, "inset_ax"):
        gw.inset_ax = None
    if hasattr(gw, "_subtitle_artist"):
        gw._subtitle_artist = None
    if hasattr(gw, "canvas"):
        gw.canvas = _NoOpCanvas()
    if norm_theme is not None and original_theme is not _MISSING:
        gw.figure_theme = norm_theme
    try:
        if gw.df is None:
            return
        if has_break:
            with plt.style.context(_THEME_STYLE_MAP.get(effective_theme, PLOT_POLICY_LIGHT)):
                gw._render_series_on(target_ax)
                gw._set_labels()
                gw._set_figure_style()
        else:
            gw.plot(gw.df)
    finally:
        for attr, val in saved.items():
            if val is _MISSING:
                continue
            setattr(gw, attr, val)


def compose_multipanel_figure_from_widgets(
    graph_widgets: dict,
    graph_ids: list,
    *,
    rows=None,
    cols=None,
    width_mm: float = 180.0,
    height_mm: float = 150.0,
    dpi: int = 300,
    theme_key=None,
    shared_labels: bool = True,
    show_panel_labels: bool = True,
    label_style: str = "a, b, c, ...",
) -> Figure:
    """Build one throwaway Figure arranging `graph_ids` from `graph_widgets`
    in a subplot grid using the native swap-render-restore path.

    Raises ValueError if `graph_ids` is empty or contains an unknown ID.
    """
    import matplotlib.pyplot as plt

    if not graph_ids:
        raise ValueError(tr("No graphs selected."))
    missing = [gid for gid in graph_ids if gid not in graph_widgets]
    if missing:
        raise ValueError(f"Unknown graph id(s): {missing}")

    if rows is None or cols is None:
        auto_rows, auto_cols = suggest_grid(len(graph_ids))
        rows = auto_rows if rows is None else int(rows)
        cols = auto_cols if cols is None else int(cols)
    else:
        rows, cols = int(rows), int(cols)
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive integers.")

    norm_theme = _normalize_theme_key(theme_key)
    size_inches = (float(width_mm) / _MM_PER_INCH, float(height_mm) / _MM_PER_INCH)

    # "constrained" layout auto-adjusts panel spacing to avoid
    # title/label collisions -- VGraph itself uses "compressed",
    # constrained's colorbar-aware sibling.
    if norm_theme is not None:
        with plt.style.context(_THEME_STYLE_MAP[norm_theme]):
            composed_fig = Figure(figsize=size_inches, dpi=int(dpi), layout="constrained")
            composed_fig.set_facecolor(plt.rcParams["figure.facecolor"])
    else:
        composed_fig = Figure(figsize=size_inches, dpi=int(dpi), layout="constrained")

    gs = composed_fig.add_gridspec(rows, cols)

    n = min(len(graph_ids), rows * cols)
    for idx in range(n):
        graph_id = graph_ids[idx]
        gw = graph_widgets[graph_id]
        r, c = divmod(idx, cols)
        target_ax = composed_fig.add_subplot(gs[r, c])

        _render_graph_onto(gw, target_ax, theme_key=norm_theme)

        if shared_labels:
            is_last_in_column = (idx + cols >= n)  # nothing below it in this column
            is_left_col = (c == 0)
            if not is_last_in_column:
                target_ax.set_xlabel('')
                target_ax.tick_params(axis='x', labelbottom=False)
            if not is_left_col:
                target_ax.set_ylabel('')
                target_ax.tick_params(axis='y', labelleft=False)

        if show_panel_labels:
            panel_theme = norm_theme or _normalize_theme_key(getattr(gw, "figure_theme", "light")) or "light"
            with plt.style.context(_THEME_STYLE_MAP[panel_theme]):
                label_color = plt.rcParams["text.color"]
            target_ax.text(
                -0.12, 1.05, panel_label(label_style, idx),
                transform=target_ax.transAxes, fontsize=13, fontweight='bold',
                va='bottom', ha='left', color=label_color,
            )

    return composed_fig


class VMultiPanelDialog(QDialog):
    """Dialog for composing several currently-open graphs into one
    exported multi-panel figure with a live preview pane."""

    def __init__(self, graph_widgets: dict, parent=None):
        """`graph_widgets`: {graph_id: VGraph}, e.g. derived from
        {gid: (widget, dialog, subwindow)} by the caller (same shape
        VBatchExportDialog takes)."""
        super().__init__(parent)
        self.graph_widgets = graph_widgets
        self._initializing = True

        bind_window_title(self, "Compose Multi-Panel Figure")
        self.setModal(True)
        self.resize(1120, 650)
        self.setMinimumSize(880, 520)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(_PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._on_preview_timeout)

        self._setup_ui()
        self._populate_graph_list()
        self._connect_preview_signals()
        self._initializing = False

        on_language_changed(self, self._on_language_changed)
        self._update_preview_meta()
        self._schedule_preview(delay_ms=0)

    def _setup_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # ── Left Pane: Configuration Controls ───────────────────────────
        left_pane = QWidget()
        left_pane.setMinimumWidth(480)
        layout = QVBoxLayout(left_pane)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(10)

        lbl_select = QLabel()
        bind_text(lbl_select, "Select graphs to include and order them (Up/Down):")
        layout.addWidget(lbl_select)

        list_row = QHBoxLayout()
        self.graph_list = QListWidget()
        self.graph_list.setSelectionMode(QListWidget.SingleSelection)
        list_row.addWidget(self.graph_list, stretch=1)

        reorder_col = QVBoxLayout()
        self.btn_move_up = QPushButton("↑")
        self.btn_move_up.setFixedWidth(30)
        bind_tooltip(self.btn_move_up, "Move selected graph earlier in the panel order")
        self.btn_move_up.clicked.connect(self._move_selected_up)
        self.btn_move_down = QPushButton("↓")
        self.btn_move_down.setFixedWidth(30)
        bind_tooltip(self.btn_move_down, "Move selected graph later in the panel order")
        self.btn_move_down.clicked.connect(self._move_selected_down)
        reorder_col.addWidget(self.btn_move_up)
        reorder_col.addWidget(self.btn_move_down)
        reorder_col.addStretch()
        list_row.addLayout(reorder_col)
        layout.addLayout(list_row)

        grid_row = QHBoxLayout()
        lbl_grid = QLabel()
        bind_text(lbl_grid, "Grid:")
        grid_row.addWidget(lbl_grid)
        lbl_rows = QLabel()
        bind_text(lbl_rows, "Rows")
        grid_row.addWidget(lbl_rows)
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(1, 12)
        grid_row.addWidget(self.spin_rows)
        lbl_cols = QLabel()
        bind_text(lbl_cols, "Cols")
        grid_row.addWidget(lbl_cols)
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 12)
        grid_row.addWidget(self.spin_cols)
        self.btn_auto_grid = QPushButton()
        bind_text(self.btn_auto_grid, "Auto")
        bind_tooltip(self.btn_auto_grid, "Suggest a roughly-square grid for the checked graphs")
        self.btn_auto_grid.clicked.connect(self._auto_grid)
        grid_row.addWidget(self.btn_auto_grid)
        grid_row.addStretch()
        layout.addLayout(grid_row)

        self.cb_shared_labels = QCheckBox()
        bind_text(self.cb_shared_labels, "Shared axis labels (hide tick/axis labels on interior panels)")
        self.cb_shared_labels.setChecked(True)
        layout.addWidget(self.cb_shared_labels)

        label_row = QHBoxLayout()
        self.cb_panel_labels = QCheckBox()
        bind_text(self.cb_panel_labels, "Panel labels:")
        self.cb_panel_labels.setChecked(True)
        label_row.addWidget(self.cb_panel_labels)
        self.combo_label_style = QComboBox()
        self.combo_label_style.addItems(_LABEL_STYLES)
        _configure_combo(self.combo_label_style, 110, 120)
        label_row.addWidget(self.combo_label_style)
        label_row.addStretch()
        layout.addLayout(label_row)

        self.panel = _ExportSettingsPanel("light")
        layout.addWidget(self.panel)
        self.settings = self.panel.settings

        size_row = QHBoxLayout()
        lbl_fig_size = QLabel()
        bind_text(lbl_fig_size, "Combined figure size (mm):")
        size_row.addWidget(lbl_fig_size)
        lbl_width = QLabel()
        bind_text(lbl_width, "Width")
        size_row.addWidget(lbl_width)
        self.spin_fig_width = QDoubleSpinBox()
        self.spin_fig_width.setRange(10.0, 2000.0)
        self.spin_fig_width.setValue(180.0)
        size_row.addWidget(self.spin_fig_width)
        lbl_height = QLabel()
        bind_text(lbl_height, "Height")
        size_row.addWidget(lbl_height)
        self.spin_fig_height = QDoubleSpinBox()
        self.spin_fig_height.setRange(10.0, 2000.0)
        self.spin_fig_height.setValue(150.0)
        size_row.addWidget(self.spin_fig_height)
        size_row.addStretch()
        layout.addLayout(size_row)

        layout.addStretch()

        # ── Right Pane: Live Preview Area ───────────────────────────────
        right_pane = QWidget()
        right_pane.setMinimumWidth(400)
        preview_layout = QVBoxLayout(right_pane)
        preview_layout.setContentsMargins(8, 0, 0, 0)
        preview_layout.setSpacing(6)

        tok = current_tokens()
        preview_header = QHBoxLayout()
        lbl_preview = QLabel()
        bind_text(lbl_preview, "Preview")
        lbl_preview.setStyleSheet("font-weight: 600;")
        preview_header.addWidget(lbl_preview)
        preview_header.addStretch()

        self.lbl_preview_meta = QLabel("")
        self.lbl_preview_meta.setStyleSheet(f"color: {tok.text_muted}; font-size: 11px;")
        preview_header.addWidget(self.lbl_preview_meta)

        self.btn_refresh_preview = QPushButton()
        self.btn_refresh_preview.setIcon(Icons.refresh())
        self.btn_refresh_preview.setIconSize(QSize(14, 14))
        self.btn_refresh_preview.setFixedSize(26, 26)
        bind_tooltip(self.btn_refresh_preview, "Refresh preview")
        self.btn_refresh_preview.clicked.connect(self.refresh_preview)
        preview_header.addWidget(self.btn_refresh_preview)
        preview_layout.addLayout(preview_header)

        self.preview_canvas = _MultiPanelPreviewCanvas(self)
        preview_layout.addWidget(self.preview_canvas, stretch=1)

        self.lbl_preview_warning = QLabel("")
        self.lbl_preview_warning.setWordWrap(True)
        self.lbl_preview_warning.setStyleSheet(
            f"color: {getattr(tok, 'warning', '#D99B26')}; font-size: 11px;"
        )
        self.lbl_preview_warning.hide()
        preview_layout.addWidget(self.lbl_preview_warning)

        splitter.addWidget(left_pane)
        splitter.addWidget(right_pane)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 600])
        root_layout.addWidget(splitter, stretch=1)

        # ── Footer Buttons ──────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton()
        bind_text(btn_cancel, "Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)
        self.btn_export = QPushButton()
        bind_text(self.btn_export, "Export...")
        self.btn_export.clicked.connect(self._on_export_clicked)
        btn_row.addWidget(self.btn_export)
        root_layout.addLayout(btn_row)

    def _connect_preview_signals(self):
        # Layout / content changes -> debounced re-render
        self.graph_list.itemChanged.connect(lambda _item: self._schedule_preview())
        self.spin_rows.valueChanged.connect(lambda _v: self._schedule_preview())
        self.spin_cols.valueChanged.connect(lambda _v: self._schedule_preview())
        self.cb_shared_labels.toggled.connect(lambda _checked: self._schedule_preview())
        self.cb_panel_labels.toggled.connect(self._on_panel_labels_toggled)
        self.combo_label_style.currentIndexChanged.connect(lambda _idx: self._schedule_preview())
        self.panel.combo_theme.currentIndexChanged.connect(lambda _idx: self._schedule_preview())
        self.panel.cb_transparent.toggled.connect(lambda _checked: self._schedule_preview())
        self.spin_fig_width.valueChanged.connect(lambda _v: self._schedule_preview())
        self.spin_fig_height.valueChanged.connect(lambda _v: self._schedule_preview())

        # Metadata-only changes -> instant label update, no re-render
        self.panel.combo_format.currentIndexChanged.connect(lambda _idx: self._update_preview_meta())
        self.panel.spin_dpi.valueChanged.connect(lambda _v: self._update_preview_meta())

    def _on_panel_labels_toggled(self, checked: bool):
        self.combo_label_style.setEnabled(bool(checked))
        self._schedule_preview()

    def _on_language_changed(self):
        try:
            self._update_preview_meta()
            if not self._checked_graph_ids_in_order():
                self.preview_canvas.set_message(tr("Select at least one graph to preview."))
        except (RuntimeError, AttributeError):
            pass

    def _schedule_preview(self, delay_ms: int | None = None):
        if self._initializing:
            return
        self._update_preview_meta()
        ms = _PREVIEW_DEBOUNCE_MS if delay_ms is None else int(delay_ms)
        self._preview_timer.start(ms)

    def _on_preview_timeout(self):
        try:
            self.refresh_preview()
        except (RuntimeError, AttributeError):
            pass

    def _update_preview_meta(self):
        w = self.spin_fig_width.value()
        h = self.spin_fig_height.value()
        rows = self.spin_rows.value()
        cols = self.spin_cols.value()
        dpi = self.panel.spin_dpi.value()
        fmt = self.panel.combo_format.currentText()
        self.lbl_preview_meta.setText(f"{w:.0f} × {h:.0f} mm · {rows}×{cols} · {dpi} DPI · {fmt}")

        total = len(self._checked_graph_ids_in_order())
        capacity = rows * cols
        if total > capacity:
            hidden = total - capacity
            self.lbl_preview_warning.setText(
                tr_plural(
                    "Grid fits {shown} of {total} selected graphs ({count} panel hidden).",
                    "Grid fits {shown} of {total} selected graphs ({count} panels hidden).",
                    hidden,
                    shown=capacity,
                    total=total,
                )
            )
            self.lbl_preview_warning.show()
        else:
            self.lbl_preview_warning.hide()

    def refresh_preview(self) -> None:
        """Render an offscreen Agg preview matching the current dialog settings."""
        import matplotlib.pyplot as plt

        self._preview_timer.stop()
        self._update_preview_meta()

        checked_ids = self._checked_graph_ids_in_order()
        if not checked_ids:
            self.preview_canvas.set_message(tr("Select at least one graph to preview."))
            return

        preview_dpi = _compute_preview_dpi(
            self.spin_fig_width.value(), self.spin_fig_height.value()
        )
        transparent = self.panel.cb_transparent.isChecked()
        dark_figure = self.panel.theme_key() in ("dark", "soft_dark")

        composed_fig = None
        try:
            composed_fig = self._compose_figure(dpi_override=preview_dpi)
            pixmap = _render_figure_to_pixmap(
                composed_fig, dpi=preview_dpi, transparent=transparent
            )
            self.preview_canvas.set_preview(
                pixmap, transparent=transparent, dark_figure=dark_figure
            )
        except Exception as exc:
            self.preview_canvas.set_message(tr("Preview unavailable: {error}", error=str(exc)))
        finally:
            if composed_fig is not None:
                plt.close(composed_fig)
                composed_fig.clear()

    def done(self, result):
        self._preview_timer.stop()
        super().done(result)

    def closeEvent(self, event):  # noqa: N802
        self._preview_timer.stop()
        super().closeEvent(event)

    def _populate_graph_list(self):
        self.graph_list.clear()
        for graph_id, gw in self.graph_widgets.items():
            item = QListWidgetItem(f"{graph_id} - {gw_display_name(gw)}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, graph_id)
            self.graph_list.addItem(item)
        self._auto_grid()

    def _move_selected_up(self):
        row = self.graph_list.currentRow()
        if row > 0:
            item = self.graph_list.takeItem(row)
            self.graph_list.insertItem(row - 1, item)
            self.graph_list.setCurrentRow(row - 1)
            self._schedule_preview()

    def _move_selected_down(self):
        row = self.graph_list.currentRow()
        if 0 <= row < self.graph_list.count() - 1:
            item = self.graph_list.takeItem(row)
            self.graph_list.insertItem(row + 1, item)
            self.graph_list.setCurrentRow(row + 1)
            self._schedule_preview()

    def _checked_graph_ids_in_order(self) -> list:
        ids = []
        for i in range(self.graph_list.count()):
            item = self.graph_list.item(i)
            if item.checkState() == Qt.Checked:
                ids.append(item.data(Qt.UserRole))
        return ids

    def _auto_grid(self):
        n = len(self._checked_graph_ids_in_order()) or len(self.graph_widgets)
        rows, cols = suggest_grid(n)
        self.spin_rows.setValue(rows)
        self.spin_cols.setValue(cols)

    # ------------------------------------------------------------------ #
    #  Composition
    # ------------------------------------------------------------------ #

    def _render_graph_onto(self, gw, target_ax):
        """Delegate to module-level swap-render-restore helper."""
        _render_graph_onto(gw, target_ax, theme_key=self.panel.theme_key())

    def _compose_figure(self, *, dpi_override: int | None = None) -> Figure:
        """Build one throwaway Figure with the checked graphs arranged in
        the requested grid. Raises ValueError if nothing is checked."""
        graph_ids = self._checked_graph_ids_in_order()
        return compose_multipanel_figure_from_widgets(
            self.graph_widgets,
            graph_ids,
            rows=self.spin_rows.value(),
            cols=self.spin_cols.value(),
            width_mm=self.spin_fig_width.value(),
            height_mm=self.spin_fig_height.value(),
            dpi=dpi_override if dpi_override is not None else self.panel.spin_dpi.value(),
            theme_key=self.panel.theme_key(),
            shared_labels=self.cb_shared_labels.isChecked(),
            show_panel_labels=self.cb_panel_labels.isChecked(),
            label_style=self.combo_label_style.currentText(),
        )

    def _on_export_clicked(self):
        import matplotlib.pyplot as plt

        try:
            composed_fig = self._compose_figure()
        except ValueError as e:
            show_notification(str(e), notification_type="warning")
            return

        try:
            ext, file_filter = self.panel.format_ext(), self.panel.file_filter()
            last_dir = self.settings.get_last_directory()
            filepath, _ = QFileDialog.getSaveFileName(
                self, tr("Export Composed Figure"), str(Path(last_dir) / f"multipanel.{ext}"), file_filter
            )
            if not filepath:
                return
            if not filepath.lower().endswith(f".{ext}"):
                filepath += f".{ext}"

            throwaway_canvas = FigureCanvas(composed_fig)
            success = export_figure_to_file(
                throwaway_canvas, filepath, ext,
                dpi=self.panel.spin_dpi.value(),
                transparent=self.panel.cb_transparent.isChecked(),
            )

            if success:
                self.panel.save_as_last_used()
                self.settings.set_last_directory(str(Path(filepath).parent))
                self.accept()
        finally:
            plt.close(composed_fig)
            composed_fig.clear()
