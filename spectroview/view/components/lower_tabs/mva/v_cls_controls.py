"""CLS reference-spectrum manager and fitting-options panel for VMVA."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import (
    bind_combo_items,
    bind_text,
    bind_title,
    bind_tooltip,
    combo_data_or_text,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.model.analysis.m_cls import CLSConfig
from spectroview.view.theme import Icons, current_tokens


class _RefNameEditorDelegate(QStyledItemDelegate):
    """Inline editor delegate giving reference name cells an opaque, full-rect QLineEdit."""

    def createEditor(
        self,
        parent: QWidget,
        option: QStyleOptionViewItem,
        _index: QModelIndex,
    ) -> QWidget:
        editor = QLineEdit(parent)
        editor.setObjectName("clsRefNameEditor")
        editor.setAutoFillBackground(True)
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
        pal = editor.palette()
        pal.setColor(QPalette.Base, QColor(input_bg))
        pal.setColor(QPalette.Window, QColor(input_bg))
        pal.setColor(QPalette.Text, QColor(text_primary))
        editor.setPalette(pal)
        editor.setStyleSheet(
            "QLineEdit#clsRefNameEditor {"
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
        return editor

    def updateEditorGeometry(
        self,
        editor: QWidget,
        option: QStyleOptionViewItem,
        _index: QModelIndex,
    ) -> None:
        editor.setGeometry(option.rect)


class VCLSControls(QWidget):
    """Compact left-panel controls for Classical Least Squares (CLS / E-CLS) fitting."""

    # Reference actions
    add_selected_refs_requested = Signal()
    load_ref_files_requested = Signal()
    clear_refs_requested = Signal()
    ref_enabled_changed = Signal(int, bool)
    ref_renamed = Signal(int, str)
    ref_color_changed = Signal(int, str)
    ref_removed = Signal(int)

    # Options & range actions
    options_changed = Signal()
    use_viewer_zoom_requested = Signal()

    # Post-fit actions
    push_to_map_viewer_requested = Signal()
    synthesize_requested = Signal(str)  # "sum" | "subtract"

    def __init__(self, parent=None, *, embed_actions: bool = True):
        super().__init__(parent)
        self._embed_actions = embed_actions
        self._maps_mode = False
        self._is_populating_table = False
        self._last_diag: dict = {}
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        # ── Reference Spectra (Loadings) ──────────────────────────────
        self.grp_refs = QGroupBox()
        bind_title(self.grp_refs, "Reference Spectra (Loadings)")
        refs_layout = QVBoxLayout(self.grp_refs)
        refs_layout.setContentsMargins(6, 6, 6, 4)
        refs_layout.setSpacing(3)

        # Single toolbar row: add currently plotted spectra (or average), load files, clear
        src_row = QHBoxLayout()
        src_row.setSpacing(4)
        self.btn_add_selected = QPushButton()
        bind_text(self.btn_add_selected, "+ Add selected spectra")
        bind_tooltip(
            self.btn_add_selected,
            "Add currently selected spectra plotted in the Spectra Viewer.\n"
            "If 'Average selected spectra' is active, adds the averaged spectrum as a loading.",
        )
        self.btn_add_selected.clicked.connect(self.add_selected_refs_requested.emit)
        src_row.addWidget(self.btn_add_selected, stretch=1)

        self.btn_load_files = QToolButton()
        self.btn_load_files.setIcon(Icons.open())
        self.btn_load_files.setIconSize(QSize(16, 16))
        self.btn_load_files.setFixedSize(26, 24)
        bind_tooltip(
            self.btn_load_files,
            "Load external reference spectrum files (.txt, .csv, .spc, .wdf, .l6s, .ngs, .dat).",
        )
        self.btn_load_files.clicked.connect(self.load_ref_files_requested.emit)
        src_row.addWidget(self.btn_load_files)

        self.btn_clear_refs = QToolButton()
        self.btn_clear_refs.setIcon(Icons.trash())
        self.btn_clear_refs.setIconSize(QSize(16, 16))
        self.btn_clear_refs.setFixedSize(26, 24)
        bind_tooltip(self.btn_clear_refs, "Clear all CLS reference spectra.")
        self.btn_clear_refs.clicked.connect(self.clear_refs_requested.emit)
        src_row.addWidget(self.btn_clear_refs)
        refs_layout.addLayout(src_row)

        # Reference table: [✓] | Color | Name | [×]
        self.tbl_refs = QTableWidget(0, 4, self.grp_refs)
        self.tbl_refs.setObjectName("clsRefsTable")
        self.tbl_refs.setStyleSheet(
            "QTableWidget#clsRefsTable::item { padding: 0px 2px; }"
        )
        self.tbl_refs.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tbl_refs.setHorizontalHeaderLabels(["", "", tr("Name"), ""])
        self.tbl_refs.verticalHeader().setVisible(False)
        self.tbl_refs.verticalHeader().setDefaultSectionSize(24)
        self.tbl_refs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_refs.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_refs.setMinimumHeight(72)
        self.tbl_refs.setMaximumHeight(120)
        hdr = self.tbl_refs.horizontalHeader()
        hdr.setMinimumSectionSize(24)
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.Fixed)
        self.tbl_refs.setColumnWidth(0, 28)
        self.tbl_refs.setColumnWidth(1, 28)
        self.tbl_refs.setColumnWidth(3, 28)
        self._name_editor_delegate = _RefNameEditorDelegate(self.tbl_refs)
        self.tbl_refs.setItemDelegateForColumn(2, self._name_editor_delegate)
        self.tbl_refs.itemChanged.connect(self._on_table_item_changed)
        refs_layout.addWidget(self.tbl_refs)

        # Live overlap & VIF diagnostics badge
        self.lbl_diagnostics = QLabel("")
        self.lbl_diagnostics.setWordWrap(True)
        tok = current_tokens()
        self.lbl_diagnostics.setStyleSheet(f"font-size: 11px; color: {tok.text_muted};")
        refs_layout.addWidget(self.lbl_diagnostics)
        root.addWidget(self.grp_refs)

        # ── Fitting Options ───────────────────────────────────────────
        self.grp_options = QGroupBox()
        bind_title(self.grp_options, "CLS Parameters")
        opt_layout = QVBoxLayout(self.grp_options)
        opt_layout.setContentsMargins(6, 8, 6, 6)
        opt_layout.setSpacing(4)

        # Range mode radio buttons (Full overlap vs Use Zoom)
        range_hdr = QHBoxLayout()
        range_hdr.setSpacing(8)
        self.rb_full_overlap = QRadioButton()
        bind_text(self.rb_full_overlap, "Full overlap")
        self.rb_full_overlap.setChecked(True)
        self.rb_full_overlap.setStyleSheet(
            "QRadioButton { spacing: 5px; min-height: 20px; }"
        )
        bind_tooltip(
            self.rb_full_overlap,
            "Fit across the full overlapping spectral range shared by target data and all references.",
        )

        self.rb_use_zoom = QRadioButton()
        bind_text(self.rb_use_zoom, "Use Zoom")
        self.rb_use_zoom.setStyleSheet(
            "QRadioButton { spacing: 5px; min-height: 20px; }"
        )
        bind_tooltip(
            self.rb_use_zoom,
            "Copy the current X-axis limits from the Spectra Viewer into the CLS fitting range.",
        )

        self.range_group = QButtonGroup(self)
        self.range_group.addButton(self.rb_full_overlap)
        self.range_group.addButton(self.rb_use_zoom)
        self.rb_use_zoom.toggled.connect(self._on_range_mode_toggled)
        self.rb_use_zoom.clicked.connect(self._on_use_zoom_clicked)

        range_hdr.addWidget(self.rb_full_overlap)
        range_hdr.addWidget(self.rb_use_zoom)
        range_hdr.addStretch(1)
        opt_layout.addLayout(range_hdr)

        # Conditional Min / Max bounds (visible only when Use Zoom is selected)
        self.range_bounds_widget = QWidget(self.grp_options)
        range_row = QHBoxLayout(self.range_bounds_widget)
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.setSpacing(4)
        self.spin_xmin = QDoubleSpinBox()
        self.spin_xmin.setRange(-1e9, 1e9)
        self.spin_xmin.setDecimals(2)
        self.spin_xmin.setValue(0.0)
        self.spin_xmin.setMinimumWidth(52)
        self.spin_xmin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_xmin.valueChanged.connect(self._emit_options_changed)
        self.spin_xmax = QDoubleSpinBox()
        self.spin_xmax.setRange(-1e9, 1e9)
        self.spin_xmax.setDecimals(2)
        self.spin_xmax.setValue(1000.0)
        self.spin_xmax.setMinimumWidth(52)
        self.spin_xmax.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_xmax.valueChanged.connect(self._emit_options_changed)
        lbl_min = QLabel()
        bind_text(lbl_min, "Min:")
        lbl_max = QLabel()
        bind_text(lbl_max, "Max:")
        range_row.addWidget(lbl_min)
        range_row.addWidget(self.spin_xmin, stretch=1)
        range_row.addWidget(lbl_max)
        range_row.addWidget(self.spin_xmax, stretch=1)
        self.range_bounds_widget.setVisible(False)
        opt_layout.addWidget(self.range_bounds_widget)

        # Reference normalization combobox
        norm_row = QHBoxLayout()
        lbl_norm = QLabel()
        bind_text(lbl_norm, "Ref. norm:")
        norm_row.addWidget(lbl_norm)
        self.cbb_ref_norm = QComboBox()
        self.cbb_ref_norm.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.cbb_ref_norm.setMinimumWidth(80)
        bind_combo_items(
            self.cbb_ref_norm,
            [
                ("Max = 1", "max"),
                ("L2 Norm = 1", "l2"),
                ("Area = 1", "area"),
                ("None (Raw)", "none"),
            ],
        )
        bind_tooltip(
            self.cbb_ref_norm,
            "Normalize reference spectra inside the fitting range before solving CLS.",
        )
        self.cbb_ref_norm.currentIndexChanged.connect(self._emit_options_changed)
        norm_row.addWidget(self.cbb_ref_norm, stretch=1)
        opt_layout.addLayout(norm_row)

        # Score closure & constraints
        self.cb_norm_scores = QCheckBox()
        bind_text(self.cb_norm_scores, "Normalize scores (%)")
        self.cb_norm_scores.setChecked(False)
        bind_tooltip(
            self.cb_norm_scores,
            "Display post-fit component contributions normalized to sum to 100%.\n"
            "Spectral reconstruction always retains true physical amplitudes.",
        )
        opt_layout.addWidget(self.cb_norm_scores)

        self.cb_non_negative = QCheckBox()
        bind_text(self.cb_non_negative, "Non-negative scores (NNLS)")
        self.cb_non_negative.setChecked(True)
        bind_tooltip(
            self.cb_non_negative,
            "Constrain component scores to be non-negative during fitting.",
        )
        opt_layout.addWidget(self.cb_non_negative)

        self.cb_single_loading = QCheckBox()
        bind_text(self.cb_single_loading, "Single dominant component")
        self.cb_single_loading.setChecked(False)
        bind_tooltip(
            self.cb_single_loading,
            "Assign each spectrum exclusively to the single reference yielding the lowest residual.",
        )
        opt_layout.addWidget(self.cb_single_loading)

        # Simultaneous baseline
        bl_row = QHBoxLayout()
        self.cb_add_baseline = QCheckBox()
        bind_text(self.cb_add_baseline, "Simultaneous baseline")
        self.cb_add_baseline.setChecked(True)
        bind_tooltip(
            self.cb_add_baseline,
            "Fit a per-spectrum orthonormal Legendre polynomial baseline simultaneously with CLS.",
        )
        self.cb_add_baseline.toggled.connect(self._on_baseline_toggled)
        bl_row.addWidget(self.cb_add_baseline, stretch=1)

        lbl_ord = QLabel()
        bind_text(lbl_ord, "Ord:")
        bl_row.addWidget(lbl_ord)
        self.spin_baseline_order = QSpinBox()
        self.spin_baseline_order.setRange(0, 4)
        self.spin_baseline_order.setValue(1)
        self.spin_baseline_order.setFixedWidth(48)
        bind_tooltip(self.spin_baseline_order, "Polynomial baseline degree (0–4).")
        self.spin_baseline_order.valueChanged.connect(self._emit_options_changed)
        bl_row.addWidget(self.spin_baseline_order)
        opt_layout.addLayout(bl_row)

        root.addWidget(self.grp_options)

        # ── Post-fit integration & component synthesis ────────────────
        self.grp_actions = QGroupBox()
        bind_title(self.grp_actions, "Map & Synthesis")
        act_layout = QVBoxLayout(self.grp_actions)
        act_layout.setContentsMargins(6, 8, 6, 6)
        act_layout.setSpacing(4)

        self.btn_push_map_viewer = QPushButton()
        bind_text(self.btn_push_map_viewer, "Push to Map Viewer")
        bind_tooltip(
            self.btn_push_map_viewer,
            "Add CLS score and error columns to Maps Fit Results for wafer/mask/profile mapping.",
        )
        self.btn_push_map_viewer.clicked.connect(self.push_to_map_viewer_requested.emit)
        self.btn_push_map_viewer.setVisible(False)
        act_layout.addWidget(self.btn_push_map_viewer)

        synth_row = QHBoxLayout()
        synth_row.setSpacing(3)
        self.btn_sum_selected = QPushButton()
        bind_text(self.btn_sum_selected, "+ Sum Selected")
        bind_tooltip(
            self.btn_sum_selected,
            "Create a new derived dataset from the checked CLS components multiplied by their scores.",
        )
        self.btn_sum_selected.clicked.connect(
            lambda: self.synthesize_requested.emit("sum")
        )
        synth_row.addWidget(self.btn_sum_selected, stretch=1)

        self.btn_sub_selected = QPushButton()
        bind_text(self.btn_sub_selected, "− Subtract")
        bind_tooltip(
            self.btn_sub_selected,
            "Create a new derived dataset by subtracting checked CLS components from the input spectra.",
        )
        self.btn_sub_selected.clicked.connect(
            lambda: self.synthesize_requested.emit("subtract")
        )
        synth_row.addWidget(self.btn_sub_selected, stretch=1)
        act_layout.addLayout(synth_row)

        if self._embed_actions:
            root.addWidget(self.grp_actions)

        self._apply_blue_action_button_styles()

    # ── Public API ────────────────────────────────────────────────────

    def set_maps_mode(self, enabled: bool) -> None:
        """Toggle Maps-specific Map Viewer push button."""
        self._maps_mode = bool(enabled)
        self.btn_push_map_viewer.setVisible(self._maps_mode)

    def set_fit_range(self, x_min: float, x_max: float) -> None:
        """Populate custom fitting range spinboxes and switch to Use Zoom mode."""
        lo, hi = (float(x_min), float(x_max)) if x_min <= x_max else (float(x_max), float(x_min))
        self.rb_full_overlap.blockSignals(True)
        self.rb_use_zoom.blockSignals(True)
        self.spin_xmin.blockSignals(True)
        self.spin_xmax.blockSignals(True)
        try:
            self.rb_use_zoom.setChecked(True)
            self.range_bounds_widget.setVisible(True)
            self.spin_xmin.setValue(lo)
            self.spin_xmax.setValue(hi)
        finally:
            self.rb_full_overlap.blockSignals(False)
            self.rb_use_zoom.blockSignals(False)
            self.spin_xmin.blockSignals(False)
            self.spin_xmax.blockSignals(False)
        self._emit_options_changed()

    def build_config(self) -> CLSConfig:
        """Read current CLS UI controls into a ``CLSConfig`` dataclass."""
        if self.rb_full_overlap.isChecked():
            x_min = None
            x_max = None
        else:
            x_min = float(self.spin_xmin.value())
            x_max = float(self.spin_xmax.value())
        return CLSConfig(
            x_min=x_min,
            x_max=x_max,
            ref_norm=str(combo_data_or_text(self.cbb_ref_norm) or "max"),
            normalize_scores=self.cb_norm_scores.isChecked(),
            non_negative=self.cb_non_negative.isChecked(),
            single_loading=self.cb_single_loading.isChecked(),
            add_baseline=self.cb_add_baseline.isChecked(),
            baseline_order=int(self.spin_baseline_order.value()),
        )

    def apply_config(self, cfg: CLSConfig | None) -> None:
        """Synchronize CLS control widgets from a ``CLSConfig`` without emitting signals."""
        if cfg is None:
            return
        widgets = (
            self.rb_full_overlap,
            self.rb_use_zoom,
            self.spin_xmin,
            self.spin_xmax,
            self.cbb_ref_norm,
            self.cb_norm_scores,
            self.cb_non_negative,
            self.cb_single_loading,
            self.cb_add_baseline,
            self.spin_baseline_order,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            use_custom = cfg.x_min is not None or cfg.x_max is not None
            self.rb_use_zoom.setChecked(use_custom)
            self.rb_full_overlap.setChecked(not use_custom)
            self.range_bounds_widget.setVisible(use_custom)
            if use_custom:
                if cfg.x_min is not None:
                    self.spin_xmin.setValue(float(cfg.x_min))
                if cfg.x_max is not None:
                    self.spin_xmax.setValue(float(cfg.x_max))
            set_combo_by_data_or_text(self.cbb_ref_norm, str(cfg.ref_norm or "max"))
            self.cb_norm_scores.setChecked(bool(cfg.normalize_scores))
            self.cb_non_negative.setChecked(bool(cfg.non_negative))
            self.cb_single_loading.setChecked(bool(cfg.single_loading))
            self.cb_add_baseline.setChecked(bool(cfg.add_baseline))
            self.spin_baseline_order.setEnabled(bool(cfg.add_baseline))
            self.spin_baseline_order.setValue(int(cfg.baseline_order))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def update_references(self, summary: dict) -> None:
        """Refresh the reference table and live overlap/VIF diagnostics badge."""
        self._last_diag = dict(summary or {})
        refs = self._last_diag.get("references", [])
        self._is_populating_table = True
        try:
            self.tbl_refs.setRowCount(len(refs))
            tok = current_tokens()
            for row, ref in enumerate(refs):
                # Col 0: enabled checkbox
                chk = QCheckBox()
                chk.setStyleSheet("QCheckBox { spacing: 0px; }")
                chk.setChecked(bool(ref.enabled))
                chk.toggled.connect(
                    lambda state, r=row: self.ref_enabled_changed.emit(r, bool(state))
                )
                chk_wrap = QWidget()
                cw_l = QHBoxLayout(chk_wrap)
                cw_l.setContentsMargins(0, 0, 0, 0)
                cw_l.setAlignment(Qt.AlignCenter)
                cw_l.addWidget(chk)
                self.tbl_refs.setCellWidget(row, 0, chk_wrap)

                # Col 1: color swatch button
                color_hex = ref.color or "#4C9BE8"
                btn_color = QPushButton("")
                btn_color.setFixedSize(16, 16)
                btn_color.setStyleSheet(
                    f"background-color: {color_hex}; border: 1px solid {tok.border}; border-radius: 3px;"
                )
                bind_tooltip(btn_color, "Change component color")
                btn_color.clicked.connect(
                    lambda _checked=False, r=row, c=color_hex: self._pick_color(r, c)
                )
                col_wrap = QWidget()
                cl_l = QHBoxLayout(col_wrap)
                cl_l.setContentsMargins(0, 0, 0, 0)
                cl_l.setAlignment(Qt.AlignCenter)
                cl_l.addWidget(btn_color)
                self.tbl_refs.setCellWidget(row, 1, col_wrap)

                # Col 2: editable name
                item_name = QTableWidgetItem(str(ref.name))
                item_name.setFlags(
                    Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable
                )
                if getattr(ref, "source_id", ""):
                    item_name.setToolTip(f"{ref.source_kind}: {ref.source_id}")
                self.tbl_refs.setItem(row, 2, item_name)

                # Col 3: remove button
                btn_del = QToolButton()
                btn_del.setIcon(Icons.close(color=tok.text_muted))
                btn_del.setIconSize(QSize(12, 12))
                btn_del.setFixedSize(20, 20)
                bind_tooltip(btn_del, "Remove reference")
                btn_del.clicked.connect(
                    lambda _checked=False, r=row: self.ref_removed.emit(r)
                )
                del_wrap = QWidget()
                dl_l = QHBoxLayout(del_wrap)
                dl_l.setContentsMargins(0, 0, 0, 0)
                dl_l.setAlignment(Qt.AlignCenter)
                dl_l.addWidget(btn_del)
                self.tbl_refs.setCellWidget(row, 3, del_wrap)
        finally:
            self._is_populating_table = False

        self._render_diagnostics_badge()

    def _render_diagnostics_badge(self) -> None:
        tok = current_tokens()
        d = self._last_diag
        n_en = int(d.get("n_enabled", 0))
        if n_en == 0:
            self.lbl_diagnostics.setStyleSheet(
                f"font-size: 11px; color: {tok.text_muted};"
            )
            self.lbl_diagnostics.setText(tr("Add reference spectra to begin."))
            self.lbl_diagnostics.setToolTip("")
            return

        overlap = d.get("overlap")
        max_vif = d.get("max_vif")
        warns = d.get("warnings") or []
        cond = d.get("condition_number")

        if overlap is None:
            self.lbl_diagnostics.setStyleSheet("font-size: 11px; color: #E06C75;")
            self.lbl_diagnostics.setText(warns[0] if warns else tr("No valid overlap."))
            self.lbl_diagnostics.setToolTip("\n".join(warns))
            return

        lo, hi, n_pts = overlap
        vif_str = (
            "∞"
            if (max_vif is None or not np.isfinite(max_vif))
            else f"{max_vif:.1f}"
        )
        msg = tr(
            "Overlap: {lo:.1f}–{hi:.1f} ({pts} pts) · max VIF: {vif}",
            lo=lo,
            hi=hi,
            pts=n_pts,
            vif=vif_str,
        )
        if cond is not None and (not np.isfinite(cond) or cond > 1e4):
            color = "#E06C75"
        elif warns:
            color = "#E5C07B"
        else:
            color = "#98C379"
        self.lbl_diagnostics.setStyleSheet(f"font-size: 11px; color: {color};")
        self.lbl_diagnostics.setText(msg)
        self.lbl_diagnostics.setToolTip("\n".join(warns) if warns else "")

    def retranslate(self) -> None:
        """Refresh dynamic headers and diagnostics label on live language switch."""
        self.tbl_refs.setHorizontalHeaderLabels(["", "", tr("Name"), ""])
        self._render_diagnostics_badge()

    def _apply_blue_action_button_styles(self) -> None:
        """Apply consistent blue primary action styles to Add selected spectra and Push to Map Viewer."""
        blue_qss = """
            QPushButton {
                background-color: #1565C0;
                color: #FFFFFF;
                border: 1px solid #1976D2;
                border-radius: 6px;
                padding: 2px 8px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1976D2;
                border-color: #64B5F6;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
                border-color: #1565C0;
            }
            QPushButton:disabled {
                background-color: rgba(21, 101, 192, 90);
                color: rgba(255, 255, 255, 140);
                border: 1px solid rgba(25, 118, 210, 90);
            }
            """
        for btn in (self.btn_add_selected, self.btn_push_map_viewer):
            btn.setProperty("variant", "primary")
            btn.setStyleSheet(blue_qss)

    def apply_theme(self, _theme: str = "") -> None:
        tok = current_tokens()
        self._apply_blue_action_button_styles()
        self.btn_load_files.setIcon(Icons.open(color=tok.text_primary))
        self.btn_clear_refs.setIcon(Icons.trash(color=tok.text_primary))
        self._render_diagnostics_badge()

    # ── Internal slots ────────────────────────────────────────────────

    def _on_range_mode_toggled(self, use_zoom: bool) -> None:
        self.range_bounds_widget.setVisible(bool(use_zoom))
        self._emit_options_changed()

    def _on_use_zoom_clicked(self) -> None:
        self.range_bounds_widget.setVisible(True)
        self.use_viewer_zoom_requested.emit()

    def _on_baseline_toggled(self, checked: bool) -> None:
        self.spin_baseline_order.setEnabled(checked)
        self._emit_options_changed()

    def _emit_options_changed(self) -> None:
        self.options_changed.emit()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._is_populating_table or item.column() != 2:
            return
        self.ref_renamed.emit(item.row(), item.text())

    def _pick_color(self, row: int, current_hex: str) -> None:
        color = QColorDialog.getColor(
            QColor(current_hex),
            self,
            tr("Select reference color"),
        )
        if color.isValid():
            self.ref_color_changed.emit(row, color.name())
