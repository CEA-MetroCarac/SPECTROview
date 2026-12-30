"""CLS reference-spectrum manager and fitting-options panel for VMVA."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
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
    tr,
)
from spectroview.model.analysis.m_cls import CLSConfig
from spectroview.view.theme import Icons, current_tokens


class VCLSControls(QWidget):
    """Compact left-panel controls for Classical Least Squares (CLS / E-CLS) fitting."""

    # Reference actions
    add_workspace_refs_requested = Signal()
    add_spectra_tab_refs_requested = Signal()
    add_roi_average_ref_requested = Signal()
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

    def __init__(self, parent=None):
        super().__init__(parent)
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
        refs_layout.setContentsMargins(6, 6, 6, 6)
        refs_layout.setSpacing(4)

        # Toolbar row 1: workspace & cross-workspace sources
        src_row1 = QHBoxLayout()
        src_row1.setSpacing(3)
        self.btn_add_ws = QPushButton()
        bind_text(self.btn_add_ws, "+ Workspace")
        bind_tooltip(
            self.btn_add_ws,
            "Add currently selected active spectra from this workspace as CLS references.",
        )
        self.btn_add_ws.clicked.connect(self.add_workspace_refs_requested.emit)
        src_row1.addWidget(self.btn_add_ws, stretch=1)

        self.btn_add_spectra_tab = QPushButton()
        bind_text(self.btn_add_spectra_tab, "+ Spectra Tab")
        bind_tooltip(
            self.btn_add_spectra_tab,
            "Import pure-component reference spectra directly from the Spectra workspace.",
        )
        self.btn_add_spectra_tab.clicked.connect(
            self.add_spectra_tab_refs_requested.emit
        )
        self.btn_add_spectra_tab.setVisible(False)
        src_row1.addWidget(self.btn_add_spectra_tab, stretch=1)
        refs_layout.addLayout(src_row1)

        # Toolbar row 2: ROI average, external files, clear
        src_row2 = QHBoxLayout()
        src_row2.setSpacing(3)
        self.btn_add_roi = QPushButton()
        bind_text(self.btn_add_roi, "+ ROI Avg")
        bind_tooltip(
            self.btn_add_roi,
            "Average the currently selected spectra into a single CLS reference loading.",
        )
        self.btn_add_roi.clicked.connect(self.add_roi_average_ref_requested.emit)
        src_row2.addWidget(self.btn_add_roi, stretch=1)

        self.btn_load_files = QToolButton()
        self.btn_load_files.setIcon(Icons.open())
        self.btn_load_files.setIconSize(QSize(16, 16))
        self.btn_load_files.setFixedSize(26, 24)
        bind_tooltip(
            self.btn_load_files,
            "Load external reference spectrum files (.txt, .csv, .spc, .wdf, .l6s, .ngs, .dat).",
        )
        self.btn_load_files.clicked.connect(self.load_ref_files_requested.emit)
        src_row2.addWidget(self.btn_load_files)

        self.btn_clear_refs = QToolButton()
        self.btn_clear_refs.setIcon(Icons.trash())
        self.btn_clear_refs.setIconSize(QSize(16, 16))
        self.btn_clear_refs.setFixedSize(26, 24)
        bind_tooltip(self.btn_clear_refs, "Clear all CLS reference spectra.")
        self.btn_clear_refs.clicked.connect(self.clear_refs_requested.emit)
        src_row2.addWidget(self.btn_clear_refs)
        refs_layout.addLayout(src_row2)

        # Reference table: [✓] | Color | Name | [×]
        self.tbl_refs = QTableWidget(0, 4, self.grp_refs)
        self.tbl_refs.setHorizontalHeaderLabels(["", "", tr("Name"), ""])
        self.tbl_refs.verticalHeader().setVisible(False)
        self.tbl_refs.verticalHeader().setDefaultSectionSize(24)
        self.tbl_refs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_refs.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_refs.setMinimumHeight(96)
        self.tbl_refs.setMaximumHeight(160)
        hdr = self.tbl_refs.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.Fixed)
        self.tbl_refs.setColumnWidth(0, 26)
        self.tbl_refs.setColumnWidth(1, 28)
        self.tbl_refs.setColumnWidth(3, 24)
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
        opt_layout.setContentsMargins(6, 6, 6, 6)
        opt_layout.setSpacing(4)

        # Range row
        range_hdr = QHBoxLayout()
        self.cb_full_overlap = QCheckBox()
        bind_text(self.cb_full_overlap, "Full overlap")
        self.cb_full_overlap.setChecked(True)
        bind_tooltip(
            self.cb_full_overlap,
            "Fit across the full overlapping spectral range shared by target data and all references.",
        )
        self.cb_full_overlap.toggled.connect(self._on_full_overlap_toggled)
        range_hdr.addWidget(self.cb_full_overlap, stretch=1)

        self.btn_use_zoom = QPushButton()
        bind_text(self.btn_use_zoom, "Use Zoom")
        bind_tooltip(
            self.btn_use_zoom,
            "Copy the current X-axis limits from the Spectra Viewer into the CLS fitting range.",
        )
        self.btn_use_zoom.clicked.connect(self.use_viewer_zoom_requested.emit)
        range_hdr.addWidget(self.btn_use_zoom)
        opt_layout.addLayout(range_hdr)

        range_row = QHBoxLayout()
        self.spin_xmin = QDoubleSpinBox()
        self.spin_xmin.setRange(-1e9, 1e9)
        self.spin_xmin.setDecimals(2)
        self.spin_xmin.setValue(0.0)
        self.spin_xmin.setEnabled(False)
        self.spin_xmin.valueChanged.connect(self._emit_options_changed)
        self.spin_xmax = QDoubleSpinBox()
        self.spin_xmax.setRange(-1e9, 1e9)
        self.spin_xmax.setDecimals(2)
        self.spin_xmax.setValue(1000.0)
        self.spin_xmax.setEnabled(False)
        self.spin_xmax.valueChanged.connect(self._emit_options_changed)
        lbl_min = QLabel()
        bind_text(lbl_min, "Min:")
        lbl_max = QLabel()
        bind_text(lbl_max, "Max:")
        range_row.addWidget(lbl_min)
        range_row.addWidget(self.spin_xmin, stretch=1)
        range_row.addWidget(lbl_max)
        range_row.addWidget(self.spin_xmax, stretch=1)
        opt_layout.addLayout(range_row)

        # Reference normalization combobox
        norm_row = QHBoxLayout()
        lbl_norm = QLabel()
        bind_text(lbl_norm, "Ref. norm:")
        norm_row.addWidget(lbl_norm)
        self.cbb_ref_norm = QComboBox()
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
        act_layout.setContentsMargins(6, 6, 6, 6)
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

        root.addWidget(self.grp_actions)

    # ── Public API ────────────────────────────────────────────────────

    def set_maps_mode(self, enabled: bool) -> None:
        """Toggle Maps-specific cross-workspace reference and Map Viewer buttons."""
        self._maps_mode = bool(enabled)
        self.btn_add_spectra_tab.setVisible(self._maps_mode)
        self.btn_push_map_viewer.setVisible(self._maps_mode)

    def set_fit_range(self, x_min: float, x_max: float) -> None:
        """Populate custom fitting range spinboxes and disable full-overlap mode."""
        lo, hi = (float(x_min), float(x_max)) if x_min <= x_max else (float(x_max), float(x_min))
        self.cb_full_overlap.blockSignals(True)
        self.spin_xmin.blockSignals(True)
        self.spin_xmax.blockSignals(True)
        try:
            self.cb_full_overlap.setChecked(False)
            self.spin_xmin.setEnabled(True)
            self.spin_xmax.setEnabled(True)
            self.spin_xmin.setValue(lo)
            self.spin_xmax.setValue(hi)
        finally:
            self.cb_full_overlap.blockSignals(False)
            self.spin_xmin.blockSignals(False)
            self.spin_xmax.blockSignals(False)
        self._emit_options_changed()

    def build_config(self) -> CLSConfig:
        """Read current CLS UI controls into a ``CLSConfig`` dataclass."""
        if self.cb_full_overlap.isChecked():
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
                chk.setChecked(bool(ref.enabled))
                chk.toggled.connect(
                    lambda state, r=row: self.ref_enabled_changed.emit(r, bool(state))
                )
                chk_wrap = QWidget()
                cw_l = QHBoxLayout(chk_wrap)
                cw_l.setContentsMargins(5, 0, 0, 0)
                cw_l.addWidget(chk)
                self.tbl_refs.setCellWidget(row, 0, chk_wrap)

                # Col 1: color swatch button
                color_hex = ref.color or "#4C9BE8"
                btn_color = QPushButton("")
                btn_color.setFixedSize(18, 18)
                btn_color.setStyleSheet(
                    f"background-color: {color_hex}; border: 1px solid {tok.border}; border-radius: 3px;"
                )
                bind_tooltip(btn_color, "Change component color")
                btn_color.clicked.connect(
                    lambda _checked=False, r=row, c=color_hex: self._pick_color(r, c)
                )
                col_wrap = QWidget()
                cl_l = QHBoxLayout(col_wrap)
                cl_l.setContentsMargins(4, 0, 4, 0)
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
                dl_l.setContentsMargins(1, 0, 1, 0)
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

    def apply_theme(self, _theme: str = "") -> None:
        tok = current_tokens()
        self.btn_load_files.setIcon(Icons.open(color=tok.text_primary))
        self.btn_clear_refs.setIcon(Icons.trash(color=tok.text_primary))
        self._render_diagnostics_badge()

    # ── Internal slots ────────────────────────────────────────────────

    def _on_full_overlap_toggled(self, checked: bool) -> None:
        self.spin_xmin.setEnabled(not checked)
        self.spin_xmax.setEnabled(not checked)
        self._emit_options_changed()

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
