# spectroview/view/components/lower_tabs/v_fit_model_builder.py
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from spectroview import PEAK_MODELS
from spectroview.fit_engine.baseline import get_baseline_method_meta
from spectroview.i18n import (
    bind_combo_items,
    bind_text,
    bind_tooltip,
    bind_title,
    combo_data_or_text,
    on_language_changed,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.view.components.lower_tabs.v_peak_table import VPeakTable
from spectroview.view.theme import Icons, current_tokens


class VFitModelBuilder(QWidget):
    """View: Fit Model Builder panel."""

    # ───── View → ViewModel signals ─────
    peak_shape_changed = Signal(str)
    spectral_range_apply_requested = Signal(float, float, bool)

    baseline_settings_changed = Signal(dict)   # sent when mode/params change (persistent)
    baseline_preview_requested = Signal(dict)   # sent on slider/spin change (live preview)
    baseline_copy_requested = Signal()
    baseline_paste_requested = Signal(bool)     # apply_all
    baseline_subtract_requested = Signal(bool)  # apply_all
    baseline_delete_requested = Signal(bool)

    peaks_copy_requested = Signal()
    peaks_paste_requested = Signal(bool)    # apply_all
    peaks_delete_requested = Signal(bool)  # apply_all
    peak_profile_changed = Signal(str)
    fit_settings_requested = Signal()

    fitmodel_copy_requested = Signal()
    fitmodel_paste_requested = Signal(bool)
    fitmodel_save_requested = Signal()

    fit_requested = Signal(bool)  # apply_all

    load_fit_models_requested = Signal()
    fit_model_dropped = Signal(str)
    refresh_fit_models_requested = Signal()
    apply_loaded_fit_model_requested = Signal(bool)  # apply_all

    # PeakTable signals:
    peak_label_changed = Signal(int, str)
    peak_model_changed = Signal(int, str)
    peak_param_changed = Signal(int, str, str, object)
    peak_deleted = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._init_ui()

        # Debounce the expensive baseline-recompute-and-replot triggered by
        # dragging sld_coef — without this, every pixel of slider movement
        # re-evaluates the baseline algorithm and redraws the full plot.
        self._coef_preview_timer = QTimer(self)
        self._coef_preview_timer.setSingleShot(True)
        self._coef_preview_timer.setInterval(80)
        self._coef_preview_timer.timeout.connect(self._emit_baseline_preview)

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal, self)
        main_layout.addWidget(splitter)

        # ==================================================
        # LEFT SIDE – Fit settings (scrollable)
        # ==================================================
        left_scroll = QScrollArea()
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setMaximumWidth(450)
        left_scroll.setMinimumWidth(330)
        left_scroll.setWidgetResizable(True)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(8)

        left_layout.addWidget(self._x_correction_group())
        left_layout.addWidget(self._spectral_range_group())
        left_layout.addWidget(self._baseline_group())
        left_layout.addWidget(self._peaks_group())
        left_layout.addStretch()

        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)

        # ==================================================
        # RIGHT SIDE – Peak table + Fit controls
        # ==================================================
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(3, 0, 0, 0)
        right_layout.setSpacing(4)

        # ── Peak table in scroll area
        peak_scroll = QScrollArea()
        peak_scroll.setObjectName("peakScrollArea")
        self.peak_scroll = peak_scroll
        peak_scroll.setFrameShape(QFrame.NoFrame)
        peak_scroll.setWidgetResizable(True)
        peak_scroll.setContentsMargins(0, 0, 0, 0)

        self.peak_table = VPeakTable()
        self.peak_table.peak_label_changed.connect(self.peak_label_changed.emit)
        self.peak_table.peak_model_changed.connect(self.peak_model_changed.emit)
        self.peak_table.peak_param_changed.connect(self.peak_param_changed.emit)
        self.peak_table.peak_deleted.connect(self.peak_deleted.emit)

        peak_scroll.setWidget(self.peak_table)

        right_layout.addWidget(peak_scroll, stretch=1)

        # ── Fit control panel (fixed)
        right_layout.addWidget(self._fit_control_panel(), stretch=0)

        splitter.addWidget(right_widget)

        # Initial sizes
        splitter.setSizes([380, 660])

        self._apply_initial_icons()
        self._apply_fit_button_style()
        self._apply_blue_action_button_styles()

    # ======================================================
    # GROUPS
    # ======================================================
    def _x_correction_group(self):
        gb = QGroupBox()
        bind_title(gb, "X-axis correction")
        l = QHBoxLayout(gb)
        l.setContentsMargins(2, 2, 2, 2)

        # Reference selection
        self.cbb_xcorr = QComboBox()
        bind_combo_items(self.cbb_xcorr, [("None", "None"), ("Si-Ref", "Si-Ref")])
        set_combo_by_data_or_text(self.cbb_xcorr, "Si-Ref")

        # User correction value
        self.spin_xcorr = QDoubleSpinBox()
        self.spin_xcorr.setRange(-100000, 100000)
        self.spin_xcorr.setFixedWidth(80)
        self.spin_xcorr.setDecimals(3)
        self.spin_xcorr.setValue(0)
        bind_tooltip(self.spin_xcorr, "Type measured reference peak position")

        # Label showing corrected value
        self.lbl_xcorr_value = QLabel("(0)")

        # Buttons
        self.btn_xcorrect = QPushButton()
        bind_text(self.btn_xcorrect, "Correct")
        bind_tooltip(self.btn_xcorrect, "Apply X correction to current selected spectrum(s)")

        self.btn_undo_corr = QPushButton()
        self.btn_undo_corr.setFixedSize(30, 24)
        bind_tooltip(self.btn_undo_corr, "Undo X correction")

        # --- Layout order ---
        l.addWidget(self.cbb_xcorr)
        l.addWidget(self.spin_xcorr)
        l.addWidget(self.lbl_xcorr_value)
        l.addStretch()
        l.addWidget(self.btn_xcorrect)
        l.addWidget(self.btn_undo_corr)

        return gb

    def set_xcorrection_value(self, value: float):
        """Update label from Model state (xcorrection_value)."""
        if abs(value) < 1e-9:
            self.lbl_xcorr_value.setText("(0)")
        else:
            self.lbl_xcorr_value.setText(f"({value:+.2f})")

    def set_spectral_range(self, xmin, xmax):
        self.spin_xmin.blockSignals(True)
        self.spin_xmax.blockSignals(True)

        self.spin_xmin.setValue(xmin)
        self.spin_xmax.setValue(xmax)

        self.spin_xmin.blockSignals(False)
        self.spin_xmax.blockSignals(False)

    def _spectral_range_group(self):
        gb = QGroupBox()
        bind_title(gb, "Spectral range (X axis)")
        l = QHBoxLayout(gb)
        l.setContentsMargins(2, 2, 2, 2)

        self.spin_xmin = QDoubleSpinBox()
        self.spin_xmin.setFixedWidth(80)
        self.spin_xmax = QDoubleSpinBox()
        self.spin_xmax.setFixedWidth(80)
        self.spin_xmin.setDecimals(3)
        self.spin_xmax.setDecimals(3)

        self.spin_xmin.setRange(-1e9, 1e9)
        self.spin_xmax.setRange(-1e9, 1e9)

        self.btn_extract = QPushButton()
        bind_text(self.btn_extract, "Crop")
        bind_tooltip(
            self.btn_extract,
            "Extract selected spectra range. Hold Ctrl + click to apply cropping to all spectra.",
        )

        self.btn_extract.clicked.connect(self._on_extract_clicked)

        lbl_minmax = QLabel()
        bind_text(lbl_minmax, "Min/Max:")
        l.addWidget(lbl_minmax)
        l.addWidget(self.spin_xmin)
        l.addWidget(QLabel("/"))
        l.addWidget(self.spin_xmax)
        l.addStretch()
        l.addWidget(self.btn_extract)

        return gb

    def _on_extract_clicked(self):
        modifiers = QApplication.keyboardModifiers()
        apply_all = modifiers & Qt.ControlModifier

        self.spectral_range_apply_requested.emit(
            self.spin_xmin.value(),
            self.spin_xmax.value(),
            bool(apply_all)
        )

    _BASELINE_MODE_KEYS = []  # populated at runtime

    def _baseline_group(self):
        gb = QGroupBox()
        bind_title(gb, "Baseline")
        v = QVBoxLayout(gb)
        v.setContentsMargins(2, 4, 2, 4)
        v.setSpacing(4)

        # ── Row 0: mode combobox ────────────────────────────────────
        row0 = QHBoxLayout()

        self.cbb_baseline_mode = QComboBox()
        self._populate_baseline_mode_combobox()
        bind_tooltip(
            self.cbb_baseline_mode,
            "Baseline correction mode.\n"
            "Manual modes (Linear/Polynomial): place anchor points on the plot.\n"
            "Auto modes (arPLS, airPLS, …): no anchor points needed; "
            "adjust the smoothness slider for a real-time preview.",
        )

        lbl_mode = QLabel()
        bind_text(lbl_mode, "Mode:")
        row0.addWidget(lbl_mode)
        row0.addWidget(self.cbb_baseline_mode)
        row0.addStretch()

        # ── Row 1: manual controls ───────────────────────────────────
        # Shown for Linear and Polynomial modes. Contents vary based on mode:
        self._row1_widget = QWidget()
        row1 = QHBoxLayout(self._row1_widget)
        row1.setContentsMargins(0, 0, 0, 0)

        self.lbl_poly_order = QLabel()
        bind_text(self.lbl_poly_order, "Order:")
        self.spin_poly = QSpinBox()
        self.spin_poly.setRange(2, 20)
        self.spin_poly.setFixedWidth(44)
        bind_tooltip(self.spin_poly, "Polynomial order")

        self.chk_attached = QCheckBox()
        bind_text(self.chk_attached, "Attached")
        self.chk_attached.setChecked(True)
        bind_tooltip(
            self.chk_attached,
            "Snap baseline anchor points vertically to the spectrum profile",
        )

        self.lbl_sigma = QLabel()
        bind_text(self.lbl_sigma, "Corr. noise:")
        self.spin_noise = QSpinBox()
        self.spin_noise.setRange(0, 20)
        self.spin_noise.setValue(4)
        self.spin_noise.setFixedWidth(40)
        bind_tooltip(
            self.spin_noise,
            "Gaussian smoothing σ applied before attachment (noise correction)",
        )

        row1.addWidget(self.lbl_poly_order)
        row1.addWidget(self.spin_poly)
        row1.addStretch()
        row1.addWidget(self.chk_attached)
        row1.addWidget(self.lbl_sigma)
        row1.addWidget(self.spin_noise)

        # ── Row 2: auto controls ────────────────────────────────────
        self._row2_widget = QWidget()
        row2 = QHBoxLayout(self._row2_widget)
        row2.setContentsMargins(0, 0, 0, 0)

        # Coef slider: integer 10–100 maps to coef 1.0–10.0 (λ = 10^coef)
        self.sld_coef = QSlider(Qt.Horizontal)
        self.sld_coef.setFixedWidth(200)
        self.sld_coef.setRange(10, 100)   # ×10 for one decimal precision
        self.sld_coef.setValue(50)         # default coef = 5 → λ = 1e5
        bind_tooltip(
            self.sld_coef,
            "Smoothness parameter (λ = 10^coef).\n"
            "Move right for smoother / higher background insensitivity.",
        )

        self.lbl_coef = QLabel("λ=1e5")
        self.lbl_coef.setFixedWidth(54)

        # Secondary parameter (order / sigma depending on method)
        self.lbl_coef2 = QLabel()
        bind_text(self.lbl_coef2, "Order:")
        self.spin_coef2 = QSpinBox()
        self.spin_coef2.setRange(1, 20)
        self.spin_coef2.setValue(1)
        self.spin_coef2.setFixedWidth(44)
        self.spin_coef2.setVisible(False)
        self.lbl_coef2.setVisible(False)

        lbl_coef_title = QLabel()
        bind_text(lbl_coef_title, "Coef:")
        row2.addWidget(lbl_coef_title)
        row2.addWidget(self.sld_coef)
        row2.addWidget(self.lbl_coef)
        row2.addWidget(self.lbl_coef2)
        row2.addWidget(self.spin_coef2)
        row2.addStretch()

        # ── Row 3: shared action buttons ──────────────────────────────
        row3 = QHBoxLayout()

        self.btn_base_delete = QPushButton()
        self.btn_base_delete.setFixedSize(30, 24)
        bind_tooltip(
            self.btn_base_delete,
            "Undo baseline subtraction (reinitialise + re-crop spectrum).\n"
            "Hold Ctrl to apply to all spectra.",
        )
        self.btn_base_delete.clicked.connect(
            lambda: self._emit_with_ctrl(self.baseline_delete_requested)
        )

        self.btn_base_copy = QPushButton()
        self.btn_base_copy.setFixedSize(30, 24)
        bind_tooltip(self.btn_base_copy, "Copy baseline")
        self.btn_base_copy.clicked.connect(self._on_base_copy_clicked)

        self.btn_base_paste = QPushButton()
        self.btn_base_paste.setFixedSize(30, 24)
        bind_tooltip(self.btn_base_paste, "Paste baseline. Hold Ctrl to paste to all spectra.")
        self.btn_base_paste.clicked.connect(self._on_base_paste_clicked)

        self.btn_base_subtract = QPushButton()
        bind_text(self.btn_base_subtract, "Subtract")
        self.btn_base_subtract.setMinimumSize(80, 24)
        bind_tooltip(
            self.btn_base_subtract,
            "Subtract baseline. Hold Ctrl to subtract from all spectra.",
        )
        self.btn_base_subtract.clicked.connect(
            lambda: self._emit_with_ctrl(self.baseline_subtract_requested)
        )

        for b in (self.btn_base_delete, self.btn_base_copy, self.btn_base_paste):
            row3.addWidget(b)
        row3.addStretch()
        row3.addWidget(self.btn_base_subtract)

        # ── Assemble ─────────────────────────────────────────────────
        v.addLayout(row0)
        v.addWidget(self._row1_widget)
        v.addWidget(self._row2_widget)
        v.addLayout(row3)

        # ── Connect signals ───────────────────────────────────────────
        self.cbb_baseline_mode.currentIndexChanged.connect(self._on_baseline_mode_changed)
        self.spin_poly.valueChanged.connect(self._emit_baseline_preview)
        self.chk_attached.toggled.connect(self._emit_baseline_preview)
        self.spin_noise.valueChanged.connect(self._emit_baseline_preview)
        self.sld_coef.valueChanged.connect(self._on_coef_slider_changed)
        self.spin_coef2.valueChanged.connect(self._on_coef2_changed)

        # Initialise UI state for the default mode ("Linear" = index 1)
        self._on_baseline_mode_changed(self.cbb_baseline_mode.currentIndex())

        return gb

    # ── Mode combobox helpers ─────────────────────────────────────────

    def _populate_baseline_mode_combobox(self):
        """Build the mode combobox with manual and the supported auto methods."""
        cbb = self.cbb_baseline_mode
        cbb.clear()
        VFitModelBuilder._BASELINE_MODE_KEYS = []

        # ── Manual methods
        manual_modes = (
            ("Linear", tr("Linear")),
            ("Polynomial", tr("Polynomial")),
        )
        for key, label in manual_modes:
            cbb.addItem(label, key)
            VFitModelBuilder._BASELINE_MODE_KEYS.append(key)

        # separator
        cbb.insertSeparator(len(VFitModelBuilder._BASELINE_MODE_KEYS))
        VFitModelBuilder._BASELINE_MODE_KEYS.append("__sep__")

        # ── Auto methods: only these methods
        _AUTO_WHITELIST = {
            "airpls": "airPLS",
            "arpls": "arPLS",
            "asls": "asLS",
            "modpoly": "ModPoly",
        }

        for key, label in _AUTO_WHITELIST.items():
            cbb.addItem(label, key)
            VFitModelBuilder._BASELINE_MODE_KEYS.append(key)

        # Set default to "Linear"
        cbb.setCurrentIndex(0)
        on_language_changed(self, self._retranslate_baseline_modes)

    def _retranslate_baseline_modes(self):
        """Retranslate manual baseline mode entries while preserving indices."""
        cbb = self.cbb_baseline_mode
        was_blocked = cbb.blockSignals(True)
        try:
            if cbb.count() >= 2:
                cbb.setItemText(0, tr("Linear"))
                cbb.setItemText(1, tr("Polynomial"))
        finally:
            cbb.blockSignals(was_blocked)

    def _current_mode_key(self):
        """Return the baseline mode key for the current combobox selection."""
        idx = self.cbb_baseline_mode.currentIndex()
        keys = VFitModelBuilder._BASELINE_MODE_KEYS
        if 0 <= idx < len(keys):
            return keys[idx]
        return None

    def _apply_mode_visibility(self, mode):
        """Update which widgets are visible for the given mode key.

        Pure side-effect on widget visibility – no signals emitted.
        Safe to call from both _on_baseline_mode_changed and update_baseline_ui.
        """
        is_manual = mode in ("Linear", "Polynomial")
        is_auto = not is_manual and mode is not None

        self._row1_widget.setVisible(is_manual)
        self._row2_widget.setVisible(is_auto)

        if is_manual:
            show_order = (mode == "Polynomial")
            self.lbl_poly_order.setVisible(show_order)
            self.spin_poly.setVisible(show_order)

        if is_auto:
            meta = get_baseline_method_meta(mode)
            if meta.get("order_kwarg"):
                bind_text(self.lbl_coef2, "Order:")
                self.spin_coef2.setRange(1, 20)
                self.lbl_coef2.setVisible(True)
                self.spin_coef2.setVisible(True)
            elif meta.get("sigma_kwarg"):
                bind_text(self.lbl_coef2, "σ:")
                self.spin_coef2.setRange(0, 50)
                self.lbl_coef2.setVisible(True)
                self.spin_coef2.setVisible(True)
            else:
                self.lbl_coef2.setVisible(False)
                self.spin_coef2.setVisible(False)

    def _on_baseline_mode_changed(self, _index):
        """Handle user combobox change: update visibility and emit settings."""
        mode = self._current_mode_key()
        if mode == "__sep__":           # separator selected – jump to next valid
            self.cbb_baseline_mode.setCurrentIndex(_index + 1)
            return

        self._apply_mode_visibility(mode)

        # Refresh coef label for auto modes (label only, no preview emission)
        if mode not in ("Linear", "Polynomial", None, "__sep__"):
            self._set_coef_label(self.sld_coef.value() / 10.0)

        # Emit so ViewModel stays in sync
        self._emit_baseline_settings()

    def _set_coef_label(self, coef: float):
        """Update lbl_coef to show λ=10**coef, switching to scientific notation past 1e6."""
        lam = 10 ** coef
        if lam >= 1e6:
            self.lbl_coef.setText(f"λ=1e{coef:.0f}")
        else:
            self.lbl_coef.setText(f"λ={lam:.0f}")

    def _on_coef_slider_changed(self, int_val):
        """Slider integer (10‒100) → coef float (1.0‒10.0) → update label & preview.

        The label updates immediately (cheap); the actual baseline
        recompute + replot is debounced so a slider drag doesn't trigger it
        on every intermediate value.
        """
        self._set_coef_label(int_val / 10.0)
        self._coef_preview_timer.start()

    def _on_coef2_changed(self, _val):
        self._emit_baseline_preview()

    # ── Signal emitters ───────────────────────────────────────────────

    def _build_baseline_dict(self) -> dict:
        """Build the common settings dict from current widget state."""
        mode = self._current_mode_key()
        coef = self.sld_coef.value() / 10.0
        meta = get_baseline_method_meta(mode) if mode not in (None, "__sep__") else {}

        d = {
            "mode": mode,
            "order_max": self.spin_poly.value() if mode == "Polynomial" else self.spin_coef2.value(),
            "sigma": self.spin_noise.value() if mode in ("Linear", "Polynomial") else (
                self.spin_coef2.value() if meta.get("sigma_kwarg") else 0
            ),
            "attached": self.chk_attached.isChecked(),
            "coef": coef,
        }
        return d

    def _emit_baseline_settings(self):
        """Persistent settings – emitted on combobox / checkbox / spinbox change."""
        self.baseline_settings_changed.emit(self._build_baseline_dict())

    def _emit_baseline_preview(self):
        """Live preview – emitted on slider move."""
        self.baseline_preview_requested.emit(self._build_baseline_dict())

    # ── Public: sync UI from selected spectrum ─────────────────────────────

    def update_baseline_ui(self, spectra):
        """Reflect the first selected spectrum's baseline settings in the GUI.

        Called whenever the spectrum selection changes so the panel always shows
        the parameters currently stored on the selected spectrum's baseline object.
        Signals are blocked during the update to avoid feedback loops.
        """
        if not isinstance(spectra, dict):
            # No spectrum selected — ViewModel emits [] in this case.
            return

        bl_configs = spectra.get("baseline_config", [])
        bl_config = bl_configs[0] if bl_configs else {}
        if bl_config is None:
            bl_config = {}
        mode = bl_config.get("mode")
        attached = bool(bl_config.get("attached", True))
        sigma = int(bl_config.get("sigma", 4))
        order_max = int(bl_config.get("order_max", 2))
        coef = float(bl_config.get("coef", 5.0))

        keys = VFitModelBuilder._BASELINE_MODE_KEYS

        # Find the combobox index for this mode key
        try:
            idx = keys.index(mode)
        except ValueError:
            idx = 0   # fall back to first manual mode

        # Block all signals to prevent cascading updates
        self.cbb_baseline_mode.blockSignals(True)
        self.sld_coef.blockSignals(True)
        self.spin_coef2.blockSignals(True)
        self.spin_poly.blockSignals(True)
        self.spin_noise.blockSignals(True)
        self.chk_attached.blockSignals(True)

        try:
            self.cbb_baseline_mode.setCurrentIndex(idx)
            # Update attached / sigma for manual modes
            self.chk_attached.setChecked(attached)
            self.spin_noise.setValue(sigma)
            self.spin_poly.setValue(order_max)
            # Update coef slider for auto modes
            coef_int = max(10, min(100, round(coef * 10)))
            self.sld_coef.setValue(coef_int)
            self._set_coef_label(coef)
        finally:
            self.cbb_baseline_mode.blockSignals(False)
            self.sld_coef.blockSignals(False)
            self.spin_coef2.blockSignals(False)
            self.spin_poly.blockSignals(False)
            self.spin_noise.blockSignals(False)
            self.chk_attached.blockSignals(False)

        # Apply widget visibility without triggering any signals or emissions
        self._apply_mode_visibility(mode)

    def _peaks_group(self):
        gb = QGroupBox()
        bind_title(gb, "Peaks")
        v = QVBoxLayout(gb)
        v.setContentsMargins(2, 2, 2, 2)

        row1 = QHBoxLayout()
        self.cbb_peak_shape = QComboBox()
        self.cbb_peak_shape.addItems(PEAK_MODELS)
        self.cbb_peak_shape.currentTextChanged.connect(self.peak_shape_changed.emit)

        lbl_peak_shape = QLabel()
        bind_text(lbl_peak_shape, "Peak shape:")
        row1.addWidget(lbl_peak_shape)
        row1.addWidget(self.cbb_peak_shape)

        row2 = QHBoxLayout()
        self.btn_peak_delete = QPushButton()
        self.btn_peak_delete.setFixedSize(30, 24)
        bind_tooltip(
            self.btn_peak_delete,
            "Delete peaks. Hold Ctrl to delete from all spectra.",
        )
        self.btn_peak_delete.clicked.connect(
            lambda: self._emit_with_ctrl(self.peaks_delete_requested)
        )

        self.btn_peak_copy = QPushButton()
        self.btn_peak_copy.setFixedSize(30, 24)
        bind_tooltip(self.btn_peak_copy, "Copy peaks.")
        self.btn_peak_copy.clicked.connect(self._on_peak_copy_clicked)

        self.btn_peak_paste = QPushButton()
        self.btn_peak_paste.setFixedSize(30, 24)
        bind_tooltip(
            self.btn_peak_paste,
            "Paste peaks. Hold Ctrl to paste to all spectra.",
        )
        self.btn_peak_paste.clicked.connect(self._on_peak_paste_clicked)

        self.cbb_peak_profile = QComboBox()
        self.cbb_peak_profile.setMinimumWidth(95)
        self.cbb_peak_profile.setMaximumWidth(145)
        bind_tooltip(
            self.cbb_peak_profile,
            "Select active peak profile for global peak limits",
        )
        self.cbb_peak_profile.currentIndexChanged.connect(self._on_peak_profile_changed)
        on_language_changed(self, self._retranslate_peak_profile_custom)

        self.btn_peak_settings = QPushButton()
        self.btn_peak_settings.setFixedSize(30, 24)
        self.btn_peak_settings.setCursor(Qt.PointingHandCursor)
        bind_tooltip(self.btn_peak_settings, "Open Fit Settings (Global Peak Limits)")
        self.btn_peak_settings.clicked.connect(self.fit_settings_requested.emit)

        for b in (self.btn_peak_delete, self.btn_peak_copy, self.btn_peak_paste):
            row2.addWidget(b)
        row2.addStretch()
        row2.addWidget(self.cbb_peak_profile)
        row2.addWidget(self.btn_peak_settings)

        v.addLayout(row1)
        v.addLayout(row2)
        return gb

    def _retranslate_peak_profile_custom(self):
        """Retranslate the trailing 'Custom' entry in cbb_peak_profile."""
        idx = self.cbb_peak_profile.findData("__custom__")
        if idx >= 0:
            self.cbb_peak_profile.setItemText(idx, tr("Custom"))

    def set_peak_profiles(self, profile_names: list[str], active_profile: str = "") -> None:
        """Populate cbb_peak_profile with available profile names and select the active one."""
        was_blocked = self.cbb_peak_profile.blockSignals(True)
        try:
            self.cbb_peak_profile.clear()
            for name in profile_names:
                self.cbb_peak_profile.addItem(name, name)
            self.cbb_peak_profile.addItem(tr("Custom"), "__custom__")

            target = active_profile if active_profile in profile_names else "__custom__"
            idx = self.cbb_peak_profile.findData(target)
            if idx >= 0:
                self.cbb_peak_profile.setCurrentIndex(idx)
        finally:
            self.cbb_peak_profile.blockSignals(was_blocked)

    def _on_peak_profile_changed(self, _index: int) -> None:
        key = combo_data_or_text(self.cbb_peak_profile)
        if key and key != "__custom__":
            self.peak_profile_changed.emit(key)

    def _emit_with_ctrl(self, signal):
        """Helper to emit signal with apply_all based on Ctrl key."""
        apply_all = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        signal.emit(apply_all)

    def flash_feedback(self, action: str) -> None:
        """Provide visual checkmark feedback for a successful clipboard action."""
        mapping = {
            "baseline_copy": (self.btn_base_copy, "copy"),
            "baseline_paste": (self.btn_base_paste, "paste"),
            "peaks_copy": (self.btn_peak_copy, "copy"),
            "peaks_paste": (self.btn_peak_paste, "paste"),
            "fitmodel_copy": (self.btn_copy, "copy"),
            "fitmodel_paste": (self.btn_paste, "paste"),
        }
        if action in mapping:
            btn, icon_type = mapping[action]
            self._flash_button_feedback(btn, icon_type=icon_type)

    def _flash_button_feedback(
        self,
        btn: QPushButton,
        icon_type: str,
    ) -> None:
        """Provide 1-second visual checkmark feedback on an action button."""
        btn.setIcon(Icons.check())

        def _reset() -> None:
            try:
                from spectroview.view.theme import ThemeManager
                icon_color = ThemeManager.instance().icon_color if ThemeManager.instance() else None
                if icon_type == "copy":
                    btn.setIcon(Icons.copy(color=icon_color))
                elif icon_type == "paste":
                    btn.setIcon(Icons.paste(color=icon_color))
            except (RuntimeError, AttributeError, TypeError):
                pass

        QTimer.singleShot(1000, self, _reset)

    def _on_base_copy_clicked(self) -> None:
        self.baseline_copy_requested.emit()

    def _on_base_paste_clicked(self) -> None:
        self._emit_with_ctrl(self.baseline_paste_requested)

    def _on_peak_copy_clicked(self) -> None:
        self.peaks_copy_requested.emit()

    def _on_peak_paste_clicked(self) -> None:
        self._emit_with_ctrl(self.peaks_paste_requested)

    def _on_fitmodel_copy_clicked(self) -> None:
        self.fitmodel_copy_requested.emit()

    def _on_fitmodel_paste_clicked(self) -> None:
        self._emit_with_ctrl(self.fitmodel_paste_requested)

    def _fit_control_panel(self):
        gb = QWidget()
        v = QVBoxLayout(gb)
        v.setContentsMargins(0, 0, 0, 0)

        # ── Row 1: Fit actions
        row1 = QHBoxLayout()
        self.btn_fit = QPushButton()
        bind_text(self.btn_fit, "Fit")
        self.btn_fit.setMinimumSize(81, 24)
        bind_tooltip(self.btn_fit, "Fit the spectrum. Hold Ctrl to fit all spectra.")
        self.btn_fit.clicked.connect(
            lambda: self._emit_with_ctrl(self.fit_requested)
        )

        self.btn_copy = QPushButton()
        bind_text(self.btn_copy, "Copy")
        bind_tooltip(self.btn_copy, "Copy fit model of selected spectrum.")
        self.btn_copy.clicked.connect(self._on_fitmodel_copy_clicked)

        self.btn_paste = QPushButton()
        bind_text(self.btn_paste, "Paste")
        bind_tooltip(
            self.btn_paste,
            "Paste fit model of selected spectrum. Hold Ctrl to paste to all spectra.",
        )
        self.btn_paste.clicked.connect(self._on_fitmodel_paste_clicked)

        self.btn_save = QPushButton()
        bind_text(self.btn_save, "Save")
        bind_tooltip(self.btn_save, "Save the current fit model.")
        self.btn_save.clicked.connect(self.fitmodel_save_requested.emit)

        self.chk_limits = QCheckBox()
        bind_text(self.chk_limits, "Limits")
        self.chk_expr = QCheckBox()
        bind_text(self.chk_expr, "Expression")

        self.chk_limits.toggled.connect(self.peak_table.set_show_limits)
        self.chk_expr.toggled.connect(self.peak_table.set_show_expr)

        for b in (self.btn_fit, self.btn_copy, self.btn_paste, self.btn_save):
            row1.addWidget(b)
        row1.addStretch()
        for c in (self.chk_limits, self.chk_expr):
            row1.addWidget(c)

        # ── Row 2: Model selection
        row2 = QHBoxLayout()
        lbl_fit_model = QLabel()
        bind_text(lbl_fit_model, "Fit model:")
        row2.addWidget(lbl_fit_model)

        self.cbb_model = QComboBox()
        self.cbb_model.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cbb_model.setMaximumWidth(302)

        bind_tooltip(
            self.cbb_model,
            "Select fit model, or drag and drop a JSON model file here.",
        )

        self.btn_apply = QPushButton()
        bind_text(self.btn_apply, "Apply")
        self.btn_apply.setMinimumWidth(86)
        bind_tooltip(
            self.btn_apply,
            "Apply selected fit model to current selected spectrum(s).",
        )
        self.btn_apply.clicked.connect(
            lambda: self._emit_with_ctrl(self.apply_loaded_fit_model_requested)
        )

        self.btn_load = QPushButton()
        bind_text(self.btn_load, "Load")
        bind_tooltip(
            self.btn_load,
            "Load fit model from a JSON file (or drag and drop JSON file).",
        )
        self.btn_load.clicked.connect(self.load_fit_models_requested.emit)

        self.btn_refresh = QPushButton()
        self.btn_refresh.setFixedSize(30, 24)
        bind_tooltip(self.btn_refresh, "Refresh fit model list.")
        self.btn_refresh.clicked.connect(self.refresh_fit_models_requested.emit)

        row2.addWidget(self.cbb_model)
        row2.addWidget(self.btn_apply)
        row2.addWidget(self.btn_load)
        row2.addWidget(self.btn_refresh)
        row2.addStretch()

        v.addLayout(row1)
        v.addLayout(row2)

        return gb

    def _apply_fit_button_style(self) -> None:
        """Apply a consistent green action style to the Fit button (matches MVA Run Analysis)."""
        self.btn_fit.setProperty("variant", "success")
        self.btn_fit.setStyleSheet(
            """
            QPushButton {
                background-color: #2E7D32;
                color: #FFFFFF;
                border: 1px solid #388E3C;
                border-radius: 6px;
                padding: 2px 6px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #388E3C;
                border-color: #4AD994;
            }
            QPushButton:pressed {
                background-color: #1B5E20;
                border-color: #2E7D32;
            }
            QPushButton:disabled {
                background-color: rgba(46, 125, 50, 90);
                color: rgba(255, 255, 255, 140);
                border: 1px solid rgba(56, 142, 60, 90);
            }
            """
        )

    def _apply_blue_action_button_styles(self) -> None:
        """Apply a consistent blue action style to the Crop and Subtract buttons."""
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
        self.btn_xcorrect.setProperty("variant", "primary")
        self.btn_xcorrect.setStyleSheet(blue_qss)
        self.btn_xcorrect.setIcon(Icons.check(color="#FFFFFF"))

        self.btn_extract.setProperty("variant", "primary")
        self.btn_extract.setStyleSheet(blue_qss)
        self.btn_extract.setIcon(Icons.cut(color="#FFFFFF"))

        self.btn_base_subtract.setProperty("variant", "primary")
        self.btn_base_subtract.setStyleSheet(blue_qss)
        self.btn_base_subtract.setIcon(Icons.check(color="#FFFFFF"))

    def set_fit_buttons_enabled(self, enabled: bool):
        """Enable/disable fit-related buttons to prevent concurrent operations."""
        self.btn_fit.setEnabled(enabled)
        self.btn_apply.setEnabled(enabled)
        self.btn_paste.setEnabled(enabled)
        if not enabled:
            tok = current_tokens()
            bind_text(self.btn_fit, "Fitting")
            self.btn_fit.setStyleSheet(f"QPushButton {{ color: {tok.error}; font-weight: 600; }}")
            bind_text(self.btn_apply, "Applying")
        else:
            bind_text(self.btn_fit, "Fit")
            self._apply_fit_button_style()
            bind_text(self.btn_apply, "Apply")

    def _apply_initial_icons(self):
        """Set default vector icons with dynamic paint-time theme coloring."""
        tok = current_tokens()
        self.btn_xcorrect.setIcon(Icons.check(color="#FFFFFF"))
        self.btn_undo_corr.setIcon(Icons.undo())
        self.btn_extract.setIcon(Icons.cut(color="#FFFFFF"))
        self.btn_base_delete.setIcon(Icons.trash(color=tok.error))
        self.btn_base_copy.setIcon(Icons.copy())
        self.btn_base_paste.setIcon(Icons.paste())
        self.btn_base_subtract.setIcon(Icons.check(color="#FFFFFF"))
        self.btn_peak_delete.setIcon(Icons.trash(color=tok.error))
        self.btn_peak_copy.setIcon(Icons.copy())
        self.btn_peak_paste.setIcon(Icons.paste())
        self.btn_peak_settings.setIcon(Icons.settings())
        self.btn_copy.setIcon(Icons.copy())
        self.btn_paste.setIcon(Icons.paste())
        self.btn_save.setIcon(Icons.save())
        self.btn_apply.setIcon(Icons.check())
        self.btn_load.setIcon(Icons.open())
        self.btn_refresh.setIcon(Icons.refresh())

    def apply_theme(self, theme: str):
        """Update icons based on the global application theme."""
        tok = current_tokens()
        icon_color = tok.text_primary

        # X-correction buttons (Correct styled blue by _apply_blue_action_button_styles)
        self.btn_undo_corr.setIcon(Icons.undo(color=icon_color))
        # X-correct, Spectral range & Baseline subtract (styled blue with white icons)
        self._apply_blue_action_button_styles()
        # Baseline buttons
        self.btn_base_delete.setIcon(Icons.trash(color=tok.error))
        self.btn_base_copy.setIcon(Icons.copy(color=icon_color))
        self.btn_base_paste.setIcon(Icons.paste(color=icon_color))
        # Peak buttons
        self.btn_peak_delete.setIcon(Icons.trash(color=tok.error))
        self.btn_peak_copy.setIcon(Icons.copy(color=icon_color))
        self.btn_peak_paste.setIcon(Icons.paste(color=icon_color))
        self.btn_peak_settings.setIcon(Icons.settings(color=icon_color))
        # Fit control buttons
        if self.btn_fit.isEnabled():
            self._apply_fit_button_style()
        self.btn_copy.setIcon(Icons.copy(color=icon_color))
        self.btn_paste.setIcon(Icons.paste(color=icon_color))
        self.btn_save.setIcon(Icons.save(color=icon_color))
        self.btn_apply.setIcon(Icons.check(color=icon_color))
        self.btn_load.setIcon(Icons.open(color=icon_color))
        self.btn_refresh.setIcon(Icons.refresh(color=icon_color))

    # ───── Drag & Drop handling ──────────────────────────────────
    def dragEnterEvent(self, event):
        """Accept dragging JSON fit model files into the builder."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith(".json"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragMoveEvent(self, event):
        """Accept dragging JSON fit model files over the builder."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith(".json"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        """Emit fit_model_dropped for each dropped JSON file."""
        if event.mimeData().hasUrls():
            json_paths = [
                url.toLocalFile() for url in event.mimeData().urls()
                if url.toLocalFile().lower().endswith(".json")
            ]
            if json_paths:
                for path in json_paths:
                    self.fit_model_dropped.emit(path)
                event.acceptProposedAction()
                return
        event.ignore()
