"""Main SpectraViewer widget: canvas layout, toolbar, options menu, and state sync."""

from __future__ import annotations

from pathlib import Path
import warnings

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpacerItem,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spectroview import PLOT_POLICY_LIGHT
from spectroview.i18n import (
    bind_placeholder,
    bind_tooltip,
    combo_data_or_text,
    on_language_changed,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.view.components.common.customized_widgets import (
    NoDoubleClickZoomToolbar,
)
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.graphs.v_export_dialog import VFigureExportDialog
from spectroview.view.components.rgb_live_maps.v_range_bracket_mixin import (
    SpectraRangeBracketMixin,
)
from spectroview.view.components.spectra_viewer.common import (
    get_cached_style_dict,
    normalize_plot_background,
    resolve_plot_policy_path,
)
from spectroview.view.components.spectra_viewer.v_interactions import (
    SpectraInteractionMixin,
)
from spectroview.view.components.spectra_viewer.v_plot_1d import SpectraPlot1DMixin
from spectroview.view.components.spectra_viewer.v_plot_3d import SpectraPlot3DMixin
from spectroview.view.components.spectra_viewer.v_plot_heatmap import (
    SpectraHeatmapMixin,
)
from spectroview.view.components.spectra_viewer.v_spectra_legend_editor import (
    SpectraLegendMixin,
)
from spectroview.view.components.spectra_viewer.v_spectra_options import (
    SpectraOptionsMenuMixin,
)
from spectroview.view.theme import Icons, current_tokens
from spectroview.viewmodel.common.export_utils import copy_df_to_clb, copy_fig_to_clb

# Suppress harmless Matplotlib constrained_layout and log-limit transition warnings
warnings.filterwarnings(
    "ignore",
    message=".*constrained_layout not applied because axes sizes collapsed to zero.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*Attempt to set non-positive .*lim on a log-scaled axis.*",
    category=UserWarning,
)


class VSpectraViewer(
    QWidget,
    SpectraOptionsMenuMixin,
    SpectraPlot1DMixin,
    SpectraHeatmapMixin,
    SpectraPlot3DMixin,
    SpectraLegendMixin,
    SpectraInteractionMixin,
    SpectraRangeBracketMixin,
):
    """Interactive spectral canvas supporting 1D overlays, 2D heatmaps, and 3D views."""

    # ───── View → ViewModel signals ─────
    copy_data_requested = Signal()  # Request ViewModel to copy spectrum data
    plotStyleChanged = Signal()
    allOptionsSyncChanged = Signal(dict)

    peak_add_requested = Signal(float)
    peak_remove_requested = Signal(float)
    baseline_add_requested = Signal(float, float)
    baseline_remove_requested = Signal(float)
    peak_dragged = Signal(float, float)
    peak_drag_finished = Signal()
    spectrumCustomized = Signal()

    # ── Cosmic-ray eraser signals ──
    cosmicRayErased = Signal(int, object)  # (spec_idx, modified_y_array) — live preview
    cosmicRayValidated = Signal()          # User accepted all erasures → persist to model
    cosmicRayCancelled = Signal()          # User exited/cancelled without validating → rollback

    # ── Spectral Range Selector signals ──
    range_toggled = Signal(str, bool)          # (color_id, is_active)
    range_changed = Signal(str, float, float)  # (color_id, x_min, x_max)
    range_drag_finished = Signal(str)          # (color_id) emitted on mouse release

    def __init__(self, parent=None):
        super().__init__(parent)
        self._colorbar_param_selection = {
            "text": "Index",
            "pos": None,
            "pattern": "Index",
        }
        self._heatmap_yaxis_selection = {
            "text": "Index",
            "pos": None,
            "pattern": "Index",
        }
        self._init_ui()
        self._current_spectra = []
        self._tensor_data = None
        self._force_autoscale = False

        self._fitted_lines = []     # [(line, peak_info)]
        self._highlighted_line = None
        self._dragging_peak = None  # Stores (line, info) when dragging

        self.zoom_pan_active = True
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.focusChanged.connect(self._hide_tooltip)

        # ── Heatmap mode state ──
        self._heatmap_mode = False
        self._heatmap_colorbar = None  # Reference to colorbar for removal

        # ── 3D view mode state ──
        self._3d_mode = False
        self._reset_3d_view = False
        self._default_3d_elev = 25.0
        self._default_3d_azim = -60.0

        # ── Cosmic-ray eraser state ──
        self._erase_mode = False
        self._erase_drag_start_x = None
        self._erase_drag_start_y = None
        self._erase_drag_last_x = None
        self._erase_highlight = None
        self._erase_history = []
        self._erase_cids = []
        self._pre_erase_tool_btn = None
        self._had_pre_erase_tool = False

        # ── Average Selected Spectra mode state ──
        self._average_mode = False
        self._avg_show_legend = True
        self._last_avg_error_sig = None
        self._last_average_stats = None

        # ── Residual subplot state ──
        self._autoscale_residual_y = True
        self._residual_curves_cache = []

        # ── MVA loading-contribution overlay state ──
        self._mva_overlay: dict | None = None
        self._mva_readout_box = None

        # ── Spectral Range Selector state & manager ──
        self._init_range_brackets()
        on_language_changed(self, self._retranslate_viewer)

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 2, 2)

        # ─── Figure ───
        with plt.style.context(PLOT_POLICY_LIGHT):
            self.figure = Figure(layout="compressed", dpi=80)
            self._gs_single = self.figure.add_gridspec(1, 1)
            self._gs_split = self.figure.add_gridspec(2, 1, height_ratios=[3.2, 1.0])
            self.ax = self.figure.add_subplot(self._gs_single[0, 0])
        self.ax_residual = None
        self.canvas = FigureCanvas(self.figure)

        self.canvas.mpl_connect("button_press_event", self._on_mouse_click)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect("figure_leave_event", self._on_figure_leave)

        # Matplotlib toolbar kept hidden as a background helper for zoom and rubberband
        self.toolbar = NoDoubleClickZoomToolbar(self.canvas, self)
        self.toolbar.hide()
        self.toolbar.zoom()  # Start with zoom enabled

        # Forward any matplotlib toolbar message events to our built-in coordinate label
        def _on_toolbar_message(s):
            clean_s = " ".join(s.split()) if s else ""
            if hasattr(self, "lbl_coordinates"):
                self.lbl_coordinates.setText(clean_s)
            if hasattr(self.toolbar, "locLabel"):
                self.toolbar.locLabel.setText(s)

        self.toolbar.set_message = _on_toolbar_message

        # ─── Vertical right panel (eraser buttons + shift sliders) ───
        self.shift_panel = self._create_vertical_right_panel()

        # ─── Canvas + Sliders row ───
        canvas_row = QHBoxLayout()
        canvas_row.setContentsMargins(0, 0, 0, 0)
        self.canvas_card = QFrame(self)
        self.canvas_card.setObjectName("canvasCard")
        self.canvas_card.setFrameShape(QFrame.NoFrame)
        canvas_card_layout = QVBoxLayout(self.canvas_card)
        canvas_card_layout.setContentsMargins(5, 5, 5, 5)
        canvas_card_layout.setSpacing(0)
        canvas_card_layout.addWidget(self.canvas)
        canvas_row.addWidget(self.canvas_card, stretch=1)
        canvas_row.addWidget(self.shift_panel)

        # ─── Control bar ───
        self.control_bar = self._create_control_bar()

        main_layout.addLayout(canvas_row)
        main_layout.addWidget(self.control_bar)

    # ─── Vertical right panel (Y-scale, eraser + shift sliders) ───
    def _create_vertical_right_panel(self):
        """Create a vertical panel with Y-scale toggle, eraser buttons, and Y/X-shift sliders."""
        panel = QGroupBox()
        panel.setFixedWidth(32)
        panel.setObjectName("shiftPanel")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 4, 2, 4)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        # ── Y-scale Linear/Log toggle button ──
        self.btn_yscale_log = QToolButton()
        self.btn_yscale_log.setObjectName("btn_yscale_log")
        self.btn_yscale_log.setCheckable(True)
        self.btn_yscale_log.setChecked(False)
        self.btn_yscale_log.setIcon(Icons.log_scale())
        self.btn_yscale_log.setIconSize(QSize(18, 18))
        self.btn_yscale_log.setFixedSize(22, 22)
        bind_tooltip(
            self.btn_yscale_log,
            "Toggle Y-axis scale (Linear / Log)",
        )
        self.btn_yscale_log.toggled.connect(self._on_yscale_btn_toggled)
        layout.addWidget(self.btn_yscale_log, 0, Qt.AlignHCenter)

        # ── Average Selected Spectra toggle button ──
        self.btn_average = QToolButton()
        self.btn_average.setObjectName("btn_average")
        self.btn_average.setCheckable(True)
        self.btn_average.setChecked(False)
        self.btn_average.setIcon(Icons.average())
        self.btn_average.setIconSize(QSize(18, 18))
        self.btn_average.setFixedSize(22, 22)
        bind_tooltip(
            self.btn_average,
            "Average selected spectra",
        )
        self.btn_average.toggled.connect(self._toggle_average_mode)
        layout.addWidget(self.btn_average, 0, Qt.AlignHCenter)

        # ── Eraser button ──
        self.btn_eraser = QToolButton()
        self.btn_eraser.setObjectName("btn_eraser")
        self.btn_eraser.setCheckable(True)
        self.btn_eraser.setIcon(Icons.eraser())
        self.btn_eraser.setIconSize(QSize(18, 18))
        self.btn_eraser.setFixedSize(22, 22)
        bind_tooltip(
            self.btn_eraser,
            "Erase Cosmic Ray - click and drag over a spike to remove it",
        )
        self.btn_eraser.toggled.connect(self._toggle_erase_mode)
        layout.addWidget(self.btn_eraser, 0, Qt.AlignHCenter)

        # ── Undo button (hidden until eraser is active) ──
        self.btn_erase_undo = QToolButton()
        self.btn_erase_undo.setObjectName("btn_erase_undo")
        self.btn_erase_undo.setIcon(Icons.undo())
        self.btn_erase_undo.setIconSize(QSize(18, 18))
        self.btn_erase_undo.setFixedSize(22, 22)
        bind_tooltip(self.btn_erase_undo, "Undo last erasure")
        self.btn_erase_undo.clicked.connect(self._erase_undo)
        self.btn_erase_undo.setEnabled(False)
        self.btn_erase_undo.setVisible(False)
        layout.addWidget(self.btn_erase_undo, 0, Qt.AlignHCenter)

        # ── Validate button (hidden until eraser is active) ──
        self.btn_erase_validate = QToolButton()
        self.btn_erase_validate.setObjectName("btn_erase_validate")
        self.btn_erase_validate.setIcon(Icons.check())
        self.btn_erase_validate.setIconSize(QSize(18, 18))
        self.btn_erase_validate.setFixedSize(22, 22)
        bind_tooltip(self.btn_erase_validate, "Validate erasures and save corrections")
        self.btn_erase_validate.clicked.connect(self._erase_validate)
        self.btn_erase_validate.setVisible(False)
        layout.addWidget(self.btn_erase_validate, 0, Qt.AlignHCenter)

        # ── Spectral Range Selector Panel (Red, Blue, Green) ──
        layout.addWidget(self._create_range_selector_panel(panel), 0, Qt.AlignHCenter)

        layout.addSpacerItem(
            QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        )

        # ── Y Shift slider ──
        lbl_y = QLabel("Y")
        lbl_y.setAlignment(Qt.AlignCenter)
        bind_tooltip(lbl_y, "Shift spectra vertically (waterfall offset)")

        self.slider_y_shift = QSlider(Qt.Vertical)
        self.slider_y_shift.setMinimumHeight(24)
        self.slider_y_shift.setMaximumHeight(120)
        self.slider_y_shift.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        self.slider_y_shift.setRange(0, 100)
        self.slider_y_shift.setValue(0)
        bind_tooltip(self.slider_y_shift, "Y Shift: offset each spectrum vertically")
        self.slider_y_shift.valueChanged.connect(self._on_shift_slider_changed)

        layout.addWidget(lbl_y, 0, Qt.AlignHCenter)
        layout.addWidget(self.slider_y_shift, 1, Qt.AlignHCenter)

        layout.addSpacing(6)

        # ── X Shift slider ──
        lbl_x = QLabel("X")
        lbl_x.setAlignment(Qt.AlignCenter)
        bind_tooltip(lbl_x, "Shift spectra horizontally")

        self.slider_x_shift = QSlider(Qt.Vertical)
        self.slider_x_shift.setMinimumHeight(24)
        self.slider_x_shift.setMaximumHeight(120)
        self.slider_x_shift.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        self.slider_x_shift.setRange(0, 100)
        self.slider_x_shift.setValue(0)
        bind_tooltip(self.slider_x_shift, "X Shift: offset each spectrum horizontally")
        self.slider_x_shift.valueChanged.connect(self._on_shift_slider_changed)

        layout.addWidget(lbl_x, 0, Qt.AlignHCenter)
        layout.addWidget(self.slider_x_shift, 1, Qt.AlignHCenter)

        return panel

    # Control bar
    def _create_control_bar(self):
        bar = QGroupBox(self)
        bar.setObjectName("controlBarPanel")
        bar.setFixedHeight(38)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(2, 2, 2, 2)

        # Rescale
        self.btn_rescale = QPushButton()
        self.btn_rescale.setIcon(Icons.rescale())
        self.btn_rescale.setIconSize(QSize(22, 22))
        self.btn_rescale.setFixedSize(30, 30)
        bind_tooltip(self.btn_rescale, "Rescale (Ctrl+R)")
        self.btn_rescale.clicked.connect(self._rescale)
        layout.addWidget(self.btn_rescale)

        # Tool buttons
        self.btn_zoom = self._tool_btn("zoom.png", "Zoom", True)
        self.btn_baseline = self._tool_btn("baseline.png", "Baseline")
        self.btn_peak = self._tool_btn("peak.png", "Peak")
        bind_tooltip(self.btn_zoom, "Zoom")
        bind_tooltip(self.btn_baseline, "Baseline")
        bind_tooltip(self.btn_peak, "Peak")

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(False)
        for btn in (self.btn_zoom, self.btn_baseline, self.btn_peak):
            self._tool_group.addButton(btn)
            layout.addWidget(btn)
        self._tool_group.buttonClicked.connect(self._on_tool_btn_clicked)
        self.btn_zoom.toggled.connect(self._toggle_zoom_pan)

        layout.addSpacing(15)

        # Normalization
        self.btn_norm = QToolButton()
        self.btn_norm.setCheckable(True)
        self.btn_norm.setObjectName("btn_norm")
        self._update_norm_button_style()
        self.btn_norm.setIcon(Icons.norm())
        bind_tooltip(
            self.btn_norm,
            "Intensity normalization to maximum of spectrum or selected region.\n"
            "Note: This normalization is just for visual change, the actual data is not changed.",
        )
        self.btn_norm.setIconSize(QSize(22, 22))
        self.btn_norm.setFixedSize(30, 30)
        self.btn_norm.toggled.connect(self._plot)
        self.btn_norm.clicked.connect(self._rescale)
        layout.addWidget(self.btn_norm)

        self.norm_xmin = QLineEdit()
        self.norm_xmin.setFixedSize(50, 30)
        bind_placeholder(self.norm_xmin, "Xmin")
        bind_tooltip(
            self.norm_xmin,
            "Intensity normalization to maximum of spectrum or selected region",
        )
        layout.addWidget(self.norm_xmin)

        self.norm_xmax = QLineEdit()
        self.norm_xmax.setFixedSize(50, 30)
        bind_placeholder(self.norm_xmax, "Xmax")
        bind_tooltip(
            self.norm_xmax,
            "Intensity normalization to maximum of spectrum or selected region",
        )
        layout.addWidget(self.norm_xmax)

        self.norm_xmin.editingFinished.connect(self._on_norm_range_edited)
        self.norm_xmax.editingFinished.connect(self._on_norm_range_edited)

        # Bestfit
        self.btn_bestfit = QToolButton()
        self.btn_bestfit.setCheckable(True)
        self.btn_bestfit.setChecked(True)
        self.btn_bestfit.setIcon(Icons.bestfit())
        bind_tooltip(self.btn_bestfit, "Show or hide best-fit lines")
        self.btn_bestfit.setIconSize(QSize(22, 22))
        self.btn_bestfit.setFixedSize(30, 30)
        self.btn_bestfit.toggled.connect(self._emit_view_options)
        layout.addWidget(self.btn_bestfit)

        # Legend
        self.btn_legend = QToolButton()
        self.btn_legend.setCheckable(True)
        self.btn_legend.setIcon(Icons.legend())
        bind_tooltip(
            self.btn_legend,
            "Show or hide the legend box. Double-click the legend to edit "
            "all spectrum labels and colors.",
        )
        self.btn_legend.setIconSize(QSize(22, 22))
        self.btn_legend.setFixedSize(30, 30)
        self.btn_legend.toggled.connect(self._on_legend_btn_toggled)
        layout.addWidget(self.btn_legend)

        # Heatmap / 3D Y-axis controls (hidden until heatmap or 3D mode is active)
        self.cbb_heatmap_yaxis = QComboBox()
        self.cbb_heatmap_yaxis.setFixedHeight(30)
        self.cbb_heatmap_yaxis.addItem(tr("Index"), None)
        bind_tooltip(
            self.cbb_heatmap_yaxis,
            "Heatmap Y-axis: choose parameter for vertical axis.\n"
            "Index = spectrum order, or select a token parsed from filenames.",
        )
        self.cbb_heatmap_yaxis.currentIndexChanged.connect(
            self._on_heatmap_yaxis_changed
        )
        self.cbb_heatmap_yaxis.setVisible(False)
        layout.addWidget(self.cbb_heatmap_yaxis)

        self.le_heatmap_ylabel = QLineEdit()
        self.le_heatmap_ylabel.setFixedHeight(30)
        self.le_heatmap_ylabel.setFixedWidth(80)
        bind_placeholder(self.le_heatmap_ylabel, "Y label")
        bind_tooltip(
            self.le_heatmap_ylabel,
            "Custom label for the heatmap Y-axis.\n"
            "Leave empty for the automatic token name.\n"
            "Example: Temperature (°C)",
        )
        self.le_heatmap_ylabel.textChanged.connect(self._on_heatmap_ylabel_changed)
        self.le_heatmap_ylabel.setVisible(False)
        layout.addWidget(self.le_heatmap_ylabel)

        self.spin_heatmap_interp = QSpinBox()
        self.spin_heatmap_interp.setFixedHeight(30)
        self.spin_heatmap_interp.setFixedWidth(85)
        self.spin_heatmap_interp.setRange(0, 2000)
        self.spin_heatmap_interp.setValue(300)
        self.spin_heatmap_interp.setPrefix(tr("Pts: "))
        bind_tooltip(
            self.spin_heatmap_interp,
            "Number of interpolation points along the Y-axis for smooth\n"
            "rendering. Set to 0 to disable interpolation (raw rows only).",
        )
        self.spin_heatmap_interp.valueChanged.connect(self._emit_view_options)
        self.spin_heatmap_interp.setVisible(False)
        layout.addWidget(self.spin_heatmap_interp)

        layout.addStretch()

        # Built-in live coordinates display
        self.lbl_coordinates = QLabel("")
        self.lbl_coordinates.setObjectName("lblCoordinates")
        self.lbl_coordinates.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_coordinates.setMinimumWidth(180)
        self.lbl_coordinates.setStyleSheet("font-size: 11px; padding: 0px 4px;")
        layout.addWidget(self.lbl_coordinates)
        # R²
        self.lbl_r2 = QLabel("R²=0")
        layout.addWidget(self.lbl_r2)
        # Noise level
        self.lbl_noise = QLabel(tr("Noise={value}", value="0"))
        layout.addWidget(self.lbl_noise)

        # Vertical separator between navigation/coordinates and right-side mode/options/copy actions
        separator = QFrame()
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        layout.addWidget(separator)

        # Right-side action group: Plot Heatmap, 3D View, More view options (Gear), Copy
        self.btn_heatmap = QToolButton()
        self.btn_heatmap.setCheckable(True)
        self.btn_heatmap.setIcon(Icons.map_2d())
        bind_tooltip(
            self.btn_heatmap,
            "Plot Heatmap — display multiple spectra as a 2D intensity map.\n"
            "X-axis: spectral axis, Y-axis: varying parameter (see options), "
            "Color: intensity.",
        )
        self.btn_heatmap.setIconSize(QSize(22, 22))
        self.btn_heatmap.setFixedSize(30, 30)
        self.btn_heatmap.toggled.connect(self._toggle_heatmap_mode)
        layout.addWidget(self.btn_heatmap)

        self.btn_3d = QToolButton()
        self.btn_3d.setCheckable(True)
        self.btn_3d.setIcon(Icons.view_3d())
        bind_tooltip(
            self.btn_3d,
            "3D View — display selected spectra in 3D.\n"
            "Drag with the mouse to rotate and explore viewing angles.",
        )
        self.btn_3d.setIconSize(QSize(22, 22))
        self.btn_3d.setFixedSize(30, 30)
        self.btn_3d.toggled.connect(self._toggle_3d_mode)
        layout.addWidget(self.btn_3d)

        self.options_menu = self._create_options_menu()
        self.btn_options = QToolButton()
        self.btn_options.setIcon(Icons.settings())
        bind_tooltip(self.btn_options, "More view options")
        self.btn_options.setIconSize(QSize(22, 22))
        self.btn_options.setFixedSize(30, 30)
        self.btn_options.setPopupMode(QToolButton.InstantPopup)
        self.btn_options.setMenu(self.options_menu)
        layout.addWidget(self.btn_options)

        self.btn_copy = QPushButton()
        self.btn_copy.setIcon(Icons.copy())
        bind_tooltip(
            self.btn_copy,
            "Copy figure to clipboard. Hold Ctrl + Click to copy data to clipboard",
        )
        self.btn_copy.setIconSize(QSize(22, 22))
        self.btn_copy.setFixedSize(30, 30)
        self.btn_copy.clicked.connect(self._emit_copy)
        layout.addWidget(self.btn_copy)

        self.btn_export = QPushButton()
        self.btn_export.setIcon(Icons.export())
        bind_tooltip(
            self.btn_export,
            "Export figure to image or vector file (PNG, SVG, PDF, TIFF, EPS)",
        )
        self.btn_export.setIconSize(QSize(22, 22))
        self.btn_export.setFixedSize(30, 30)
        self.btn_export.clicked.connect(self._export_figure)
        layout.addWidget(self.btn_export)

        return bar

    def _tool_btn(self, icon, tooltip, checked=False):
        btn = QToolButton()
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setAutoExclusive(False)
        btn.setIcon(Icons.get(icon))
        btn.setIconSize(QSize(22, 22))
        btn.setFixedSize(30, 30)
        btn.setToolTip(tooltip)
        return btn

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────
    def set_plot_data(self, data):
        self._reset_erase_session_on_data_change()
        if isinstance(data, dict) and data.get("type") in ["tensor", "tensor_list"]:
            self._tensor_data = data
            self._current_spectra = data.get("proxies", [])
            self._sync_ranges_with_plot_data(data.get("x"))
        else:
            self._tensor_data = None
            self._current_spectra = []

        # Keep parameter token choices up-to-date with the current selection
        self._refresh_colorbar_param_choices()
        if getattr(self, "_heatmap_mode", False) or getattr(self, "_3d_mode", False):
            self._refresh_heatmap_yaxis_choices()

        self._autoscale_residual_y = True
        prev_force = getattr(self, "_force_autoscale", False)
        try:
            if self._tensor_data and getattr(self.ax, "name", None) != "3d":
                cur_xlim = self.ax.get_xlim()
                cur_ylim = self.ax.get_ylim()
                if not (cur_xlim == (0.0, 1.0) and cur_ylim == (0.0, 1.0)):
                    xbounds = self._extract_data_xbounds(self._tensor_data.get("x"))
                    if xbounds is not None:
                        cur_lo, cur_hi = min(cur_xlim), max(cur_xlim)
                        if xbounds[1] < cur_lo or xbounds[0] > cur_hi:
                            self._force_autoscale = True
            self._plot()
        finally:
            self._force_autoscale = prev_force

    def set_mva_overlay(self, overlay: dict | None, *, redraw: bool = True) -> None:
        """Attach or clear an MVA loading-contribution overlay for the selected spectrum."""
        prev = getattr(self, "_mva_overlay", None)
        self._mva_overlay = overlay
        if redraw and (prev is not None or overlay is not None) and self._tensor_data:
            self._plot()

    def is_average_mode_active(self) -> bool:
        """Return True when 'Average selected spectra' mode is currently active."""
        return bool(
            getattr(self, "_average_mode", False)
            or (hasattr(self, "btn_average") and self.btn_average.isChecked())
        )

    def get_plotted_spectra_snapshot(self) -> dict | None:
        """Return a read-only snapshot of the spectra currently plotted in the viewer."""
        td = getattr(self, "_tensor_data", None)
        if not isinstance(td, dict):
            return None
        x_val = td.get("x")
        y_val = td.get("y")
        if x_val is None or y_val is None or len(y_val) == 0:
            return None
        proxies = list(td.get("proxies") or [])
        is_bl_sub = False
        if proxies:
            flags = []
            for proxy in proxies:
                flag = getattr(getattr(proxy, "baseline", None), "is_subtracted", False)
                if isinstance(flag, np.ndarray):
                    flags.append(bool(np.any(flag)))
                else:
                    flags.append(bool(flag))
            is_bl_sub = all(flags)
        return {
            "type": td.get("type"),
            "x": x_val,
            "y": y_val,
            "fnames": list(td.get("fnames") or []),
            "labels": list(td.get("labels") or []),
            "colors": list(td.get("colors") or []),
            "average_mode": self.is_average_mode_active(),
            "is_baseline_subtracted": is_bl_sub,
        }

    @staticmethod
    def _extract_data_xbounds(x_val):
        """Return finite (min_x, max_x) bounds for a 1D array or list of arrays."""
        if x_val is None:
            return None
        if isinstance(x_val, list):
            mins, maxs = [], []
            for arr in x_val:
                xa = np.asarray(arr, dtype=float)
                finite = xa[np.isfinite(xa)]
                if finite.size > 0:
                    mins.append(float(np.min(finite)))
                    maxs.append(float(np.max(finite)))
            if mins and maxs:
                return min(mins), max(maxs)
            return None
        xa = np.asarray(x_val, dtype=float)
        finite = xa[np.isfinite(xa)]
        if finite.size > 0:
            return float(np.min(finite)), float(np.max(finite))
        return None

    def _should_show_residual_axes(self) -> bool:
        """Return True only when Residual is checked in standard 1D spectrum mode."""
        return bool(
            hasattr(self, "act_residual")
            and self.act_residual.isChecked()
            and not getattr(self, "_heatmap_mode", False)
            and not getattr(self, "_3d_mode", False)
            and not getattr(self, "_average_mode", False)
        )

    def _set_residual_axes_visible(self, visible: bool) -> None:
        """Create, reuse, or remove the dedicated lower residual subplot."""
        currently_visible = (
            self.ax_residual is not None and self.ax_residual in self.figure.axes
        )
        if bool(visible) == currently_visible:
            return

        style_name = (
            combo_data_or_text(self.cbb_theme)
            if hasattr(self, "cbb_theme")
            else "Light Mode"
        )
        style_path = resolve_plot_policy_path(style_name)
        style_dict = get_cached_style_dict(style_path)

        if visible:
            self.ax.set_subplotspec(self._gs_split[0, 0])
            with plt.style.context(style_path):
                self.ax_residual = self.figure.add_subplot(
                    self._gs_split[1, 0], sharex=self.ax
                )
            self._apply_2d_axes_style(style_dict)
            engine = self.figure.get_layout_engine()
            if engine is not None:
                engine.set(h_pad=0.02, hspace=0.015)
            self._autoscale_residual_y = True
        else:
            if self.ax_residual is not None:
                if self.ax_residual in self.figure.axes:
                    self.figure.delaxes(self.ax_residual)
                self.ax_residual = None
            self._residual_curves_cache = []
            if (
                getattr(self.ax, "name", None) != "3d"
                and hasattr(self, "_gs_single")
            ):
                self.ax.set_subplotspec(self._gs_single[0, 0])
                self.ax.tick_params(axis="x", labelbottom=True)
            engine = self.figure.get_layout_engine()
            if engine is not None:
                engine.set(w_pad=0.04167, h_pad=0.04167, wspace=0.02, hspace=0.02)

    def _on_norm_range_edited(self):
        """Unified handler when norm bounds change: plot and rescale once."""
        self._plot()
        self._rescale()

    def _on_legend_btn_toggled(self, checked: bool):
        """Track manual legend visibility during Average Mode without mutating persisted state."""
        if getattr(self, "_average_mode", False) and not getattr(
            self, "_is_setting_options", False
        ):
            self._avg_show_legend = bool(checked)
        self._emit_view_options()

    def _clear_average_state(self, *, deactivate: bool = False):
        """Reset cached average-spectrum state and optionally exit Average Mode."""
        self._last_avg_error_sig = None
        self._last_average_stats = None
        if deactivate:
            if hasattr(self, "btn_average") and self.btn_average.isChecked():
                self.btn_average.blockSignals(True)
                self.btn_average.setChecked(False)
                self.btn_average.blockSignals(False)
            self._average_mode = False

    def _toggle_average_mode(self, checked: bool):
        """Activate or deactivate point-by-point averaging of currently selected spectra."""
        self._average_mode = bool(checked)
        self._clear_average_state()
        if checked:
            self._avg_show_legend = True
            if getattr(self, "_erase_mode", False):
                self.btn_eraser.setChecked(False)
            if not self._tensor_data or len(self._tensor_data.get("y", [])) == 0:
                show_notification(
                    tr("No spectra selected to average."),
                    notification_type="warning",
                )
        self._force_autoscale = True
        try:
            self._plot()
        finally:
            self._force_autoscale = False

    def _on_shift_slider_changed(self, _value: int = 0):
        """Redraw shifted spectra and auto-rescale axes to keep all shifted curves in view."""
        self._force_autoscale = True
        try:
            self._plot()
        finally:
            self._force_autoscale = False

    def _plot(self):
        style_name = combo_data_or_text(self.cbb_theme)
        style_path = resolve_plot_policy_path(style_name)
        with plt.style.context(style_path):
            self._plot_internal()

    def _retranslate_viewer(self):
        """Refresh non-bound labels, 'Index' token entries, and active plot on language switch."""
        for attr in ("cbb_colorbar_param", "cbb_heatmap_yaxis"):
            cb = getattr(self, attr, None)
            if cb is not None and cb.count() > 0 and cb.itemData(0) is None:
                cb.setItemText(0, tr("Index"))
        if hasattr(self, "spin_heatmap_interp"):
            self.spin_heatmap_interp.setPrefix(tr("Pts: "))
        if getattr(self, "_tensor_data", None):
            self._plot()
        elif hasattr(self, "lbl_noise") and self.lbl_noise.text():
            self.lbl_noise.setText(tr("Noise={value}", value="0"))

    def _plot_internal(self):
        if self._range_drag_bg is not None or self._suspended_range_layout is not None:
            self._end_range_drag_blit()
        if not self._tensor_data:
            self._last_average_stats = None
            is_3d = bool(getattr(self, "_3d_mode", False))
            if is_3d:
                self._set_residual_axes_visible(False)
                self._ensure_axes_projection(True)
            else:
                self._ensure_axes_projection(False)
                self._set_residual_axes_visible(self._should_show_residual_axes())
            self.ax.clear()
            self._erase_highlight = None
            self._remove_heatmap_colorbar()
            self._residual_curves_cache = []
            self._mva_readout_box = None
            if is_3d:
                self._apply_3d_axes_style()
                self.ax.set_navigate_mode(None)
            elif self.ax_residual is not None:
                fg_color = plt.rcParams.get("axes.labelcolor", "black")
                self.ax_residual.clear()
                self._format_residual_axes(fg_color)
                self.ax_residual.set_ylim(-1.0, 1.0)
            self.lbl_r2.setText("R²=0")
            self.lbl_noise.setText(tr("Noise={value}", value="0"))
            self.canvas.draw_idle()
            return

        # ── Heatmap branch ──
        if self._heatmap_mode:
            self._set_residual_axes_visible(False)
            self._ensure_axes_projection(False)
            self._plot_heatmap()
            return

        # ── 3D view branch ──
        if getattr(self, "_3d_mode", False):
            self._set_residual_axes_visible(False)
            self._ensure_axes_projection(True)
            self._plot_3d()
            return

        # ── Average Selected Spectra branch ──
        if getattr(self, "_average_mode", False):
            self._set_residual_axes_visible(False)
            self._ensure_axes_projection(False)
            self._plot_average()
            return

        self._ensure_axes_projection(False)

        # Save current zoom/pan limits so they survive a full ax.clear()
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        is_default = getattr(self, "_force_autoscale", False) or (
            xlim == (0.0, 1.0) and ylim == (0.0, 1.0)
        )
        had_res_ax = (
            self.ax_residual is not None and self.ax_residual in self.figure.axes
        )
        res_ylim = self.ax_residual.get_ylim() if had_res_ax else None

        self._set_residual_axes_visible(self._should_show_residual_axes())

        fg_color = plt.rcParams.get("axes.labelcolor", "black")

        self.ax.clear()
        self._erase_highlight = None
        self._remove_heatmap_colorbar()
        self._fitted_lines.clear()
        self._residual_curves_cache = []
        self._mva_readout_box = None
        if self.ax_residual is not None:
            self.ax_residual.clear()

        self._update_r2_display()

        x = self._tensor_data["x"]
        Y = self._tensor_data["y"]
        Y_norm = self._get_normalized_y_tensor(x, Y)
        x_shift_step, y_shift_step = self._compute_shift_steps(Y_norm=Y_norm)
        plot_style = combo_data_or_text(self.cbb_plotstyle)
        lw = self.spin_lw.value()
        dot_size = self.spin_dotsize.value()
        if self._is_legend_colorbar_active():
            param_values, _cbar_label = self._get_colorbar_values()
            _cmap, _norm, colors_cycle = self._resolve_colorbar_cmap_and_norm(
                len(Y), param_values
            )
        else:
            colors_cycle = self._get_colors_cycle(len(Y))

        # ── Step 1: Build bulk segment data (main spectra + raw overlay) ──
        segments = self._build_tensor_segments(
            x_shift_step,
            y_shift_step,
            plot_style,
            lw,
            fg_color,
            colors_cycle,
            Y_norm=Y_norm,
        )

        # ── Step 2: Draw heavy per-spectrum overlays ──
        self._draw_tensor_overlays(
            x_shift_step,
            y_shift_step,
            lw,
            fg_color,
            main_colors=segments["main_colors"],
        )

        # ── Step 3: Commit everything to the canvas ──
        self._finalize_plot(
            segments,
            plot_style,
            lw,
            dot_size,
            fg_color,
            xlim,
            ylim,
            is_default,
            res_ylim=res_ylim,
        )

    def keyPressEvent(self, event):
        """Support Escape (cancel drag / exit erase mode) and Ctrl+Z (undo erasure)."""
        if getattr(self, "_erase_mode", False) and self._handle_erase_qt_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def _sync_mode_toolbar_state(self):
        """Synchronize toolbar button visibility, eraser state, and zoom mode across 2D/Heatmap/3D."""
        is_heatmap = bool(getattr(self, "_heatmap_mode", False))
        is_3d = bool(getattr(self, "_3d_mode", False))
        is_standard = not is_heatmap and not is_3d

        if is_heatmap or is_3d:
            self._refresh_heatmap_yaxis_choices()
            if getattr(self, "_erase_mode", False):
                self.btn_eraser.setChecked(False)
            if getattr(self, "_average_mode", False):
                self._clear_average_state(deactivate=True)

        if is_3d:
            self.btn_zoom.blockSignals(True)
            self.btn_zoom.setChecked(False)
            self.btn_zoom.blockSignals(False)
            self._set_zoom_tool_active(False)
            for b in (self.btn_peak, self.btn_baseline):
                if b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
        else:
            self.btn_zoom.blockSignals(True)
            self.btn_zoom.setChecked(True)
            self.btn_zoom.blockSignals(False)
            self._set_zoom_tool_active(True)
            for b in (self.btn_peak, self.btn_baseline):
                if b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)

        self.btn_zoom.setVisible(not is_3d)
        self.btn_peak.setVisible(is_standard)
        self.btn_baseline.setVisible(is_standard)
        self.btn_yscale_log.setVisible(is_standard)
        self.btn_average.setVisible(is_standard)
        self.btn_eraser.setVisible(is_standard)
        self.shift_panel.setVisible(is_standard)

        self.btn_norm.setVisible(not is_heatmap)
        self.norm_xmin.setVisible(not is_heatmap)
        self.norm_xmax.setVisible(not is_heatmap)
        self.btn_bestfit.setVisible(not is_heatmap)

        self.cbb_heatmap_yaxis.setVisible(is_heatmap or is_3d)
        self.le_heatmap_ylabel.setVisible(is_heatmap or is_3d)
        self.spin_heatmap_interp.setVisible(is_heatmap)

        if not is_heatmap:
            self._remove_heatmap_colorbar()

    def _emit_copy(self):
        modifiers = QApplication.keyboardModifiers() & Qt.ControlModifier

        if modifiers:
            stats = getattr(self, "_last_average_stats", None)
            if getattr(self, "_average_mode", False) and stats is not None:
                import pandas as pd

                x_avg, y_avg, y_min, y_max, n_spectra = stats
                if n_spectra >= 2 and y_min is not None and y_max is not None:
                    copy_df_to_clb(
                        pd.DataFrame({
                            "X values": x_avg,
                            "Average Y values": y_avg,
                            "Min Y values": y_min,
                            "Max Y values": y_max,
                        })
                    )
                else:
                    copy_df_to_clb(
                        pd.DataFrame({"X values": x_avg, "Average Y values": y_avg})
                    )
            else:
                # Request ViewModel to copy spectrum data
                self.copy_data_requested.emit()
        else:
            width = float(self.width_entry.text()) if self.width_entry.text() else 5.5
            height = float(self.height_entry.text()) if self.height_entry.text() else 4.0

            target_theme = normalize_plot_background(
                combo_data_or_text(self.cbb_copy_theme)
                if hasattr(self, "cbb_copy_theme")
                else "Light Mode"
            )
            original_theme = normalize_plot_background(
                combo_data_or_text(self.cbb_theme)
            )

            if target_theme != original_theme:
                self._is_copying = True
                try:
                    self.cbb_theme.blockSignals(True)
                    set_combo_by_data_or_text(self.cbb_theme, target_theme)
                    self._apply_plot_style()
                    self._plot()
                    self.canvas.draw()

                    copy_fig_to_clb(self.canvas, size_ratio=(width, height))
                finally:
                    set_combo_by_data_or_text(self.cbb_theme, original_theme)
                    self.cbb_theme.blockSignals(False)
                    self._apply_plot_style()
                    self._plot()
                    self._is_copying = False
            else:
                copy_fig_to_clb(self.canvas, size_ratio=(width, height))

        self._flash_copy_feedback()

    def _flash_copy_feedback(self) -> None:
        """Provide 1-second visual checkmark feedback on copy button."""
        self.btn_copy.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_copy_feedback)

    def _reset_copy_feedback(self) -> None:
        try:
            from spectroview.view.theme import ThemeManager

            icon_color = (
                ThemeManager.instance().icon_color if ThemeManager.instance() else None
            )
            self.btn_copy.setIcon(Icons.copy(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def _export_figure(self):
        """Open the export dialog to save the current spectra figure (PNG/SVG/PDF/TIFF/EPS)."""
        if not self._tensor_data:
            show_notification(tr("No plot to export."), notification_type="warning")
            return

        original_theme = combo_data_or_text(self.cbb_theme) or "Light Mode"
        target_theme = (
            combo_data_or_text(self.cbb_copy_theme)
            if hasattr(self, "cbb_copy_theme")
            else original_theme
        ) or original_theme
        _theme_to_key = {
            "Light Mode": "light",
            "Gray Mode": "gray",
            "Dark Mode": "dark",
        }
        _key_to_theme = {
            "light": "Light Mode",
            "gray": "Gray Mode",
            "dark": "Dark Mode",
        }
        current_theme_key = _theme_to_key.get(
            normalize_plot_background(original_theme), "light"
        )
        default_theme_key = (
            "dark" if normalize_plot_background(target_theme) == "Dark Mode" else "light"
        )

        fnames = self._tensor_data.get("fnames") or []
        map_name = self._tensor_data.get("map_name")
        if len(fnames) == 1:
            stem = Path(str(fnames[0])).stem
        elif map_name:
            stem = Path(str(map_name)).stem
        else:
            stem = "spectra"
        if getattr(self, "_heatmap_mode", False):
            stem = f"{stem}_heatmap"
        elif getattr(self, "_3d_mode", False):
            stem = f"{stem}_3d"
        elif getattr(self, "_average_mode", False):
            stem = f"{stem}_average"

        def _retheme(theme_key: str) -> None:
            theme_name = _key_to_theme.get(theme_key, "Light Mode")
            self._is_copying = True
            try:
                self.cbb_theme.blockSignals(True)
                set_combo_by_data_or_text(self.cbb_theme, theme_name)
                self._apply_plot_style()
                self._plot()
                self.canvas.draw()
            finally:
                self.cbb_theme.blockSignals(False)
                self._is_copying = False

        dialog = VFigureExportDialog(
            self.canvas,
            default_filename_stem=stem,
            default_theme_key=default_theme_key,
            current_theme_key=current_theme_key,
            retheme_callback=_retheme,
            title_key="Export Figure",
            parent=self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._flash_export_feedback()

    def _flash_export_feedback(self) -> None:
        """Provide 1-second visual checkmark feedback on export button."""
        self.btn_export.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_export_feedback)

    def _reset_export_feedback(self) -> None:
        try:
            from spectroview.view.theme import ThemeManager

            icon_color = (
                ThemeManager.instance().icon_color if ThemeManager.instance() else None
            )
            self.btn_export.setIcon(Icons.export(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def _update_norm_button_style(self):
        """Update norm toggle button styling based on current theme tokens."""
        tok = current_tokens()
        self.btn_norm.setStyleSheet(
            f"QToolButton#btn_norm:checked {{ background-color: {tok.warning_tint}; border: 1px solid {tok.warning}; }}"
        )

    def apply_global_theme(self, global_theme: str):
        """Update SpectraViewer's icons based on the global application theme, independently of the plot theme."""
        tok = current_tokens()
        icon_color = tok.text_primary
        self._update_norm_button_style()
        if hasattr(self, "btn_rescale"):
            self.btn_rescale.setIcon(Icons.rescale(color=icon_color))
            self.btn_zoom.setIcon(Icons.zoom(color=icon_color))
            self.btn_baseline.setIcon(Icons.baseline(color=icon_color))
            self.btn_peak.setIcon(Icons.peak(color=icon_color))
            self.btn_norm.setIcon(Icons.norm(color=icon_color))
            self.btn_bestfit.setIcon(Icons.bestfit(color=icon_color))
            self.btn_legend.setIcon(Icons.legend(color=icon_color))
            self.btn_copy.setIcon(Icons.copy(color=icon_color))
            self.btn_export.setIcon(Icons.export(color=icon_color))
            self.btn_options.setIcon(Icons.settings(color=icon_color))
            self.btn_heatmap.setIcon(Icons.map_2d(color=icon_color))
            self.btn_3d.setIcon(Icons.view_3d(color=icon_color))

        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setStyleSheet(
                f"font-size: 11px; padding: 0px 4px; color: {tok.text_secondary};"
            )

        if hasattr(self, "btn_yscale_log"):
            self.btn_yscale_log.setIcon(Icons.log_scale(color=icon_color))

        if hasattr(self, "btn_average"):
            self.btn_average.setIcon(Icons.average(color=icon_color))

        if hasattr(self, "btn_eraser"):
            self.btn_eraser.setIcon(Icons.eraser(color=icon_color))
            self.btn_erase_undo.setIcon(Icons.undo(color=icon_color))
            self.btn_erase_validate.setIcon(Icons.check(color=icon_color))

        if hasattr(self, "canvas_card") and getattr(self, "figure", None) is not None:
            from matplotlib.colors import to_hex
            fig_hex = to_hex(self.figure.patch.get_facecolor())
            self.canvas_card.setStyleSheet(
                f"QFrame#canvasCard {{ background-color: {fig_hex}; border: 1px solid {tok.border}; border-radius: 8px; }}"
            )
