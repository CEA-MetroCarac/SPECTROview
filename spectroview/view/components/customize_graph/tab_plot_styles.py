# spectroview/view/components/customize_graph/tab_plot_styles.py
"""Plot Style and Fitting tab: style options, unified error bars, trendline equations, and histogram controls."""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import (
    bind_combo_items,
    bind_header_labels,
    bind_text,
    bind_title,
    bind_tooltip,
    combo_data_or_text,
    on_language_changed,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.view.components.customize_graph.common import (
    create_scrollable_container,
    highlight_group_style,
)
from spectroview.view.theme import Icons

_ERROR_BAR_STYLES = ("point", "line", "bar", "errorbar")


class TabPlotStyles(QWidget):
    """Category 6: Plot Style & Fitting."""

    KEYWORDS = [
        "plot style", "style", "options", "point", "scatter", "dodge",
        "join", "wafer", "statistics", "wafer stats", "error bar",
        "error bars", "capsize", "sd", "sem", "ci95", "std dev",
        "trendline", "fit", "fitting", "polynomial", "order", "anchor",
        "equation", "r2", "r-squared", "copy", "histogram", "bins",
        "kde", "step", "filled", "smoothing", "smooth", "2dmap", "2d map",
        "heatmap", "interpolation", "bilinear",
    ]

    def __init__(self, graph_widget: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.graph_widget = graph_widget
        self._setup_ui()
        self.load_settings()

    def switch_graph(self, graph_widget: QWidget) -> None:
        """Switch to a new graph widget and reload settings."""
        self.graph_widget = graph_widget
        self.load_settings()

    def _setup_ui(self) -> None:
        self._scroll, _container, layout = create_scrollable_container(self)

        # ───── Plot Style Options ─────
        self.grp_style_options = QGroupBox()
        bind_title(self.grp_style_options, "Plot Style Options:")
        opt_layout = QVBoxLayout(self.grp_style_options)
        opt_layout.setContentsMargins(8, 8, 8, 8)
        opt_layout.setSpacing(6)

        self._cb_join = QCheckBox()
        bind_text(self._cb_join, "Join data points (point plot)")
        bind_tooltip(self._cb_join, "Connect consecutive data points with line segments in point plot mode.")
        opt_layout.addWidget(self._cb_join)

        self._cb_dodge = QCheckBox()
        bind_text(self._cb_dodge, "Dodge overlapping points (point plot)")
        bind_tooltip(self._cb_dodge, "Separate overlapping data points along category intervals in point plot mode.")
        opt_layout.addWidget(self._cb_dodge)

        self._cb_dodge_scatter = QCheckBox()
        bind_text(self._cb_dodge_scatter, "Dodge overlapping points (scatter plot)")
        bind_tooltip(self._cb_dodge_scatter, "Slightly shift overlapping points horizontally to reduce visual overplotting.")
        opt_layout.addWidget(self._cb_dodge_scatter)

        self._cb_wafer_stats = QCheckBox()
        bind_text(self._cb_wafer_stats, "Show statistics summary (wafer plot)")
        bind_tooltip(self._cb_wafer_stats, "Display statistical summary overlay (Mean, Std Dev, Min, Max, Uniformity) for wafer maps.")
        opt_layout.addWidget(self._cb_wafer_stats)

        self._cb_heatmap_smoothing = QCheckBox()
        bind_text(self._cb_heatmap_smoothing, "Enable smoothing (2D map)")
        bind_tooltip(self._cb_heatmap_smoothing, "Apply bilinear interpolation smoothing to 2D map heatmaps.")
        opt_layout.addWidget(self._cb_heatmap_smoothing)

        layout.addWidget(self.grp_style_options)

        # ───── Error Bars (Unified) ─────
        self.grp_error_bars = QGroupBox()
        bind_title(self.grp_error_bars, "Error Bars:")
        eb_layout = QVBoxLayout(self.grp_error_bars)
        eb_layout.setContentsMargins(8, 8, 8, 8)
        eb_layout.setSpacing(6)

        self._cb_error_bar = QCheckBox()
        bind_text(self._cb_error_bar, "Show error bars (bar plot)")
        bind_tooltip(self._cb_error_bar, "Toggle error bar visibility on bar plots.")
        eb_layout.addWidget(self._cb_error_bar)

        eb_ctrl_row = QHBoxLayout()
        lbl_eb_type = QLabel()
        bind_text(lbl_eb_type, "Type:")
        bind_tooltip(lbl_eb_type, "Dispersion or confidence calculation for error bars (Std Dev, Std Error, or 95% Confidence Interval).")
        eb_ctrl_row.addWidget(lbl_eb_type)
        self.cbb_error_bar_type = QComboBox()
        self.cbb_error_bar_type.setMinimumWidth(130)
        self.cbb_error_bar_type.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        if self.cbb_error_bar_type.view():
            self.cbb_error_bar_type.view().setMinimumWidth(130)
        bind_tooltip(self.cbb_error_bar_type, "Dispersion or confidence calculation for error bars.")
        eb_ctrl_row.addWidget(self.cbb_error_bar_type)

        eb_ctrl_row.addSpacing(16)
        lbl_cap = QLabel()
        bind_text(lbl_cap, "Cap size:")
        bind_tooltip(lbl_cap, "Width of horizontal crossbars at error bar endpoints in points (pt).")
        eb_ctrl_row.addWidget(lbl_cap)
        self.spin_error_bar_capsize = QDoubleSpinBox()
        self.spin_error_bar_capsize.setRange(0.0, 20.0)
        self.spin_error_bar_capsize.setDecimals(1)
        self.spin_error_bar_capsize.setSingleStep(0.5)
        self.spin_error_bar_capsize.setValue(3.0)
        self.spin_error_bar_capsize.setMaximumWidth(70)
        bind_tooltip(self.spin_error_bar_capsize, "Width of horizontal crossbars at error bar endpoints in points (pt).")
        eb_ctrl_row.addWidget(self.spin_error_bar_capsize)

        eb_ctrl_row.addStretch()
        eb_layout.addLayout(eb_ctrl_row)
        layout.addWidget(self.grp_error_bars)

        # ───── Trendline Fitting (trendline style only) ─────
        self._trendline_group = QGroupBox()
        bind_title(self._trendline_group, "Trendline Fitting:")
        tl_layout = QVBoxLayout(self._trendline_group)
        tl_layout.setContentsMargins(8, 8, 8, 8)
        tl_layout.setSpacing(6)

        order_row = QHBoxLayout()
        lbl_ord = QLabel()
        bind_text(lbl_ord, "Polynomial order:")
        bind_tooltip(lbl_ord, "Degree of polynomial fit (1 = Linear, 2 = Quadratic, etc.).")
        order_row.addWidget(lbl_ord)
        self._spin_order = QSpinBox()
        self._spin_order.setRange(1, 10)
        self._spin_order.setValue(1)
        self._spin_order.setMaximumWidth(60)
        bind_tooltip(self._spin_order, "Degree of polynomial fit (1 = Linear, 2 = Quadratic, etc.).")
        order_row.addWidget(self._spin_order)
        lbl_recompute = QLabel()
        bind_text(lbl_recompute, "<i>(Apply to recompute equations)</i>")
        order_row.addWidget(lbl_recompute)
        order_row.addStretch()
        tl_layout.addLayout(order_row)

        self._anchor_grp = QGroupBox()
        bind_title(self._anchor_grp, "Anchor point")
        self._anchor_grp.setCheckable(True)
        self._anchor_grp.setChecked(False)
        bind_tooltip(self._anchor_grp, "Force polynomial fitted curve to pass through a specific fixed coordinate.")
        anchor_layout = QVBoxLayout(self._anchor_grp)
        anchor_layout.setContentsMargins(6, 6, 6, 6)
        anchor_layout.setSpacing(6)

        self._rb_origin = QRadioButton()
        bind_text(self._rb_origin, "Through origin (0, 0)")
        self._rb_origin.setChecked(True)
        bind_tooltip(self._rb_origin, "Force trendline curve through (0, 0).")
        self._rb_custom = QRadioButton()
        bind_text(self._rb_custom, "Custom point:")
        bind_tooltip(self._rb_custom, "Force trendline curve through custom (X₀, Y₀).")
        anchor_layout.addWidget(self._rb_origin)

        custom_row = QHBoxLayout()
        custom_row.addWidget(self._rb_custom)
        custom_row.addWidget(QLabel("X₀:"))
        self._spin_ax = QDoubleSpinBox()
        self._spin_ax.setRange(-999999, 999999)
        self._spin_ax.setValue(0.0)
        self._spin_ax.setMaximumWidth(90)
        bind_tooltip(self._spin_ax, "Fixed X anchor coordinate.")
        custom_row.addWidget(self._spin_ax)
        custom_row.addWidget(QLabel("Y₀:"))
        self._spin_ay = QDoubleSpinBox()
        self._spin_ay.setRange(-999999, 999999)
        self._spin_ay.setValue(0.0)
        self._spin_ay.setMaximumWidth(90)
        bind_tooltip(self._spin_ay, "Fixed Y anchor coordinate.")
        custom_row.addWidget(self._spin_ay)
        custom_row.addStretch()
        anchor_layout.addLayout(custom_row)

        self._rb_origin.toggled.connect(lambda on: self._spin_ax.setEnabled(not on))
        self._rb_origin.toggled.connect(lambda on: self._spin_ay.setEnabled(not on))
        self._spin_ax.setEnabled(False)
        self._spin_ay.setEnabled(False)
        tl_layout.addWidget(self._anchor_grp)

        self._cb_trendline_ci = QCheckBox()
        bind_text(self._cb_trendline_ci, "Show 95% confidence band")
        tl_layout.addWidget(self._cb_trendline_ci)

        self._cb_trendline_eq_box = QCheckBox()
        bind_text(self._cb_trendline_eq_box, "Show equation box on plot")
        tl_layout.addWidget(self._cb_trendline_eq_box)

        eq_header_row = QHBoxLayout()
        lbl_eq = QLabel()
        bind_text(lbl_eq, "Fit Equation(s):")
        eq_header_row.addWidget(lbl_eq)
        self._btn_copy_eq = QPushButton()
        bind_text(self._btn_copy_eq, "Copy")
        self._btn_copy_eq.setIcon(Icons.copy())
        self._btn_copy_eq.setMaximumWidth(80)
        bind_tooltip(self._btn_copy_eq, "Copy fit equations and R² coefficients to clipboard.")
        self._btn_copy_eq.clicked.connect(self._copy_equations)
        eq_header_row.addStretch()
        eq_header_row.addWidget(self._btn_copy_eq)
        tl_layout.addLayout(eq_header_row)

        self._eq_table = QTableWidget(0, 3)
        bind_header_labels(self._eq_table, ["Group", "Equation", "R²"])
        self._eq_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._eq_table.setMinimumHeight(90)
        tl_layout.addWidget(self._eq_table)

        layout.addWidget(self._trendline_group)

        # ───── Histogram Settings (histogram style only) ─────
        self._histogram_group = QGroupBox()
        bind_title(self._histogram_group, "Histogram Settings:")
        hist_layout = QVBoxLayout(self._histogram_group)
        hist_layout.setContentsMargins(8, 8, 8, 8)
        hist_layout.setSpacing(6)

        bins_row = QHBoxLayout()
        lbl_bins = QLabel()
        bind_text(lbl_bins, "Bins count:")
        bind_tooltip(lbl_bins, "Number of equal-width bins used to partition the data range.")
        bins_row.addWidget(lbl_bins)
        self._spin_bins = QSpinBox()
        self._spin_bins.setRange(2, 500)
        self._spin_bins.setSingleStep(10)
        self._spin_bins.setValue(20)
        self._spin_bins.setMaximumWidth(80)
        bind_tooltip(self._spin_bins, "Number of equal-width bins used to partition the data range.")
        bins_row.addWidget(self._spin_bins)
        bins_row.addStretch()
        hist_layout.addLayout(bins_row)

        self._cb_kde = QCheckBox()
        bind_text(self._cb_kde, "Overlay KDE density curve")
        bind_tooltip(self._cb_kde, "Plot a smooth Gaussian Kernel Density Estimate curve alongside bars.")
        hist_layout.addWidget(self._cb_kde)

        step_row = QHBoxLayout()
        lbl_fill = QLabel()
        bind_text(lbl_fill, "Fill style:")
        bind_tooltip(lbl_fill, "Bar appearance: solid filled bars or outline step style.")
        step_row.addWidget(lbl_fill)
        self._rb_filled = QRadioButton()
        bind_text(self._rb_filled, "Filled")
        bind_tooltip(self._rb_filled, "Render histogram with solid filled bars.")
        self._rb_step = QRadioButton()
        bind_text(self._rb_step, "Step (outline)")
        bind_tooltip(self._rb_step, "Render histogram with outline step boundary.")
        self._rb_filled.setChecked(True)
        step_row.addWidget(self._rb_filled)
        step_row.addWidget(self._rb_step)
        step_row.addStretch()
        hist_layout.addLayout(step_row)

        hist_flags = QHBoxLayout()
        self._cb_hist_density = QCheckBox()
        bind_text(self._cb_hist_density, "Density")
        hist_flags.addWidget(self._cb_hist_density)
        self._cb_hist_stacked = QCheckBox()
        bind_text(self._cb_hist_stacked, "Stacked")
        hist_flags.addWidget(self._cb_hist_stacked)
        self._cb_hist_cumulative = QCheckBox()
        bind_text(self._cb_hist_cumulative, "Cumulative")
        hist_flags.addWidget(self._cb_hist_cumulative)
        hist_flags.addStretch()
        hist_layout.addLayout(hist_flags)

        layout.addWidget(self._histogram_group)

        # ───── Bar Options ─────
        self._bar_group = QGroupBox()
        bind_title(self._bar_group, "Bar Settings:")
        bar_l = QHBoxLayout(self._bar_group)
        self._cb_bar_stacked = QCheckBox()
        bind_text(self._cb_bar_stacked, "Stacked")
        bar_l.addWidget(self._cb_bar_stacked)
        self._cb_bar_horizontal = QCheckBox()
        bind_text(self._cb_bar_horizontal, "Horizontal")
        bar_l.addWidget(self._cb_bar_horizontal)
        lbl_bw = QLabel()
        bind_text(lbl_bw, "Width:")
        bar_l.addWidget(lbl_bw)
        self._spin_bar_width = QDoubleSpinBox()
        self._spin_bar_width.setRange(0.1, 1.5)
        self._spin_bar_width.setSingleStep(0.1)
        self._spin_bar_width.setValue(0.8)
        bar_l.addWidget(self._spin_bar_width)
        bar_l.addStretch()
        layout.addWidget(self._bar_group)

        # ───── Box Options ─────
        self._box_group = QGroupBox()
        bind_title(self._box_group, "Box Plot Settings:")
        box_l = QHBoxLayout(self._box_group)
        self._cb_box_notch = QCheckBox()
        bind_text(self._cb_box_notch, "Notched median")
        box_l.addWidget(self._cb_box_notch)
        self._cb_box_fliers = QCheckBox()
        bind_text(self._cb_box_fliers, "Show outliers")
        self._cb_box_fliers.setChecked(True)
        box_l.addWidget(self._cb_box_fliers)
        box_l.addStretch()
        layout.addWidget(self._box_group)

        # ───── Violin Options ─────
        self._violin_group = QGroupBox()
        bind_title(self._violin_group, "Violin Settings:")
        vio_l = QHBoxLayout(self._violin_group)
        self._cb_violin_box = QCheckBox()
        bind_text(self._cb_violin_box, "Show inner quartiles")
        self._cb_violin_box.setChecked(True)
        vio_l.addWidget(self._cb_violin_box)
        vio_l.addStretch()
        layout.addWidget(self._violin_group)

        # ───── KDE Options ─────
        self._kde_group = QGroupBox()
        bind_title(self._kde_group, "Density (KDE) Settings:")
        kde_l = QHBoxLayout(self._kde_group)
        self._cb_kde_fill = QCheckBox()
        bind_text(self._cb_kde_fill, "Fill under curve")
        self._cb_kde_fill.setChecked(True)
        kde_l.addWidget(self._cb_kde_fill)
        lbl_bw_adj = QLabel()
        bind_text(lbl_bw_adj, "Bandwidth scale:")
        kde_l.addWidget(lbl_bw_adj)
        self._spin_kde_bw = QDoubleSpinBox()
        self._spin_kde_bw.setRange(0.1, 5.0)
        self._spin_kde_bw.setSingleStep(0.1)
        self._spin_kde_bw.setValue(1.0)
        kde_l.addWidget(self._spin_kde_bw)
        kde_l.addStretch()
        layout.addWidget(self._kde_group)

        # ───── ECDF Options ─────
        self._ecdf_group = QGroupBox()
        bind_title(self._ecdf_group, "ECDF Settings:")
        ecdf_l = QHBoxLayout(self._ecdf_group)
        self._cb_ecdf_comp = QCheckBox()
        bind_text(self._cb_ecdf_comp, "Complementary (1 - F(x))")
        ecdf_l.addWidget(self._cb_ecdf_comp)
        ecdf_l.addStretch()
        layout.addWidget(self._ecdf_group)

        # ───── Strip Options ─────
        self._strip_group = QGroupBox()
        bind_title(self._strip_group, "Strip Settings:")
        strip_l = QHBoxLayout(self._strip_group)
        lbl_jit = QLabel()
        bind_text(lbl_jit, "Jitter:")
        strip_l.addWidget(lbl_jit)
        self._spin_strip_jitter = QDoubleSpinBox()
        self._spin_strip_jitter.setRange(0.0, 0.5)
        self._spin_strip_jitter.setSingleStep(0.05)
        self._spin_strip_jitter.setValue(0.2)
        strip_l.addWidget(self._spin_strip_jitter)
        strip_l.addStretch()
        layout.addWidget(self._strip_group)

        # ───── Step Options ─────
        self._step_group = QGroupBox()
        bind_title(self._step_group, "Step Settings:")
        step_l = QHBoxLayout(self._step_group)
        lbl_sw = QLabel()
        bind_text(lbl_sw, "Alignment:")
        step_l.addWidget(lbl_sw)
        self._combo_step_where = QComboBox()
        bind_combo_items(self._combo_step_where, [("Mid", "mid"), ("Pre", "pre"), ("Post", "post")])
        step_l.addWidget(self._combo_step_where)
        self._cb_step_fill = QCheckBox()
        bind_text(self._cb_step_fill, "Fill under curve")
        step_l.addWidget(self._cb_step_fill)
        step_l.addStretch()
        layout.addWidget(self._step_group)

        # ───── Errorbar Explicit Columns ─────
        self._errorbar_cols_group = QGroupBox()
        bind_title(self._errorbar_cols_group, "Error Bar Columns:")
        ebc_l = QHBoxLayout(self._errorbar_cols_group)
        lbl_ye = QLabel()
        bind_text(lbl_ye, "Y error:")
        ebc_l.addWidget(lbl_ye)
        self._combo_yerr_col = QComboBox()
        ebc_l.addWidget(self._combo_yerr_col)
        lbl_xe = QLabel()
        bind_text(lbl_xe, "X error:")
        ebc_l.addWidget(lbl_xe)
        self._combo_xerr_col = QComboBox()
        ebc_l.addWidget(self._combo_xerr_col)
        self._cb_eb_connect = QCheckBox()
        bind_text(self._cb_eb_connect, "Connect points")
        self._cb_eb_connect.setChecked(True)
        ebc_l.addWidget(self._cb_eb_connect)
        ebc_l.addStretch()
        layout.addWidget(self._errorbar_cols_group)

        # ───── Waterfall Options ─────
        self._waterfall_group = QGroupBox()
        bind_title(self._waterfall_group, "Waterfall Settings:")
        wf_l = QHBoxLayout(self._waterfall_group)
        lbl_wfo = QLabel()
        bind_text(lbl_wfo, "Offset (0 = auto):")
        wf_l.addWidget(lbl_wfo)
        self._spin_waterfall_offset = QDoubleSpinBox()
        self._spin_waterfall_offset.setRange(0.0, 1e6)
        self._spin_waterfall_offset.setDecimals(2)
        wf_l.addWidget(self._spin_waterfall_offset)
        self._cb_waterfall_fill = QCheckBox()
        bind_text(self._cb_waterfall_fill, "Fill under curves")
        wf_l.addWidget(self._cb_waterfall_fill)
        wf_l.addStretch()
        layout.addWidget(self._waterfall_group)

        # ───── Hist2D Options ─────
        self._hist2d_group = QGroupBox()
        bind_title(self._hist2d_group, "2D Histogram Settings:")
        h2_l = QHBoxLayout(self._hist2d_group)
        lbl_h2b = QLabel()
        bind_text(lbl_h2b, "Bins:")
        h2_l.addWidget(lbl_h2b)
        self._spin_hist2d_bins = QSpinBox()
        self._spin_hist2d_bins.setRange(2, 500)
        self._spin_hist2d_bins.setValue(30)
        h2_l.addWidget(self._spin_hist2d_bins)
        lbl_h2m = QLabel()
        bind_text(lbl_h2m, "Mode:")
        h2_l.addWidget(lbl_h2m)
        self._combo_hist2d_mode = QComboBox()
        bind_combo_items(self._combo_hist2d_mode, [("Rectangular", "rect"), ("Hexbin", "hexbin")])
        h2_l.addWidget(self._combo_hist2d_mode)
        h2_l.addStretch()
        layout.addWidget(self._hist2d_group)

        # ───── Contour Options ─────
        self._contour_group = QGroupBox()
        bind_title(self._contour_group, "Contour Settings:")
        ct_l = QHBoxLayout(self._contour_group)
        lbl_ctl = QLabel()
        bind_text(lbl_ctl, "Levels:")
        ct_l.addWidget(lbl_ctl)
        self._spin_contour_levels = QSpinBox()
        self._spin_contour_levels.setRange(2, 200)
        self._spin_contour_levels.setValue(12)
        ct_l.addWidget(self._spin_contour_levels)
        self._cb_contour_filled = QCheckBox()
        bind_text(self._cb_contour_filled, "Filled")
        self._cb_contour_filled.setChecked(True)
        ct_l.addWidget(self._cb_contour_filled)
        self._cb_contour_labels = QCheckBox()
        bind_text(self._cb_contour_labels, "Contour labels")
        ct_l.addWidget(self._cb_contour_labels)
        ct_l.addStretch()
        layout.addWidget(self._contour_group)

        # ───── Correlation Matrix Options ─────
        self._corr_group = QGroupBox()
        bind_title(self._corr_group, "Correlation Matrix Settings:")
        cm_l = QHBoxLayout(self._corr_group)
        lbl_cmm = QLabel()
        bind_text(lbl_cmm, "Method:")
        cm_l.addWidget(lbl_cmm)
        self._combo_corr_method = QComboBox()
        bind_combo_items(
            self._combo_corr_method,
            [("Pearson", "pearson"), ("Spearman", "spearman"), ("Kendall", "kendall")],
        )
        cm_l.addWidget(self._combo_corr_method)
        self._cb_corr_annotate = QCheckBox()
        bind_text(self._cb_corr_annotate, "Annotate values")
        self._cb_corr_annotate.setChecked(True)
        cm_l.addWidget(self._cb_corr_annotate)
        cm_l.addStretch()
        layout.addWidget(self._corr_group)

        layout.addStretch()
        on_language_changed(self, self._retranslate_error_bar_types)

    def _refresh_equation_table(self) -> None:
        equations = getattr(self.graph_widget, "trendline_equations", [])
        self._eq_table.setRowCount(len(equations))
        for row, entry in enumerate(equations):
            self._eq_table.setItem(row, 0, QTableWidgetItem(str(entry.get("label", ""))))
            self._eq_table.setItem(row, 1, QTableWidgetItem(str(entry.get("equation", ""))))
            self._eq_table.setItem(row, 2, QTableWidgetItem(str(entry.get("r2", ""))))
        self._eq_table.resizeColumnsToContents()

    def _copy_equations(self) -> None:
        equations = getattr(self.graph_widget, "trendline_equations", [])
        if not equations:
            return
        lines = [f"{tr('Group')}\t{tr('Equation')}\tR²"]
        for entry in equations:
            lines.append(f"{entry.get('label', '')}\t{entry.get('equation', '')}\t{entry.get('r2', '')}")
        QApplication.clipboard().setText("\n".join(lines))

    def _retranslate_error_bar_types(self) -> None:
        style = getattr(self.graph_widget, "plot_style", "")
        if style not in _ERROR_BAR_STYLES:
            return
        current_value = self.cbb_error_bar_type.currentData() if self.cbb_error_bar_type.count() else None
        is_bar = (style == "bar")
        labels = [
            (tr("Std. Dev."), "sd"),
            (tr("Std. Error"), "sem"),
            (tr("95% CI"), "ci95"),
        ]
        if not is_bar:
            labels = [(tr("None"), "none")] + labels
        self.cbb_error_bar_type.blockSignals(True)
        try:
            self.cbb_error_bar_type.clear()
            for text, value in labels:
                self.cbb_error_bar_type.addItem(text, value)
            idx = self.cbb_error_bar_type.findData(current_value)
            self.cbb_error_bar_type.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self.cbb_error_bar_type.blockSignals(False)

    def _load_error_bar_settings(self) -> None:
        style = getattr(self.graph_widget, "plot_style", "")
        self.grp_error_bars.setVisible(style in _ERROR_BAR_STYLES)
        if style not in _ERROR_BAR_STYLES:
            return

        is_bar = (style == "bar")
        self._cb_error_bar.setVisible(is_bar)
        self._cb_error_bar.setChecked(getattr(self.graph_widget, "show_bar_plot_error_bar", True))

        labels = [
            (tr("Std. Dev."), "sd"),
            (tr("Std. Error"), "sem"),
            (tr("95% CI"), "ci95"),
        ]
        if not is_bar:
            labels = [(tr("None"), "none")] + labels
        current_value = (
            getattr(self.graph_widget, "bar_error_bar_type", "sd") if is_bar
            else getattr(self.graph_widget, "error_bar_type", "ci95")
        )

        self.cbb_error_bar_type.blockSignals(True)
        try:
            self.cbb_error_bar_type.clear()
            for text, value in labels:
                self.cbb_error_bar_type.addItem(text, value)
            idx = self.cbb_error_bar_type.findData(current_value)
            self.cbb_error_bar_type.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self.cbb_error_bar_type.blockSignals(False)

        self.spin_error_bar_capsize.setValue(getattr(self.graph_widget, "error_bar_capsize", 3.0))

    def load_settings(self) -> None:
        """Load plot style options into controls from graph widget."""
        gw = self.graph_widget
        style = getattr(gw, "plot_style", "")

        # Style options
        self._cb_join.setChecked(getattr(gw, "join_for_point_plot", False))
        self._cb_dodge.setChecked(getattr(gw, "dodge_point_plot", True))
        self._cb_dodge_scatter.setChecked(getattr(gw, "dodge_scatter_plot", False))
        self._cb_wafer_stats.setChecked(getattr(gw, "wafer_stats", True))
        self._cb_heatmap_smoothing.setChecked(bool(getattr(gw, "heatmap_smoothing", False)))

        self._cb_join.setEnabled(style == "point")
        self._cb_dodge.setEnabled(style == "point")
        self._cb_dodge_scatter.setEnabled(style == "scatter")
        self._cb_wafer_stats.setEnabled(style == "wafer")
        self._cb_heatmap_smoothing.setEnabled(style == "2Dmap")

        # Error bars
        self._load_error_bar_settings()

        # Trendline
        is_trendline = (style == "trendline")
        self._trendline_group.setVisible(is_trendline)
        if is_trendline:
            self._spin_order.setValue(getattr(gw, "trendline_order", 1))
            self._cb_trendline_ci.setChecked(bool(getattr(gw, "trendline_show_ci", True)))
            self._cb_trendline_eq_box.setChecked(bool(getattr(gw, "trendline_show_eq_box", False)))
            anchor_on = getattr(gw, "trendline_anchor_enabled", False)
            self._anchor_grp.setChecked(anchor_on)
            origin = getattr(gw, "trendline_anchor_origin", True)
            self._rb_origin.setChecked(origin)
            self._rb_custom.setChecked(not origin)
            self._spin_ax.setValue(getattr(gw, "trendline_anchor_x", 0.0))
            self._spin_ay.setValue(getattr(gw, "trendline_anchor_y", 0.0))
            self._refresh_equation_table()

        # Histogram
        is_hist = (style == "histogram")
        self._histogram_group.setVisible(is_hist)
        if is_hist:
            self._spin_bins.setValue(getattr(gw, "hist_bins", 20))
            self._cb_kde.setChecked(getattr(gw, "hist_kde", False))
            step = getattr(gw, "hist_step", False)
            self._rb_step.setChecked(step)
            self._rb_filled.setChecked(not step)
            self._cb_hist_density.setChecked(bool(getattr(gw, "hist_density", False)))
            self._cb_hist_stacked.setChecked(bool(getattr(gw, "hist_stacked", False)))
            self._cb_hist_cumulative.setChecked(bool(getattr(gw, "hist_cumulative", False)))

        # Extended adaptive groups
        self._bar_group.setVisible(style == "bar")
        if style == "bar":
            self._cb_bar_stacked.setChecked(bool(getattr(gw, "bar_stacked", False)))
            self._cb_bar_horizontal.setChecked(bool(getattr(gw, "bar_horizontal", False)))
            self._spin_bar_width.setValue(float(getattr(gw, "bar_width", 0.8) or 0.8))

        self._box_group.setVisible(style == "box")
        if style == "box":
            self._cb_box_notch.setChecked(bool(getattr(gw, "box_notch", False)))
            self._cb_box_fliers.setChecked(bool(getattr(gw, "box_show_fliers", True)))

        self._violin_group.setVisible(style == "violin")
        if style == "violin":
            self._cb_violin_box.setChecked(bool(getattr(gw, "violin_show_box", True)))

        self._kde_group.setVisible(style == "kde")
        if style == "kde":
            self._cb_kde_fill.setChecked(bool(getattr(gw, "kde_fill", True)))
            self._spin_kde_bw.setValue(float(getattr(gw, "kde_bw_adjust", 1.0) or 1.0))

        self._ecdf_group.setVisible(style == "ecdf")
        if style == "ecdf":
            self._cb_ecdf_comp.setChecked(bool(getattr(gw, "ecdf_complementary", False)))

        self._strip_group.setVisible(style == "strip")
        if style == "strip":
            self._spin_strip_jitter.setValue(float(getattr(gw, "strip_jitter", 0.2)))

        self._step_group.setVisible(style == "step")
        if style == "step":
            set_combo_by_data_or_text(self._combo_step_where, getattr(gw, "step_where", "mid") or "mid")
            self._cb_step_fill.setChecked(bool(getattr(gw, "step_fill", False)))

        self._errorbar_cols_group.setVisible(style == "errorbar")
        if style == "errorbar":
            df = getattr(gw, "df", None)
            cols = list(df.columns) if df is not None else []
            for combo, attr in ((self._combo_yerr_col, "yerr_col"), (self._combo_xerr_col, "xerr_col")):
                combo.blockSignals(True)
                combo.clear()
                combo.addItem(tr("None"), "")
                for col in cols:
                    combo.addItem(str(col), str(col))
                set_combo_by_data_or_text(combo, getattr(gw, attr, None) or "")
                combo.blockSignals(False)
            self._cb_eb_connect.setChecked(bool(getattr(gw, "errorbar_connect", True)))

        self._waterfall_group.setVisible(style == "waterfall")
        if style == "waterfall":
            self._spin_waterfall_offset.setValue(float(getattr(gw, "waterfall_offset", 0.0) or 0.0))
            self._cb_waterfall_fill.setChecked(bool(getattr(gw, "waterfall_fill", False)))

        self._hist2d_group.setVisible(style == "hist2d")
        if style == "hist2d":
            self._spin_hist2d_bins.setValue(int(getattr(gw, "hist2d_bins", 30) or 30))
            set_combo_by_data_or_text(self._combo_hist2d_mode, getattr(gw, "hist2d_mode", "rect") or "rect")

        self._contour_group.setVisible(style == "contour")
        if style == "contour":
            self._spin_contour_levels.setValue(int(getattr(gw, "contour_levels", 12) or 12))
            self._cb_contour_filled.setChecked(bool(getattr(gw, "contour_filled", True)))
            self._cb_contour_labels.setChecked(bool(getattr(gw, "contour_labels", False)))

        self._corr_group.setVisible(style == "corr_matrix")
        if style == "corr_matrix":
            set_combo_by_data_or_text(self._combo_corr_method, getattr(gw, "corr_method", "pearson") or "pearson")
            self._cb_corr_annotate.setChecked(bool(getattr(gw, "corr_annotate", True)))

    def apply_settings(self, replot: bool = False) -> dict:
        """Write controls back to graph widget, returning changed property dict."""
        gw = self.graph_widget
        style = getattr(gw, "plot_style", "")

        gw.join_for_point_plot = self._cb_join.isChecked()
        gw.dodge_point_plot = self._cb_dodge.isChecked()
        gw.dodge_scatter_plot = self._cb_dodge_scatter.isChecked()
        gw.wafer_stats = self._cb_wafer_stats.isChecked()
        gw.heatmap_smoothing = self._cb_heatmap_smoothing.isChecked()

        gw.show_bar_plot_error_bar = self._cb_error_bar.isChecked()
        if style == "bar":
            gw.bar_error_bar_type = self.cbb_error_bar_type.currentData()
        elif style in ("point", "line", "errorbar"):
            gw.error_bar_type = self.cbb_error_bar_type.currentData()
        gw.error_bar_capsize = self.spin_error_bar_capsize.value()

        props = {
            "join_for_point_plot": gw.join_for_point_plot,
            "dodge_point_plot": gw.dodge_point_plot,
            "dodge_scatter_plot": gw.dodge_scatter_plot,
            "wafer_stats": gw.wafer_stats,
            "heatmap_smoothing": gw.heatmap_smoothing,
            "show_bar_plot_error_bar": gw.show_bar_plot_error_bar,
            "error_bar_capsize": gw.error_bar_capsize,
        }
        if style == "bar":
            gw.bar_stacked = self._cb_bar_stacked.isChecked()
            gw.bar_horizontal = self._cb_bar_horizontal.isChecked()
            gw.bar_width = self._spin_bar_width.value()
            props["bar_error_bar_type"] = gw.bar_error_bar_type
            props.update({"bar_stacked": gw.bar_stacked, "bar_horizontal": gw.bar_horizontal, "bar_width": gw.bar_width})
        elif style in ("point", "line", "errorbar"):
            props["error_bar_type"] = gw.error_bar_type

        if style == "box":
            gw.box_notch = self._cb_box_notch.isChecked()
            gw.box_show_fliers = self._cb_box_fliers.isChecked()
            props.update({"box_notch": gw.box_notch, "box_show_fliers": gw.box_show_fliers})

        if style == "violin":
            gw.violin_show_box = self._cb_violin_box.isChecked()
            props["violin_show_box"] = gw.violin_show_box

        if style == "kde":
            gw.kde_fill = self._cb_kde_fill.isChecked()
            gw.kde_bw_adjust = self._spin_kde_bw.value()
            props.update({"kde_fill": gw.kde_fill, "kde_bw_adjust": gw.kde_bw_adjust})

        if style == "ecdf":
            gw.ecdf_complementary = self._cb_ecdf_comp.isChecked()
            props["ecdf_complementary"] = gw.ecdf_complementary

        if style == "strip":
            gw.strip_jitter = self._spin_strip_jitter.value()
            props["strip_jitter"] = gw.strip_jitter

        if style == "step":
            gw.step_where = combo_data_or_text(self._combo_step_where) or "mid"
            gw.step_fill = self._cb_step_fill.isChecked()
            props.update({"step_where": gw.step_where, "step_fill": gw.step_fill})

        if style == "errorbar":
            ye = combo_data_or_text(self._combo_yerr_col)
            xe = combo_data_or_text(self._combo_xerr_col)
            gw.yerr_col = ye or None
            gw.xerr_col = xe or None
            gw.errorbar_connect = self._cb_eb_connect.isChecked()
            props.update({"yerr_col": gw.yerr_col, "xerr_col": gw.xerr_col, "errorbar_connect": gw.errorbar_connect})

        if style == "waterfall":
            gw.waterfall_offset = self._spin_waterfall_offset.value()
            gw.waterfall_fill = self._cb_waterfall_fill.isChecked()
            props.update({"waterfall_offset": gw.waterfall_offset, "waterfall_fill": gw.waterfall_fill})

        if style == "hist2d":
            gw.hist2d_bins = self._spin_hist2d_bins.value()
            gw.hist2d_mode = combo_data_or_text(self._combo_hist2d_mode) or "rect"
            props.update({"hist2d_bins": gw.hist2d_bins, "hist2d_mode": gw.hist2d_mode})

        if style == "contour":
            gw.contour_levels = self._spin_contour_levels.value()
            gw.contour_filled = self._cb_contour_filled.isChecked()
            gw.contour_labels = self._cb_contour_labels.isChecked()
            props.update({
                "contour_levels": gw.contour_levels,
                "contour_filled": gw.contour_filled,
                "contour_labels": gw.contour_labels,
            })

        if style == "corr_matrix":
            gw.corr_method = combo_data_or_text(self._combo_corr_method) or "pearson"
            gw.corr_annotate = self._cb_corr_annotate.isChecked()
            props.update({"corr_method": gw.corr_method, "corr_annotate": gw.corr_annotate})

        if style == "trendline":
            gw.trendline_order = self._spin_order.value()
            gw.trendline_show_ci = self._cb_trendline_ci.isChecked()
            gw.trendline_show_eq_box = self._cb_trendline_eq_box.isChecked()
            gw.trendline_anchor_enabled = self._anchor_grp.isChecked()
            gw.trendline_anchor_origin = self._rb_origin.isChecked()
            gw.trendline_anchor_x = self._spin_ax.value()
            gw.trendline_anchor_y = self._spin_ay.value()
            props.update({
                "trendline_order": gw.trendline_order,
                "trendline_show_ci": gw.trendline_show_ci,
                "trendline_show_eq_box": gw.trendline_show_eq_box,
                "trendline_anchor_enabled": gw.trendline_anchor_enabled,
                "trendline_anchor_origin": gw.trendline_anchor_origin,
                "trendline_anchor_x": gw.trendline_anchor_x,
                "trendline_anchor_y": gw.trendline_anchor_y,
            })

        if style == "histogram":
            gw.hist_bins = self._spin_bins.value()
            gw.hist_kde = self._cb_kde.isChecked()
            gw.hist_step = self._rb_step.isChecked()
            gw.hist_density = self._cb_hist_density.isChecked()
            gw.hist_stacked = self._cb_hist_stacked.isChecked()
            gw.hist_cumulative = self._cb_hist_cumulative.isChecked()
            props.update({
                "hist_bins": gw.hist_bins,
                "hist_kde": gw.hist_kde,
                "hist_step": gw.hist_step,
                "hist_density": gw.hist_density,
                "hist_stacked": gw.hist_stacked,
                "hist_cumulative": gw.hist_cumulative,
            })

        if replot:
            if getattr(gw, "df", None) is not None:
                gw.plot(gw.df)
            if style == "trendline":
                self._refresh_equation_table()

        return props

    # Alias for existing test calls
    _apply = apply_settings

    def highlight_search(self, query: str) -> None:
        """Highlight matching groupboxes based on search query."""
        q = query.strip().lower()
        self.grp_style_options.setStyleSheet("")
        self.grp_error_bars.setStyleSheet("")
        self._trendline_group.setStyleSheet("")
        self._histogram_group.setStyleSheet("")

        if not q:
            return

        opt_terms = [
            "join", "dodge", "wafer", "stats", "point", "scatter",
            "smooth", "smoothing", "2dmap", "2d map", "heatmap", "interpolation", "bilinear",
        ]
        eb_terms = ["error", "error bar", "error bars", "capsize", "sd", "sem", "ci95", "std dev"]
        tl_terms = ["trendline", "fit", "fitting", "polynomial", "order", "anchor", "origin", "equation", "r2", "r-squared"]
        hist_terms = ["histogram", "bins", "kde", "density", "step", "filled"]

        first_match: Optional[QWidget] = None
        if any(t in q or q in t for t in opt_terms):
            self.grp_style_options.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self.grp_style_options

        if any(t in q or q in t for t in eb_terms):
            self.grp_error_bars.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self.grp_error_bars

        if any(t in q or q in t for t in tl_terms):
            self._trendline_group.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self._trendline_group

        if any(t in q or q in t for t in hist_terms):
            self._histogram_group.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self._histogram_group

        if first_match:
            self._scroll.ensureWidgetVisible(first_match, 0, 30)

