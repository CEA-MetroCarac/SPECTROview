# spectroview/view/components/customize_graph/tab_general.py
"""General tab: figure theme, grid lines, label rotation, typography font sizes, and data sorting."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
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
from spectroview.model.graphs.graph_style import apply_style_dict
from spectroview.model.graphs.style_presets import STYLE_PRESET_NAMES, get_style_preset
from spectroview.view.components.customize_graph.common import (
    create_scrollable_container,
    highlight_group_style,
)
from spectroview.view.components.customize_graph.spin_widgets import PlaceholderDoubleSpinBox
from spectroview.view.theme import current_tokens

_DEFAULT_TITLE_FONTSIZE = 12
_DEFAULT_AXIS_LABEL_FONTSIZE = 12
_DEFAULT_TICK_FONTSIZE = 9
_DEFAULT_COLORBAR_FONTSIZE = 10
_UNSET = -999999.0


class TabGeneral(QWidget):
    """Category 1: General & Typography."""

    KEYWORDS = [
        "general", "preset", "style preset", "theme", "dark", "light", "figure theme", "grid",
        "rotation", "x label rotation", "angle", "font", "fonts",
        "font size", "size", "typography", "title", "title font",
        "axis label", "tick label", "colorbar", "colorbar font",
        "sort", "sorting", "order", "intelligent sorting", "data sorting",
    ]

    def __init__(self, graph_widget: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.graph_widget = graph_widget
        self._preset_applier: Optional[Callable[[str], None]] = None
        self._setup_ui()
        self.load_settings()

    def set_preset_applier(self, applier: Optional[Callable[[str], None]]) -> None:
        """Register a parent-dialog callback that applies a preset and syncs all tabs."""
        self._preset_applier = applier

    def switch_graph(self, graph_widget: QWidget) -> None:
        """Switch to a new graph widget and reload settings."""
        self.graph_widget = graph_widget
        self.load_settings()

    def _setup_ui(self) -> None:
        self._scroll, _container, layout = create_scrollable_container(self)

        # ───── Style Preset ─────
        self.grp_preset = QGroupBox()
        bind_title(self.grp_preset, "Style preset:")
        preset_row = QHBoxLayout(self.grp_preset)
        preset_row.setContentsMargins(8, 8, 8, 8)
        preset_row.setSpacing(6)
        self._combo_style_preset = QComboBox()
        preset_items = [("Custom / Keep current", "")] + [
            (name.replace("_", " ").title(), name) for name in STYLE_PRESET_NAMES
        ]
        bind_combo_items(self._combo_style_preset, preset_items)
        self._combo_style_preset.setMinimumWidth(160)
        bind_tooltip(self._combo_style_preset, "Choose a built-in scientific style preset and click Apply Preset.")
        self._combo_style_preset.currentIndexChanged.connect(self._on_preset_combo_changed)
        preset_row.addWidget(self._combo_style_preset)
        self._btn_apply_preset = QPushButton()
        bind_text(self._btn_apply_preset, "Apply Preset")
        bind_tooltip(self._btn_apply_preset, "Apply the selected built-in preset's theme, palette, fonts, grid, and line defaults.")
        self._btn_apply_preset.clicked.connect(self._on_apply_preset_clicked)
        preset_row.addWidget(self._btn_apply_preset)
        preset_row.addStretch()
        layout.addWidget(self.grp_preset)

        # ───── Display & Grid ─────
        self.grp_display = QGroupBox()
        bind_title(self.grp_display, "Display & Grid:")
        display_layout = QVBoxLayout(self.grp_display)
        display_layout.setContentsMargins(8, 8, 8, 8)
        display_layout.setSpacing(6)

        grid_row = QHBoxLayout()
        self._cb_grid = QCheckBox()
        bind_text(self._cb_grid, "Show grid lines")
        bind_tooltip(self._cb_grid, "Toggle Cartesian grid lines on the plot canvas (G key shortcut).")
        grid_row.addWidget(self._cb_grid)
        grid_row.addStretch()
        display_layout.addLayout(grid_row)

        theme_row = QHBoxLayout()
        lbl_figure_theme = QLabel()
        bind_text(lbl_figure_theme, "Figure theme:")
        theme_row.addWidget(lbl_figure_theme)
        self._combo_figure_theme = QComboBox()
        bind_combo_items(
            self._combo_figure_theme,
            [("Light", "light"), ("Dark", "dark")],
        )
        self._combo_figure_theme.setMinimumWidth(110)
        self._combo_figure_theme.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        if self._combo_figure_theme.view():
            self._combo_figure_theme.view().setMinimumWidth(110)
        bind_tooltip(self._combo_figure_theme, "Select the Matplotlib figure theme for this graph (Light or Dark).")
        theme_row.addWidget(self._combo_figure_theme)

        theme_row.addSpacing(16)
        lbl_x_rot = QLabel()
        bind_text(lbl_x_rot, "X label rotation:")
        theme_row.addWidget(lbl_x_rot)
        self._spin_xlabel_rotation = QSpinBox()
        self._spin_xlabel_rotation.setRange(0, 90)
        self._spin_xlabel_rotation.setSingleStep(10)
        self._spin_xlabel_rotation.setSuffix("°")
        self._spin_xlabel_rotation.setMaximumWidth(75)
        bind_tooltip(self._spin_xlabel_rotation, "Rotate X-axis tick labels between 0° (horizontal) and 90° (vertical).")
        theme_row.addWidget(self._spin_xlabel_rotation)

        theme_row.addStretch()
        display_layout.addLayout(theme_row)

        # Grid styling row
        grid_style_row = QHBoxLayout()
        lbl_gls = QLabel()
        bind_text(lbl_gls, "Grid style:")
        grid_style_row.addWidget(lbl_gls)
        self._combo_grid_linestyle = QComboBox()
        bind_combo_items(
            self._combo_grid_linestyle,
            [("Dashed (--)", "--"), ("Solid (-)", "-"), ("Dotted (:)", ":"), ("Dash-dot (-.)", "-.")],
        )
        grid_style_row.addWidget(self._combo_grid_linestyle)

        lbl_ga = QLabel()
        bind_text(lbl_ga, "Alpha:")
        grid_style_row.addWidget(lbl_ga)
        self._spin_grid_alpha = QDoubleSpinBox()
        self._spin_grid_alpha.setRange(0.05, 1.0)
        self._spin_grid_alpha.setSingleStep(0.05)
        self._spin_grid_alpha.setDecimals(2)
        self._spin_grid_alpha.setValue(0.5)
        self._spin_grid_alpha.setMaximumWidth(65)
        grid_style_row.addWidget(self._spin_grid_alpha)

        lbl_gw = QLabel()
        bind_text(lbl_gw, "Grid ticks:")
        grid_style_row.addWidget(lbl_gw)
        self._combo_grid_which = QComboBox()
        bind_combo_items(
            self._combo_grid_which,
            [("Major", "major"), ("Minor", "minor"), ("Both", "both")],
        )
        grid_style_row.addWidget(self._combo_grid_which)
        grid_style_row.addStretch()
        display_layout.addLayout(grid_style_row)

        # Background, spines linewidth, aspect ratio, margins
        appear_row = QHBoxLayout()
        lbl_bg = QLabel()
        bind_text(lbl_bg, "Background:")
        appear_row.addWidget(lbl_bg)
        self._selected_facecolor = None
        self._btn_facecolor = QPushButton()
        bind_text(self._btn_facecolor, "Theme")
        self._btn_facecolor.setFixedWidth(75)
        self._btn_facecolor.clicked.connect(self._pick_facecolor)
        appear_row.addWidget(self._btn_facecolor)
        self._btn_clear_facecolor = QPushButton()
        bind_text(self._btn_clear_facecolor, "Reset")
        self._btn_clear_facecolor.setFixedWidth(52)
        self._btn_clear_facecolor.clicked.connect(self._clear_facecolor)
        appear_row.addWidget(self._btn_clear_facecolor)

        appear_row.addSpacing(10)
        lbl_aspect = QLabel()
        bind_text(lbl_aspect, "Aspect:")
        appear_row.addWidget(lbl_aspect)
        self._combo_aspect_ratio = QComboBox()
        bind_combo_items(
            self._combo_aspect_ratio,
            [("Auto", ""), ("Equal (1:1)", "equal"), ("Wide (0.75)", "0.75"), ("Tall (1.33)", "1.33")],
        )
        appear_row.addWidget(self._combo_aspect_ratio)
        appear_row.addStretch()
        display_layout.addLayout(appear_row)

        chrome_row = QHBoxLayout()
        lbl_axlw = QLabel()
        bind_text(lbl_axlw, "Border width:")
        chrome_row.addWidget(lbl_axlw)
        self._spin_axes_linewidth = PlaceholderDoubleSpinBox(_UNSET, 1.0)
        self._spin_axes_linewidth.setRange(_UNSET, 10.0)
        self._spin_axes_linewidth.setDecimals(2)
        self._spin_axes_linewidth.setSingleStep(0.1)
        self._spin_axes_linewidth.setMaximumWidth(70)
        chrome_row.addWidget(self._spin_axes_linewidth)

        chrome_row.addSpacing(10)
        lbl_mx = QLabel()
        bind_text(lbl_mx, "Margin X:")
        chrome_row.addWidget(lbl_mx)
        self._spin_margin_x = QDoubleSpinBox()
        self._spin_margin_x.setRange(0.0, 0.5)
        self._spin_margin_x.setSingleStep(0.01)
        self._spin_margin_x.setDecimals(2)
        self._spin_margin_x.setValue(0.05)
        self._spin_margin_x.setMaximumWidth(65)
        chrome_row.addWidget(self._spin_margin_x)

        lbl_my = QLabel()
        bind_text(lbl_my, "Margin Y:")
        chrome_row.addWidget(lbl_my)
        self._spin_margin_y = QDoubleSpinBox()
        self._spin_margin_y.setRange(0.0, 0.5)
        self._spin_margin_y.setSingleStep(0.01)
        self._spin_margin_y.setDecimals(2)
        self._spin_margin_y.setValue(0.05)
        self._spin_margin_y.setMaximumWidth(65)
        chrome_row.addWidget(self._spin_margin_y)
        chrome_row.addStretch()
        display_layout.addLayout(chrome_row)
        layout.addWidget(self.grp_display)

        # ───── Typography & Font Sizes ─────
        self.grp_fonts = QGroupBox()
        bind_title(self.grp_fonts, "Typography & Font Sizes (pt):")
        fonts_outer = QVBoxLayout(self.grp_fonts)
        fonts_outer.setContentsMargins(8, 8, 8, 8)
        fonts_outer.setSpacing(6)

        font_fam_row = QHBoxLayout()
        lbl_ff = QLabel()
        bind_text(lbl_ff, "Font family:")
        font_fam_row.addWidget(lbl_ff)
        self._combo_font_family = QComboBox()
        bind_combo_items(
            self._combo_font_family,
            [
                ("Default", ""),
                ("Sans-serif (DejaVu Sans)", "DejaVu Sans"),
                ("Serif (DejaVu Serif)", "DejaVu Serif"),
                ("Monospace", "DejaVu Sans Mono"),
                ("Arial", "Arial"),
            ],
        )
        font_fam_row.addWidget(self._combo_font_family)
        font_fam_row.addStretch()
        fonts_outer.addLayout(font_fam_row)

        fonts_layout = QHBoxLayout()
        fonts_layout.setContentsMargins(0, 0, 0, 0)
        fonts_layout.setSpacing(8)

        tooltips_fonts = {
            "_spin_title_fontsize": "Font size for the plot title in points (pt).",
            "_spin_axis_label_fontsize": "Font size for X and Y axis labels in points (pt).",
            "_spin_tick_fontsize": "Font size for numeric tick labels in points (pt).",
            "_spin_colorbar_fontsize": "Font size for colorbar tick labels on wafer/2Dmap plots in points (pt).",
        }

        for label_text, attr, default in [
            ("Title:", "_spin_title_fontsize", _DEFAULT_TITLE_FONTSIZE),
            ("Axis label:", "_spin_axis_label_fontsize", _DEFAULT_AXIS_LABEL_FONTSIZE),
            ("Tick label:", "_spin_tick_fontsize", _DEFAULT_TICK_FONTSIZE),
            ("Colorbar:", "_spin_colorbar_fontsize", _DEFAULT_COLORBAR_FONTSIZE),
        ]:
            lbl = QLabel()
            bind_text(lbl, label_text)
            fonts_layout.addWidget(lbl)
            spin = QSpinBox()
            spin.setRange(4, 72)
            spin.setSingleStep(1)
            spin.setValue(default)
            spin.setMaximumWidth(60)
            bind_tooltip(spin, tooltips_fonts[attr])
            setattr(self, attr, spin)
            fonts_layout.addWidget(spin)

        fonts_layout.addStretch()
        fonts_outer.addLayout(fonts_layout)
        layout.addWidget(self.grp_fonts)

        # ───── Data Sorting ─────
        self._sorting_group = QGroupBox()
        bind_title(self._sorting_group, "Data Sorting:")
        sort_layout = QVBoxLayout(self._sorting_group)
        sort_layout.setContentsMargins(8, 8, 8, 8)
        sort_layout.setSpacing(6)

        sort_row = QHBoxLayout()
        self._cb_sort_enabled = QCheckBox()
        bind_text(self._cb_sort_enabled, "Enable intelligent data sorting")
        self._cb_sort_enabled.setChecked(True)
        bind_tooltip(self._cb_sort_enabled, "Sort legend and series drawing order automatically for consistent, deterministic plots.")
        self._cb_sort_enabled.toggled.connect(self._on_sort_enabled_toggled)
        sort_row.addWidget(self._cb_sort_enabled)

        self._lbl_sort_by = QLabel()
        bind_text(self._lbl_sort_by, "Sort by:")
        sort_row.addWidget(self._lbl_sort_by)

        self._cbb_sort_by = QComboBox()
        bind_combo_items(
            self._cbb_sort_by,
            [("Z (hue values)", "Z"), ("X values", "X"), ("Y values", "Y")],
        )
        self._cbb_sort_by.setCurrentIndex(0)
        self._cbb_sort_by.setMinimumWidth(140)
        self._cbb_sort_by.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        bind_tooltip(self._cbb_sort_by, "Select the field used to order series: Z (hue values), X values, or Y values.")
        sort_row.addWidget(self._cbb_sort_by)

        sort_row.addStretch()
        sort_layout.addLayout(sort_row)

        sort_info = QLabel()
        bind_text(sort_info, "Sorts legend and series drawing order for consistent, deterministic plots.")
        sort_info.setStyleSheet(f"color: {current_tokens().text_muted}; font-style: italic; font-size: 10px;")
        sort_info.setWordWrap(True)
        sort_layout.addWidget(sort_info)

        layout.addWidget(self._sorting_group)
        layout.addStretch()

    def _pick_facecolor(self) -> None:
        initial = QColor(self._selected_facecolor or "#FFFFFF")
        color = QColorDialog.getColor(initial, self, tr("Select Figure Background Color"))
        if color.isValid():
            self._selected_facecolor = color.name()
            self._update_facecolor_button()

    def _clear_facecolor(self) -> None:
        self._selected_facecolor = None
        self._update_facecolor_button()

    def _update_facecolor_button(self) -> None:
        if self._selected_facecolor:
            c = QColor(self._selected_facecolor)
            text_col = "#000000" if c.lightness() > 140 else "#ffffff"
            self._btn_facecolor.setText(self._selected_facecolor)
            self._btn_facecolor.setStyleSheet(f"background-color: {c.name()}; color: {text_col};")
        else:
            self._btn_facecolor.setText(tr("Theme"))
            self._btn_facecolor.setStyleSheet("")

    def _on_preset_combo_changed(self, _index: int) -> None:
        self._apply_selected_preset()

    def _on_apply_preset_clicked(self) -> None:
        self._apply_selected_preset()

    def _apply_selected_preset(self) -> None:
        preset_name = combo_data_or_text(self._combo_style_preset)
        if not preset_name:
            return
        if self._preset_applier is not None:
            self._preset_applier(preset_name)
            return
        try:
            preset = get_style_preset(preset_name)
        except KeyError:
            return
        gw = self.graph_widget
        apply_style_dict(gw, preset)
        self.load_settings(preserve_preset=preset_name)
        if getattr(gw, "df", None) is not None:
            gw.plot(gw.df)

    def _on_sort_enabled_toggled(self, checked: bool) -> None:
        self._cbb_sort_by.setVisible(checked)
        if hasattr(self, "_lbl_sort_by"):
            self._lbl_sort_by.setVisible(checked)

    def load_settings(self, preserve_preset: Optional[str] = None) -> None:
        """Load settings from current graph widget into controls."""
        gw = self.graph_widget
        self._combo_style_preset.blockSignals(True)
        try:
            set_combo_by_data_or_text(self._combo_style_preset, preserve_preset or "")
        finally:
            self._combo_style_preset.blockSignals(False)
        theme_val = getattr(gw, "figure_theme", "light")
        set_combo_by_data_or_text(
            self._combo_figure_theme,
            "dark" if theme_val in ("dark", "soft_dark") else "light",
        )
        self._spin_xlabel_rotation.setValue(getattr(gw, "x_rot", 0))
        self._cb_grid.setChecked(getattr(gw, "grid", False))
        set_combo_by_data_or_text(self._combo_grid_linestyle, getattr(gw, "grid_linestyle", "--") or "--")
        self._spin_grid_alpha.setValue(float(getattr(gw, "grid_alpha", 0.5) if getattr(gw, "grid_alpha", None) is not None else 0.5))
        set_combo_by_data_or_text(self._combo_grid_which, getattr(gw, "grid_which", "major") or "major")

        self._selected_facecolor = getattr(gw, "figure_facecolor", None)
        self._update_facecolor_button()
        set_combo_by_data_or_text(self._combo_aspect_ratio, getattr(gw, "aspect_ratio", None) or "")
        axes_lw = getattr(gw, "axes_linewidth", None)
        self._spin_axes_linewidth.set_placeholder_value(0.8)
        self._spin_axes_linewidth.setValue(float(axes_lw) if axes_lw is not None else _UNSET)
        margins = getattr(gw, "figure_margins", None) or [0.05, 0.05]
        self._spin_margin_x.setValue(float(margins[0]))
        self._spin_margin_y.setValue(float(margins[1]))
        set_combo_by_data_or_text(self._combo_font_family, getattr(gw, "font_family", None) or "")

        self._spin_title_fontsize.setValue(getattr(gw, "title_fontsize", None) or _DEFAULT_TITLE_FONTSIZE)
        self._spin_axis_label_fontsize.setValue(
            getattr(gw, "axis_label_fontsize", None) or _DEFAULT_AXIS_LABEL_FONTSIZE
        )
        self._spin_tick_fontsize.setValue(getattr(gw, "tick_label_fontsize", None) or _DEFAULT_TICK_FONTSIZE)
        self._spin_colorbar_fontsize.setValue(
            getattr(gw, "colorbar_fontsize", None) or _DEFAULT_COLORBAR_FONTSIZE
        )

        sort_enabled = getattr(gw, "sort_data_enabled", True)
        self._cb_sort_enabled.setChecked(sort_enabled)
        self._cbb_sort_by.setVisible(sort_enabled)
        if hasattr(self, "_lbl_sort_by"):
            self._lbl_sort_by.setVisible(sort_enabled)

        sort_by = getattr(gw, "sort_data_by", "Z")
        set_combo_by_data_or_text(self._cbb_sort_by, sort_by)

    def apply_settings(self, replot: bool = False) -> dict:
        """Write controls back to graph widget, returning changed property dict."""
        gw = self.graph_widget
        gw.figure_theme = combo_data_or_text(self._combo_figure_theme)
        gw.x_rot = self._spin_xlabel_rotation.value()
        gw.grid = self._cb_grid.isChecked()
        gw.grid_linestyle = combo_data_or_text(self._combo_grid_linestyle)
        gw.grid_alpha = self._spin_grid_alpha.value()
        gw.grid_which = combo_data_or_text(self._combo_grid_which)

        gw.figure_facecolor = self._selected_facecolor
        aspect_val = combo_data_or_text(self._combo_aspect_ratio)
        gw.aspect_ratio = aspect_val or None
        axlw_val = self._spin_axes_linewidth.value()
        gw.axes_linewidth = float(axlw_val) if axlw_val != _UNSET else None
        gw.figure_margins = [self._spin_margin_x.value(), self._spin_margin_y.value()]
        ff_val = combo_data_or_text(self._combo_font_family)
        gw.font_family = ff_val or None

        gw.title_fontsize = self._spin_title_fontsize.value()
        gw.axis_label_fontsize = self._spin_axis_label_fontsize.value()
        gw.tick_label_fontsize = self._spin_tick_fontsize.value()
        gw.colorbar_fontsize = self._spin_colorbar_fontsize.value()

        old_sort_enabled = getattr(gw, "sort_data_enabled", True)
        old_sort_by = getattr(gw, "sort_data_by", "Z")
        gw.sort_data_enabled = self._cb_sort_enabled.isChecked()
        gw.sort_data_by = combo_data_or_text(self._cbb_sort_by)

        if gw.sort_data_enabled != old_sort_enabled or gw.sort_data_by != old_sort_by:
            gw.legend_properties = []

        if replot and getattr(gw, "df", None) is not None:
            gw.plot(gw.df)

        return {
            "figure_theme": gw.figure_theme,
            "x_rot": gw.x_rot,
            "grid": gw.grid,
            "grid_linestyle": gw.grid_linestyle,
            "grid_alpha": gw.grid_alpha,
            "grid_which": gw.grid_which,
            "figure_facecolor": gw.figure_facecolor,
            "aspect_ratio": gw.aspect_ratio,
            "axes_linewidth": gw.axes_linewidth,
            "figure_margins": gw.figure_margins,
            "font_family": gw.font_family,
            "title_fontsize": gw.title_fontsize,
            "axis_label_fontsize": gw.axis_label_fontsize,
            "tick_label_fontsize": gw.tick_label_fontsize,
            "colorbar_fontsize": gw.colorbar_fontsize,
            "sort_data_enabled": gw.sort_data_enabled,
            "sort_data_by": gw.sort_data_by,
        }

    def highlight_search(self, query: str) -> None:
        """Highlight matching groupboxes based on search query."""
        q = query.strip().lower()
        self.grp_preset.setStyleSheet("")
        self.grp_display.setStyleSheet("")
        self.grp_fonts.setStyleSheet("")
        self._sorting_group.setStyleSheet("")

        if not q:
            return

        preset_terms = ["preset", "style preset", "publication", "minimal", "grayscale", "colorblind"]
        display_terms = ["display", "theme", "dark", "light", "grid", "rotation", "angle"]
        font_terms = ["font", "size", "typography", "title", "label", "tick", "colorbar", "pt"]
        sort_terms = ["sort", "sorting", "order", "intelligent", "z", "hue"]

        first_match: Optional[QWidget] = None
        if any(t in q or q in t for t in preset_terms):
            self.grp_preset.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self.grp_preset

        if any(t in q or q in t for t in display_terms):
            self.grp_display.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self.grp_display

        if any(t in q or q in t for t in font_terms):
            self.grp_fonts.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self.grp_fonts

        if any(t in q or q in t for t in sort_terms):
            self._sorting_group.setStyleSheet(highlight_group_style())
            if first_match is None:
                first_match = self._sorting_group

        if first_match:
            self._scroll.ensureWidgetVisible(first_match, 0, 30)

