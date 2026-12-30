"""Compact 2-column 'More view options' menu mixin for the Multivariate Analysis (MVA) tab."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QAction, QDoubleValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from spectroview import PALETTE
from spectroview.i18n import (
    bind_combo_items,
    bind_text,
    bind_tooltip,
    combo_data_or_text,
    set_combo_by_data_or_text,
)
from spectroview.view.components.common.customized_widgets import CustomizedPalette
from spectroview.view.components.spectra_viewer.common import (
    SPECTRA_COLOR_PALETTES,
    SPECTRA_CUSTOM_PALETTES,
)

DEFAULT_MVA_VIEW_OPTIONS: dict[str, object] = {
    "plot_theme": "Light Mode",
    "xaxis": "Wavenumber (cm$^{-1}$)",
    "color_palette": "DEFAULT_COLORS",
    "heatmap_cmap": "jet",
    "line_width": 1.2,
    "dot_size": 5.0,
    "copy_fig_width": "5.5",
    "copy_fig_height": "4.0",
    "copy_fig_theme": "Light Mode",
    "show_legend": True,
    "legend_outside": False,
    "fill_loading_area": True,
    "show_grid": False,
    "remove_outlier": True,
}


class MVAOptionsMenuMixin:
    """Two-column 'More view options' menu builder and state synchronization for VMVA."""

    def _init_view_options(self) -> None:
        """Initialize MVA view options dictionary and update guard."""
        self._view_options: dict[str, object] = dict(DEFAULT_MVA_VIEW_OPTIONS)
        self._is_updating_options: bool = False

    def _wrap_menu_row(
        self, parent_widget: QWidget, label: str, widget: QWidget
    ) -> QWidget:
        """Build a compact label + control row for the 2-column options menu."""
        row_widget = QWidget(parent_widget)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(2, 1, 2, 1)
        row_layout.setSpacing(6)
        lbl = QLabel(row_widget)
        bind_text(lbl, label)
        row_layout.addWidget(lbl)
        row_layout.addWidget(widget, stretch=1)
        return row_widget

    @staticmethod
    def _menu_h_separator(parent_widget: QWidget) -> QFrame:
        """Return a hairline horizontal separator for the 2-column options menu."""
        line = QFrame(parent_widget)
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setFixedHeight(1)
        return line

    def _bind_menu_checkbox(
        self,
        parent_widget: QWidget,
        menu: QMenu,
        text: str,
        checked: bool,
        on_toggled,
    ) -> tuple[QAction, QCheckBox]:
        """Create a compact QCheckBox synchronized with a programmatic QAction."""
        act = QAction(menu)
        bind_text(act, text)
        act.setCheckable(True)
        act.setChecked(bool(checked))

        chk = QCheckBox(parent_widget)
        bind_text(chk, text)
        chk.setChecked(bool(checked))

        def _on_act_toggled(val: bool) -> None:
            val = bool(val)
            if chk.isChecked() != val:
                chk.blockSignals(True)
                chk.setChecked(val)
                chk.blockSignals(False)
            on_toggled(val)

        def _on_chk_toggled(val: bool) -> None:
            val = bool(val)
            if act.isChecked() != val:
                act.setChecked(val)

        act.toggled.connect(_on_act_toggled)
        chk.toggled.connect(_on_chk_toggled)
        return act, chk

    @staticmethod
    def _sanitize_dim_text(line_edit: QLineEdit, fallback: str) -> str:
        """Validate positive copied-figure inch dimension text."""
        raw = str(line_edit.text() or "").strip().replace(",", ".")
        try:
            val = float(raw)
            if 0.5 <= val <= 50.0 and np.isfinite(val):
                formatted = f"{val:g}" if "." not in raw else raw
                if line_edit.text() != formatted:
                    line_edit.blockSignals(True)
                    line_edit.setText(formatted)
                    line_edit.blockSignals(False)
                return formatted
        except (TypeError, ValueError):
            pass
        line_edit.blockSignals(True)
        line_edit.setText(fallback)
        line_edit.blockSignals(False)
        return fallback

    def _create_options_menu(self) -> QMenu:
        """Build a compact 2-column 'More view options' menu mirroring VSpectraViewer."""
        menu = QMenu(self)
        panel = QWidget(menu)
        self._options_panel = panel

        outer_layout = QVBoxLayout(panel)
        outer_layout.setContentsMargins(6, 4, 6, 4)
        outer_layout.setSpacing(2)

        cols_layout = QHBoxLayout()
        cols_layout.setContentsMargins(0, 0, 0, 0)
        cols_layout.setSpacing(8)

        left_col = QWidget(panel)
        left_layout = QVBoxLayout(left_col)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(2)

        right_col = QWidget(panel)
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(2)

        # ── Left Column: Theme, X-axis, Palettes, Sizes & Copy Options ──
        self.cbb_theme = QComboBox(left_col)
        bind_combo_items(
            self.cbb_theme,
            [("Light Mode", "Light Mode"), ("Dark Mode", "Dark Mode")],
        )
        set_combo_by_data_or_text(
            self.cbb_theme, str(self._view_options["plot_theme"])
        )
        self.cbb_theme.currentIndexChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "Plot Theme:", self.cbb_theme)
        )

        self.cbb_xaxis = QComboBox(left_col)
        bind_combo_items(
            self.cbb_xaxis,
            [
                ("Wavenumber (cm$^{-1}$)", "Wavenumber (cm$^{-1}$)"),
                ("Wavelength (nm)", "Wavelength (nm)"),
                ("Emission energy (eV)", "Emission energy (eV)"),
                ("Binding energy (eV)", "Binding energy (eV)"),
                ("Energy (keV)", "Energy (keV)"),
                ("Frequency (GHz)", "Frequency (GHz)"),
                (r"$2\theta$ (°)", r"$2\theta$ (°)"),
                ("Time (ns)", "Time (ns)"),
            ],
        )
        set_combo_by_data_or_text(self.cbb_xaxis, str(self._view_options["xaxis"]))
        self.cbb_xaxis.currentIndexChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "X-axis:", self.cbb_xaxis)
        )

        left_layout.addWidget(self._menu_h_separator(left_col))

        self.cbb_color_palette = CustomizedPalette(
            palette_list=SPECTRA_COLOR_PALETTES,
            custom_palettes=SPECTRA_CUSTOM_PALETTES,
            parent=left_col,
        )
        self.cbb_color_palette.setCurrentText(str(self._view_options["color_palette"]))
        self.cbb_color_palette.currentIndexChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "Color palette:", self.cbb_color_palette)
        )

        self.cbb_heatmap_cmap = CustomizedPalette(
            palette_list=PALETTE,
            parent=left_col,
        )
        self.cbb_heatmap_cmap.setCurrentText(str(self._view_options["heatmap_cmap"]))
        self.cbb_heatmap_cmap.currentIndexChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "Heatmap colormap:", self.cbb_heatmap_cmap)
        )

        self.spin_lw = QDoubleSpinBox(left_col)
        self.spin_lw.setRange(0.5, 5.0)
        self.spin_lw.setSingleStep(0.25)
        self.spin_lw.setValue(float(self._view_options["line_width"]))
        self.spin_lw.valueChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "Line width:", self.spin_lw)
        )

        self.spin_dotsize = QDoubleSpinBox(left_col)
        self.spin_dotsize.setRange(1.0, 14.0)
        self.spin_dotsize.setSingleStep(0.5)
        self.spin_dotsize.setValue(float(self._view_options["dot_size"]))
        self.spin_dotsize.valueChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "Dot size:", self.spin_dotsize)
        )

        left_layout.addWidget(self._menu_h_separator(left_col))

        ratio_widget = QWidget(left_col)
        ratio_layout = QHBoxLayout(ratio_widget)
        ratio_layout.setContentsMargins(2, 1, 2, 1)
        ratio_layout.setSpacing(4)
        lbl_copy_size = QLabel(ratio_widget)
        bind_text(lbl_copy_size, "Copied figure size:")
        ratio_layout.addWidget(lbl_copy_size)
        ratio_layout.addStretch(1)

        dim_validator = QDoubleValidator(0.5, 50.0, 2, ratio_widget)
        self.width_entry = QLineEdit(ratio_widget)
        self.width_entry.setFixedWidth(40)
        self.width_entry.setValidator(dim_validator)
        self.width_entry.setText(str(self._view_options["copy_fig_width"]))
        bind_tooltip(self.width_entry, "Copied figure width (inches)")
        self.width_entry.editingFinished.connect(self._commit_copy_size_entries)
        ratio_layout.addWidget(self.width_entry)

        self.height_entry = QLineEdit(ratio_widget)
        self.height_entry.setFixedWidth(40)
        self.height_entry.setValidator(dim_validator)
        self.height_entry.setText(str(self._view_options["copy_fig_height"]))
        bind_tooltip(self.height_entry, "Copied figure height (inches)")
        self.height_entry.editingFinished.connect(self._commit_copy_size_entries)
        ratio_layout.addWidget(self.height_entry)
        left_layout.addWidget(ratio_widget)

        self.cbb_copy_theme = QComboBox(left_col)
        bind_combo_items(
            self.cbb_copy_theme,
            [("Light Mode", "Light Mode"), ("Dark Mode", "Dark Mode")],
        )
        set_combo_by_data_or_text(
            self.cbb_copy_theme, str(self._view_options["copy_fig_theme"])
        )
        self.cbb_copy_theme.currentIndexChanged.connect(self._on_view_option_changed)
        left_layout.addWidget(
            self._wrap_menu_row(left_col, "Copied figure theme:", self.cbb_copy_theme)
        )
        left_layout.addStretch(1)

        # ── Right Column: Legend, Display Toggles & Reset ──
        self.act_show_legend, self.chk_show_legend = self._bind_menu_checkbox(
            right_col,
            menu,
            "Show legend",
            bool(self._view_options["show_legend"]),
            lambda _v: self._on_view_option_changed(),
        )
        right_layout.addWidget(self.chk_show_legend)

        self.act_legend_outside, self.chk_legend_outside = self._bind_menu_checkbox(
            right_col,
            menu,
            "Move legend box outside",
            bool(self._view_options["legend_outside"]),
            lambda _v: self._on_view_option_changed(),
        )
        right_layout.addWidget(self.chk_legend_outside)

        self.act_fill_loading_area, self.chk_fill_loading_area = (
            self._bind_menu_checkbox(
                right_col,
                menu,
                "Fill loading area",
                bool(self._view_options["fill_loading_area"]),
                lambda _v: self._on_view_option_changed(),
            )
        )
        right_layout.addWidget(self.chk_fill_loading_area)

        self.act_grid, self.chk_grid = self._bind_menu_checkbox(
            right_col,
            menu,
            "Grid",
            bool(self._view_options["show_grid"]),
            lambda _v: self._on_view_option_changed(),
        )
        right_layout.addWidget(self.chk_grid)

        self.act_remove_outlier, self.chk_remove_outlier = self._bind_menu_checkbox(
            right_col,
            menu,
            "Remove Outlier",
            bool(self._view_options["remove_outlier"]),
            lambda _v: self._on_view_option_changed(),
        )
        right_layout.addWidget(self.chk_remove_outlier)

        right_layout.addWidget(self._menu_h_separator(right_col))

        self.btn_reset_options = QPushButton(right_col)
        bind_text(self.btn_reset_options, "Reset view options")
        self.btn_reset_options.clicked.connect(self.reset_view_options)
        right_layout.addWidget(self.btn_reset_options)
        right_layout.addStretch(1)

        v_sep = QFrame(panel)
        v_sep.setFrameShape(QFrame.VLine)
        v_sep.setFrameShadow(QFrame.Sunken)

        cols_layout.addWidget(left_col, stretch=1)
        cols_layout.addWidget(v_sep)
        cols_layout.addWidget(right_col, stretch=1)
        outer_layout.addLayout(cols_layout)

        container_action = QWidgetAction(menu)
        container_action.setDefaultWidget(panel)
        menu.addAction(container_action)
        return menu

    def _commit_copy_size_entries(self) -> None:
        """Validate and persist Copied figure size inputs."""
        if self._is_updating_options:
            return
        if hasattr(self, "width_entry"):
            self._view_options["copy_fig_width"] = self._sanitize_dim_text(
                self.width_entry, str(DEFAULT_MVA_VIEW_OPTIONS["copy_fig_width"])
            )
        if hasattr(self, "height_entry"):
            self._view_options["copy_fig_height"] = self._sanitize_dim_text(
                self.height_entry, str(DEFAULT_MVA_VIEW_OPTIONS["copy_fig_height"])
            )

    def _on_view_option_changed(self) -> None:
        """Read current option widgets into _view_options and re-render MVA plots."""
        if self._is_updating_options:
            return
        self._view_options.update({
            "plot_theme": combo_data_or_text(self.cbb_theme) or "Light Mode",
            "xaxis": combo_data_or_text(self.cbb_xaxis) or "Wavenumber (cm$^{-1}$)",
            "color_palette": self.cbb_color_palette.currentText() or "DEFAULT_COLORS",
            "heatmap_cmap": self.cbb_heatmap_cmap.currentText() or "jet",
            "line_width": float(self.spin_lw.value()),
            "dot_size": float(self.spin_dotsize.value()),
            "copy_fig_theme": combo_data_or_text(self.cbb_copy_theme) or "Light Mode",
            "show_legend": bool(self.act_show_legend.isChecked()),
            "legend_outside": bool(self.act_legend_outside.isChecked()),
            "fill_loading_area": bool(self.act_fill_loading_area.isChecked()),
            "show_grid": bool(self.act_grid.isChecked()),
            "remove_outlier": bool(self.act_remove_outlier.isChecked()),
        })
        self._apply_view_options()
        sig = getattr(self, "view_options_changed", None)
        if sig is not None:
            sig.emit()

    def get_options_state(self) -> dict[str, object]:
        """Return a copy of the current MVA view options."""
        return dict(self._view_options)

    def set_options_state(self, state: dict[str, object]) -> None:
        """Apply partial or full MVA view options and sync all menu controls."""
        merged = dict(self._view_options)
        for key, val in (state or {}).items():
            if key in DEFAULT_MVA_VIEW_OPTIONS:
                merged[key] = val
        self._view_options = merged

        self._is_updating_options = True
        try:
            widgets = (
                self.cbb_theme,
                self.cbb_xaxis,
                self.cbb_color_palette,
                self.cbb_heatmap_cmap,
                self.spin_lw,
                self.spin_dotsize,
                self.width_entry,
                self.height_entry,
                self.cbb_copy_theme,
                self.act_show_legend,
                self.chk_show_legend,
                self.act_legend_outside,
                self.chk_legend_outside,
                self.act_fill_loading_area,
                self.chk_fill_loading_area,
                self.act_grid,
                self.chk_grid,
                self.act_remove_outlier,
                self.chk_remove_outlier,
            )
            for w in widgets:
                w.blockSignals(True)
            try:
                set_combo_by_data_or_text(self.cbb_theme, str(merged["plot_theme"]))
                set_combo_by_data_or_text(self.cbb_xaxis, str(merged["xaxis"]))
                self.cbb_color_palette.setCurrentText(str(merged["color_palette"]))
                self.cbb_heatmap_cmap.setCurrentText(str(merged["heatmap_cmap"]))
                self.spin_lw.setValue(float(merged["line_width"]))
                self.spin_dotsize.setValue(float(merged["dot_size"]))
                self.width_entry.setText(str(merged["copy_fig_width"]))
                self.height_entry.setText(str(merged["copy_fig_height"]))
                set_combo_by_data_or_text(
                    self.cbb_copy_theme, str(merged["copy_fig_theme"])
                )
                for act, chk, key in (
                    (self.act_show_legend, self.chk_show_legend, "show_legend"),
                    (
                        self.act_legend_outside,
                        self.chk_legend_outside,
                        "legend_outside",
                    ),
                    (
                        self.act_fill_loading_area,
                        self.chk_fill_loading_area,
                        "fill_loading_area",
                    ),
                    (self.act_grid, self.chk_grid, "show_grid"),
                    (self.act_remove_outlier, self.chk_remove_outlier, "remove_outlier"),
                ):
                    flag = bool(merged[key])
                    act.setChecked(flag)
                    chk.setChecked(flag)
            finally:
                for w in widgets:
                    w.blockSignals(False)
        finally:
            self._is_updating_options = False

        self._apply_view_options()
        sig = getattr(self, "view_options_changed", None)
        if sig is not None:
            sig.emit()

    def reset_view_options(self) -> None:
        """Reset all MVA view options back to their defaults."""
        self.set_options_state(DEFAULT_MVA_VIEW_OPTIONS)

    def _get_copy_options(self) -> dict[str, object]:
        """Return resolved copy figure dimensions and plot/copy theme names."""
        try:
            width = float(
                str(self._view_options.get("copy_fig_width", "5.5")).replace(",", ".")
            )
        except (TypeError, ValueError):
            width = 5.5
        try:
            height = float(
                str(self._view_options.get("copy_fig_height", "4.0")).replace(",", ".")
            )
        except (TypeError, ValueError):
            height = 4.0
        return {
            "width": width,
            "height": height,
            "copy_theme": str(self._view_options.get("copy_fig_theme", "Light Mode")),
            "plot_theme": str(self._view_options.get("plot_theme", "Light Mode")),
        }
