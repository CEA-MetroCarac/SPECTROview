"""MVA plot tab widget and Matplotlib plotting mixin (Summary, Scree, Loadings, Heatmap, Scores, Residuals)."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT,
)
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spectroview import PLOT_POLICY_DARK, PLOT_POLICY_LIGHT
from spectroview.i18n import bind_tooltip, tr
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.graphs.v_export_dialog import VFigureExportDialog
from spectroview.view.components.lower_tabs.mva.v_mva_options import (
    DEFAULT_MVA_VIEW_OPTIONS,
)
from spectroview.view.components.spectra_viewer.common import get_colors_for_palette
from spectroview.view.theme import Icons, current_tokens
from spectroview.viewmodel.common.export_utils import copy_df_to_clb, copy_fig_to_clb
from spectroview.viewmodel.common.spectral_utils import parse_coords_from_fname


class _PlotTab(QWidget):
    """A widget containing a matplotlib Figure, Canvas, and themed bottom control bar."""

    copy_data_requested = Signal()

    def __init__(self, parent=None, export_stem: str = "mva_plot"):
        super().__init__(parent)
        self._export_stem = export_stem
        self._has_plot = False
        self._export_theme_snapshot = None
        self._copy_data_provider = None
        self._copy_options_provider = None
        self._export_retheme_override = None
        self._plot_theme = "Light Mode"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        with plt.style.context(PLOT_POLICY_LIGHT):
            self.figure = Figure(layout="compressed", dpi=80)
            self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.mpl_connect("figure_leave_event", self._on_figure_leave)

        # Matplotlib toolbar kept hidden as a background helper for pan/zoom/home
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.hide()
        self.toolbar.set_message = self._on_toolbar_message

        # Canvas card wrapper matching VSpectraViewer and VMapViewer
        self.canvas_card = QFrame(self)
        self.canvas_card.setObjectName("canvasCard")
        self.canvas_card.setFrameShape(QFrame.NoFrame)
        card_layout = QVBoxLayout(self.canvas_card)
        card_layout.setContentsMargins(5, 5, 5, 5)
        card_layout.setSpacing(0)
        card_layout.addWidget(self.canvas)

        # Themed custom control bar placed below the canvas
        self.control_bar = self._create_control_bar()

        layout.addWidget(self.canvas_card, stretch=1)
        layout.addWidget(self.control_bar)
        self._update_canvas_card_style()

    def _create_control_bar(self) -> QGroupBox:
        """Create a compact themed toolbar matching SPECTROview viewers."""
        bar = QGroupBox(self)
        bar.setObjectName("controlBarPanel")
        bar.setFixedHeight(36)
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(4, 2, 4, 2)
        bar_layout.setSpacing(4)

        tok = current_tokens()
        icon_color = tok.text_primary

        # Navigation buttons (Home/Rescale, Pan, Zoom)
        self.btn_home = QPushButton(bar)
        self.btn_home.setIcon(Icons.rescale(color=icon_color))
        self.btn_home.setIconSize(QSize(20, 20))
        self.btn_home.setFixedSize(28, 28)
        bind_tooltip(self.btn_home, "Rescale / Reset original view")
        self.btn_home.clicked.connect(self.toolbar.home)
        self.btn_rescale = self.btn_home
        bar_layout.addWidget(self.btn_home)

        self.btn_pan = QToolButton(bar)
        self.btn_pan.setCheckable(True)
        self.btn_pan.setIcon(Icons.pan(color=icon_color))
        self.btn_pan.setIconSize(QSize(20, 20))
        self.btn_pan.setFixedSize(28, 28)
        bind_tooltip(self.btn_pan, "Pan / Drag axes with left mouse, zoom with right")
        self.btn_pan.clicked.connect(self.toolbar.pan)
        bar_layout.addWidget(self.btn_pan)

        self.btn_zoom = QToolButton(bar)
        self.btn_zoom.setCheckable(True)
        self.btn_zoom.setIcon(Icons.zoom(color=icon_color))
        self.btn_zoom.setIconSize(QSize(20, 20))
        self.btn_zoom.setFixedSize(28, 28)
        bind_tooltip(self.btn_zoom, "Zoom to rectangle")
        self.btn_zoom.clicked.connect(self.toolbar.zoom)
        bar_layout.addWidget(self.btn_zoom)

        # Bidirectional sync with hidden matplotlib toolbar action states
        action_dict = {a.text(): a for a in self.toolbar.actions() if a.text()}
        if "Pan" in action_dict:
            action_dict["Pan"].toggled.connect(self.btn_pan.setChecked)
        if "Zoom" in action_dict:
            action_dict["Zoom"].toggled.connect(self.btn_zoom.setChecked)

        bar_layout.addStretch()

        # Built-in live coordinates display
        self.lbl_coordinates = QLabel("", bar)
        self.lbl_coordinates.setObjectName("lblCoordinates")
        self.lbl_coordinates.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_coordinates.setMinimumWidth(160)
        self.lbl_coordinates.setStyleSheet(
            f"font-size: 11px; padding: 0px 4px; color: {tok.text_secondary};"
        )
        bar_layout.addWidget(self.lbl_coordinates)

        # Vertical separator between coordinates and options/copy/export actions
        separator = QFrame(bar)
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        bar_layout.addWidget(separator)

        # More view options (Gear) button — hidden until VMVA attaches shared menu
        self.btn_options = QToolButton(bar)
        self.btn_options.setIcon(Icons.settings(color=icon_color))
        self.btn_options.setIconSize(QSize(20, 20))
        self.btn_options.setFixedSize(28, 28)
        self.btn_options.setPopupMode(QToolButton.InstantPopup)
        bind_tooltip(self.btn_options, "More view options")
        self.btn_options.setVisible(False)
        bar_layout.addWidget(self.btn_options)

        # Copy button
        self.btn_copy = QPushButton(bar)
        self.btn_copy.setIcon(Icons.copy(color=icon_color))
        self.btn_copy.setIconSize(QSize(20, 20))
        self.btn_copy.setFixedSize(28, 28)
        bind_tooltip(
            self.btn_copy,
            "Copy figure to clipboard. Hold Ctrl + Click to copy data to clipboard",
        )
        self.btn_copy.clicked.connect(self._copy_figure_to_clipboard)
        bar_layout.addWidget(self.btn_copy)

        # Export button
        self.btn_export = QPushButton(bar)
        self.btn_export.setIcon(Icons.export(color=icon_color))
        self.btn_export.setIconSize(QSize(20, 20))
        self.btn_export.setFixedSize(28, 28)
        bind_tooltip(
            self.btn_export,
            "Export figure to image or vector file (PNG, SVG, PDF, TIFF, EPS)",
        )
        self.btn_export.clicked.connect(self._export_figure)
        bar_layout.addWidget(self.btn_export)

        return bar

    def _on_toolbar_message(self, s: str) -> None:
        """Forward matplotlib coordinate/status messages to the custom label."""
        clean_s = " ".join(s.split()) if s else ""
        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText(clean_s)
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText(s)

    def _on_figure_leave(self, _event) -> None:
        """Clear live coordinate readout when cursor leaves the canvas."""
        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText("")
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText("")

    def _update_canvas_card_style(self) -> None:
        """Match canvas card background to figure patch with themed border."""
        tok = current_tokens()
        fig_hex = to_hex(self.figure.patch.get_facecolor())
        self.canvas_card.setStyleSheet(
            f"QFrame#canvasCard {{ background-color: {fig_hex}; border: 1px solid {tok.border}; border-radius: 8px; }}"
        )

    def apply_theme(self, theme: str = "") -> None:
        """Update toolbar icons, coordinate text, and canvas card border for active theme."""
        tok = current_tokens()
        icon_color = tok.text_primary
        self.btn_home.setIcon(Icons.rescale(color=icon_color))
        self.btn_pan.setIcon(Icons.pan(color=icon_color))
        self.btn_zoom.setIcon(Icons.zoom(color=icon_color))
        self.btn_options.setIcon(Icons.settings(color=icon_color))
        self.btn_copy.setIcon(Icons.copy(color=icon_color))
        self.btn_export.setIcon(Icons.export(color=icon_color))
        self.lbl_coordinates.setStyleSheet(
            f"font-size: 11px; padding: 0px 4px; color: {tok.text_secondary};"
        )
        self._update_canvas_card_style()

    apply_global_theme = apply_theme

    def set_options_menu(self, menu) -> None:
        """Attach the shared 'More view options' menu to this tab's gear button."""
        self.btn_options.setMenu(menu)
        self.btn_options.setVisible(menu is not None)

    def set_copy_options_provider(self, provider) -> None:
        """Register callable returning copy size and plot/copy theme options."""
        self._copy_options_provider = provider

    def set_retheme_callback(self, callback) -> None:
        """Register callback to re-render this tab cleanly during theme-swapped copy/export."""
        self._export_retheme_override = callback

    def set_plot_theme(self, theme_name: str) -> None:
        """Sync figure background and canvas card border to the active plot theme."""
        self._plot_theme = "Dark Mode" if theme_name == "Dark Mode" else "Light Mode"
        style_path = (
            PLOT_POLICY_DARK if self._plot_theme == "Dark Mode" else PLOT_POLICY_LIGHT
        )
        with plt.style.context(style_path):
            fig_fc = plt.rcParams["figure.facecolor"]
        self.figure.patch.set_facecolor(fig_fc)
        self._update_canvas_card_style()

    def set_copy_data_provider(self, provider) -> None:
        """Register callable returning a DataFrame for Ctrl+Click TSV copy."""
        self._copy_data_provider = provider

    def _copy_figure_to_clipboard(self) -> None:
        """Copy figure (click) or Excel-ready TSV plot data (Ctrl+Click) to clipboard."""
        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            self.copy_data_requested.emit()
            df = (
                self._copy_data_provider()
                if self._copy_data_provider is not None
                else None
            )
            if df is not None and not df.empty and copy_df_to_clb(df):
                self._flash_copy_feedback()
            else:
                show_notification(tr("No data to copy."), notification_type="warning")
            return

        opts = (
            self._copy_options_provider()
            if self._copy_options_provider is not None
            else None
        )
        size_ratio = (opts["width"], opts["height"]) if opts else None
        copy_theme = opts["copy_theme"] if opts else self._plot_theme
        plot_theme = opts["plot_theme"] if opts else self._plot_theme
        retheme_cb = self._export_retheme_override or self._apply_export_theme

        if opts and copy_theme != plot_theme:
            target_key = "dark" if copy_theme == "Dark Mode" else "light"
            original_key = "dark" if plot_theme == "Dark Mode" else "light"
            try:
                retheme_cb(target_key)
                copy_fig_to_clb(self.canvas, size_ratio=size_ratio)
            finally:
                retheme_cb(original_key)
        else:
            copy_fig_to_clb(self.canvas, size_ratio=size_ratio)
        self._flash_copy_feedback()

    def _flash_copy_feedback(self) -> None:
        """Provide 1-second visual checkmark feedback on the copy button."""
        self.btn_copy.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_copy_feedback)

    def _reset_copy_feedback(self) -> None:
        try:
            icon_color = current_tokens().text_primary
            self.btn_copy.setIcon(Icons.copy(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def _apply_export_theme(self, theme_key: str) -> None:
        """Temporarily swap figure colors for export and restore original colors afterwards."""
        if theme_key == "dark":
            if self._export_theme_snapshot is None:
                axes_snap = []
                for ax in self.figure.axes:
                    spines_snap = {
                        name: spine.get_edgecolor()
                        for name, spine in ax.spines.items()
                    }
                    legend = ax.get_legend()
                    legend_snap = None
                    if legend is not None:
                        frame = legend.get_frame()
                        legend_snap = (
                            frame.get_facecolor(),
                            frame.get_edgecolor(),
                            [t.get_color() for t in legend.get_texts()],
                        )
                    axes_snap.append({
                        "ax": ax,
                        "facecolor": ax.get_facecolor(),
                        "title_color": ax.title.get_color(),
                        "xlabel_color": ax.xaxis.label.get_color(),
                        "ylabel_color": ax.yaxis.label.get_color(),
                        "xtick_colors": [t.get_color() for t in ax.get_xticklabels()],
                        "ytick_colors": [t.get_color() for t in ax.get_yticklabels()],
                        "tick_params_x": ax.xaxis.get_tick_params(which="major"),
                        "tick_params_y": ax.yaxis.get_tick_params(which="major"),
                        "text_colors": [t.get_color() for t in ax.texts],
                        "spines": spines_snap,
                        "legend": legend_snap,
                    })
                self._export_theme_snapshot = {
                    "fig_facecolor": self.figure.get_facecolor(),
                    "axes": axes_snap,
                }

            with plt.style.context(PLOT_POLICY_DARK):
                fig_fc = plt.rcParams["figure.facecolor"]
                ax_fc = plt.rcParams["axes.facecolor"]
                edge_c = plt.rcParams["axes.edgecolor"]
                label_c = plt.rcParams["axes.labelcolor"]
                xtick_c = plt.rcParams["xtick.color"]
                ytick_c = plt.rcParams["ytick.color"]
                text_c = plt.rcParams["text.color"]
                leg_fc = plt.rcParams["legend.facecolor"]
                leg_ec = plt.rcParams["legend.edgecolor"]

            self.figure.patch.set_facecolor(fig_fc)
            for ax in self.figure.axes:
                ax.set_facecolor(ax_fc)
                ax.title.set_color(text_c)
                ax.xaxis.label.set_color(label_c)
                ax.yaxis.label.set_color(label_c)
                ax.tick_params(axis="x", colors=xtick_c)
                ax.tick_params(axis="y", colors=ytick_c)
                for spine in ax.spines.values():
                    spine.set_edgecolor(edge_c)
                for txt in ax.texts:
                    txt.set_color(text_c)
                legend = ax.get_legend()
                if legend is not None:
                    frame = legend.get_frame()
                    frame.set_facecolor(ax_fc if leg_fc == "inherit" else leg_fc)
                    frame.set_edgecolor(leg_ec)
                    for txt in legend.get_texts():
                        txt.set_color(text_c)
        elif self._export_theme_snapshot is not None:
            snap = self._export_theme_snapshot
            self.figure.patch.set_facecolor(snap["fig_facecolor"])
            for entry in snap["axes"]:
                ax = entry["ax"]
                ax.set_facecolor(entry["facecolor"])
                ax.title.set_color(entry["title_color"])
                ax.xaxis.label.set_color(entry["xlabel_color"])
                ax.yaxis.label.set_color(entry["ylabel_color"])
                for spine_name, color in entry["spines"].items():
                    if spine_name in ax.spines:
                        ax.spines[spine_name].set_edgecolor(color)
                ax.tick_params(axis="x", colors=entry["tick_params_x"].get("labelcolor", "black"))
                ax.tick_params(axis="y", colors=entry["tick_params_y"].get("labelcolor", "black"))
                for lbl, col in zip(ax.get_xticklabels(), entry["xtick_colors"]):
                    lbl.set_color(col)
                for lbl, col in zip(ax.get_yticklabels(), entry["ytick_colors"]):
                    lbl.set_color(col)
                for txt, col in zip(ax.texts, entry["text_colors"]):
                    txt.set_color(col)
                legend = ax.get_legend()
                if legend is not None and entry["legend"] is not None:
                    leg_fc, leg_ec, leg_txt_colors = entry["legend"]
                    frame = legend.get_frame()
                    frame.set_facecolor(leg_fc)
                    frame.set_edgecolor(leg_ec)
                    for txt, col in zip(legend.get_texts(), leg_txt_colors):
                        txt.set_color(col)
            self._export_theme_snapshot = None

        self.canvas.draw()

    def _export_figure(self) -> None:
        """Open the export dialog to save this MVA figure (PNG/SVG/PDF/TIFF/EPS)."""
        if not self._has_plot:
            show_notification(tr("No plot to export."), notification_type="warning")
            return

        opts = (
            self._copy_options_provider()
            if self._copy_options_provider is not None
            else None
        )
        current_theme_key = "dark" if self._plot_theme == "Dark Mode" else "light"
        if opts:
            default_theme_key = (
                "dark" if opts["copy_theme"] == "Dark Mode" else "light"
            )
        else:
            default_theme_key = current_theme_key
        retheme_cb = self._export_retheme_override or self._apply_export_theme

        dialog = VFigureExportDialog(
            self.canvas,
            default_filename_stem=self._export_stem,
            default_theme_key=default_theme_key,
            current_theme_key=current_theme_key,
            retheme_callback=retheme_cb,
            title_key="Export Figure",
            parent=self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._flash_export_feedback()

    def _flash_export_feedback(self) -> None:
        """Provide 1-second visual checkmark feedback on the export button."""
        self.btn_export.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_export_feedback)

    def _reset_export_feedback(self) -> None:
        try:
            icon_color = current_tokens().text_primary
            self.btn_export.setIcon(Icons.export(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def clear_and_placeholder(self, message: str | None = None):
        """Clear the axes and show a placeholder message."""
        if message is None:
            message = tr("Run an analysis to see results here")
        self._has_plot = False
        self._export_theme_snapshot = None
        tok = current_tokens()
        style_path = (
            PLOT_POLICY_DARK if self._plot_theme == "Dark Mode" else PLOT_POLICY_LIGHT
        )
        with plt.style.context(style_path):
            self.figure.patch.set_facecolor(plt.rcParams["figure.facecolor"])
            self.figure.clear()
            self.ax = self.figure.add_subplot(111)
            self.ax.text(
                0.5, 0.5, message,
                transform=self.ax.transAxes,
                ha="center", va="center",
                fontsize=13, color=tok.text_muted, style="italic",
            )
            self.ax.set_axis_off()
        self._update_canvas_card_style()
        self.canvas.draw_idle()

    def redraw(self):
        """Convenience method to redraw the canvas and reset navigation history."""
        self._has_plot = True
        self._export_theme_snapshot = None
        self.toolbar.update()
        self.canvas.draw_idle()


class MVAPlotMixin:
    """Plot rendering helpers for Summary, Scree, Loadings, Heatmap, Scores, and Residuals tabs."""

    def _mva_opt(self, key: str, default=None):
        """Read an MVA view option with fallback to DEFAULT_MVA_VIEW_OPTIONS."""
        opts = getattr(self, "_view_options", None) or DEFAULT_MVA_VIEW_OPTIONS
        if key in opts:
            return opts[key]
        if default is not None:
            return default
        return DEFAULT_MVA_VIEW_OPTIONS.get(key)

    def _mva_style_path(self) -> str:
        """Return active Matplotlib style policy path for MVA plots."""
        return (
            PLOT_POLICY_DARK
            if self._mva_opt("plot_theme", "Light Mode") == "Dark Mode"
            else PLOT_POLICY_LIGHT
        )

    def _mva_series_colors(self, count: int) -> list[str]:
        """Return colors sampled from the selected MVA color palette."""
        palette_name = str(self._mva_opt("color_palette", "DEFAULT_COLORS"))
        return get_colors_for_palette(palette_name, max(4, int(count)))

    def _apply_common_axes_options(self, ax) -> None:
        """Apply shared grid option to an Axes."""
        if self._mva_opt("show_grid", False):
            ax.grid(True, linestyle="--", alpha=0.35)
        else:
            ax.grid(False)

    def _apply_legend_options(self, ax, fontsize: float = 8) -> None:
        """Render or omit legend according to show_legend and legend_outside options."""
        if not self._mva_opt("show_legend", True):
            return
        if self._mva_opt("legend_outside", False):
            ax.legend(
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
                borderaxespad=0.0,
                fontsize=fontsize,
            )
        else:
            ax.legend(loc="best", fontsize=fontsize)

    def _apply_view_options(self) -> None:
        """Sync plot theme across all MVA plot tabs and re-render figures or placeholders."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        if hasattr(self, "_all_plot_tabs"):
            for tab in self._all_plot_tabs():
                tab.set_plot_theme(plot_theme)
        self._retranslate_plots()

    def _retheme_single_tab_for_export(self, tab_key: str, theme_key: str) -> None:
        """Re-render a single MVA plot tab in the requested light/dark theme for copy/export."""
        theme_name = "Dark Mode" if theme_key == "dark" else "Light Mode"
        opts = getattr(self, "_view_options", None)
        if opts is None:
            return
        prev_theme = opts.get("plot_theme", "Light Mode")
        opts["plot_theme"] = theme_name
        tab_map = {
            "summary": self.tab_summary,
            "scree": self.tab_scree,
            "loadings": self.tab_loadings,
            "heatmap": self.tab_heatmap,
            "scores": self.tab_scores,
            "residuals": self.tab_residuals,
        }
        tab = tab_map[tab_key]
        try:
            tab.set_plot_theme(theme_name)
            payload, is_pca = self._active_mva_payload()
            if payload is None:
                tab.clear_and_placeholder()
            elif tab_key == "summary":
                self._plot_summary()
            elif tab_key == "scree" and is_pca:
                res = payload["result"]
                self._plot_scree(res.explained_variance_ratio, res.cumulative_variance)
            elif tab_key == "loadings":
                res = payload["result"]
                self._plot_loadings(
                    payload["x_axis"],
                    res.loadings if is_pca else res.H,
                    prefix="PC" if is_pca else "NMF",
                    explained_var_ratio=res.explained_variance_ratio if is_pca else None,
                )
            elif tab_key == "heatmap":
                self._replot_heatmap()
            elif tab_key == "scores":
                self._replot_scores()
            elif tab_key == "residuals":
                self._plot_residuals(payload["fnames"], payload["reconstruction_errors"])
            tab.canvas.draw()
        finally:
            opts["plot_theme"] = prev_theme

    def _wire_copy_data_providers(self) -> None:
        """Register Ctrl+Click TSV data providers on all MVA plot tabs."""
        self.tab_summary.set_copy_data_provider(self._build_summary_clipboard_df)
        self.tab_scree.set_copy_data_provider(self._build_scree_clipboard_df)
        self.tab_loadings.set_copy_data_provider(self._build_loadings_clipboard_df)
        self.tab_heatmap.set_copy_data_provider(self._build_heatmap_clipboard_df)
        self.tab_scores.set_copy_data_provider(self._build_scores_clipboard_df)
        self.tab_residuals.set_copy_data_provider(self._build_residuals_clipboard_df)

    def _active_mva_payload(self) -> tuple[dict | None, bool]:
        """Return ``(payload, is_pca)`` for the currently displayed MVA result."""
        if self._pca_payload is not None:
            return self._pca_payload, True
        if self._nmf_payload is not None:
            return self._nmf_payload, False
        return None, False

    def _build_summary_clipboard_df(self) -> pd.DataFrame | None:
        """Build side-by-side Excel-ready DataFrame summarizing Scree, Loadings, and Scores."""
        payload, is_pca = self._active_mva_payload()
        if payload is None:
            return None
        result = payload["result"]
        prefix = "PC" if is_pca else "NMF"
        x_axis = payload["x_axis"]
        fnames = payload["fnames"]
        loadings = result.loadings if is_pca else result.H
        scores = result.scores if is_pca else result.W

        columns: dict[str, pd.Series] = {}
        if is_pca:
            n_scree = min(len(result.explained_variance_ratio), 10)
            columns["Component"] = pd.Series(np.arange(1, n_scree + 1))
            columns["Explained Variance (%)"] = pd.Series(
                result.explained_variance_ratio[:n_scree] * 100.0
            )
            columns["Cumulative Variance (%)"] = pd.Series(
                result.cumulative_variance[:n_scree] * 100.0
            )

        columns["Wavenumber"] = pd.Series(x_axis)
        for i in range(min(3, loadings.shape[0])):
            columns[f"{prefix}{i + 1}_loading"] = pd.Series(loadings[i])

        columns["Spectrum"] = pd.Series(fnames)
        for i in range(scores.shape[1]):
            columns[f"{prefix}{i + 1}_score"] = pd.Series(scores[:, i])

        return pd.DataFrame(columns)

    def _build_scree_clipboard_df(self) -> pd.DataFrame | None:
        """Build DataFrame for PCA Scree Plot (explained & cumulative variance)."""
        if self._pca_payload is None:
            return None
        result = self._pca_payload["result"]
        n = len(result.explained_variance_ratio)
        return pd.DataFrame({
            "Component": np.arange(1, n + 1),
            "Explained Variance (%)": result.explained_variance_ratio * 100.0,
            "Cumulative Variance (%)": result.cumulative_variance * 100.0,
        })

    def _build_loadings_clipboard_df(self) -> pd.DataFrame | None:
        """Build DataFrame for Loadings plot (Wavenumber + component loadings)."""
        payload, is_pca = self._active_mva_payload()
        if payload is None:
            return None
        result = payload["result"]
        prefix = "PC" if is_pca else "NMF"
        loadings = result.loadings if is_pca else result.H
        data = {"Wavenumber": payload["x_axis"]}
        for i in range(loadings.shape[0]):
            data[f"{prefix}{i + 1}"] = loadings[i]
        return pd.DataFrame(data)

    def _build_heatmap_clipboard_df(self) -> pd.DataFrame | None:
        """Build DataFrame for spatial Heatmap tab (Spectrum, X, Y, score)."""
        payload, is_pca = self._active_mva_payload()
        if payload is None:
            return None
        result = payload["result"]
        fnames = payload["fnames"]
        prefix = "PC" if is_pca else "NMF"
        scores = result.scores if is_pca else result.W

        comp_idx = self.cbb_heatmap_comp.currentIndex()
        if comp_idx < 0 or comp_idx >= scores.shape[1]:
            return None

        sel_fnames: list[str] = []
        coords_x: list[float] = []
        coords_y: list[float] = []
        valid_indices: list[int] = []
        for i, fname in enumerate(fnames):
            coords = parse_coords_from_fname(fname)
            if coords is not None:
                sel_fnames.append(fname)
                coords_x.append(coords[0])
                coords_y.append(coords[1])
                valid_indices.append(i)

        if not valid_indices:
            return None

        return pd.DataFrame({
            "Spectrum": sel_fnames,
            "X": coords_x,
            "Y": coords_y,
            f"{prefix}{comp_idx + 1}": scores[valid_indices, comp_idx],
        })

    def _build_scores_clipboard_df(self) -> pd.DataFrame | None:
        """Build DataFrame for Scores scatter tab (Spectrum + selected X/Y axes)."""
        payload, is_pca = self._active_mva_payload()
        if payload is None:
            return None
        result = payload["result"]
        fnames = payload["fnames"]
        prefix = "PC" if is_pca else "NMF"
        scores = result.scores if is_pca else result.W

        ix = self.cbb_score_x.currentIndex()
        iy = self.cbb_score_y.currentIndex()
        if ix < 0 or iy < 0 or ix >= scores.shape[1] or iy >= scores.shape[1]:
            return None

        data: dict[str, object] = {
            "Spectrum": fnames,
            f"{prefix}{ix + 1}": scores[:, ix],
        }
        if iy != ix:
            data[f"{prefix}{iy + 1}"] = scores[:, iy]
        return pd.DataFrame(data)

    def _build_residuals_clipboard_df(self) -> pd.DataFrame | None:
        """Build DataFrame for Residuals plot (Spectrum + L2 reconstruction error)."""
        payload, _is_pca = self._active_mva_payload()
        if payload is None:
            return None
        return pd.DataFrame({
            "Spectrum": payload["fnames"],
            "Reconstruction Error (L2)": payload["reconstruction_errors"],
        })

    def _show_all_placeholders(self):
        """Show placeholder messages on all plot tabs."""
        self.tab_summary.clear_and_placeholder()
        self.tab_scree.clear_and_placeholder()
        self.tab_loadings.clear_and_placeholder()
        self.tab_heatmap.clear_and_placeholder()
        self.tab_scores.clear_and_placeholder()
        self.tab_residuals.clear_and_placeholder()

    def _populate_score_combos(self, n_components: int, prefix: str = "PC"):
        """Fill the score and heatmap axis comboboxes."""
        self.cbb_score_x.blockSignals(True)
        self.cbb_score_y.blockSignals(True)
        self.cbb_heatmap_comp.blockSignals(True)
        self.cbb_score_x.clear()
        self.cbb_score_y.clear()
        self.cbb_heatmap_comp.clear()
        labels = [f"{prefix}{i+1}" for i in range(n_components)]
        self.cbb_score_x.addItems(labels)
        self.cbb_score_y.addItems(labels)
        self.cbb_heatmap_comp.addItems(labels)
        if n_components >= 2:
            self.cbb_score_x.setCurrentIndex(0)
            self.cbb_score_y.setCurrentIndex(1)
        if n_components >= 1:
            self.cbb_heatmap_comp.setCurrentIndex(0)
        self.cbb_score_x.blockSignals(False)
        self.cbb_score_y.blockSignals(False)
        self.cbb_heatmap_comp.blockSignals(False)

    def _replot_heatmap(self):
        """Replot the heatmap based on current component selection."""
        if self._pca_payload is not None:
            result = self._pca_payload["result"]
            fnames = self._pca_payload["fnames"]
            self._plot_heatmap(result.scores, fnames, prefix="PC")
        elif self._nmf_payload is not None:
            result = self._nmf_payload["result"]
            fnames = self._nmf_payload["fnames"]
            self._plot_heatmap(result.W, fnames, prefix="NMF")
        else:
            self.tab_heatmap.clear_and_placeholder()

    def _plot_heatmap(self, scores, fnames, prefix="PC"):
        """2D spatial map of selected component score."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_heatmap.set_plot_theme(plot_theme)
        comp_idx = self.cbb_heatmap_comp.currentIndex()
        if comp_idx < 0 or comp_idx >= scores.shape[1]:
            return

        # Extract coordinates
        coords_x = []
        coords_y = []
        valid_indices = []

        for i, fname in enumerate(fnames):
            coords = parse_coords_from_fname(fname)
            if coords is not None:
                coords_x.append(coords[0])
                coords_y.append(coords[1])
                valid_indices.append(i)

        if not coords_x:
            self.tab_heatmap.clear_and_placeholder(
                tr("Cannot render heatmap:\nNo spatial (x, y) coordinates found in spectra names.")
            )
            return

        coords_x = np.array(coords_x)
        coords_y = np.array(coords_y)
        z_data = scores[valid_indices, comp_idx]
        cmap_name = str(self._mva_opt("heatmap_cmap", "viridis"))
        dot_size = float(self._mva_opt("dot_size", 5.0))
        marker_size = max(15.0, (dot_size ** 2) * 2.4)

        with plt.style.context(self._mva_style_path()):
            self.tab_heatmap.figure.clear()
            ax = self.tab_heatmap.figure.add_subplot(111)
            self.tab_heatmap.ax = ax

            sc = ax.scatter(
                coords_x, coords_y, c=z_data, cmap=cmap_name, s=marker_size, marker="s"
            )

            x_range = coords_x.max() - coords_x.min()
            y_range = coords_y.max() - coords_y.min()
            if x_range > 0 and y_range > 0:
                ax.set_aspect("equal", adjustable="datalim")

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_title(tr("Spatial Map: {comp} Scores", comp=f"{prefix}{comp_idx+1}"))
            self._apply_common_axes_options(ax)
            self.tab_heatmap.figure.colorbar(sc, ax=ax, label=tr("Score Value"))

        self.tab_heatmap.redraw()

    def _plot_summary(self):
        """Plot a summary grid containing Scree, Loadings, and Scores."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_summary.set_plot_theme(plot_theme)

        is_pca = self._pca_payload is not None
        payload = self._pca_payload if is_pca else self._nmf_payload

        if payload is None:
            self.tab_summary.clear_and_placeholder()
            return

        result = payload["result"]
        x_axis = payload["x_axis"]

        prefix = "PC" if is_pca else "NMF"
        explained_var_ratio = result.explained_variance_ratio if is_pca else None
        cumulative = result.cumulative_variance if is_pca else None

        loadings = result.loadings if is_pca else result.H
        scores = result.scores if is_pca else result.W

        colors = self._mva_series_colors(max(4, min(3, loadings.shape[0])))
        lw = float(self._mva_opt("line_width", 1.2))
        dot_size = float(self._mva_opt("dot_size", 5.0))
        fill_area = bool(self._mva_opt("fill_loading_area", True))
        xaxis_label = tr(str(self._mva_opt("xaxis", "Wavenumber (cm$^{-1}$)")))
        scatter_size = max(8.0, (dot_size ** 2) * 0.8)

        with plt.style.context(self._mva_style_path()):
            self.tab_summary.figure.clear()

            # 2x2 grid layout
            axs = self.tab_summary.figure.subplots(2, 2)
            ax_scree, ax_loadings = axs[0, 0], axs[0, 1]
            ax_sc1, ax_sc2 = axs[1, 0], axs[1, 1]

            if not is_pca:
                ax_scree.set_visible(False)

            # 1. Plot Scree (if PCA)
            if is_pca:
                n = len(explained_var_ratio)
                indices = np.arange(1, min(n + 1, 11))  # Top 10 max
                ax_scree.bar(
                    indices, explained_var_ratio[:10] * 100, color=colors[0], alpha=0.85
                )
                ax_scree.set_title(tr("Scree Plot (Top 10)"), fontsize=9)
                ax_scree.set_ylabel(tr("Variance (%)"), fontsize=8)
                ax_scree.tick_params(labelsize=8)
                ax_scree.set_xticks(indices)
                self._apply_common_axes_options(ax_scree)
                ax2 = ax_scree.twinx()
                ax2.plot(
                    indices,
                    cumulative[:10] * 100,
                    "o-",
                    color=colors[3],
                    ms=max(2.5, dot_size * 0.7),
                    lw=max(0.8, lw),
                )
                ax2.tick_params(labelsize=8)

            # 2. Plot Loadings (First 3)
            n_comp_plot = min(3, loadings.shape[0])
            for i in range(n_comp_plot):
                color = colors[i]
                label = f"{prefix}{i+1}"
                if explained_var_ratio is not None:
                    label += f" ({explained_var_ratio[i]*100:.1f}%)"
                ax_loadings.plot(x_axis, loadings[i], lw=lw, color=color, label=label)
                if fill_area:
                    ax_loadings.fill_between(x_axis, loadings[i], alpha=0.08, color=color)
            ax_loadings.set_title(tr("Loadings (First {n})", n=n_comp_plot), fontsize=9)
            ax_loadings.set_xlabel(xaxis_label, fontsize=8)
            self._apply_legend_options(ax_loadings, fontsize=6)
            ax_loadings.axhline(0, color="gray", lw=0.5, ls="--")
            ax_loadings.tick_params(labelsize=8)
            self._apply_common_axes_options(ax_loadings)

            # 3. Plot Scores (1 vs 2)
            if scores.shape[1] >= 2:
                ax_sc1.scatter(
                    scores[:, 0], scores[:, 1], s=scatter_size, c=colors[0], alpha=0.75
                )
                x_label = f"{prefix}1"
                y_label = f"{prefix}2"
                if explained_var_ratio is not None:
                    x_label += f" ({explained_var_ratio[0]*100:.1f}%)"
                    y_label += f" ({explained_var_ratio[1]*100:.1f}%)"
                ax_sc1.set_xlabel(x_label, fontsize=8)
                ax_sc1.set_ylabel(y_label, fontsize=8)
                ax_sc1.set_title(
                    tr("Scores: {x} vs {y}", x=f"{prefix}1", y=f"{prefix}2"), fontsize=9
                )
                ax_sc1.axhline(0, color="gray", lw=0.5, ls="--")
                ax_sc1.axvline(0, color="gray", lw=0.5, ls="--")
                ax_sc1.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_sc1)
            else:
                ax_sc1.set_visible(False)

            # 4. Plot Scores (2 vs 3 if >=3 comps, else hidden)
            if scores.shape[1] >= 3:
                ax_sc2.scatter(
                    scores[:, 1], scores[:, 2], s=scatter_size, c=colors[1], alpha=0.75
                )
                x_label = f"{prefix}2"
                y_label = f"{prefix}3"
                if explained_var_ratio is not None:
                    x_label += f" ({explained_var_ratio[1]*100:.1f}%)"
                    y_label += f" ({explained_var_ratio[2]*100:.1f}%)"
                ax_sc2.set_xlabel(x_label, fontsize=8)
                ax_sc2.set_ylabel(y_label, fontsize=8)
                ax_sc2.set_title(
                    tr("Scores: {x} vs {y}", x=f"{prefix}2", y=f"{prefix}3"), fontsize=9
                )
                ax_sc2.axhline(0, color="gray", lw=0.5, ls="--")
                ax_sc2.axvline(0, color="gray", lw=0.5, ls="--")
                ax_sc2.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_sc2)
            else:
                ax_sc2.set_visible(False)

        self.tab_summary.redraw()

    def _plot_scree(self, explained_var_ratio, cumulative):
        """Bar chart of explained variance + cumulative line."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_scree.set_plot_theme(plot_theme)
        colors = self._mva_series_colors(4)
        lw = float(self._mva_opt("line_width", 1.2))
        dot_size = float(self._mva_opt("dot_size", 5.0))

        with plt.style.context(self._mva_style_path()):
            self.tab_scree.figure.clear()
            ax = self.tab_scree.figure.add_subplot(111)
            self.tab_scree.ax = ax

            n = len(explained_var_ratio)
            indices = np.arange(1, n + 1)

            # Bars
            bars = ax.bar(
                indices,
                explained_var_ratio * 100,
                color=colors[0],
                edgecolor=colors[0],
                alpha=0.85,
                zorder=2,
            )
            # Annotate bars
            for bar, val in zip(bars, explained_var_ratio * 100):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=8,
                )

            # Cumulative line
            ax2 = ax.twinx()
            ax2.plot(
                indices,
                cumulative * 100,
                "o-",
                color=colors[3],
                lw=max(1.0, lw * 1.4),
                ms=max(3.0, dot_size),
                zorder=3,
            )
            ax2.set_ylabel(tr("Cumulative (%)"))
            ax2.set_ylim(0, 105)

            ax.set_xlabel(tr("Principal Component"))
            ax.set_ylabel(tr("Explained Variance (%)"))
            ax.set_title(tr("Scree Plot"))
            ax.set_xticks(indices)
            ax.set_xlim(0.4, n + 0.6)
            self._apply_common_axes_options(ax)

        self.tab_scree.redraw()

    def _plot_loadings(self, x_axis, loadings, prefix="PC",
                       explained_var_ratio=None):
        """Overlay spectral loadings on wavenumber axis with optional fill-between."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_loadings.set_plot_theme(plot_theme)
        n_components = loadings.shape[0]
        colors = self._mva_series_colors(n_components)
        lw = float(self._mva_opt("line_width", 1.2))
        fill_area = bool(self._mva_opt("fill_loading_area", True))
        xaxis_label = tr(str(self._mva_opt("xaxis", "Wavenumber (cm$^{-1}$)")))

        with plt.style.context(self._mva_style_path()):
            self.tab_loadings.figure.clear()
            ax = self.tab_loadings.figure.add_subplot(111)
            self.tab_loadings.ax = ax

            for i in range(n_components):
                color = colors[i]
                label = f"{prefix}{i+1}"
                if explained_var_ratio is not None and i < len(explained_var_ratio):
                    label += f" ({explained_var_ratio[i]*100:.1f}%)"
                ax.plot(x_axis, loadings[i], lw=lw, color=color, label=label)
                if fill_area:
                    ax.fill_between(x_axis, loadings[i], alpha=0.08, color=color)

            ax.set_xlabel(xaxis_label)
            ax.set_ylabel(tr("Loading"))
            ax.set_title(tr("{prefix} Loadings", prefix=prefix))
            self._apply_legend_options(ax, fontsize=8)
            ax.axhline(0, color="gray", lw=0.5, ls="--", alpha=0.5)
            self._apply_common_axes_options(ax)

        self.tab_loadings.redraw()

    def _replot_scores(self):
        """Replot the scores scatter based on current axis selection."""
        if self._pca_payload is not None:
            result = self._pca_payload["result"]
            fnames = self._pca_payload["fnames"]
            self._plot_scores(result.scores, fnames, prefix="PC",
                              explained_var_ratio=result.explained_variance_ratio)
        elif self._nmf_payload is not None:
            result = self._nmf_payload["result"]
            fnames = self._nmf_payload["fnames"]
            self._plot_scores(result.W, fnames, prefix="NMF")
        else:
            self.tab_scores.clear_and_placeholder()

    def _plot_scores(self, scores, fnames, prefix="PC",
                     explained_var_ratio=None):
        """2D scatter of scores with spectrum labels."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_scores.set_plot_theme(plot_theme)
        ix = self.cbb_score_x.currentIndex()
        iy = self.cbb_score_y.currentIndex()

        if ix < 0 or iy < 0 or ix >= scores.shape[1] or iy >= scores.shape[1]:
            return

        colors = self._mva_series_colors(4)
        dot_size = float(self._mva_opt("dot_size", 5.0))
        marker_size = max(12.0, (dot_size ** 2) * 2.0)

        x_data = scores[:, ix]
        y_data = scores[:, iy]

        with plt.style.context(self._mva_style_path()):
            self.tab_scores.figure.clear()
            ax = self.tab_scores.figure.add_subplot(111)
            self.tab_scores.ax = ax

            ax.scatter(
                x_data,
                y_data,
                s=marker_size,
                c=colors[0],
                edgecolors=colors[0],
                alpha=0.85,
                zorder=3,
            )

            # Build axis labels with variance info if available
            x_label = f"{prefix}{ix+1}"
            y_label = f"{prefix}{iy+1}"
            if explained_var_ratio is not None:
                if ix < len(explained_var_ratio):
                    x_label += f" ({explained_var_ratio[ix]*100:.1f}%)"
                if iy < len(explained_var_ratio):
                    y_label += f" ({explained_var_ratio[iy]*100:.1f}%)"

            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_title(tr("Scores: {x} vs {y}", x=f"{prefix}{ix+1}", y=f"{prefix}{iy+1}"))
            ax.axhline(0, color="gray", lw=0.5, ls="--")
            ax.axvline(0, color="gray", lw=0.5, ls="--")
            self._apply_common_axes_options(ax)

        self.tab_scores.redraw()

    def _plot_residuals(self, fnames, reconstruction_errors):
        """Bar chart of per-spectrum reconstruction errors."""
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_residuals.set_plot_theme(plot_theme)
        colors = self._mva_series_colors(4)

        with plt.style.context(self._mva_style_path()):
            self.tab_residuals.figure.clear()
            ax = self.tab_residuals.figure.add_subplot(111)
            self.tab_residuals.ax = ax

            n = len(fnames)
            indices = np.arange(n)

            ax.bar(
                indices,
                reconstruction_errors,
                color=colors[1],
                edgecolor=colors[1],
                alpha=0.85,
                zorder=2,
            )

            ax.set_xlabel(tr("Spectrum"))
            ax.set_ylabel(tr("Reconstruction Error (L2)"))
            ax.set_title(tr("Per-Spectrum Reconstruction Error"))

            # Show spectrum names on x-axis if not too many
            if n <= 30:
                # Truncate names for readability
                short_names = [f[:15] + "…" if len(f) > 15 else f for f in fnames]
                ax.set_xticks(indices)
                ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=7)
            else:
                ax.set_xticks([0, n // 4, n // 2, 3 * n // 4, n - 1])

            self._apply_common_axes_options(ax)

        self.tab_residuals.redraw()

    def _retranslate_plots(self):
        """Re-render active MVA figures or empty placeholders on live language change."""
        if self._pca_payload is not None:
            payload = self._pca_payload
            result = payload["result"]
            self._plot_summary()
            self._plot_scree(result.explained_variance_ratio, result.cumulative_variance)
            self._plot_loadings(
                payload["x_axis"],
                result.loadings,
                prefix="PC",
                explained_var_ratio=result.explained_variance_ratio,
            )
            self._replot_heatmap()
            self._replot_scores()
            self._plot_residuals(payload["fnames"], payload["reconstruction_errors"])
        elif self._nmf_payload is not None:
            payload = self._nmf_payload
            result = payload["result"]
            self._plot_summary()
            self._plot_loadings(payload["x_axis"], result.H, prefix="NMF")
            self._replot_heatmap()
            self._replot_scores()
            self._plot_residuals(payload["fnames"], payload["reconstruction_errors"])
        else:
            self._show_all_placeholders()
