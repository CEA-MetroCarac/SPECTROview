"""MVA plot tab widget and Matplotlib plotting mixin.

Supports Summary, Scree Plot (PCA), Spectrum Fit (CLS), Loadings, Heatmap,
Scores, and Residuals tabs with a themed bottom control bar and Ctrl+Click TSV copy.
"""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT,
)
from matplotlib import patches
from matplotlib.collections import PatchCollection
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
from spectroview.i18n import (
    bind_tooltip,
    combo_data_or_text,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.model.analysis.m_cls import MCLS
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.graphs.v_export_dialog import VFigureExportDialog
from spectroview.view.components.lower_tabs.mva.v_mva_options import (
    DEFAULT_MVA_VIEW_OPTIONS,
)
from spectroview.view.components.map_viewer.map_selection import (
    compute_2d_spatial_geometry,
    get_drag_box_edgecolor,
    is_ctrl_event,
    remove_map_outliers,
    resolve_index_selection,
    resolve_xy_selection,
)
from spectroview.view.components.spectra_viewer.common import get_colors_for_palette
from spectroview.view.theme import Icons, current_tokens
from spectroview.viewmodel.common.export_utils import copy_df_to_clb, copy_fig_to_clb
from spectroview.viewmodel.common.spectral_utils import parse_coords_from_fname

_CLS_METRIC_KEYS = (
    "__rmse__",
    "__error_pct__",
    "__one_minus_r2__",
    "__dominant__",
)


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

        action_dict = {a.text(): a for a in self.toolbar.actions() if a.text()}
        if "Pan" in action_dict:
            action_dict["Pan"].toggled.connect(self.btn_pan.setChecked)
        if "Zoom" in action_dict:
            action_dict["Zoom"].toggled.connect(self.btn_zoom.setChecked)

        bar_layout.addStretch()

        self.lbl_coordinates = QLabel("", bar)
        self.lbl_coordinates.setObjectName("lblCoordinates")
        self.lbl_coordinates.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_coordinates.setMinimumWidth(160)
        self.lbl_coordinates.setStyleSheet(
            f"font-size: 11px; padding: 0px 4px; color: {tok.text_secondary};"
        )
        bar_layout.addWidget(self.lbl_coordinates)

        separator = QFrame(bar)
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        bar_layout.addWidget(separator)

        self.btn_options = QToolButton(bar)
        self.btn_options.setIcon(Icons.settings(color=icon_color))
        self.btn_options.setIconSize(QSize(20, 20))
        self.btn_options.setFixedSize(28, 28)
        self.btn_options.setPopupMode(QToolButton.InstantPopup)
        bind_tooltip(self.btn_options, "More view options")
        self.btn_options.setVisible(False)
        bar_layout.addWidget(self.btn_options)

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
        clean_s = " ".join(s.split()) if s else ""
        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText(clean_s)
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText(s)

    def _on_figure_leave(self, _event) -> None:
        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText("")
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText("")

    def _update_canvas_card_style(self) -> None:
        tok = current_tokens()
        fig_hex = to_hex(self.figure.patch.get_facecolor())
        self.canvas_card.setStyleSheet(
            f"QFrame#canvasCard {{ background-color: {fig_hex}; border: 1px solid {tok.border}; border-radius: 8px; }}"
        )

    def apply_theme(self, theme: str = "") -> None:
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
        self.btn_options.setMenu(menu)
        self.btn_options.setVisible(menu is not None)

    def set_copy_options_provider(self, provider) -> None:
        self._copy_options_provider = provider

    def set_retheme_callback(self, callback) -> None:
        self._export_retheme_override = callback

    def set_plot_theme(self, theme_name: str) -> None:
        self._plot_theme = "Dark Mode" if theme_name == "Dark Mode" else "Light Mode"
        style_path = (
            PLOT_POLICY_DARK if self._plot_theme == "Dark Mode" else PLOT_POLICY_LIGHT
        )
        with plt.style.context(style_path):
            fig_fc = plt.rcParams["figure.facecolor"]
        self.figure.patch.set_facecolor(fig_fc)
        self._update_canvas_card_style()

    def set_copy_data_provider(self, provider) -> None:
        self._copy_data_provider = provider

    def _copy_figure_to_clipboard(self) -> None:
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
        self.btn_copy.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_copy_feedback)

    def _reset_copy_feedback(self) -> None:
        try:
            icon_color = current_tokens().text_primary
            self.btn_copy.setIcon(Icons.copy(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def _apply_export_theme(self, theme_key: str) -> None:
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
        if not self._has_plot:
            show_notification(tr("No plot to export."), notification_type="warning")
            return

        opts = (
            self._copy_options_provider()
            if self._copy_options_provider is not None
            else None
        )
        current_theme_key = "dark" if self._plot_theme == "Dark Mode" else "light"
        default_theme_key = (
            ("dark" if opts["copy_theme"] == "Dark Mode" else "light")
            if opts
            else current_theme_key
        )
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
        self.btn_export.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_export_feedback)

    def _reset_export_feedback(self) -> None:
        try:
            icon_color = current_tokens().text_primary
            self.btn_export.setIcon(Icons.export(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def clear_and_placeholder(self, message: str | None = None):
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
        self._has_plot = True
        self._export_theme_snapshot = None
        self.toolbar.update()
        self.canvas.draw_idle()


class MVAPlotMixin:
    """Plot rendering helpers for Summary, Scree, Spectrum Fit, Loadings, Heatmap, Scores, and Residuals."""

    def _mva_opt(self, key: str, default=None):
        opts = getattr(self, "_view_options", None) or DEFAULT_MVA_VIEW_OPTIONS
        if key in opts:
            return opts[key]
        if default is not None:
            return default
        return DEFAULT_MVA_VIEW_OPTIONS.get(key)

    def _mva_style_path(self) -> str:
        return (
            PLOT_POLICY_DARK
            if self._mva_opt("plot_theme", "Light Mode") == "Dark Mode"
            else PLOT_POLICY_LIGHT
        )

    def _mva_series_colors(self, count: int) -> list[str]:
        palette_name = str(self._mva_opt("color_palette", "DEFAULT_COLORS"))
        return get_colors_for_palette(palette_name, max(4, int(count)))

    def _resolve_cls_colors(self, result) -> list[str]:
        fallback = self._mva_series_colors(result.n_components)
        return [
            c if c else fallback[i]
            for i, c in enumerate(result.ref_colors)
        ]

    def _apply_common_axes_options(self, ax) -> None:
        if self._mva_opt("show_grid", False):
            ax.grid(True, linestyle="--", alpha=0.35)
        else:
            ax.grid(False)

    def _apply_legend_options(self, ax, fontsize: float = 8) -> None:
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
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        if hasattr(self, "_all_plot_tabs"):
            for tab in self._all_plot_tabs():
                tab.set_plot_theme(plot_theme)
        self._retranslate_plots()

    def _active_mva_method_and_payload(self) -> tuple[str | None, dict | None]:
        """Return ``(method, payload)`` where ``method`` is ``'pca'``, ``'nmf'``, ``'cls'``, or ``None``."""
        if self._pca_payload is not None:
            return "pca", self._pca_payload
        if self._nmf_payload is not None:
            return "nmf", self._nmf_payload
        if self._cls_payload is not None:
            return "cls", self._cls_payload
        return None, None

    def _retheme_single_tab_for_export(self, tab_key: str, theme_key: str) -> None:
        theme_name = "Dark Mode" if theme_key == "dark" else "Light Mode"
        opts = getattr(self, "_view_options", None)
        if opts is None:
            return
        prev_theme = opts.get("plot_theme", "Light Mode")
        opts["plot_theme"] = theme_name
        tab_map = {
            "summary": self.tab_summary,
            "scree": self.tab_scree,
            "spectrum_fit": self.tab_spectrum_fit,
            "loadings": self.tab_loadings,
            "heatmap": self.tab_heatmap,
            "scores": self.tab_scores,
            "residuals": self.tab_residuals,
        }
        tab = tab_map[tab_key]
        try:
            tab.set_plot_theme(theme_name)
            method, payload = self._active_mva_method_and_payload()
            if payload is None:
                tab.clear_and_placeholder()
            elif tab_key == "summary":
                self._plot_summary()
            elif tab_key == "scree" and method == "pca":
                res = payload["result"]
                self._plot_scree(res.explained_variance_ratio, res.cumulative_variance)
            elif tab_key == "spectrum_fit" and method == "cls":
                self._replot_spectrum_fit()
            elif tab_key == "loadings":
                res = payload["result"]
                if method == "pca":
                    self._plot_loadings(
                        payload["x_axis"],
                        res.loadings,
                        prefix="PC",
                        explained_var_ratio=res.explained_variance_ratio,
                    )
                elif method == "nmf":
                    self._plot_loadings(payload["x_axis"], res.H, prefix="NMF")
                else:
                    self._plot_loadings(
                        res.x_axis,
                        res.loadings_aligned,
                        prefix="CLS",
                        labels=res.ref_names,
                        colors_override=res.ref_colors,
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
        self.tab_summary.set_copy_data_provider(self._build_summary_clipboard_df)
        self.tab_scree.set_copy_data_provider(self._build_scree_clipboard_df)
        self.tab_spectrum_fit.set_copy_data_provider(self._build_spectrum_fit_clipboard_df)
        self.tab_loadings.set_copy_data_provider(self._build_loadings_clipboard_df)
        self.tab_heatmap.set_copy_data_provider(self._build_heatmap_clipboard_df)
        self.tab_scores.set_copy_data_provider(self._build_scores_clipboard_df)
        self.tab_residuals.set_copy_data_provider(self._build_residuals_clipboard_df)

    # ── Coordinate helper ─────────────────────────────────────────────

    @staticmethod
    def _extract_valid_coords(payload: dict) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
        """Prefer authoritative ``payload['coords']`` with fname-parsing fallback."""
        fnames = payload.get("fnames", [])
        coords_arr = payload.get("coords")
        if coords_arr is not None and len(coords_arr) == len(fnames) and coords_arr.shape[1] >= 2:
            valid = np.all(np.isfinite(coords_arr[:, :2]), axis=1)
            v_idx = np.nonzero(valid)[0].tolist()
            return (
                coords_arr[v_idx, 0].astype(np.float64),
                coords_arr[v_idx, 1].astype(np.float64),
                v_idx,
                [fnames[i] for i in v_idx],
            )

        xs: list[float] = []
        ys: list[float] = []
        v_idx = []
        sel_fnames: list[str] = []
        for i, fname in enumerate(fnames):
            xy = parse_coords_from_fname(fname)
            if xy is not None:
                xs.append(xy[0])
                ys.append(xy[1])
                v_idx.append(i)
                sel_fnames.append(fname)
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), v_idx, sel_fnames

    # ── Clipboard TSV providers ───────────────────────────────────────

    def _build_summary_clipboard_df(self) -> pd.DataFrame | None:
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return None
        result = payload["result"]
        x_axis = payload["x_axis"]
        fnames = payload["fnames"]

        columns: dict[str, pd.Series] = {}
        if method == "pca":
            n_scree = min(len(result.explained_variance_ratio), 10)
            columns["Component"] = pd.Series(np.arange(1, n_scree + 1))
            columns["Explained Variance (%)"] = pd.Series(
                result.explained_variance_ratio[:n_scree] * 100.0
            )
            columns["Cumulative Variance (%)"] = pd.Series(
                result.cumulative_variance[:n_scree] * 100.0
            )
            prefix = "PC"
            loadings = result.loadings
            scores = result.scores
            col_names = [f"{prefix}{i + 1}_score" for i in range(scores.shape[1])]
            load_names = [f"{prefix}{i + 1}_loading" for i in range(min(3, loadings.shape[0]))]
        elif method == "nmf":
            prefix = "NMF"
            loadings = result.H
            scores = result.W
            col_names = [f"{prefix}{i + 1}_score" for i in range(scores.shape[1])]
            load_names = [f"{prefix}{i + 1}_loading" for i in range(min(3, loadings.shape[0]))]
        else:
            loadings = result.loadings_aligned
            scores = result.scores
            col_names = list(result.ref_names)
            load_names = [f"{n}_loading" for n in result.ref_names[:3]]

        columns["Wavenumber"] = pd.Series(x_axis)
        for i, lname in enumerate(load_names):
            columns[lname] = pd.Series(loadings[i])

        columns["Spectrum"] = pd.Series(fnames)
        for i, cname in enumerate(col_names):
            columns[cname] = pd.Series(scores[:, i])

        return pd.DataFrame(columns)

    def _build_scree_clipboard_df(self) -> pd.DataFrame | None:
        if self._pca_payload is None:
            return None
        result = self._pca_payload["result"]
        n = len(result.explained_variance_ratio)
        return pd.DataFrame({
            "Component": np.arange(1, n + 1),
            "Explained Variance (%)": result.explained_variance_ratio * 100.0,
            "Cumulative Variance (%)": result.cumulative_variance * 100.0,
        })

    def _build_spectrum_fit_clipboard_df(self) -> pd.DataFrame | None:
        if self._cls_payload is None:
            return None
        idx = self.cbb_fit_spectrum.currentIndex()
        result = self._cls_payload["result"]
        if idx < 0 or idx >= result.n_spectra:
            return None
        data_matrix = self._cls_payload.get("data_matrix")
        y_row = (
            data_matrix[idx]
            if data_matrix is not None and 0 <= idx < len(data_matrix)
            else None
        )
        rec = MCLS.reconstruct_spectrum(result, y_row, idx)
        data: dict[str, object] = {
            "Wavenumber": rec["x_axis"],
            "Sum_Fit": rec["y_fit"],
        }
        if rec["y_obs"] is not None:
            data["Observed"] = rec["y_obs"]
        if rec["y_residual"] is not None:
            data["Residual"] = rec["y_residual"]
        if rec["y_baseline"] is not None:
            data["Baseline"] = rec["y_baseline"]
        for k, name in enumerate(result.ref_names):
            data[name] = rec["components"][k]
        return pd.DataFrame(data)

    def _build_loadings_clipboard_df(self) -> pd.DataFrame | None:
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return None
        result = payload["result"]
        if method == "cls":
            data: dict[str, object] = {"Wavenumber": result.x_axis}
            for i, name in enumerate(result.ref_names):
                data[name] = result.loadings_aligned[i]
            return pd.DataFrame(data)
        prefix = "PC" if method == "pca" else "NMF"
        loadings = result.loadings if method == "pca" else result.H
        data = {"Wavenumber": payload["x_axis"]}
        for i in range(loadings.shape[0]):
            data[f"{prefix}{i + 1}"] = loadings[i]
        return pd.DataFrame(data)

    def _cls_metric_series(self, result, key: str) -> tuple[np.ndarray, str] | None:
        if key == "__rmse__":
            return result.rmse, "RMSE"
        if key == "__error_pct__":
            return result.error_pct, "Error (%)"
        if key == "__one_minus_r2__":
            return 1.0 - result.r2, "1 - R²"
        if key == "__dominant__":
            return np.where(result.dominant_idx >= 0, result.dominant_idx + 1, np.nan), "Dominant"
        if key in result.ref_names:
            idx = result.ref_names.index(key)
            label = f"{key} (%)" if result.config.normalize_scores else key
            return result.scores[:, idx], label
        return None

    def _build_heatmap_clipboard_df(self) -> pd.DataFrame | None:
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return None
        result = payload["result"]
        coords_x, coords_y, valid_indices, sel_fnames = self._extract_valid_coords(payload)
        if not valid_indices:
            return None

        if method == "cls":
            key = str(combo_data_or_text(self.cbb_heatmap_comp) or "")
            resolved = self._cls_metric_series(result, key)
            if resolved is None:
                return None
            values, col_label = resolved
            return pd.DataFrame({
                "Spectrum": sel_fnames,
                "X": coords_x,
                "Y": coords_y,
                col_label: values[valid_indices],
            })

        prefix = "PC" if method == "pca" else "NMF"
        scores = result.scores if method == "pca" else result.W
        comp_idx = self.cbb_heatmap_comp.currentIndex()
        if comp_idx < 0 or comp_idx >= scores.shape[1]:
            return None

        return pd.DataFrame({
            "Spectrum": sel_fnames,
            "X": coords_x,
            "Y": coords_y,
            f"{prefix}{comp_idx + 1}": scores[valid_indices, comp_idx],
        })

    def _build_scores_clipboard_df(self) -> pd.DataFrame | None:
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return None
        result = payload["result"]
        fnames = payload["fnames"]

        if method == "cls":
            kx = str(combo_data_or_text(self.cbb_score_x) or "")
            ky = str(combo_data_or_text(self.cbb_score_y) or "")
            rx = self._cls_metric_series(result, kx)
            ry = self._cls_metric_series(result, ky)
            if rx is None or ry is None:
                return None
            data: dict[str, object] = {"Spectrum": fnames, rx[1]: rx[0]}
            if ky != kx:
                data[ry[1]] = ry[0]
            return pd.DataFrame(data)

        prefix = "PC" if method == "pca" else "NMF"
        scores = result.scores if method == "pca" else result.W
        ix = self.cbb_score_x.currentIndex()
        iy = self.cbb_score_y.currentIndex()
        if ix < 0 or iy < 0 or ix >= scores.shape[1] or iy >= scores.shape[1]:
            return None

        data = {"Spectrum": fnames, f"{prefix}{ix + 1}": scores[:, ix]}
        if iy != ix:
            data[f"{prefix}{iy + 1}"] = scores[:, iy]
        return pd.DataFrame(data)

    def _build_residuals_clipboard_df(self) -> pd.DataFrame | None:
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return None
        data: dict[str, object] = {
            "Spectrum": payload["fnames"],
            "Reconstruction Error (L2)": payload["reconstruction_errors"],
        }
        if method == "cls":
            res = payload["result"]
            data["RMSE"] = res.rmse
            data["Error (%)"] = res.error_pct
            data["R2"] = res.r2
        return pd.DataFrame(data)

    # ── Placeholders & combo population ───────────────────────────────

    def _show_all_placeholders(self):
        self.tab_summary.clear_and_placeholder()
        self.tab_scree.clear_and_placeholder()
        self.tab_spectrum_fit.clear_and_placeholder()
        self.tab_loadings.clear_and_placeholder()
        self.tab_heatmap.clear_and_placeholder()
        self.tab_scores.clear_and_placeholder()
        self.tab_residuals.clear_and_placeholder()

    def _populate_score_combos(self, n_components: int, prefix: str = "PC"):
        self.cbb_score_x.blockSignals(True)
        self.cbb_score_y.blockSignals(True)
        self.cbb_heatmap_comp.blockSignals(True)
        self.cbb_score_x.clear()
        self.cbb_score_y.clear()
        self.cbb_heatmap_comp.clear()
        labels = [f"{prefix}{i+1}" for i in range(n_components)]
        for lbl in labels:
            self.cbb_score_x.addItem(lbl, lbl)
            self.cbb_score_y.addItem(lbl, lbl)
            self.cbb_heatmap_comp.addItem(lbl, lbl)
        if n_components >= 2:
            self.cbb_score_x.setCurrentIndex(0)
            self.cbb_score_y.setCurrentIndex(1)
        if n_components >= 1:
            self.cbb_heatmap_comp.setCurrentIndex(0)
        self.cbb_score_x.blockSignals(False)
        self.cbb_score_y.blockSignals(False)
        self.cbb_heatmap_comp.blockSignals(False)

    def _populate_cls_combos(
        self,
        result,
        *,
        cur_hm: str | None = None,
        cur_sx: str | None = None,
        cur_sy: str | None = None,
    ) -> None:
        metric_items = [
            (tr("Fit Error (RMSE)"), "__rmse__"),
            (tr("Fit Error Δ(%)"), "__error_pct__"),
            (tr("1 − R²"), "__one_minus_r2__"),
            (tr("Dominant Component"), "__dominant__"),
        ]
        self.cbb_score_x.blockSignals(True)
        self.cbb_score_y.blockSignals(True)
        self.cbb_heatmap_comp.blockSignals(True)
        try:
            self.cbb_score_x.clear()
            self.cbb_score_y.clear()
            self.cbb_heatmap_comp.clear()

            for name in result.ref_names:
                self.cbb_score_x.addItem(name, name)
                self.cbb_score_y.addItem(name, name)
                self.cbb_heatmap_comp.addItem(name, name)

            for label, key in metric_items:
                self.cbb_heatmap_comp.addItem(label, key)
                if key in ("__error_pct__", "__rmse__"):
                    self.cbb_score_x.addItem(label, key)
                    self.cbb_score_y.addItem(label, key)

            if cur_hm and set_combo_by_data_or_text(self.cbb_heatmap_comp, cur_hm):
                pass
            else:
                self.cbb_heatmap_comp.setCurrentIndex(0)

            if cur_sx and set_combo_by_data_or_text(self.cbb_score_x, cur_sx):
                pass
            else:
                self.cbb_score_x.setCurrentIndex(0)

            if cur_sy and set_combo_by_data_or_text(self.cbb_score_y, cur_sy):
                pass
            elif result.n_components >= 2:
                self.cbb_score_y.setCurrentIndex(1)
            else:
                set_combo_by_data_or_text(self.cbb_score_y, "__error_pct__")
        finally:
            self.cbb_score_x.blockSignals(False)
            self.cbb_score_y.blockSignals(False)
            self.cbb_heatmap_comp.blockSignals(False)

    # ── Interactive selection (Heatmap & Scores, reusing MapCanvasSelector) ──

    def _selected_mva_indices(self) -> list[int]:
        fmap = getattr(self, "_fname_to_mva_idx", None) or {}
        sel = getattr(self, "_selected_fnames", None) or []
        return [fmap[fn] for fn in sel if fn in fmap]

    def _selected_hm_points(self) -> list[tuple[float, float]]:
        _method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return []
        sel = getattr(self, "_selected_fnames", None) or []
        if not sel:
            return []
        fmap = getattr(self, "_fname_to_mva_idx", None) or {}
        coords_arr = payload.get("coords")
        pts: list[tuple[float, float]] = []
        seen: set[tuple[float, float]] = set()
        if coords_arr is not None and len(coords_arr) == len(payload.get("fnames", [])):
            for fn in sel:
                idx = fmap.get(fn)
                if idx is None or idx >= len(coords_arr):
                    continue
                x, y = float(coords_arr[idx, 0]), float(coords_arr[idx, 1])
                if np.isfinite(x) and np.isfinite(y):
                    key = (round(x, 4), round(y, 4))
                    if key not in seen:
                        seen.add(key)
                        pts.append((x, y))
            return pts
        for fn in sel:
            xy = parse_coords_from_fname(fn)
            if xy is not None:
                key = (round(float(xy[0]), 4), round(float(xy[1]), 4))
                if key not in seen:
                    seen.add(key)
                    pts.append((float(xy[0]), float(xy[1])))
        return pts

    def _fnames_from_hm_points(self, pts: list[tuple[float, float]]) -> list[str]:
        coord_map = getattr(self, "_hm_coord_to_fnames", None) or {}
        out: list[str] = []
        seen: set[str] = set()
        for x, y in pts:
            key = (round(float(x), 4), round(float(y), 4))
            for fn in coord_map.get(key, []):
                if fn not in seen:
                    seen.add(fn)
                    out.append(fn)
        return out

    def _update_heatmap_selection_overlay(self, draw: bool = True) -> None:
        selector = getattr(self, "_hm_selector", None)
        if selector is None:
            return
        geom = getattr(self, "_hm_geom", None)
        if (
            geom is None
            or self.tab_heatmap.ax is None
            or not getattr(self.tab_heatmap, "_has_plot", False)
        ):
            selector.clear_overlay()
            if draw and self.tab_heatmap.canvas is not None:
                self.tab_heatmap.canvas.draw_idle()
            return
        selector.ax = self.tab_heatmap.ax
        pts = self._selected_hm_points()
        selector.draw_2d_overlay(
            pts, geom["dx"], geom["dy"], draw=draw, max_rects=2000
        )

    def _update_scores_selection_overlay(self, draw: bool = True) -> None:
        selector = getattr(self, "_scores_selector", None)
        if selector is None:
            return
        scores_xy = getattr(self, "_scores_xy", None)
        if (
            scores_xy is None
            or self.tab_scores.ax is None
            or not getattr(self.tab_scores, "_has_plot", False)
        ):
            selector.clear_overlay()
            if draw and self.tab_scores.canvas is not None:
                self.tab_scores.canvas.draw_idle()
            return
        xs_all, ys_all = scores_xy
        indices = [
            i for i in self._selected_mva_indices() if 0 <= i < len(xs_all)
        ]
        sel_x: list[float] = []
        sel_y: list[float] = []
        for i in indices:
            xv, yv = float(xs_all[i]), float(ys_all[i])
            if np.isfinite(xv) and np.isfinite(yv):
                sel_x.append(xv)
                sel_y.append(yv)

        scatter = getattr(self, "_scores_scatter", None)
        if scatter is not None:
            try:
                scatter.set_alpha(0.35 if sel_x else 0.85)
            except Exception:
                pass

        selector.ax = self.tab_scores.ax
        if sel_x:
            dot_size = float(self._mva_opt("dot_size", 5.0))
            is_dark = str(self._mva_opt("plot_theme", "Light Mode")) == "Dark Mode"
            edge_c = "#FFFFFF" if is_dark else "#7F1D1D"
            ms = max(7.5, dot_size * 1.6)
            existing = selector.selection_markers
            if existing is not None and getattr(existing, "axes", None) is self.tab_scores.ax:
                existing.set_data(sel_x, sel_y)
                existing.set_markersize(ms)
                existing.set_markeredgecolor(edge_c)
                existing.set_visible(True)
            else:
                selector.clear_overlay()
                (line,) = self.tab_scores.ax.plot(
                    sel_x,
                    sel_y,
                    linestyle="None",
                    marker="o",
                    markersize=ms,
                    markerfacecolor="#EF4444",
                    markeredgecolor=edge_c,
                    markeredgewidth=1.4,
                    zorder=10,
                    label="_selection_overlay_",
                )
                selector.selection_markers = line
        else:
            selector.clear_overlay()

        if draw and self.tab_scores.canvas is not None:
            self.tab_scores.canvas.draw_idle()

    def _commit_mva_selection(self, fnames: list[str]) -> None:
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return
        fmap = getattr(self, "_fname_to_mva_idx", None) or {}
        valid = [fn for fn in dict.fromkeys(fnames or []) if fn in fmap]
        self._selected_fnames = valid
        self._update_heatmap_selection_overlay(draw=True)
        self._update_scores_selection_overlay(draw=True)
        if method == "cls" and valid:
            target_idx = fmap[valid[-1]]
            if 0 <= target_idx < self.cbb_fit_spectrum.count():
                if self.cbb_fit_spectrum.currentIndex() != target_idx:
                    is_fit_visible = (
                        self.plot_tabs.currentWidget() is self.tab_spectrum_fit
                    )
                    self.cbb_fit_spectrum.blockSignals(not is_fit_visible)
                    try:
                        self.cbb_fit_spectrum.setCurrentIndex(target_idx)
                    finally:
                        self.cbb_fit_spectrum.blockSignals(False)
        self.spectra_selected.emit(list(valid))
        if valid:
            self.spectrum_inspected.emit(valid[-1])

    def _on_scores_mouse_press(self, event) -> None:
        _method, payload = self._active_mva_method_and_payload()
        selector = getattr(self, "_scores_selector", None)
        if (
            payload is None
            or selector is None
            or self.tab_scores.toolbar.mode
            or getattr(self, "_scores_xy", None) is None
        ):
            return
        selector.ax = self.tab_scores.ax
        selector.begin_press(event)

    def _on_scores_mouse_move(self, event) -> None:
        selector = getattr(self, "_scores_selector", None)
        if (
            selector is None
            or selector.rect_start is None
            or self.tab_scores.toolbar.mode
        ):
            return
        is_dark = str(self._mva_opt("plot_theme", "Light Mode")) == "Dark Mode"
        selector.ax = self.tab_scores.ax
        selector.update_move(event, edgecolor=get_drag_box_edgecolor(is_dark))

    def _on_scores_mouse_release(self, event) -> None:
        _method, payload = self._active_mva_method_and_payload()
        selector = getattr(self, "_scores_selector", None)
        if payload is None or selector is None or self.tab_scores.toolbar.mode:
            return
        selector.ax = self.tab_scores.ax
        gesture = selector.finish_release(event)
        if gesture is None:
            return
        scores_xy = getattr(self, "_scores_xy", None)
        if scores_xy is None:
            return
        xs, ys = scores_xy
        x0, y0, x1, y1, is_rect = gesture
        xlim = self.tab_scores.ax.get_xlim()
        ylim = self.tab_scores.ax.get_ylim()
        new_indices = resolve_index_selection(
            xs,
            ys,
            self._selected_mva_indices(),
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            is_rect=is_rect,
            ctrl_held=is_ctrl_event(event),
            x_span=abs(xlim[1] - xlim[0]),
            y_span=abs(ylim[1] - ylim[0]),
        )
        fnames = payload.get("fnames", [])
        new_fnames = [fnames[i] for i in new_indices if 0 <= i < len(fnames)]
        self._commit_mva_selection(new_fnames)

    def _on_heatmap_mouse_press(self, event) -> None:
        _method, payload = self._active_mva_method_and_payload()
        selector = getattr(self, "_hm_selector", None)
        coords_x = getattr(self, "_hm_coords_x", None)
        if (
            payload is None
            or selector is None
            or self.tab_heatmap.toolbar.mode
            or coords_x is None
            or len(coords_x) == 0
        ):
            return
        selector.ax = self.tab_heatmap.ax
        selector.begin_press(event)

    def _on_heatmap_mouse_move(self, event) -> None:
        selector = getattr(self, "_hm_selector", None)
        if (
            selector is None
            or selector.rect_start is None
            or self.tab_heatmap.toolbar.mode
        ):
            return
        is_dark = str(self._mva_opt("plot_theme", "Light Mode")) == "Dark Mode"
        selector.ax = self.tab_heatmap.ax
        selector.update_move(event, edgecolor=get_drag_box_edgecolor(is_dark))

    def _on_heatmap_mouse_release(self, event) -> None:
        _method, payload = self._active_mva_method_and_payload()
        selector = getattr(self, "_hm_selector", None)
        if payload is None or selector is None or self.tab_heatmap.toolbar.mode:
            return
        selector.ax = self.tab_heatmap.ax
        gesture = selector.finish_release(event)
        if gesture is None:
            return
        coords_x = getattr(self, "_hm_coords_x", None)
        coords_y = getattr(self, "_hm_coords_y", None)
        if coords_x is None or coords_y is None or len(coords_x) == 0:
            return
        x0, y0, x1, y1, is_rect = gesture
        new_pts = resolve_xy_selection(
            coords_x,
            coords_y,
            self._selected_hm_points(),
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            is_rect=is_rect,
            ctrl_held=is_ctrl_event(event),
        )
        self._commit_mva_selection(self._fnames_from_hm_points(new_pts))

    def _on_scores_canvas_click(self, event) -> None:
        """Backward-compatible single-click handler for Scores canvas."""
        method, payload = self._active_mva_method_and_payload()
        if (
            payload is None
            or event.inaxes is not self.tab_scores.ax
            or event.xdata is None
            or event.ydata is None
            or getattr(event, "button", 1) not in (1, None)
        ):
            return
        if self.tab_scores.toolbar.mode:
            return
        result = payload["result"]
        if method == "cls":
            if result.n_spectra < 1:
                return
            kx = str(combo_data_or_text(self.cbb_score_x) or "")
            ky = str(combo_data_or_text(self.cbb_score_y) or "")
            rx = self._cls_metric_series(result, kx)
            ry = self._cls_metric_series(result, ky)
            if rx is None or ry is None:
                return
            xs, ys = rx[0], ry[0]
        else:
            scores = result.scores if method == "pca" else result.W
            if scores.shape[0] < 1:
                return
            ix = self.cbb_score_x.currentIndex()
            iy = self.cbb_score_y.currentIndex()
            if ix < 0 or iy < 0 or ix >= scores.shape[1] or iy >= scores.shape[1]:
                return
            xs, ys = scores[:, ix], scores[:, iy]
        new_indices = resolve_index_selection(
            xs,
            ys,
            self._selected_mva_indices(),
            x0=float(event.xdata),
            y0=float(event.ydata),
            x1=float(event.xdata),
            y1=float(event.ydata),
            is_rect=False,
            ctrl_held=is_ctrl_event(event),
        )
        fnames = payload.get("fnames", [])
        self._commit_mva_selection([fnames[i] for i in new_indices if 0 <= i < len(fnames)])

    def _on_heatmap_canvas_click(self, event) -> None:
        """Backward-compatible single-click handler for Heatmap canvas."""
        _method, payload = self._active_mva_method_and_payload()
        if (
            payload is None
            or event.inaxes is not self.tab_heatmap.ax
            or event.xdata is None
            or event.ydata is None
            or getattr(event, "button", 1) not in (1, None)
        ):
            return
        if self.tab_heatmap.toolbar.mode:
            return
        coords_x, coords_y, valid_indices, sel_fnames = self._extract_valid_coords(payload)
        if not valid_indices:
            return
        if not getattr(self, "_hm_coord_to_fnames", None):
            cmap_dict: dict[tuple[float, float], list[str]] = {}
            for cx, cy, fn in zip(coords_x, coords_y, sel_fnames):
                cmap_dict.setdefault((round(float(cx), 4), round(float(cy), 4)), []).append(fn)
            self._hm_coord_to_fnames = cmap_dict
        new_pts = resolve_xy_selection(
            coords_x,
            coords_y,
            self._selected_hm_points(),
            x0=float(event.xdata),
            y0=float(event.ydata),
            x1=float(event.xdata),
            y1=float(event.ydata),
            is_rect=False,
            ctrl_held=is_ctrl_event(event),
        )
        self._commit_mva_selection(self._fnames_from_hm_points(new_pts))

    def _select_inspected_spectrum(self, index: int) -> None:
        _method, payload = self._active_mva_method_and_payload()
        if payload is None:
            return
        fnames = payload.get("fnames", [])
        if not (0 <= index < len(fnames)):
            return
        self._commit_mva_selection([fnames[index]])

    # ── CLS Spectrum Fit tab ──────────────────────────────────────────

    def _replot_spectrum_fit(self) -> None:
        if self._cls_payload is None:
            self.tab_spectrum_fit.clear_and_placeholder()
            return
        idx = self.cbb_fit_spectrum.currentIndex()
        result = self._cls_payload["result"]
        if idx < 0 or idx >= result.n_spectra:
            self.tab_spectrum_fit.clear_and_placeholder()
            return
        self._plot_spectrum_fit(idx)

    def _plot_spectrum_fit(self, idx: int) -> None:
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_spectrum_fit.set_plot_theme(plot_theme)
        result = self._cls_payload["result"]
        fnames = self._cls_payload["fnames"]
        data_matrix = self._cls_payload.get("data_matrix")
        y_row = (
            data_matrix[idx]
            if data_matrix is not None and 0 <= idx < len(data_matrix)
            else None
        )
        rec = MCLS.reconstruct_spectrum(result, y_row, idx)
        x_axis = rec["x_axis"]

        colors = self._resolve_cls_colors(result)
        lw = float(self._mva_opt("line_width", 1.2))
        fill_area = bool(self._mva_opt("fill_loading_area", True))
        xaxis_label = tr(str(self._mva_opt("xaxis", "Wavenumber (cm$^{-1}$)")))
        is_dark = plot_theme == "Dark Mode"
        obs_color = "#E6E8EC" if is_dark else "#1F2937"
        sum_color = "#38BDF8" if is_dark else "#0284C7"
        base_color = "#9CA3AF" if is_dark else "#6B7280"
        show_comps = self.cb_fit_components.isChecked()
        show_sum = self.cb_fit_sum.isChecked()
        show_bl = self.cb_fit_baseline.isChecked() and rec["y_baseline"] is not None
        show_res = self.cb_fit_residual.isChecked() and rec["y_residual"] is not None
        decimals = int(self.spin_fit_decimals.value())

        with plt.style.context(self._mva_style_path()):
            self.tab_spectrum_fit.figure.clear()
            if show_res:
                gs = self.tab_spectrum_fit.figure.add_gridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.08)
                ax = self.tab_spectrum_fit.figure.add_subplot(gs[0])
                ax_r = self.tab_spectrum_fit.figure.add_subplot(gs[1], sharex=ax)
                ax.tick_params(labelbottom=False)
            else:
                ax = self.tab_spectrum_fit.figure.add_subplot(111)
                ax_r = None
            self.tab_spectrum_fit.ax = ax

            # Observed spectrum
            if rec["y_obs"] is not None:
                ax.plot(x_axis, rec["y_obs"], lw=lw, color=obs_color, alpha=0.85, label=tr("Observed"))

            # Simultaneous baseline
            if show_bl:
                ax.plot(x_axis, rec["y_baseline"], lw=max(0.8, lw * 0.9), ls="--", color=base_color, label=tr("Baseline"))

            # Scaled component contributions
            if show_comps:
                base_off = rec["y_baseline"] if (show_bl and rec["y_baseline"] is not None) else 0.0
                for k, name in enumerate(result.ref_names):
                    comp_curve = rec["components"][k] + base_off
                    ax.plot(x_axis, comp_curve, lw=max(0.8, lw * 0.9), color=colors[k], label=name)
                    if fill_area:
                        ax.fill_between(x_axis, base_off, comp_curve, color=colors[k], alpha=0.10)

            # Reconstructed sum fit
            if show_sum:
                ax.plot(x_axis, rec["y_fit"], lw=max(1.1, lw * 1.1), ls="-.", color=sum_color, label=tr("Sum Fit"))

            ax.set_ylabel(tr("Intensity"))
            spec_name = fnames[idx] if 0 <= idx < len(fnames) else f"#{idx + 1}"
            ax.set_title(tr("CLS Fit: {name}", name=spec_name))
            self._apply_legend_options(ax, fontsize=7.5)
            self._apply_common_axes_options(ax)

            # Readout badge: scores + R² + Δ(%)
            suffix = "%" if result.config.normalize_scores else ""
            lines = [
                f"{name} = {result.scores[idx, k]:.{decimals}f}{suffix}"
                for k, name in enumerate(result.ref_names)
            ]
            r2_val = result.r2[idx]
            err_val = result.error_pct[idx]
            if np.isfinite(r2_val):
                lines.append(f"R² = {r2_val:.{max(2, decimals)}f}")
            if np.isfinite(err_val):
                lines.append(f"Δ(%) = {err_val:.2f}%")
            ax.text(
                0.985,
                0.96,
                "\n".join(lines),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="#2B2E38" if is_dark else "#F8FAFC",
                    edgecolor="#4B5563" if is_dark else "#CBD5E1",
                    alpha=0.88,
                ),
            )

            if ax_r is not None:
                ax_r.plot(x_axis, rec["y_residual"], lw=max(0.8, lw * 0.9), color=sum_color)
                ax_r.axhline(0, color=base_color, lw=0.6, ls="--")
                ax_r.set_xlabel(xaxis_label)
                ax_r.set_ylabel(tr("Resid."))
                self._apply_common_axes_options(ax_r)
            else:
                ax.set_xlabel(xaxis_label)

        self.tab_spectrum_fit.redraw()

    # ── Heatmap tab ───────────────────────────────────────────────────

    def _replot_heatmap(self):
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            self.tab_heatmap.clear_and_placeholder()
            return
        result = payload["result"]
        if method == "cls":
            key = str(combo_data_or_text(self.cbb_heatmap_comp) or "")
            resolved = self._cls_metric_series(result, key)
            if resolved is None:
                self.tab_heatmap.clear_and_placeholder()
                return
            values, label = resolved
            self._plot_heatmap_values(
                values,
                payload,
                title=tr("Spatial Map: {comp}", comp=label),
                cbar_label=label,
                allow_outlier_removal=(key != "__dominant__"),
            )
        else:
            prefix = "PC" if method == "pca" else "NMF"
            scores = result.scores if method == "pca" else result.W
            comp_idx = self.cbb_heatmap_comp.currentIndex()
            if comp_idx < 0 or comp_idx >= scores.shape[1]:
                return
            self._plot_heatmap_values(
                scores[:, comp_idx],
                payload,
                title=tr("Spatial Map: {comp} Scores", comp=f"{prefix}{comp_idx + 1}"),
                cbar_label=tr("Score Value"),
            )

    def _plot_heatmap(self, scores, fnames, prefix="PC"):
        """Backward-compatible wrapper for direct calls."""
        comp_idx = self.cbb_heatmap_comp.currentIndex()
        if comp_idx < 0 or comp_idx >= scores.shape[1]:
            return
        self._plot_heatmap_values(
            scores[:, comp_idx],
            {"fnames": fnames},
            title=tr("Spatial Map: {comp} Scores", comp=f"{prefix}{comp_idx + 1}"),
            cbar_label=tr("Score Value"),
        )

    def _plot_heatmap_values(
        self,
        values: np.ndarray,
        payload: dict,
        *,
        title: str,
        cbar_label: str,
        allow_outlier_removal: bool = True,
    ) -> None:
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_heatmap.set_plot_theme(plot_theme)
        coords_x, coords_y, valid_indices, sel_fnames = self._extract_valid_coords(payload)
        if not valid_indices:
            self._hm_coords_x = None
            self._hm_coords_y = None
            self._hm_valid_indices = []
            self._hm_coord_to_fnames = {}
            self._hm_geom = None
            if getattr(self, "_hm_selector", None) is not None:
                self._hm_selector.reset()
            self.tab_heatmap.clear_and_placeholder(
                tr("Cannot render heatmap:\nNo spatial (x, y) coordinates found in spectra names.")
            )
            return

        self._hm_coords_x = coords_x
        self._hm_coords_y = coords_y
        self._hm_valid_indices = valid_indices
        coord_to_fnames: dict[tuple[float, float], list[str]] = {}
        for cx, cy, fn in zip(coords_x, coords_y, sel_fnames):
            coord_to_fnames.setdefault((round(float(cx), 4), round(float(cy), 4)), []).append(fn)
        self._hm_coord_to_fnames = coord_to_fnames

        geom = compute_2d_spatial_geometry(coords_x, coords_y)
        self._hm_geom = geom
        dx = float(geom["dx"])
        dy = float(geom["dy"])
        extent = geom["extent"]

        z_data = np.asarray(values, dtype=np.float64)[valid_indices]
        if allow_outlier_removal and bool(self._mva_opt("remove_outlier", True)):
            z_data = remove_map_outliers(z_data)
        cmap_name = str(self._mva_opt("heatmap_cmap", "jet"))
        dot_size = float(self._mva_opt("dot_size", 5.0))
        marker_size = max(15.0, (dot_size ** 2) * 2.4)
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="none")

        with plt.style.context(self._mva_style_path()):
            self.tab_heatmap.figure.clear()
            ax = self.tab_heatmap.figure.add_subplot(111)
            self.tab_heatmap.ax = ax

            if geom["is_regular"]:
                u_x = np.unique(coords_x)
                u_y = np.unique(coords_y)
                nx, ny = len(u_x), len(u_y)
                x_edges = np.linspace(u_x[0] - 0.5 * dx, u_x[-1] + 0.5 * dx, nx + 1)
                y_edges = np.linspace(u_y[0] - 0.5 * dy, u_y[-1] + 0.5 * dy, ny + 1)
                ix = np.clip(np.round((coords_x - u_x[0]) / dx).astype(np.int64), 0, nx - 1)
                iy = np.clip(np.round((coords_y - u_y[0]) / dy).astype(np.int64), 0, ny - 1)
                z_grid = np.full((ny, nx), np.nan, dtype=np.float64)
                if geom["has_duplicates"]:
                    finite_z = np.isfinite(z_data)
                    sums = np.zeros((ny, nx), dtype=np.float64)
                    counts = np.zeros((ny, nx), dtype=np.float64)
                    np.add.at(sums, (iy[finite_z], ix[finite_z]), z_data[finite_z])
                    np.add.at(counts, (iy[finite_z], ix[finite_z]), 1.0)
                    valid_cell = counts > 0
                    z_grid[valid_cell] = sums[valid_cell] / counts[valid_cell]
                else:
                    z_grid[iy, ix] = z_data
                sc = ax.pcolormesh(x_edges, y_edges, z_grid, cmap=cmap, shading="flat")
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
            elif len(coords_x) <= 2000:
                rects = [
                    patches.Rectangle((cx - dx / 2.0, cy - dy / 2.0), dx, dy)
                    for cx, cy in zip(coords_x, coords_y)
                ]
                sc = PatchCollection(rects, cmap=cmap, edgecolors="none")
                sc.set_array(z_data)
                finite_z = z_data[np.isfinite(z_data)]
                if finite_z.size > 0:
                    vmin, vmax = float(finite_z.min()), float(finite_z.max())
                    if vmax > vmin:
                        sc.set_clim(vmin, vmax)
                    else:
                        sc.set_clim(vmin - 0.5, vmax + 0.5)
                sc.set_mouseover(True)

                def _get_cursor_data(event, _xs=coords_x, _ys=coords_y, _zs=z_data, _dx=dx, _dy=dy):
                    if event.xdata is None or event.ydata is None or len(_xs) == 0:
                        return None
                    d2 = (_xs - event.xdata) ** 2 + (_ys - event.ydata) ** 2
                    idx = int(np.argmin(d2))
                    if abs(_xs[idx] - event.xdata) <= _dx / 2.0 and abs(_ys[idx] - event.ydata) <= _dy / 2.0:
                        return float(_zs[idx]) if np.isfinite(_zs[idx]) else None
                    return None

                sc.get_cursor_data = _get_cursor_data
                ax.add_collection(sc)
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
            else:
                sc = ax.scatter(
                    coords_x, coords_y, c=z_data, cmap=cmap, s=marker_size, marker="s"
                )

            if (coords_x.max() - coords_x.min()) > 0 and (coords_y.max() - coords_y.min()) > 0:
                ax.set_aspect("equal", adjustable="box")

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_title(title)
            self._apply_common_axes_options(ax)
            self.tab_heatmap.figure.colorbar(sc, ax=ax, label=cbar_label)

        selector = getattr(self, "_hm_selector", None)
        if selector is not None:
            selector.ax = ax
            selector.selection_collection = None
            selector.selection_markers = None
            selector.rect_patch = None
            selector.rect_start = None
        self.tab_heatmap._has_plot = True
        self._update_heatmap_selection_overlay(draw=False)
        self.tab_heatmap.redraw()

    # ── Summary tab ───────────────────────────────────────────────────

    def _plot_summary(self):
        method, payload = self._active_mva_method_and_payload()
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_summary.set_plot_theme(plot_theme)
        if payload is None:
            self.tab_summary.clear_and_placeholder()
            return

        if method == "cls":
            self._plot_cls_summary(payload)
            return

        is_pca = method == "pca"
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
            axs = self.tab_summary.figure.subplots(2, 2)
            ax_scree, ax_loadings = axs[0, 0], axs[0, 1]
            ax_sc1, ax_sc2 = axs[1, 0], axs[1, 1]

            if not is_pca:
                ax_scree.set_visible(False)
            else:
                n = len(explained_var_ratio)
                indices = np.arange(1, min(n + 1, 11))
                ax_scree.bar(indices, explained_var_ratio[:10] * 100, color=colors[0], alpha=0.85)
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

            if scores.shape[1] >= 2:
                ax_sc1.scatter(scores[:, 0], scores[:, 1], s=scatter_size, c=colors[0], alpha=0.75)
                x_label, y_label = f"{prefix}1", f"{prefix}2"
                if explained_var_ratio is not None:
                    x_label += f" ({explained_var_ratio[0]*100:.1f}%)"
                    y_label += f" ({explained_var_ratio[1]*100:.1f}%)"
                ax_sc1.set_xlabel(x_label, fontsize=8)
                ax_sc1.set_ylabel(y_label, fontsize=8)
                ax_sc1.set_title(tr("Scores: {x} vs {y}", x=f"{prefix}1", y=f"{prefix}2"), fontsize=9)
                ax_sc1.axhline(0, color="gray", lw=0.5, ls="--")
                ax_sc1.axvline(0, color="gray", lw=0.5, ls="--")
                ax_sc1.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_sc1)
            else:
                ax_sc1.set_visible(False)

            if scores.shape[1] >= 3:
                ax_sc2.scatter(scores[:, 1], scores[:, 2], s=scatter_size, c=colors[1], alpha=0.75)
                x_label, y_label = f"{prefix}2", f"{prefix}3"
                if explained_var_ratio is not None:
                    x_label += f" ({explained_var_ratio[1]*100:.1f}%)"
                    y_label += f" ({explained_var_ratio[2]*100:.1f}%)"
                ax_sc2.set_xlabel(x_label, fontsize=8)
                ax_sc2.set_ylabel(y_label, fontsize=8)
                ax_sc2.set_title(tr("Scores: {x} vs {y}", x=f"{prefix}2", y=f"{prefix}3"), fontsize=9)
                ax_sc2.axhline(0, color="gray", lw=0.5, ls="--")
                ax_sc2.axvline(0, color="gray", lw=0.5, ls="--")
                ax_sc2.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_sc2)
            else:
                ax_sc2.set_visible(False)

        self.tab_summary.redraw()

    def _plot_cls_summary(self, payload: dict) -> None:
        result = payload["result"]
        colors = self._resolve_cls_colors(result)
        lw = float(self._mva_opt("line_width", 1.2))
        dot_size = float(self._mva_opt("dot_size", 5.0))
        fill_area = bool(self._mva_opt("fill_loading_area", True))
        xaxis_label = tr(str(self._mva_opt("xaxis", "Wavenumber (cm$^{-1}$)")))
        cmap_name = str(self._mva_opt("heatmap_cmap", "jet"))
        is_dark = str(self._mva_opt("plot_theme", "Light Mode")) == "Dark Mode"
        obs_color = "#E6E8EC" if is_dark else "#1F2937"
        sum_color = "#38BDF8" if is_dark else "#0284C7"

        data_matrix = payload.get("data_matrix")
        y_row0 = data_matrix[0] if (data_matrix is not None and len(data_matrix) > 0) else None
        rec = MCLS.reconstruct_spectrum(result, y_row0, 0)
        coords_x, coords_y, v_idx, _ = self._extract_valid_coords(payload)

        with plt.style.context(self._mva_style_path()):
            self.tab_summary.figure.clear()
            axs = self.tab_summary.figure.subplots(2, 2)
            ax_load, ax_fit = axs[0, 0], axs[0, 1]
            ax_map, ax_err = axs[1, 0], axs[1, 1]

            # 1. Reference Loadings
            for k, name in enumerate(result.ref_names):
                ax_load.plot(result.x_axis, result.loadings_aligned[k], lw=lw, color=colors[k], label=name)
                if fill_area:
                    ax_load.fill_between(result.x_axis, result.loadings_aligned[k], color=colors[k], alpha=0.08)
            ax_load.set_title(tr("Reference Loadings"), fontsize=9)
            ax_load.set_xlabel(xaxis_label, fontsize=8)
            self._apply_legend_options(ax_load, fontsize=6)
            ax_load.tick_params(labelsize=8)
            self._apply_common_axes_options(ax_load)

            # 2. First Spectrum Fit preview
            if rec["y_obs"] is not None:
                ax_fit.plot(rec["x_axis"], rec["y_obs"], lw=lw, color=obs_color, alpha=0.85, label=tr("Observed"))
            ax_fit.plot(rec["x_axis"], rec["y_fit"], lw=lw, ls="--", color=sum_color, label=tr("Sum Fit"))
            ax_fit.set_title(
                tr("Spectrum Fit (Δ={err}%)", err=f"{result.error_pct[0]:.1f}" if np.isfinite(result.error_pct[0]) else "—"),
                fontsize=9,
            )
            ax_fit.set_xlabel(xaxis_label, fontsize=8)
            self._apply_legend_options(ax_fit, fontsize=6)
            ax_fit.tick_params(labelsize=8)
            self._apply_common_axes_options(ax_fit)

            # 3. Spatial error map (if spatial) OR mean/first-spectrum scores bar
            if v_idx and result.n_spectra > 1:
                z_err = result.error_pct[v_idx]
                if bool(self._mva_opt("remove_outlier", True)):
                    z_err = remove_map_outliers(z_err)
                sc = ax_map.scatter(coords_x, coords_y, c=z_err, cmap=cmap_name, s=max(10.0, (dot_size ** 2) * 1.4), marker="s")
                ax_map.set_title(tr("Fit Error Δ(%)"), fontsize=9)
                ax_map.set_xlabel("X", fontsize=8)
                ax_map.set_ylabel("Y", fontsize=8)
                ax_map.tick_params(labelsize=8)
                self.tab_summary.figure.colorbar(sc, ax=ax_map)
            else:
                mean_scores = np.nanmean(result.scores, axis=0)
                x_pos = np.arange(result.n_components)
                ax_map.bar(x_pos, mean_scores, color=colors, alpha=0.85)
                ax_map.set_xticks(x_pos)
                ax_map.set_xticklabels(result.ref_names, rotation=20, ha="right", fontsize=7)
                ax_map.set_title(tr("Mean Scores"), fontsize=9)
                ax_map.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_map)

            # 4. Score scatter (if >=2 components & >=2 spectra) OR error distribution
            if result.n_components >= 2 and result.n_spectra >= 2:
                ax_err.scatter(result.scores[:, 0], result.scores[:, 1], s=max(8.0, (dot_size ** 2) * 0.8), c=sum_color, alpha=0.75)
                ax_err.set_xlabel(result.ref_names[0], fontsize=8)
                ax_err.set_ylabel(result.ref_names[1], fontsize=8)
                ax_err.set_title(tr("Scores: {x} vs {y}", x=result.ref_names[0], y=result.ref_names[1]), fontsize=9)
                ax_err.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_err)
            else:
                indices = np.arange(result.n_spectra)
                ax_err.bar(indices, result.error_pct, color=colors[0], alpha=0.85)
                ax_err.set_title(tr("Fit Error Δ(%)"), fontsize=9)
                ax_err.set_xlabel(tr("Spectrum"), fontsize=8)
                ax_err.tick_params(labelsize=8)
                self._apply_common_axes_options(ax_err)

        self.tab_summary.redraw()

    # ── Scree / Loadings / Scores / Residuals ─────────────────────────

    def _plot_scree(self, explained_var_ratio, cumulative):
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

            bars = ax.bar(indices, explained_var_ratio * 100, color=colors[0], edgecolor=colors[0], alpha=0.85, zorder=2)
            for bar, val in zip(bars, explained_var_ratio * 100):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=8,
                )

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

    def _plot_loadings(
        self,
        x_axis,
        loadings,
        prefix="PC",
        explained_var_ratio=None,
        *,
        labels: list[str] | None = None,
        colors_override: list[str | None] | None = None,
    ):
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_loadings.set_plot_theme(plot_theme)
        n_components = loadings.shape[0]
        palette = self._mva_series_colors(n_components)
        lw = float(self._mva_opt("line_width", 1.2))
        fill_area = bool(self._mva_opt("fill_loading_area", True))
        xaxis_label = tr(str(self._mva_opt("xaxis", "Wavenumber (cm$^{-1}$)")))

        with plt.style.context(self._mva_style_path()):
            self.tab_loadings.figure.clear()
            ax = self.tab_loadings.figure.add_subplot(111)
            self.tab_loadings.ax = ax

            for i in range(n_components):
                override_c = colors_override[i] if (colors_override and i < len(colors_override)) else None
                color = override_c or palette[i]
                label = labels[i] if (labels and i < len(labels)) else f"{prefix}{i+1}"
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
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            self.tab_scores.clear_and_placeholder()
            return
        result = payload["result"]
        if method == "cls":
            kx = str(combo_data_or_text(self.cbb_score_x) or "")
            ky = str(combo_data_or_text(self.cbb_score_y) or "")
            rx = self._cls_metric_series(result, kx)
            ry = self._cls_metric_series(result, ky)
            if rx is None or ry is None:
                self.tab_scores.clear_and_placeholder()
                return
            self._plot_scores_xy(rx[0], ry[0], rx[1], ry[1])
        elif method == "pca":
            self._plot_scores(
                result.scores,
                payload["fnames"],
                prefix="PC",
                explained_var_ratio=result.explained_variance_ratio,
            )
        else:
            self._plot_scores(result.W, payload["fnames"], prefix="NMF")

    def _plot_scores(self, scores, fnames, prefix="PC", explained_var_ratio=None):
        ix = self.cbb_score_x.currentIndex()
        iy = self.cbb_score_y.currentIndex()
        if ix < 0 or iy < 0 or ix >= scores.shape[1] or iy >= scores.shape[1]:
            return
        x_label = f"{prefix}{ix+1}"
        y_label = f"{prefix}{iy+1}"
        if explained_var_ratio is not None:
            if ix < len(explained_var_ratio):
                x_label += f" ({explained_var_ratio[ix]*100:.1f}%)"
            if iy < len(explained_var_ratio):
                y_label += f" ({explained_var_ratio[iy]*100:.1f}%)"
        self._plot_scores_xy(
            scores[:, ix],
            scores[:, iy],
            x_label,
            y_label,
            title=tr("Scores: {x} vs {y}", x=f"{prefix}{ix+1}", y=f"{prefix}{iy+1}"),
        )

    def _plot_scores_xy(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray,
        x_label: str,
        y_label: str,
        *,
        title: str | None = None,
    ) -> None:
        plot_theme = str(self._mva_opt("plot_theme", "Light Mode"))
        self.tab_scores.set_plot_theme(plot_theme)
        colors = self._mva_series_colors(4)
        dot_size = float(self._mva_opt("dot_size", 5.0))
        marker_size = max(12.0, (dot_size ** 2) * 2.0)
        x_arr = np.asarray(x_data, dtype=np.float64)
        y_arr = np.asarray(y_data, dtype=np.float64)
        self._scores_xy = (x_arr, y_arr)

        with plt.style.context(self._mva_style_path()):
            self.tab_scores.figure.clear()
            ax = self.tab_scores.figure.add_subplot(111)
            self.tab_scores.ax = ax

            self._scores_scatter = ax.scatter(
                x_arr,
                y_arr,
                s=marker_size,
                c=colors[0],
                edgecolors=colors[0],
                alpha=0.85,
                zorder=3,
            )
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_title(title or tr("Scores: {x} vs {y}", x=x_label, y=y_label))
            ax.axhline(0, color="gray", lw=0.5, ls="--")
            ax.axvline(0, color="gray", lw=0.5, ls="--")
            self._apply_common_axes_options(ax)

        selector = getattr(self, "_scores_selector", None)
        if selector is not None:
            selector.ax = ax
            selector.selection_collection = None
            selector.selection_markers = None
            selector.rect_patch = None
            selector.rect_start = None
        self.tab_scores._has_plot = True
        self._update_scores_selection_overlay(draw=False)
        self.tab_scores.redraw()

    def _plot_residuals(self, fnames, reconstruction_errors):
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

            if n <= 30:
                short_names = [f[:15] + "…" if len(f) > 15 else f for f in fnames]
                ax.set_xticks(indices)
                ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=7)
            else:
                ax.set_xticks([0, n // 4, n // 2, 3 * n // 4, n - 1])

            self._apply_common_axes_options(ax)

        self.tab_residuals.redraw()

    def _retranslate_plots(self):
        method, payload = self._active_mva_method_and_payload()
        if payload is None:
            self._show_all_placeholders()
            return
        result = payload["result"]
        if method == "pca":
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
        elif method == "nmf":
            self._plot_summary()
            self._plot_loadings(payload["x_axis"], result.H, prefix="NMF")
            self._replot_heatmap()
            self._replot_scores()
            self._plot_residuals(payload["fnames"], payload["reconstruction_errors"])
        else:
            self._plot_summary()
            self._replot_spectrum_fit()
            self._plot_loadings(
                result.x_axis,
                result.loadings_aligned,
                prefix="CLS",
                labels=result.ref_names,
                colors_override=result.ref_colors,
            )
            self._replot_heatmap()
            self._replot_scores()
            self._plot_residuals(payload["fnames"], payload["reconstruction_errors"])
