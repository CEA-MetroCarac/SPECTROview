"""View for Multivariate Analysis (MVA) tab — UI controls and result plots.

Provides a tabbed interface for visualizing PCA, NMF, and Classical Least
Squares (CLS / E-CLS) results with dedicated tabs for Summary, Scree Plot
(PCA), Spectrum Fit (CLS), Loadings, Heatmap, Scores, and Residuals. Each tab
includes a themed bottom plot control bar for interactive exploration, live
coordinates, clipboard copy, and figure export.

References
----------
.. [1] S. Wold, K. Esbensen, and P. Geladi, "Principal component analysis,"
       *Chemometrics and intelligent laboratory systems*, vol. 2, no. 1-3,
       pp. 37-52, 1987.
.. [2] D. D. Lee and H. S. Seung, "Learning the parts of objects by
       non-negative matrix factorization," *Nature*, vol. 401, no. 6755,
       pp. 788-791, 1999.
.. [3] C. L. Lawson and R. J. Hanson, *Solving Least Squares Problems*,
       SIAM, 1995.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import (
    bind_placeholder,
    bind_tab_text,
    bind_text,
    bind_title,
    bind_tooltip,
    combo_data_or_text,
    on_language_changed,
    tr,
)
from spectroview.view.components.lower_tabs.mva.v_cls_controls import VCLSControls
from spectroview.view.components.lower_tabs.mva.v_mva_options import MVAOptionsMenuMixin
from spectroview.view.components.lower_tabs.mva.v_mva_plots import MVAPlotMixin, _PlotTab
from spectroview.view.components.map_viewer.map_selection import MapCanvasSelector
from spectroview.view.theme import Icons, current_tokens


class VMVA(QWidget, MVAOptionsMenuMixin, MVAPlotMixin):
    """View for Multivariate Analysis (MVA) feature (PCA, NMF, CLS).

    The right panel uses a QTabWidget with dedicated tabs for each plot type
    (Summary, Scree Plot [PCA], Spectrum Fit [CLS], Loadings, Heatmap, Scores,
    Residuals), each equipped with a themed bottom plot toolbar.
    """

    # ───── View → ViewModel signals ─────
    run_pca_requested = Signal(int, bool)             # n_components, center
    run_nmf_requested = Signal(int, int, float, int)  # n_components, max_iter, tol, seed
    run_cls_requested = Signal(object)                # CLSConfig
    method_changed = Signal(str)                      # "cls" | "pca" | "nmf"
    reinit_requested = Signal()                       # clear all current MVA results, plots, and overlays
    send_to_graphs_requested = Signal(str)            # df_name
    spectrum_inspected = Signal(str)                  # fname clicked in Scores/Heatmap (legacy)
    spectra_selected = Signal(list)                   # list[str] fnames selected in Scores/Heatmap
    spectra_overlay_toggled = Signal(bool)            # overlay MVA components in Spectra Viewer
    view_options_changed = Signal()                   # emitted when MVA view options change

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pca_payload = None   # cached PCA results for re-plotting
        self._nmf_payload = None   # cached NMF results for re-plotting
        self._cls_payload = None   # cached CLS results for re-plotting
        self._status_is_ready = False
        self._maps_mode = False
        self._syncing_method = False
        self._selected_fnames: list[str] = []
        self._fname_to_mva_idx: dict[str, int] = {}
        self._hm_selector: MapCanvasSelector | None = None
        self._scores_selector: MapCanvasSelector | None = None
        self._hm_geom: dict | None = None
        self._hm_coords_x = None
        self._hm_coords_y = None
        self._hm_valid_indices: list[int] = []
        self._hm_coord_to_fnames: dict[tuple[float, float], list[str]] = {}
        self._scores_xy = None
        self._scores_scatter = None
        self._init_view_options()
        self.init_ui()
        on_language_changed(self, self._retranslate_mva)

    # ══════════════════════════════════════════════════════════════════
    # UI Construction
    # ══════════════════════════════════════════════════════════════════

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal)
        self.splitter = splitter
        main_layout.addWidget(splitter)

        # ── LEFT PANEL: Controls ──────────────────────────────────────
        left_scroll_area = QScrollArea()
        left_scroll_area.setFrameShape(QScrollArea.NoFrame)
        left_scroll_area.setWidgetResizable(True)
        left_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll_area.setMinimumWidth(340)
        left_scroll_area.setMaximumWidth(440)
        self.left_scroll_area = left_scroll_area

        left_panel = QWidget()
        self.left_panel = left_panel
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 10, 4)
        left_layout.setSpacing(6)

        # Method selection (CLS first and checked by default)
        method_layout = QHBoxLayout()
        method_layout.setSpacing(8)
        lbl_method = QLabel()
        bind_text(lbl_method, "Method:")
        method_layout.addWidget(lbl_method)
        self.rb_cls = QRadioButton("CLS")
        self.rb_pca = QRadioButton("PCA")
        self.rb_nmf = QRadioButton("NMF")
        self.rb_cls.setChecked(True)
        self.method_group = QButtonGroup(self)
        self.method_group.addButton(self.rb_cls)
        self.method_group.addButton(self.rb_pca)
        self.method_group.addButton(self.rb_nmf)

        for rb in (self.rb_cls, self.rb_pca, self.rb_nmf):
            rb.setStyleSheet(
                "QRadioButton { spacing: 5px; min-height: 20px; }"
            )
            rb.setMinimumWidth(56)
            method_layout.addWidget(rb)
        method_layout.addStretch(1)
        left_layout.addLayout(method_layout)

        # ── PCA Parameters ────────────────────────────────────────────
        self.grp_pca_params = QGroupBox()
        bind_title(self.grp_pca_params, "PCA Parameters")
        pca_params_layout = QVBoxLayout(self.grp_pca_params)

        row_nc_pca = QHBoxLayout()
        lbl_nc_pca = QLabel()
        bind_text(lbl_nc_pca, "Components:")
        row_nc_pca.addWidget(lbl_nc_pca)
        self.spin_n_components_pca = QSpinBox()
        self.spin_n_components_pca.setRange(2, 50)
        self.spin_n_components_pca.setValue(5)
        row_nc_pca.addWidget(self.spin_n_components_pca)
        pca_params_layout.addLayout(row_nc_pca)

        self.cb_center = QCheckBox()
        bind_text(self.cb_center, "Mean centering")
        self.cb_center.setChecked(True)
        bind_tooltip(
            self.cb_center,
            "Subtract the mean spectrum before SVD.\n"
            "Standard practice for PCA on spectral data.",
        )
        pca_params_layout.addWidget(self.cb_center)
        left_layout.addWidget(self.grp_pca_params)

        # ── NMF Parameters ────────────────────────────────────────────
        self.grp_nmf_params = QGroupBox()
        bind_title(self.grp_nmf_params, "NMF Parameters")
        nmf_params_layout = QVBoxLayout(self.grp_nmf_params)

        row_nc_nmf = QHBoxLayout()
        lbl_nc_nmf = QLabel()
        bind_text(lbl_nc_nmf, "Components:")
        row_nc_nmf.addWidget(lbl_nc_nmf)
        self.spin_n_components_nmf = QSpinBox()
        self.spin_n_components_nmf.setRange(2, 50)
        self.spin_n_components_nmf.setValue(5)
        row_nc_nmf.addWidget(self.spin_n_components_nmf)
        nmf_params_layout.addLayout(row_nc_nmf)

        row_iter = QHBoxLayout()
        lbl_max_iter = QLabel()
        bind_text(lbl_max_iter, "Max iterations:")
        row_iter.addWidget(lbl_max_iter)
        self.spin_max_iter = QSpinBox()
        self.spin_max_iter.setRange(50, 5000)
        self.spin_max_iter.setValue(500)
        self.spin_max_iter.setSingleStep(50)
        row_iter.addWidget(self.spin_max_iter)
        nmf_params_layout.addLayout(row_iter)

        row_tol = QHBoxLayout()
        lbl_tol = QLabel()
        bind_text(lbl_tol, "Tolerance:")
        row_tol.addWidget(lbl_tol)
        self.spin_tol = QDoubleSpinBox()
        self.spin_tol.setDecimals(6)
        self.spin_tol.setRange(1e-8, 1.0)
        self.spin_tol.setValue(1e-4)
        self.spin_tol.setSingleStep(1e-4)
        row_tol.addWidget(self.spin_tol)
        nmf_params_layout.addLayout(row_tol)

        row_seed = QHBoxLayout()
        lbl_seed = QLabel()
        bind_text(lbl_seed, "Random seed:")
        row_seed.addWidget(lbl_seed)
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 99999)
        self.spin_seed.setValue(42)
        bind_tooltip(self.spin_seed, "Random seed for reproducible NMF results")
        row_seed.addWidget(self.spin_seed)
        nmf_params_layout.addLayout(row_seed)
        left_layout.addWidget(self.grp_nmf_params)

        # ── CLS Parameters & Reference Manager ────────────────────────
        self.cls_controls = VCLSControls(self, embed_actions=False)
        left_layout.addWidget(self.cls_controls)

        # Run & Reinit buttons (placed above CLS Map & Synthesis groupbox)
        self.run_actions_row = QWidget()
        run_row_layout = QHBoxLayout(self.run_actions_row)
        run_row_layout.setContentsMargins(0, 0, 0, 0)
        run_row_layout.setSpacing(6)

        self.btn_run = QPushButton()
        bind_text(self.btn_run, "Run Analysis")
        self.btn_run.setMinimumHeight(30)
        self._apply_run_button_style()
        run_row_layout.addWidget(self.btn_run, stretch=1)

        self.btn_reinit = QPushButton()
        bind_text(self.btn_reinit, "Reinit")
        bind_tooltip(self.btn_reinit, "Clear all current MVA analysis results and overlays")
        self.btn_reinit.setMinimumHeight(30)
        self._apply_reinit_button_style()
        run_row_layout.addWidget(self.btn_reinit)

        left_layout.addWidget(self.run_actions_row)

        # Post-fit CLS Map & Synthesis actions (visible in CLS mode only)
        left_layout.addWidget(self.cls_controls.grp_actions)

        # Spectra Viewer MVA loading-contribution overlay toggle
        self.cb_overlay_spectra = QCheckBox()
        bind_text(self.cb_overlay_spectra, "Overlay in Spectra Viewer")
        bind_tooltip(
            self.cb_overlay_spectra,
            "Display MVA loading/component contributions and reconstruction\n"
            "in the Spectra Viewer when a single spectrum is selected.",
        )
        self.cb_overlay_spectra.setChecked(True)
        self.cb_overlay_spectra.toggled.connect(self.spectra_overlay_toggled.emit)
        left_layout.addWidget(self.cb_overlay_spectra)

        # Export section
        grp_export = QGroupBox()
        bind_title(grp_export, "Export to Graphs")
        export_layout = QVBoxLayout(grp_export)
        self.ent_df_name = QLineEdit()
        bind_placeholder(self.ent_df_name, "DataFrame name")
        self.ent_df_name.setText("MVA_scores")
        export_layout.addWidget(self.ent_df_name)
        self.btn_send = QPushButton()
        bind_text(self.btn_send, "Send to Graphs")
        self._apply_send_button_style()
        export_layout.addWidget(self.btn_send)
        left_layout.addWidget(grp_export)

        # Status
        tok = current_tokens()
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet(f"color: {tok.text_muted}; font-style: italic;")
        left_layout.addWidget(self.lbl_status)
        left_layout.addStretch()

        # ── RIGHT PANEL: Tabbed plot area ─────────────────────────────
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(3, 0, 0, 0)

        self.plot_tabs = QTabWidget()

        # Create plot tabs (7 total: Spectrum Fit visible only in CLS mode)
        self.tab_summary = _PlotTab(export_stem="mva_summary")
        self.tab_scree = _PlotTab(export_stem="mva_scree")
        self.tab_spectrum_fit = _PlotTab(export_stem="mva_spectrum_fit")
        self.tab_loadings = _PlotTab(export_stem="mva_loadings")
        self.tab_heatmap = _PlotTab(export_stem="mva_heatmap")
        self.tab_scores = _PlotTab(export_stem="mva_scores")
        self.tab_residuals = _PlotTab(export_stem="mva_residuals")
        self._wire_copy_data_providers()

        self.options_menu = self._create_options_menu()
        for key, tab in (
            ("summary", self.tab_summary),
            ("scree", self.tab_scree),
            ("spectrum_fit", self.tab_spectrum_fit),
            ("loadings", self.tab_loadings),
            ("heatmap", self.tab_heatmap),
            ("scores", self.tab_scores),
            ("residuals", self.tab_residuals),
        ):
            tab.set_options_menu(self.options_menu)
            tab.set_copy_options_provider(self._get_copy_options)
            tab.set_retheme_callback(
                lambda theme_key, k=key: self._retheme_single_tab_for_export(
                    k, theme_key
                )
            )

        self.plot_tabs.addTab(self.tab_summary, tr("Summary"))
        self.plot_tabs.addTab(self.tab_scree, tr("Scree Plot"))
        self.plot_tabs.addTab(self.tab_loadings, tr("Loadings"))
        self.plot_tabs.addTab(self.tab_heatmap, tr("Heatmap"))
        self.plot_tabs.addTab(self.tab_scores, tr("Scores"))
        self.plot_tabs.addTab(self.tab_residuals, tr("Residuals"))
        bind_tab_text(self.plot_tabs, self.tab_summary, "Summary")
        bind_tab_text(self.plot_tabs, self.tab_scree, "Scree Plot")
        bind_tab_text(self.plot_tabs, self.tab_spectrum_fit, "Spectrum Fit")
        bind_tab_text(self.plot_tabs, self.tab_loadings, "Loadings")
        bind_tab_text(self.plot_tabs, self.tab_heatmap, "Heatmap")
        bind_tab_text(self.plot_tabs, self.tab_scores, "Scores")
        bind_tab_text(self.plot_tabs, self.tab_residuals, "Residuals")

        # Interactive selection wiring on Scores and Heatmap canvases (reusing MapCanvasSelector)
        self._scores_selector = MapCanvasSelector(
            self.tab_scores.ax, self.tab_scores.canvas
        )
        self._hm_selector = MapCanvasSelector(
            self.tab_heatmap.ax, self.tab_heatmap.canvas
        )
        self.tab_scores.canvas.mpl_connect(
            "button_press_event", self._on_scores_mouse_press
        )
        self.tab_scores.canvas.mpl_connect(
            "motion_notify_event", self._on_scores_mouse_move
        )
        self.tab_scores.canvas.mpl_connect(
            "button_release_event", self._on_scores_mouse_release
        )
        self.tab_heatmap.canvas.mpl_connect(
            "button_press_event", self._on_heatmap_mouse_press
        )
        self.tab_heatmap.canvas.mpl_connect(
            "motion_notify_event", self._on_heatmap_mouse_move
        )
        self.tab_heatmap.canvas.mpl_connect(
            "button_release_event", self._on_heatmap_mouse_release
        )

        # ── Contextual control strips beneath the tab widget ──────────
        # 1. CLS Spectrum Fit controls
        fit_controls = QWidget()
        fit_layout = QHBoxLayout(fit_controls)
        fit_layout.setContentsMargins(4, 2, 4, 2)
        fit_layout.setSpacing(6)
        self.btn_prev_fit_spec = QPushButton("◀")
        self.btn_prev_fit_spec.setFixedWidth(26)
        self.btn_prev_fit_spec.clicked.connect(lambda: self._step_fit_spectrum(-1))
        fit_layout.addWidget(self.btn_prev_fit_spec)

        self.cbb_fit_spectrum = QComboBox()
        self.cbb_fit_spectrum.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.cbb_fit_spectrum.setMinimumWidth(140)
        self.cbb_fit_spectrum.currentIndexChanged.connect(self._replot_spectrum_fit)
        fit_layout.addWidget(self.cbb_fit_spectrum, stretch=1)

        self.btn_next_fit_spec = QPushButton("▶")
        self.btn_next_fit_spec.setFixedWidth(26)
        self.btn_next_fit_spec.clicked.connect(lambda: self._step_fit_spectrum(1))
        fit_layout.addWidget(self.btn_next_fit_spec)

        self.cb_fit_components = QCheckBox()
        bind_text(self.cb_fit_components, "Components")
        self.cb_fit_components.setChecked(True)
        self.cb_fit_components.toggled.connect(self._replot_spectrum_fit)
        fit_layout.addWidget(self.cb_fit_components)

        self.cb_fit_sum = QCheckBox()
        bind_text(self.cb_fit_sum, "Sum")
        self.cb_fit_sum.setChecked(True)
        self.cb_fit_sum.toggled.connect(self._replot_spectrum_fit)
        fit_layout.addWidget(self.cb_fit_sum)

        self.cb_fit_baseline = QCheckBox()
        bind_text(self.cb_fit_baseline, "Baseline")
        self.cb_fit_baseline.setChecked(True)
        self.cb_fit_baseline.toggled.connect(self._replot_spectrum_fit)
        fit_layout.addWidget(self.cb_fit_baseline)

        self.cb_fit_residual = QCheckBox()
        bind_text(self.cb_fit_residual, "Residual")
        self.cb_fit_residual.setChecked(True)
        self.cb_fit_residual.toggled.connect(self._replot_spectrum_fit)
        fit_layout.addWidget(self.cb_fit_residual)

        lbl_dec = QLabel()
        bind_text(lbl_dec, "Decimals:")
        fit_layout.addWidget(lbl_dec)
        self.spin_fit_decimals = QSpinBox()
        self.spin_fit_decimals.setRange(0, 6)
        self.spin_fit_decimals.setValue(3)
        self.spin_fit_decimals.setFixedWidth(44)
        self.spin_fit_decimals.valueChanged.connect(self._replot_spectrum_fit)
        fit_layout.addWidget(self.spin_fit_decimals)
        self.spectrum_fit_controls = fit_controls

        # 2. Score axis selectors
        score_controls = QWidget()
        score_controls_layout = QHBoxLayout(score_controls)
        score_controls_layout.setContentsMargins(4, 2, 4, 2)
        lbl_score_axes = QLabel()
        bind_text(lbl_score_axes, "Score axes:")
        score_controls_layout.addWidget(lbl_score_axes)
        score_controls_layout.addWidget(QLabel("X:"))
        self.cbb_score_x = QComboBox()
        self.cbb_score_x.setMinimumWidth(80)
        score_controls_layout.addWidget(self.cbb_score_x)
        score_controls_layout.addWidget(QLabel("Y:"))
        self.cbb_score_y = QComboBox()
        self.cbb_score_y.setMinimumWidth(80)
        score_controls_layout.addWidget(self.cbb_score_y)
        score_controls_layout.addStretch()
        self.score_controls = score_controls

        # 3. Heatmap controls
        heatmap_controls = QWidget()
        heatmap_controls_layout = QHBoxLayout(heatmap_controls)
        heatmap_controls_layout.setContentsMargins(4, 2, 4, 2)
        lbl_comp_map = QLabel()
        bind_text(lbl_comp_map, "Component to map:")
        heatmap_controls_layout.addWidget(lbl_comp_map)
        self.cbb_heatmap_comp = QComboBox()
        self.cbb_heatmap_comp.setMinimumWidth(110)
        heatmap_controls_layout.addWidget(self.cbb_heatmap_comp)
        heatmap_controls_layout.addStretch()
        self.heatmap_controls = heatmap_controls

        right_layout.addWidget(self.plot_tabs)
        right_layout.addWidget(self.spectrum_fit_controls)
        right_layout.addWidget(self.score_controls)
        right_layout.addWidget(self.heatmap_controls)

        left_scroll_area.setWidget(left_panel)
        splitter.addWidget(left_scroll_area)
        splitter.addWidget(right_panel)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 690])

        # ── Internal connections ──────────────────────────────────────
        self.rb_pca.toggled.connect(self._on_method_changed)
        self.rb_nmf.toggled.connect(self._on_method_changed)
        self.rb_cls.toggled.connect(self._on_method_changed)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_reinit.clicked.connect(self.reinit_requested.emit)
        self.btn_send.clicked.connect(self._on_send)
        self.cbb_score_x.currentIndexChanged.connect(self._replot_scores)
        self.cbb_score_y.currentIndexChanged.connect(self._replot_scores)
        self.cbb_heatmap_comp.currentIndexChanged.connect(self._replot_heatmap)
        self.plot_tabs.currentChanged.connect(self._on_tab_changed)

        # Initial state
        self._syncing_method = True
        try:
            self._on_method_changed(True)
        finally:
            self._syncing_method = False
        self._show_all_placeholders()

    # ══════════════════════════════════════════════════════════════════
    # Internal UI logic
    # ══════════════════════════════════════════════════════════════════

    def set_maps_mode(self, enabled: bool) -> None:
        """Toggle Maps-specific controls inside the CLS sub-panel."""
        self._maps_mode = bool(enabled)
        self.cls_controls.set_maps_mode(self._maps_mode)

    def _on_method_changed(self, checked: bool = True):
        """Show/hide method-specific parameter groups and tabs."""
        if not checked:
            return
        is_pca = self.rb_pca.isChecked()
        is_nmf = self.rb_nmf.isChecked()
        is_cls = self.rb_cls.isChecked()

        self.grp_pca_params.setVisible(is_pca)
        self.grp_nmf_params.setVisible(is_nmf)
        self.cls_controls.setVisible(is_cls)
        self.cls_controls.grp_actions.setVisible(is_cls)

        # Scree Plot tab: PCA only
        scree_idx = self.plot_tabs.indexOf(self.tab_scree)
        if is_pca:
            if scree_idx < 0:
                self.plot_tabs.insertTab(1, self.tab_scree, tr("Scree Plot"))
                bind_tab_text(self.plot_tabs, self.tab_scree, "Scree Plot")
        else:
            if scree_idx >= 0:
                self.plot_tabs.removeTab(scree_idx)

        # Spectrum Fit tab: CLS only
        fit_idx = self.plot_tabs.indexOf(self.tab_spectrum_fit)
        if is_cls:
            if fit_idx < 0:
                self.plot_tabs.insertTab(1, self.tab_spectrum_fit, tr("Spectrum Fit"))
                bind_tab_text(self.plot_tabs, self.tab_spectrum_fit, "Spectrum Fit")
        else:
            if fit_idx >= 0:
                self.plot_tabs.removeTab(fit_idx)

        self._update_score_controls_visibility()

        if not self._syncing_method:
            method_key = "pca" if is_pca else ("nmf" if is_nmf else "cls")
            self.method_changed.emit(method_key)

    def _set_method_checked_silently(self, method: str) -> None:
        """Select a method radio button and update tab visibility without emitting ``method_changed``."""
        target = {
            "pca": self.rb_pca,
            "nmf": self.rb_nmf,
            "cls": self.rb_cls,
        }.get(method)
        if target is None:
            return
        self._syncing_method = True
        try:
            target.setChecked(True)
            self._on_method_changed(True)
        finally:
            self._syncing_method = False

    def _apply_payload_params(self, method: str, payload: dict) -> None:
        """Synchronize method parameter widgets from a restored payload without re-running."""
        params = payload.get("params") or {}
        if method == "pca":
            if "n_components" in params:
                self.spin_n_components_pca.blockSignals(True)
                self.spin_n_components_pca.setValue(int(params["n_components"]))
                self.spin_n_components_pca.blockSignals(False)
            if "center" in params:
                self.cb_center.blockSignals(True)
                self.cb_center.setChecked(bool(params["center"]))
                self.cb_center.blockSignals(False)
        elif method == "nmf":
            for widget, key, caster in (
                (self.spin_n_components_nmf, "n_components", int),
                (self.spin_max_iter, "max_iter", int),
                (self.spin_tol, "tol", float),
                (self.spin_seed, "seed", int),
            ):
                if key in params:
                    widget.blockSignals(True)
                    widget.setValue(caster(params[key]))
                    widget.blockSignals(False)
        elif method == "cls":
            res = payload.get("result")
            if res is not None and getattr(res, "config", None) is not None:
                self.cls_controls.apply_config(res.config)

    def _on_tab_changed(self):
        """Update contextual bottom control bars when plot tab changes."""
        self._update_score_controls_visibility()

    def _update_score_controls_visibility(self):
        """Show contextual controls only when their owning plot tab is active."""
        current_tab = self.plot_tabs.currentWidget()
        self.spectrum_fit_controls.setVisible(current_tab is self.tab_spectrum_fit)
        self.score_controls.setVisible(current_tab is self.tab_scores)
        self.heatmap_controls.setVisible(current_tab is self.tab_heatmap)

    def _step_fit_spectrum(self, delta: int) -> None:
        count = self.cbb_fit_spectrum.count()
        if count <= 0:
            return
        idx = (self.cbb_fit_spectrum.currentIndex() + delta) % count
        self.cbb_fit_spectrum.setCurrentIndex(idx)

    def _on_run(self):
        """Emit the appropriate signal based on selected method."""
        if self.rb_pca.isChecked():
            nc = self.spin_n_components_pca.value()
            center = self.cb_center.isChecked()
            self.run_pca_requested.emit(nc, center)
        elif self.rb_nmf.isChecked():
            nc = self.spin_n_components_nmf.value()
            self.run_nmf_requested.emit(
                nc,
                self.spin_max_iter.value(),
                self.spin_tol.value(),
                self.spin_seed.value(),
            )
        else:
            self.run_cls_requested.emit(self.cls_controls.build_config())

    def _on_send(self):
        """Emit export signal."""
        name = self.ent_df_name.text().strip()
        if name:
            self.send_to_graphs_requested.emit(name)

    def clear(self):
        """Clear all results, dropdown choices, selections, and reset plots to placeholders."""
        self._pca_payload = None
        self._nmf_payload = None
        self._cls_payload = None
        self._selected_fnames = []
        self._fname_to_mva_idx = {}
        self._hm_geom = None
        self._hm_coords_x = None
        self._hm_coords_y = None
        self._hm_valid_indices = []
        self._hm_coord_to_fnames = {}
        self._scores_xy = None
        self._scores_scatter = None
        if self._hm_selector is not None:
            self._hm_selector.reset()
        if self._scores_selector is not None:
            self._scores_selector.reset()
        self.cbb_score_x.clear()
        self.cbb_score_y.clear()
        self.cbb_heatmap_comp.clear()
        self.cbb_fit_spectrum.clear()
        self._show_all_placeholders()
        self._status_is_ready = True
        self.lbl_status.setText(tr("Ready"))

    def is_spectra_overlay_enabled(self) -> bool:
        """Return True when MVA loading contributions should overlay in Spectra Viewer."""
        return bool(
            hasattr(self, "cb_overlay_spectra") and self.cb_overlay_spectra.isChecked()
        )

    def set_selected_fnames(self, fnames: list[str]) -> None:
        """Silently synchronize external selection to MVA Heatmap, Scores, and CLS Fit combo.

        Never emits ``spectra_selected`` or ``spectrum_inspected`` so bidirectional
        synchronization with Map Viewer / Spectra List cannot loop recursively.
        """
        valid = [
            fn for fn in dict.fromkeys(fnames or []) if fn in self._fname_to_mva_idx
        ]
        if valid == self._selected_fnames:
            return
        self._selected_fnames = valid
        self._update_heatmap_selection_overlay(draw=True)
        self._update_scores_selection_overlay(draw=True)
        if self._cls_payload is not None and valid:
            target_idx = self._fname_to_mva_idx[valid[0]]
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

    def _prepare_results_selection_state(self, payload: dict) -> None:
        """Rebuild fname-to-index map and prune stale selection on new MVA results."""
        fnames = payload.get("fnames", [])
        self._fname_to_mva_idx = {fn: i for i, fn in enumerate(fnames)}
        self._selected_fnames = [
            fn for fn in self._selected_fnames if fn in self._fname_to_mva_idx
        ]
        if self._hm_selector is not None:
            self._hm_selector.reset()
        if self._scores_selector is not None:
            self._scores_selector.reset()

    def set_busy(self, busy: bool) -> None:
        """Disable Run button while background MVAThread is executing."""
        self.btn_run.setEnabled(not busy)
        if busy:
            self.set_status(tr("Running multivariate analysis..."))

    def _retranslate_mva(self):
        """Retranslate status label, CLS sub-panel, and MVA figures on language switch."""
        if self._status_is_ready:
            self.lbl_status.setText(tr("Ready"))
        self.cls_controls.retranslate()
        # Keep CLS heatmap/score metric dropdown labels synchronized
        if self._cls_payload is not None:
            result = self._cls_payload["result"]
            cur_hm = combo_data_or_text(self.cbb_heatmap_comp)
            cur_sx = combo_data_or_text(self.cbb_score_x)
            cur_sy = combo_data_or_text(self.cbb_score_y)
            self._populate_cls_combos(result, cur_hm=cur_hm, cur_sx=cur_sx, cur_sy=cur_sy)
        self._retranslate_plots()

    # ══════════════════════════════════════════════════════════════════
    # Public slots — called by ViewModel via signals
    # ══════════════════════════════════════════════════════════════════

    def display_pca_results(self, payload: dict):
        """Receive PCA results from ViewModel and plot all tabs."""
        self._pca_payload = payload
        self._nmf_payload = None
        self._cls_payload = None
        self._prepare_results_selection_state(payload)

        result = payload["result"]
        self._populate_score_combos(result.scores.shape[1], prefix="PC")
        self._set_method_checked_silently("pca")
        if payload.get("restored"):
            self._apply_payload_params("pca", payload)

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

    def display_nmf_results(self, payload: dict):
        """Receive NMF results from ViewModel and plot all tabs."""
        self._nmf_payload = payload
        self._pca_payload = None
        self._cls_payload = None
        self._prepare_results_selection_state(payload)

        result = payload["result"]
        self._populate_score_combos(result.W.shape[1], prefix="NMF")
        self._set_method_checked_silently("nmf")
        if payload.get("restored"):
            self._apply_payload_params("nmf", payload)

        self._plot_summary()
        self._plot_loadings(payload["x_axis"], result.H, prefix="NMF")
        self._replot_heatmap()
        self._replot_scores()
        self._plot_residuals(payload["fnames"], payload["reconstruction_errors"])

    def display_cls_results(self, payload: dict):
        """Receive CLS results from ViewModel and plot all CLS tabs."""
        self._cls_payload = payload
        self._pca_payload = None
        self._nmf_payload = None
        self._prepare_results_selection_state(payload)

        result = payload["result"]
        fnames = payload["fnames"]

        self._set_method_checked_silently("cls")
        if payload.get("restored"):
            self._apply_payload_params("cls", payload)
        self._populate_cls_combos(result)

        self.cbb_fit_spectrum.blockSignals(True)
        self.cbb_fit_spectrum.clear()
        self.cbb_fit_spectrum.addItems(fnames)
        if fnames:
            self.cbb_fit_spectrum.setCurrentIndex(0)
        self.cbb_fit_spectrum.blockSignals(False)

        # Default export name for CLS
        if self.ent_df_name.text().strip() == "MVA_scores":
            self.ent_df_name.setText("CLS_scores")

        # For single-spectrum CLS, focus directly on Spectrum Fit diagnostic tab
        if result.n_spectra == 1:
            self.plot_tabs.setCurrentWidget(self.tab_spectrum_fit)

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
        self._plot_residuals(fnames, payload["reconstruction_errors"])

    def set_status(self, msg: str):
        """Update the status label."""
        self._status_is_ready = False
        self.lbl_status.setText(msg)

    def _all_plot_tabs(self):
        """Return all MVA plot tab widgets."""
        return (
            self.tab_summary,
            self.tab_scree,
            self.tab_spectrum_fit,
            self.tab_loadings,
            self.tab_heatmap,
            self.tab_scores,
            self.tab_residuals,
        )

    def _apply_run_button_style(self) -> None:
        """Apply a consistent green primary action style to the Run Analysis button."""
        self.btn_run.setProperty("variant", "success")
        self.btn_run.setIcon(Icons.play(color="#FFFFFF"))
        self.btn_run.setStyleSheet(
            """
            QPushButton {
                background-color: #2E7D32;
                color: #FFFFFF;
                border: 1px solid #388E3C;
                border-radius: 6px;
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

    def _apply_reinit_button_style(self) -> None:
        """Refresh themed icon on the Reinit button."""
        tok = current_tokens()
        self.btn_reinit.setIcon(Icons.undo(color=tok.text_primary))

    def _apply_send_button_style(self) -> None:
        """Apply a consistent blue primary action style to the Send to Graphs button."""
        self.btn_send.setProperty("variant", "primary")
        self.btn_send.setIcon(Icons.send(color="#FFFFFF"))
        self.btn_send.setStyleSheet(
            """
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
        )

    def apply_theme(self, theme: str = ""):
        """Update icons and colors on theme change."""
        tok = current_tokens()
        self._apply_run_button_style()
        self._apply_reinit_button_style()
        self._apply_send_button_style()
        self.lbl_status.setStyleSheet(f"color: {tok.text_muted}; font-style: italic;")
        self.cls_controls.apply_theme(theme)
        for tab in self._all_plot_tabs():
            tab.apply_theme(theme)

    apply_global_theme = apply_theme
