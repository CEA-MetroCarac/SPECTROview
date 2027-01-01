"""View for Spectra Workspace - main UI coordinator for spectral analysis."""
from pathlib import Path

import pandas as pd

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QApplication,
    QPushButton, QCheckBox, QProgressBar, QSplitter, QTabWidget,
    QFrame, QFileDialog
)

from spectroview.i18n import (
    bind_plural_text,
    bind_tab_text,
    bind_text,
    bind_tooltip,
    tr,
)
from spectroview.model.m_settings import MSettings, resolve_peak_profile_xaxis

from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.theme import Icons, current_tokens
from spectroview.view.components.lower_tabs import (
    VFitModelBuilder,
    VFitResults,
    VMoreTab,
    VMVA,
)
from spectroview.view.components.rgb_live_maps import VLiveMaps
from spectroview.view.components.lists.v_spectra_list import VSpectraList
from spectroview.view.components.spectra_viewer import VSpectraViewer
from spectroview.viewmodel.spectra.vm_fit_model_builder import VMFitModelBuilder
from spectroview.viewmodel.maps.vm_live_maps import VMLiveMaps
from spectroview.viewmodel.spectra.vm_workspace_spectra import VMWorkspaceSpectra
from spectroview.viewmodel.analysis.vm_mva import VMMVA


class VWorkspaceSpectra(QWidget):
    fit_settings_requested = Signal()
    peak_profile_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.m_settings = MSettings()
        self.vm = None if getattr(self, "_skip_parent_setup", False) else VMWorkspaceSpectra(self.m_settings) # To bind View to ViewModel
        self._syncing_mva_selection = False
        
        self.init_ui()
        self.setup_connections()

    def init_ui(self):
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setObjectName("SpectraTab")
        self.setAcceptDrops(True)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # Main vertical splitter
        main_splitter = QSplitter(Qt.Horizontal, self)
        main_layout.addWidget(main_splitter)

        # LEFT SIDE (Viewer + Tabs)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        left_splitter = QSplitter(Qt.Vertical, left_widget)
        left_layout.addWidget(left_splitter)

        # --- Upper: SpectraViewer (placeholder for now)
        self.v_spectra_viewer = VSpectraViewer(parent=self)
        self.v_spectra_viewer.setMinimumHeight(200)
        
        # Shortcut for rescale - only works when this workspace is active
        self.shortcut_rescale = QShortcut(QKeySequence("Ctrl+R"), self)
        self.shortcut_rescale.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_rescale.activated.connect(self.v_spectra_viewer._rescale)
        
        # --- Lower: TabWidget
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.setMinimumHeight(150)
        self.v_fit_model_builder = VFitModelBuilder()
        self.v_fit_results = VFitResults()
        self.v_live_maps = VLiveMaps(self, mode="spectra")
        self.v_more_tab = VMoreTab()
        self.v_mva = VMVA()
        self.vm_fit_model_builder = VMFitModelBuilder(self.m_settings)
        self.vm_live_maps = VMLiveMaps(self.m_settings, parent=self, mode="spectra")
        self._live_maps_dirty = False
        self.vm_mva = VMMVA(self.m_settings)
        if self.vm is not None:
            self.vm.set_fit_model_builder(self.vm_fit_model_builder) # 🔑 inject dependency
        
        self.bottom_tabs.addTab(self.v_fit_model_builder, tr("Fit Model Builder"))
        self.bottom_tabs.addTab(self.v_fit_results, tr("Fit Results"))
        self.bottom_tabs.addTab(self.v_live_maps, tr("Live Maps"))
        self.bottom_tabs.addTab(self.v_mva, tr("Multivariate Analysis (MVA)"))
        self.bottom_tabs.addTab(self.v_more_tab, tr("More"))
        bind_tab_text(self.bottom_tabs, self.v_fit_model_builder, "Fit Model Builder")
        bind_tab_text(self.bottom_tabs, self.v_fit_results, "Fit Results")
        bind_tab_text(self.bottom_tabs, self.v_live_maps, "Live Maps")
        bind_tab_text(self.bottom_tabs, self.v_mva, "Multivariate Analysis (MVA)")
        bind_tab_text(self.bottom_tabs, self.v_more_tab, "More")
        
        left_splitter.addWidget(self.v_spectra_viewer)
        left_splitter.addWidget(self.bottom_tabs)
        left_splitter.setSizes([530, 470])

        # RIGHT SIDE (Sidebar)
        right_widget = QFrame()
        right_widget.setObjectName("workspaceRightPanel")
        right_widget.setFrameShape(QFrame.NoFrame)
        right_widget.setMinimumWidth(200)
        right_widget.setMaximumWidth(450)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(6)

        # --- Top buttons row
        buttons_layout = QHBoxLayout()

        self.btn_select_all = QPushButton()
        self.btn_select_all.setIcon(Icons.check_circle())
        bind_tooltip(self.btn_select_all, "Select all spectra")
        
        self.btn_remove = QPushButton()
        self.btn_remove.setIcon(Icons.trash())
        bind_tooltip(self.btn_remove, "Remove selected spectra")

        self.btn_reinit = QPushButton()
        self.btn_reinit.setIcon(Icons.undo())
        bind_text(self.btn_reinit, "Reinit")
        bind_tooltip(self.btn_reinit, "Reinitialize selected spectra to original values")

        self.btn_save_spectra_data = QPushButton()
        self.btn_save_spectra_data.setIcon(Icons.save())
        bind_text(self.btn_save_spectra_data, "Save Data")
        bind_tooltip(self.btn_save_spectra_data, "Save selected spectra data to TXT file")

        for btn in (self.btn_select_all, self.btn_remove, self.btn_reinit, self.btn_save_spectra_data):
            buttons_layout.addWidget(btn)

        right_layout.addLayout(buttons_layout)

        # --- Check all checkbox
        self.cb_check_all = QCheckBox()
        bind_text(self.cb_check_all, "Check All")
        self.cb_check_all.setChecked(True)  # Checked by default
        right_layout.addWidget(self.cb_check_all)

        # --- Spectra list
        self.v_spectra_list = VSpectraList()
        right_layout.addWidget(self.v_spectra_list, stretch=1)

        # --- Footer: count + progress + stop button
        footer_layout = QHBoxLayout()
        footer_layout.setSpacing(4)
        
        self.lbl_count = QLabel()
        bind_plural_text(self.lbl_count, "{count} spectrum", "{count} spectra", 0)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(100)
        self.progress_bar.setFixedHeight(17)
        
        self.btn_stop_fit = QPushButton()
        bind_text(self.btn_stop_fit, "Stop")
        self.btn_stop_fit.setIcon(Icons.stop())
        self.btn_stop_fit.setFixedHeight(17)
        self.btn_stop_fit.setFixedWidth(50)
        self.btn_stop_fit.setVisible(False)  # Hidden by default

        footer_layout.addWidget(self.lbl_count)
        footer_layout.addWidget(self.progress_bar)
        footer_layout.addWidget(self.btn_stop_fit)
        right_layout.addLayout(footer_layout)

        # Assemble main splitter
        main_splitter.addWidget(left_widget)
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([900, 400])

    def _apply_with_ctrl(self, fn):
        apply_all = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        fn(apply_all)

    def _update_progress_bar(self, current: int, total: int, percentage: int, elapsed_time: float, converged: int = 0):
        """Update progress bar with fitting progress and elapsed time."""
        if total > 0:
            self.progress_bar.setValue(percentage)
            # Format elapsed time in seconds with 2 decimal places
            time_str = f"{elapsed_time:.2f}s"
            self.progress_bar.setFormat(
                tr(
                    "({percentage}%) converged {converged}/{total} - {time_str}",
                    percentage=percentage,
                    converged=converged,
                    total=total,
                    time_str=time_str,
                )
            )
        else:
            # Reset to default state
            self.progress_bar.setValue(100)
            self.progress_bar.setFormat("")
            self.progress_bar.setToolTip("")
    
    def _on_spectra_list_changed(self, spectra: list):
        """Handle spectra list update from ViewModel."""
        self.v_spectra_list.set_spectra_names(spectra)
    
    def _on_checkbox_changed(self, item):
        """Notify the ViewModel when a spectrum's checkbox state changes."""
        if item is None:
            return
        fname = item.data(Qt.UserRole + 1)
        if fname:
            self.vm.set_spectrum_active(fname, item.checkState() == Qt.Checked)
            self._on_selection_changed_for_live_maps(None)

    def _on_check_all_toggled(self, checked: bool):
        """Handle check all checkbox toggle."""
        self.v_spectra_list.set_all_checked(checked)
        self.vm.set_all_spectra_active(checked)
        self._on_selection_changed_for_live_maps(None)

    def setup_connections(self):
        """Connect ViewModel signals and slots to the View components."""
        vm = self.vm # VMWorkspaceSpectra
        
        self.btn_select_all.clicked.connect(self.v_spectra_list.select_all)
        self.btn_remove.clicked.connect(vm.remove_selected_spectra)
        self.btn_reinit.clicked.connect(lambda: self._apply_with_ctrl(vm.reinit_spectra))
        self.btn_reinit.clicked.connect(self.v_spectra_viewer._rescale)  # Auto-rescale after reinit
        self.btn_save_spectra_data.clicked.connect(lambda: vm.save_spectra_data(parent_widget=self))

        # Connection with VMWorkspaceSpectra (vm)
        self.v_spectra_list.selection_changed.connect(vm.set_selected_indices) # V Notify VM of selection change
        self.v_spectra_list.order_changed.connect(vm.reorder_spectra)

        self.v_spectra_viewer.peak_add_requested.connect(vm.add_peak_at)
        self.v_spectra_viewer.peak_remove_requested.connect(vm.remove_peak_at)
        self.v_spectra_viewer.baseline_add_requested.connect(vm.add_baseline_point)
        self.v_spectra_viewer.baseline_remove_requested.connect(vm.remove_baseline_point)
        self.v_spectra_viewer.copy_data_requested.connect(vm.copy_spectrum_data_to_clipboard)
        self.v_spectra_viewer.spectrumCustomized.connect(vm._emit_selected_spectra)
        self.v_spectra_viewer.spectrumCustomized.connect(vm._emit_list_update)
        
        # Peak dragging
        self.v_spectra_viewer.peak_dragged.connect(vm.update_dragged_peak)
        self.v_spectra_viewer.peak_drag_finished.connect(vm.finalize_peak_drag)

        # Cosmic-ray eraser
        self.v_spectra_viewer.cosmicRayErased.connect(vm.apply_cosmic_ray_erase)
        self.v_spectra_viewer.cosmicRayValidated.connect(vm.validate_cosmic_ray_erase)
        self.v_spectra_viewer.cosmicRayCancelled.connect(vm.cancel_cosmic_ray_erase)

        self.v_fit_model_builder.btn_xcorrect.clicked.connect(lambda: vm.apply_x_correction(self.v_fit_model_builder.spin_xcorr.value()))
        self.v_fit_model_builder.btn_undo_corr.clicked.connect(vm.undo_x_correction)
        self.v_fit_model_builder.spectral_range_apply_requested.connect(vm.apply_spectral_range)
        self.v_fit_model_builder.spectral_range_apply_requested.connect(self.v_spectra_viewer._rescale)  # Auto-rescale after crop
        self.v_fit_model_builder.baseline_settings_changed.connect(vm.set_baseline_settings)
        self.v_fit_model_builder.baseline_preview_requested.connect(vm.preview_baseline)

        self.v_fit_model_builder.baseline_copy_requested.connect(vm.copy_baseline)
        self.v_fit_model_builder.baseline_paste_requested.connect(vm.paste_baseline)
        self.v_fit_model_builder.baseline_subtract_requested.connect(vm.subtract_baseline)
        self.v_fit_model_builder.baseline_subtract_requested.connect(self.v_spectra_viewer._rescale)  # Auto-rescale after subtract
        self.v_fit_model_builder.baseline_delete_requested.connect(vm.delete_baseline)

        self.v_fit_model_builder.peaks_copy_requested.connect(vm.copy_peaks)
        self.v_fit_model_builder.peaks_paste_requested.connect(vm.paste_peaks)
        self.v_fit_model_builder.peaks_delete_requested.connect(vm.delete_peaks)
        self.v_fit_model_builder.peak_profile_changed.connect(self._on_peak_profile_selected)
        self.v_fit_model_builder.fit_settings_requested.connect(self.fit_settings_requested.emit)
        self.v_fit_model_builder.peak_shape_changed.connect(self.vm.set_peak_shape)

        #Fit control
        self.v_fit_model_builder.fit_requested.connect(vm.fit)
        self.v_fit_model_builder.fitmodel_copy_requested.connect(vm.copy_fit_model)
        self.v_fit_model_builder.fitmodel_paste_requested.connect(vm.paste_fit_model)
        self.v_fit_model_builder.fitmodel_paste_requested.connect(self.v_spectra_viewer._rescale)  # Auto-rescale after paste
        self.v_fit_model_builder.fitmodel_save_requested.connect(vm.save_fit_model)
        vm.clipboard_action_succeeded.connect(self.v_fit_model_builder.flash_feedback)

        # Check all checkbox
        self.cb_check_all.toggled.connect(self._on_check_all_toggled)
        
        # SpectraList connection: ViewModel → View
        vm.spectra_list_changed.connect(self._on_spectra_list_changed)
        self.v_spectra_list.itemChanged.connect(self._on_checkbox_changed)
        self.v_spectra_list.set_metadata_provider(self._get_spectrum_metadata)
        vm.spectra_selection_changed.connect(self._on_spectra_selection_for_viewer)
        vm.spectra_selection_changed.connect(self._update_metadata_display)
        vm.spectra_selection_changed.connect(self.v_fit_model_builder.update_baseline_ui)
        vm.spectra_selection_changed.connect(self._update_peak_table)
        vm.count_changed.connect(
            lambda n: bind_plural_text(self.lbl_count, "{count} spectrum", "{count} spectra", n)
        )
        vm.notify.connect(self._show_notification)

        # MetaData connections
        self.v_more_tab.intensity_correction_requested.connect(
            lambda factor: self._apply_with_ctrl(lambda apply_all: vm.apply_intensity_correction(factor, apply_all))
        )
        self.v_more_tab.undo_intensity_correction_requested.connect(
            lambda: self._apply_with_ctrl(vm.undo_intensity_correction)
        )

        # ═════════════════════════════════════════════════════════════════
        # Live Maps connections
        # ═════════════════════════════════════════════════════════════════
        self.v_spectra_viewer.range_toggled.connect(self._on_range_selector_toggled)
        self.v_spectra_viewer.range_changed.connect(self._on_range_selector_changed)
        self.v_spectra_viewer.range_drag_finished.connect(self._on_range_drag_finished)
        self.v_live_maps.parameter_change_requested.connect(self._on_range_selector_parameter_changed)
        self.v_live_maps.zscale_changed.connect(self.vm_live_maps.set_zscale)
        self.vm_live_maps.set_zscale(self.v_live_maps.get_view_options().get("zscale", "linear"))
        self.v_live_maps.set_2d_data_provider(self.vm_live_maps.get_2d_copy_points)
        self.vm_live_maps.map_data_ready.connect(self.v_live_maps.update_map_data)
        self.vm_live_maps.series_data_ready.connect(self.v_live_maps.update_series_data)
        self.vm_live_maps.profile_data_ready.connect(self.v_live_maps.update_profile_data)
        self.vm_live_maps.selector_state_changed.connect(self._on_vm_selector_state_changed)
        self.bottom_tabs.currentChanged.connect(self._on_bottom_tab_changed)
        vm.spectra_selection_changed.connect(self._on_selection_changed_for_live_maps)


        # ═════════════════════════════════════════════════════════════════
        # MVA connections (PCA, NMF, CLS)
        # ═════════════════════════════════════════════════════════════════
        self.vm_mva.set_store(self.vm.store)  # inject SpectraStore reference
        self.vm_mva.set_selected_fnames_provider(lambda: list(self.vm.selected_fnames))
        self.vm_mva.set_plotted_spectra_provider(
            self.v_spectra_viewer.get_plotted_spectra_snapshot
        )
        self.v_mva.run_pca_requested.connect(self.vm_mva.run_pca)
        self.v_mva.run_nmf_requested.connect(self.vm_mva.run_nmf)
        self.v_mva.run_cls_requested.connect(self.vm_mva.run_cls)
        self.v_mva.method_changed.connect(self.vm_mva.set_active_method)
        self.v_mva.reinit_requested.connect(self._on_mva_reinit_requested)
        self.v_mva.send_to_graphs_requested.connect(self.vm_mva.send_to_graphs)
        self.v_mva.spectra_selected.connect(self._on_mva_spectra_selected)
        self.v_mva.spectra_overlay_toggled.connect(self._refresh_mva_overlay_on_viewer)
        self.v_mva.view_options_changed.connect(self._refresh_mva_overlay_on_viewer)

        cls_ui = self.v_mva.cls_controls
        cls_ui.add_selected_refs_requested.connect(
            self.vm_mva.add_cls_references_from_selection
        )
        cls_ui.load_ref_files_requested.connect(self._pick_cls_reference_files)
        cls_ui.clear_refs_requested.connect(self.vm_mva.clear_cls_references)
        cls_ui.ref_enabled_changed.connect(self.vm_mva.set_cls_reference_enabled)
        cls_ui.ref_renamed.connect(self.vm_mva.rename_cls_reference)
        cls_ui.ref_color_changed.connect(self.vm_mva.set_cls_reference_color)
        cls_ui.ref_removed.connect(self.vm_mva.remove_cls_reference)
        cls_ui.options_changed.connect(
            lambda: self.vm_mva.refresh_cls_diagnostics(cls_ui.build_config())
        )
        cls_ui.use_viewer_zoom_requested.connect(self._apply_viewer_zoom_to_cls)
        cls_ui.push_to_map_viewer_requested.connect(
            self.vm_mva.push_cls_to_map_viewer
        )
        cls_ui.synthesize_requested.connect(self.vm_mva.synthesize_cls_dataset)

        self.vm_mva.pca_results_ready.connect(self.v_mva.display_pca_results)
        self.vm_mva.nmf_results_ready.connect(self.v_mva.display_nmf_results)
        self.vm_mva.cls_results_ready.connect(self.v_mva.display_cls_results)
        self.vm_mva.pca_results_ready.connect(self._on_mva_results_displayed)
        self.vm_mva.nmf_results_ready.connect(self._on_mva_results_displayed)
        self.vm_mva.cls_results_ready.connect(self._on_mva_results_displayed)
        self.vm_mva.cls_references_changed.connect(cls_ui.update_references)
        self.vm_mva.cls_derived_dataset_ready.connect(self._on_cls_derived_dataset)
        self.vm_mva.results_cleared.connect(self._on_mva_results_cleared)
        self.vm_mva.analysis_in_progress.connect(self.v_mva.set_busy)
        self.vm_mva.send_df_to_graphs.connect(self._send_df_to_graphs)
        self.vm_mva.status_updated.connect(self.v_mva.set_status)
        self.vm_mva.notify.connect(self._show_notification)
        self.vm_mva.notify.connect(self.v_mva.set_status)

        vm.show_xcorrection_value.connect(self.v_fit_model_builder.set_xcorrection_value)        
        vm.spectral_range_changed.connect(self.v_fit_model_builder.set_spectral_range)
        vm.fit_in_progress.connect(lambda in_progress: self.v_fit_model_builder.set_fit_buttons_enabled(not in_progress))
        vm.fit_in_progress.connect(self.btn_stop_fit.setVisible)  # Show/hide Stop button
        vm.fit_progress_updated.connect(self._update_progress_bar)
        vm.fit_timings_ready.connect(self.progress_bar.setToolTip)
        
        # Send DataFrame to Graphs workspace
        vm.send_df_to_graphs.connect(self._send_df_to_graphs)
        
        # Stop button → ViewModel
        self.btn_stop_fit.clicked.connect(vm.stop_fit)

        # V_FitModelBuilder <-> VM_FitModelBuilder
        self.v_fit_model_builder.refresh_fit_models_requested.connect(self.vm_fit_model_builder.refresh_models)
        self.v_fit_model_builder.load_fit_models_requested.connect(self.vm_fit_model_builder.pick_and_load_model)
        self.v_fit_model_builder.fit_model_dropped.connect(self.load_fit_model_file)
        self.v_fit_model_builder.cbb_model.currentTextChanged.connect(self.vm_fit_model_builder.set_current_model)
        self.v_fit_model_builder.apply_loaded_fit_model_requested.connect(vm.apply_fit_model)
        self.v_fit_model_builder.apply_loaded_fit_model_requested.connect(self.v_spectra_viewer._rescale)  # Auto-rescale after apply

        self.vm_fit_model_builder.models_changed.connect(self.v_fit_model_builder.cbb_model.clear)
        self.vm_fit_model_builder.models_changed.connect(self.v_fit_model_builder.cbb_model.addItems)
        self.vm_fit_model_builder.model_selected.connect(self.v_fit_model_builder.cbb_model.setCurrentText)
        self.vm_fit_model_builder.notify.connect(self._show_notification)
        self.vm_fit_model_builder.refresh_models() # Initial load of models


        # PeakTable → VMWorkspaceSpectra
        pt = self.v_fit_model_builder.peak_table
        pt.peak_label_changed.connect(vm.update_peak_label)
        pt.peak_model_changed.connect(vm.update_peak_model)
        pt.peak_param_changed.connect(vm.update_peak_param)
        pt.peak_deleted.connect(vm.delete_peak)
        
        # ═════════════════════════════════════════════════════════════════
        # Fit Results connections
        # ═════════════════════════════════════════════════════════════════
        self.v_fit_results.collect_results_requested.connect(vm.collect_fit_results)
        self.v_fit_results.split_fname_requested.connect(vm.split_filename)
        self.v_fit_results.add_column_requested.connect(vm.add_column_from_filename)
        self.v_fit_results.compute_column_requested.connect(vm.compute_column_from_expression)
        self.v_fit_results.results_decimals_changed.connect(vm.set_results_decimals)
        self.v_fit_results.save_results_requested.connect(vm.save_fit_results)
        self.v_fit_results.send_to_viz_requested.connect(vm.send_results_to_graphs)
        self.v_fit_results.fit_results_modified.connect(vm.sync_edited_fit_results)
        self.v_fit_results.locate_spectra_requested.connect(self._on_locate_fit_result_rows)
        self.v_fit_results.plot_columns_requested.connect(self._on_plot_fit_result_columns)
        
        # ViewModel → View for fit results
        vm.fit_results_updated.connect(self._update_fit_results)
        vm.split_parts_updated.connect(self.v_fit_results.populate_split_combobox)

        # Sync sidebar icons with theme changes
        # Called externally by main.py via apply_theme()
        self.apply_theme("gray")  # Default initial call, updated by main.py soon after
        self.refresh_peak_profiles()

    def refresh_peak_profiles(self) -> None:
        """Reload available peak profiles and active selection into FitModelBuilder."""
        self.m_settings.settings.sync()
        profiles = self.m_settings.get_all_peak_profiles()
        active = self.m_settings.get_active_peak_profile_name()
        self.v_fit_model_builder.set_peak_profiles(list(profiles.keys()), active)

    def _on_peak_profile_selected(self, name: str) -> None:
        """Apply the chosen peak profile globally and notify sibling workspaces."""
        if self.m_settings.apply_peak_profile(name) is not None:
            xaxis = resolve_peak_profile_xaxis(name)
            if xaxis and hasattr(self, "v_spectra_viewer"):
                self.v_spectra_viewer.set_xaxis_label(xaxis, emit_sync=True)
            self.peak_profile_changed.emit(name)

    def apply_theme(self, theme: str):
        """Called by main.py to update icons based on the global theme."""
        tok = current_tokens()
        icon_color = tok.text_primary
        
        for btn, icon_fn in (
            (getattr(self, 'btn_select_all', None), Icons.check_circle),
            (getattr(self, 'btn_remove', None), Icons.trash),
            (getattr(self, 'btn_reinit', None), Icons.undo),
            (getattr(self, 'btn_save_spectra_data', None), Icons.save),
            (getattr(self, 'btn_stop_fit', None), Icons.stop),
        ):
            if btn is not None:
                try:
                    btn.setIcon(icon_fn(color=icon_color))
                except RuntimeError:
                    pass

        # Propagate to Fit Model Builder
        if hasattr(self, 'v_fit_model_builder'):
            self.v_fit_model_builder.apply_theme(theme)

        # Propagate to Fit Results
        if hasattr(self, 'v_fit_results') and hasattr(self.v_fit_results, 'apply_theme'):
            self.v_fit_results.apply_theme(theme)

        # Propagate to More Tab
        if hasattr(self, 'v_more_tab') and hasattr(self.v_more_tab, 'apply_theme'):
            self.v_more_tab.apply_theme(theme)

        # Propagate to MVA
        if hasattr(self, 'v_mva') and hasattr(self.v_mva, 'apply_theme'):
            self.v_mva.apply_theme(theme)

        # Propagate Qt icon theme to Live Maps without overriding its Plot theme
        if hasattr(self, 'v_live_maps'):
            if hasattr(self.v_live_maps, 'apply_global_theme'):
                self.v_live_maps.apply_global_theme(theme)
            elif hasattr(self.v_live_maps, 'apply_theme'):
                self.v_live_maps.apply_theme(theme)

    def _is_live_maps_tab_active(self) -> bool:
        """True when the Live Maps bottom tab is currently visible to the user."""
        return hasattr(self, "bottom_tabs") and self.bottom_tabs.currentWidget() is self.v_live_maps

    def _on_bottom_tab_changed(self, _index: int):
        """Flush deferred Live Maps computation when switching to the Live Maps tab."""
        if self._is_live_maps_tab_active() and getattr(self, "_live_maps_dirty", False):
            self._live_maps_dirty = False
            self._flush_live_maps_sync()

    def _on_vm_selector_state_changed(self, color_id: str, _is_active: bool, x_min: float, x_max: float):
        """Keep subpanel range label synchronized when VMLiveMaps clamps or initializes a range."""
        if hasattr(self, "v_live_maps"):
            self.v_live_maps.set_selector_range(color_id, x_min, x_max)

    def _flush_live_maps_sync(self):
        """Push current selected series to Live Maps immediately."""
        if not hasattr(self, "vm_live_maps"):
            return
        fnames = self.vm._get_selected_spectra()
        mds = [
            self.vm.store.get_map_data(fname)
            for fname in fnames
            if self.vm.store.get_map_data(fname) is not None
        ]
        self.vm_live_maps.set_series_data(mds)

    def _on_range_selector_toggled(self, color_id: str, is_active: bool):
        """Handle activation / deactivation of a spectral range selector."""
        if is_active and hasattr(self, "bottom_tabs") and self.bottom_tabs.currentWidget() is not self.v_live_maps:
            self.bottom_tabs.setCurrentWidget(self.v_live_maps)
        tab_active = self._is_live_maps_tab_active()
        if is_active and hasattr(self, "v_spectra_viewer"):
            x_min, x_max = self.v_spectra_viewer.range_manager.get_range(color_id)
            self.v_live_maps.set_selector_range(color_id, x_min, x_max)
            self.vm_live_maps.set_selector_range(color_id, x_min, x_max, immediate=False, calculate=False)
        self.v_live_maps.set_selector_active(color_id, is_active)
        if not tab_active:
            self._live_maps_dirty = True
        self.vm_live_maps.set_selector_active(color_id, is_active, calculate=tab_active)

    def _on_range_selector_changed(self, color_id: str, x_min: float, x_max: float):
        """Handle boundary change of a spectral range selector."""
        self.v_live_maps.set_selector_range(color_id, x_min, x_max)
        tab_active = self._is_live_maps_tab_active()
        if not tab_active:
            self._live_maps_dirty = True
        self.vm_live_maps.set_selector_range(color_id, x_min, x_max, calculate=tab_active)

    def _on_range_drag_finished(self, _color_id: str):
        """Flush queued Live Maps calculations immediately when bracket drag ends."""
        if hasattr(self, "vm_live_maps") and self._is_live_maps_tab_active():
            self.vm_live_maps.flush_pending()

    def _on_range_selector_parameter_changed(self, color_id: str, parameter: str):
        """Sync bracket visibility on VSpectraViewer and forward parameter change to VMLiveMaps."""
        if hasattr(self, "v_live_maps"):
            panel = self.v_live_maps.panels.get(color_id)
            if panel is not None and panel.get_selected_parameter() != parameter:
                panel.cbb_param.blockSignals(True)
                try:
                    panel.set_selected_parameter(parameter)
                    panel._refresh_range_label()
                    panel._sync_1d_controls_visibility()
                finally:
                    panel.cbb_param.blockSignals(False)
            self.v_live_maps.sync_rgb_channel_info()
        if hasattr(self, "v_spectra_viewer"):
            self.v_spectra_viewer.set_range_selector_parameter(color_id, parameter)
        self.vm_live_maps.set_selector_parameter(color_id, parameter)

    def _on_selection_changed_for_live_maps(self, selected_data):
        """Update Live Maps with the currently selected spectra (deferred when tab hidden)."""
        if not hasattr(self, "vm_live_maps"):
            return
        if not self._is_live_maps_tab_active():
            self._live_maps_dirty = True
            return
        self._live_maps_dirty = False
        self._flush_live_maps_sync()

    def _update_fit_results(self, df):
        """Update fit results table display."""
        if df is not None and not df.empty:
            self.v_fit_results.show_results(df)
        else:
            self.v_fit_results.clear_results()
        self._on_selection_changed_for_live_maps(None)
    
    def _update_metadata_display(self, selected_spectra):
        """Update metadata display with first selected spectrum's metadata."""
        specs = selected_spectra.get("proxies", []) if isinstance(selected_spectra, dict) else selected_spectra
        if specs and len(specs) > 0:
            spectrum = specs[0]
            self.v_more_tab.show_metadata(spectrum)
        else:
            self.v_more_tab.clear_metadata()

    def _get_spectrum_metadata(self, item_or_fname):
        """Retrieve metadata for a spectrum item or filename."""
        fname = item_or_fname.text() if hasattr(item_or_fname, "text") else str(item_or_fname)
        if self.vm and hasattr(self.vm, "store"):
            md = self.vm.store.get_map_data(fname)
            if md:
                return getattr(md, "map_metadata", {})
        if hasattr(item_or_fname, "data"):
            return item_or_fname.data(Qt.UserRole + 2) or {}
        return {}
    
    def save_work(self):
        """Trigger save work in ViewModel."""
        self.vm.save_work()

    def load_work(self, file_path: str):
        """Trigger load work in ViewModel."""
        if hasattr(self, "vm_mva"):
            self.vm_mva.shutdown()
        self.vm.load_work(file_path)
        if hasattr(self, "vm_mva"):
            self.vm_mva.sync_from_store(self.vm.store, None, load_cls_refs=True)
        self._refresh_mva_overlay_on_viewer()

    def clear_workspace(self):
        """Trigger workspace clear in ViewModel and clean view states."""
        self.vm.clear_workspace()
        if hasattr(self, 'vm_mva'):
            self.vm_mva.clear()
            self.vm_mva.set_store(self.vm.store)
        if hasattr(self, 'v_mva'):
            self.v_mva.clear()
        if hasattr(self, "v_spectra_viewer"):
            self.v_spectra_viewer.set_mva_overlay(None, redraw=False)
        if hasattr(self, 'cb_check_all'):
            self.cb_check_all.blockSignals(True)
            self.cb_check_all.setChecked(True)
            self.cb_check_all.blockSignals(False)
    

    def _pick_cls_reference_files(self):
        """Open file picker and load external reference spectra for CLS."""
        last_dir = self.m_settings.get_last_directory() if self.m_settings else ""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr("Load CLS Reference Spectra"),
            last_dir,
            tr("Spectroscopic files (*.csv *.txt *.dat *.wdf *.spc *.l6s *.ngs *.ngc)"),
        )
        if paths:
            self.vm_mva.load_cls_reference_files(paths)

    def _apply_viewer_zoom_to_cls(self):
        """Copy current SpectraViewer X-axis bounds into CLS range controls."""
        if hasattr(self, "v_spectra_viewer") and getattr(self.v_spectra_viewer, "ax", None) is not None:
            xmin, xmax = self.v_spectra_viewer.ax.get_xlim()
            self.v_mva.cls_controls.set_fit_range(xmin, xmax)

    def _on_mva_results_cleared(self) -> None:
        """Clear MVA plot tabs and viewer overlay when active map/method has no results."""
        if hasattr(self, "v_mva"):
            self.v_mva.clear()
        self._refresh_mva_overlay_on_viewer()

    def _on_mva_reinit_requested(self) -> None:
        """Cancel any running MVA job and clear MVA results for the current map/workspace."""
        if hasattr(self, "vm_mva"):
            self.vm_mva.clear_results()
        else:
            self._on_mva_results_cleared()

    def _on_cls_derived_dataset(self, payload: dict):
        """Handle non-destructive CLS sum/subtract derived dataset creation."""
        self.vm.ingest_derived_spectra(payload)

    def _build_mva_overlay_for_fnames(self, fnames: list[str]) -> dict | None:
        """Build MVA loading-contribution overlay for a single selected spectrum."""
        if (
            not hasattr(self, "v_mva")
            or not hasattr(self, "vm_mva")
            or not self.v_mva.is_spectra_overlay_enabled()
            or not self.vm_mva.has_results_for_current_context()
            or len(fnames) != 1
        ):
            return None
        colors = self.v_mva._mva_series_colors(20)
        fill_area = bool(self.v_mva._mva_opt("fill_loading_area", True))
        return self.vm_mva.build_spectrum_overlay(
            fnames[0], colors=colors, fill_area=fill_area
        )

    def _stage_mva_overlay_for_selection(self, data) -> None:
        """Stage MVA overlay on SpectraViewer before set_plot_data performs its single redraw."""
        if not hasattr(self, "v_spectra_viewer"):
            return
        fnames = list(data.get("fnames") or []) if isinstance(data, dict) else []
        overlay = self._build_mva_overlay_for_fnames(fnames)
        self.v_spectra_viewer.set_mva_overlay(overlay, redraw=False)

    def _refresh_mva_overlay_on_viewer(self, *_args) -> None:
        """Immediately recompute and redraw the SpectraViewer MVA loading overlay."""
        if not hasattr(self, "v_spectra_viewer") or self.vm is None:
            return
        fnames = list(getattr(self.vm, "selected_fnames", None) or [])
        overlay = self._build_mva_overlay_for_fnames(fnames)
        self.v_spectra_viewer.set_mva_overlay(overlay, redraw=True)

    def _on_spectra_selection_for_viewer(self, data) -> None:
        """Single-pass handler: stage MVA overlay, render SpectraViewer, silently sync MVA views."""
        self._stage_mva_overlay_for_selection(data)
        self.v_spectra_viewer.set_plot_data(data)
        if hasattr(self, "v_mva"):
            fnames = list(data.get("fnames") or []) if isinstance(data, dict) else []
            self.v_mva.set_selected_fnames(fnames)

    def _on_mva_results_displayed(self, _payload) -> None:
        """Sync existing workspace selection into fresh MVA plots and update viewer overlay."""
        if self.vm is not None and hasattr(self, "v_mva"):
            self.v_mva.set_selected_fnames(list(getattr(self.vm, "selected_fnames", None) or []))
        self._refresh_mva_overlay_on_viewer()

    def _on_mva_spectra_selected(self, fnames: list[str]) -> None:
        """Sync selection originating from MVA Heatmap or Scores back to workspace and list."""
        if getattr(self, "_syncing_mva_selection", False):
            return
        if self.vm is None:
            return
        self._syncing_mva_selection = True
        try:
            selected = list(fnames or [])
            self.vm.set_selected_fnames(selected)
            if hasattr(self, "v_spectra_list") and self.v_spectra_list is not None:
                try:
                    self.v_spectra_list.set_selected_fnames(selected)
                except RuntimeError:
                    pass
        finally:
            self._syncing_mva_selection = False

    def _on_mva_spectrum_inspected(self, fname: str):
        """Highlight the clicked MVA spectrum in the workspace viewer."""
        self._on_mva_spectra_selected([fname] if fname else [])

    def _on_locate_fit_result_rows(self, row_indices: list):
        """Select spectrum row(s) referenced from Fit Results in the Spectra viewer."""
        df = getattr(self.vm, "df_fit_results", None)
        if df is None or df.empty or "Filename" not in df.columns:
            return
        fnames = [
            str(df.iloc[r]["Filename"])
            for r in row_indices
            if 0 <= int(r) < len(df)
        ]
        if fnames:
            self.vm.set_selected_fnames(fnames)

    def _on_plot_fit_result_columns(self, columns: list):
        """Send Fit Results to Graphs and create a quick plot for the selected columns."""
        df = getattr(self.vm, "df_fit_results", None)
        if df is None or df.empty or not columns:
            return
        parent_window = self.window()
        if not hasattr(parent_window, "v_graphs_workspace"):
            return
        df_name = self.v_fit_results.ent_send_df_to_viz.text().strip() or "best_fit_results"
        graphs_ws = parent_window.v_graphs_workspace
        graphs_ws.vm.add_dataframe(df_name, df.copy(), force_replace=True)
        if len(columns) == 1:
            cfg = {"df_name": df_name, "plot_style": "histogram", "x": columns[0], "y": []}
        else:
            cfg = {"df_name": df_name, "plot_style": "scatter", "x": columns[0], "y": list(columns[1:])}
        if hasattr(graphs_ws, "create_plot_from_config"):
            graphs_ws.create_plot_from_config(df_name, cfg)
        if hasattr(parent_window, "tabWidget"):
            parent_window.tabWidget.setCurrentWidget(graphs_ws)

    def _send_df_to_graphs(self, df_name: str, df: pd.DataFrame, force_replace: bool = False):
        """Forward DataFrame to Graphs workspace"""
        # Access the parent window's Graphs workspace
        parent_window = self.window()
        if not hasattr(parent_window, 'v_graphs_workspace'):
            return
        
        # Add DataFrame to Graphs workspace via its ViewModel
        graphs_workspace = parent_window.v_graphs_workspace
        graphs_workspace.vm.add_dataframe(df_name, df, force_replace)
        
    def _show_notification(self, message: str, notification_type=None, duration: int = 3500, title: str | None = None):
        """Show native floating notification in the application toolbar."""
        show_notification(
            message=message,
            notification_type=notification_type,
            duration=duration,
            title=title,
            parent=self,
        )

    def _show_toast_notification(self, message: str):
        """Backward-compatible alias for _show_notification."""
        self._show_notification(message)

    def _update_peak_table(self, spectra):
        """Update the peak table with the first selected spectrum."""
        if not spectra:
            self.v_fit_model_builder.peak_table.clear()
            return
        
        if isinstance(spectra, dict):
            # Tensor dictionary payload
            self.v_fit_model_builder.peak_table.set_spectrum(spectra)
        elif isinstance(spectra, list) and len(spectra) > 0:
            # Legacy list of objects
            self.v_fit_model_builder.peak_table.set_spectrum(spectra[0])
        else:
            self.v_fit_model_builder.peak_table.clear()

    def load_fit_model_file(self, file_path: str) -> bool:
        """Load a JSON fit model file into the workspace fit model builder."""
        success = self.vm_fit_model_builder.load_model_file(file_path)
        if success:
            self.bottom_tabs.setCurrentWidget(self.v_fit_model_builder)
            self._show_notification(tr("Fit model loaded: {name}", name=Path(file_path).name))
        return success

    # ───── Drag & Drop handling ──────────────────────────────────
    def dragEnterEvent(self, event):
        """Accept dragging JSON fit model files into the workspace."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith(".json"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragMoveEvent(self, event):
        """Accept dragging JSON fit model files over the workspace."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith(".json"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        """Handle dropped JSON fit model files."""
        if event.mimeData().hasUrls():
            json_paths = [
                url.toLocalFile() for url in event.mimeData().urls()
                if url.toLocalFile().lower().endswith(".json")
            ]
            if json_paths:
                for path in json_paths:
                    self.load_fit_model_file(path)
                event.acceptProposedAction()
                return
        event.ignore()


