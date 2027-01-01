import pandas as pd
import matplotlib.pyplot as plt

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMessageBox,
    QVBoxLayout,
)

from spectroview.i18n import (
    bind_combo_items,
    bind_plural_text,
    bind_tooltip,
    combo_data_or_text,
    set_combo_by_data_or_text,
    tr,
    tr_plural,
)
from spectroview.view.workspaces.v_workspace_spectra import VWorkspaceSpectra
from spectroview.view.components.lists.v_map_list import VMapsList
from spectroview.view.components.map_viewer import VMapViewer, VMapViewerDialog
from spectroview.view.components.lists.v_dataframe_table import (
    TableEditPolicy,
    VDataframeDialog,
)
from spectroview.viewmodel.maps.vm_workspace_maps import VMWorkspaceMaps
from spectroview.viewmodel.common.spectral_utils import parse_coords_from_fname


class VWorkspaceMaps(VWorkspaceSpectra):
    """Maps Workspace View - inherits from Spectra Workspace and adds map visualization.

    Inherits discrete spectra visualization, fit model builder, drag-and-drop fit model
    loading, and adds hyperspectral 2D/wafer map visualization.
    """
    
    def __init__(self, parent=None):
        # Temporarily store original setup_connections to prevent parent from calling it
        self._skip_parent_setup = True
        
        # Call parent constructor - init UI but skip connections
        super().__init__(parent)
        
        # Replace parent's ViewModel with Maps-specific ViewModel
        self.vm = VMWorkspaceMaps(self.m_settings)
        
        # Track additional viewer dialogs
        self.viewer_dialogs = []  # List of VMapViewerDialog instances
        self._map_df_dialogs: dict[str, VDataframeDialog] = {}
        self.next_viewer_number = 2  # Counter for dialog titles
        
        # Centralized map type - all viewers reference this
        self.selected_map_type = '2Dmap'
        
        # Shared data references to avoid duplication
        self._current_map_df = None
        self._current_fit_results = None
        
        # Re-inject the fit model builder dependency (required for apply_loaded_fit_model)
        self.vm.set_fit_model_builder(self.vm_fit_model_builder)

        # ── Live Maps Configuration (2D spatial heatmaps in Maps workspace) ──
        self.v_live_maps.set_mode("map")
        self.vm_live_maps.set_mode("map")
        
        # Now set up ALL connections with the correct VM
        self._skip_parent_setup = False
        self.setup_connections()
        
        self._add_maps_panel()
        self._connect_signals()
    
    @staticmethod
    def _extract_coords_from_fname(fname: str) -> tuple[float, float] | None:
        """Extract (x, y) coordinates from a spectrum fname."""
        return parse_coords_from_fname(fname)
    
    def setup_connections(self):
        """Override to prevent double connection during parent init, then connect properly."""
        if hasattr(self, '_skip_parent_setup') and self._skip_parent_setup:
            return  # Skip during parent's __init__
        
        # Call parent's setup_connections which will connect to self.vm (now VMWorkspaceMaps)
        super().setup_connections()
    
    def _update_metadata_display(self, selected_spectra):
        """Override: In Maps workspace, show spectrum metadata if selected, else map metadata."""
        specs = selected_spectra.get("proxies", []) if isinstance(selected_spectra, dict) else selected_spectra
        if specs and len(specs) > 0:
            spectrum = specs[0]
            self.v_more_tab.show_metadata(spectrum)
        else:
            if self.vm and self.vm.current_map_name:
                map_metadata = self.vm.maps_metadata.get(self.vm.current_map_name, {})
                self.v_more_tab.show_metadata(map_metadata)
            else:
                self.v_more_tab.clear_metadata()
    
    def _add_maps_panel(self):
        """Replace the simple spectra list sidebar with Maps-specific controls."""
        main_layout = self.layout()
        main_splitter = main_layout.itemAt(0).widget()  # QSplitter
        
        # Remove the old right widget and create new one
        old_right = main_splitter.widget(1)
        if old_right:
            old_right.setParent(None)
            old_right.deleteLater()
            # Clear inherited references to buttons owned by old_right so
            # VWorkspaceSpectra.apply_theme() never touches deleted C++ widgets.
            self.btn_select_all = None
            self.btn_remove = None
            self.btn_reinit = None
            self.btn_save_spectra_data = None
        
        # Create new right panel with Maps features
        right_widget = self._create_maps_right_panel()
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([900, 400])
    
    def _create_maps_right_panel(self):
        """Create the right panel with map viewer and controls."""
        # Main panel wrapper
        panel = QFrame()
        panel.setObjectName("workspaceRightPanel")
        panel.setMaximumWidth(450)
        panel.setFrameShape(QFrame.NoFrame)
        
        # Main layout (formerly scroll_content)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        
        # ══════════════════════════════════════════════════════════════
        # MAP VIEWER WIDGET (with matplotlib canvas and controls)
        # ══════════════════════════════════════════════════════════════
        self.v_map_viewer = VMapViewer()
        if hasattr(self, 'v_spectra_viewer'):
            self.v_map_viewer.v_spectra_viewer_ref = self.v_spectra_viewer
        layout.addWidget(self.v_map_viewer)
        
        # ══════════════════════════════════════════════════════════════
        # MAPS AND SPECTRA LIST (VMapsList widget with action buttons)
        # ══════════════════════════════════════════════════════════════
        self.v_maps_list = VMapsList()
        layout.addWidget(self.v_maps_list, stretch=1)
        
        # ── Footer: count + progress bar + stop button ──
        footer_layout = QHBoxLayout()
        footer_layout.setSpacing(4)
        
        bind_plural_text(self.lbl_count, "{count} spectrum", "{count} spectra", 0)
        self.progress_bar.setFixedHeight(17)
        
        # Stop button is inherited from parent but needs to be added to layout
        self.btn_stop_fit.setFixedHeight(17)
        self.btn_stop_fit.setFixedWidth(50)
        
        footer_layout.addWidget(self.lbl_count)
        footer_layout.addWidget(self.progress_bar)
        footer_layout.addWidget(self.btn_stop_fit)
        layout.addLayout(footer_layout)
        
        return panel
        
    def apply_theme(self, theme: str):
        """Update Maps-specific sidebar icons dynamically."""
        super().apply_theme(theme)
        if hasattr(self, 'v_maps_list'):
            self.v_maps_list.apply_theme(theme)

        # Map viewer toolbar icons
        if hasattr(self, 'v_map_viewer'):
            if hasattr(self.v_map_viewer, 'apply_global_theme'):
                self.v_map_viewer.apply_global_theme(theme)
        for dialog in getattr(self, 'viewer_dialogs', []):
            if hasattr(dialog, 'map_viewer'):
                if hasattr(dialog.map_viewer, 'apply_global_theme'):
                    dialog.map_viewer.apply_global_theme(theme)
        for df_dlg in getattr(self, '_map_df_dialogs', {}).values():
            df_dlg.apply_theme(theme)
    
    def _on_spectra_list_changed(self, spectra: list):
        """Handle spectra list update from ViewModel (no-op: selection is heatmap-driven)."""
        pass

    def _connect_signals(self):
        """Connect Maps-specific signals between View and ViewModel."""
        # ── VMapsList → ViewModel connections ──
        self.v_maps_list.maps_selection_changed.connect(self._on_maps_selection_changed)
        self.v_maps_list.maps_order_changed.connect(self.vm.reorder_maps)

        # ── VMapsList button connections ──
        self.v_maps_list.view_map_requested.connect(self._on_view_map_requested)
        self.v_maps_list.delete_map_requested.connect(self._on_delete_maps_requested)
        self.v_maps_list.save_requested.connect(self._on_save_map_requested)
        self.v_maps_list.select_all_requested.connect(self._on_select_all_spectra)
        self.v_maps_list.reinitialize_requested.connect(self._on_reinit_spectra)
        self.v_maps_list.reinitialize_requested.connect(self.v_spectra_viewer._rescale)  # Auto-rescale after reinit
        self.v_maps_list.send_to_spectra_requested.connect(self._on_send_to_spectra)

        # ── VMapViewer → ViewModel connections ──
        self.v_map_viewer.spectra_selected.connect(self._on_map_viewer_selection)
        self.v_map_viewer.multi_viewer_requested.connect(self._on_add_viewer_requested)
        self.v_map_viewer.cbb_map_type.currentIndexChanged.connect(
            lambda _idx: self._on_map_type_changed(
                combo_data_or_text(self.v_map_viewer.cbb_map_type)
            )
        )
        self.v_map_viewer.extract_profile_requested.connect(self._on_extract_profile_requested)

        # ── VSpectraViewer → ViewModel connections ──
        # (Connected in parent class VWorkspaceSpectra to self.vm methods)

        # ── ViewModel → VMapsList connections ──
        self.vm.maps_list_changed.connect(self.v_maps_list.set_maps_names)
        self.vm.live_maps_selection_changed.connect(self._on_live_maps_selection_changed)
        self.v_maps_list.set_map_metadata_provider(self._get_map_metadata)

        # Clear griddata cache when map data changes (after fitting)
        self.vm.clear_map_cache_requested.connect(self.v_map_viewer.clear_cache_for_map)

        # Note: send_spectra_to_workspace → Spectra VM.receive_spectra is wired
        # in main.py::setup_connections() (cross-workspace links live there).

        # ── ViewModel → VMapViewer connections ──
        self.vm.map_data_updated.connect(self._on_map_data_changed)
        self.vm.map_type_changed.connect(self._on_vm_map_type_changed)

        # Update parameter lists when fit results change (e.g., computed columns added)
        self.vm.fit_results_updated.connect(self._on_fit_results_updated)
        self.vm.fit_results_edited.connect(self._on_fit_results_edited)

        # ── Multi-Map Live Maps connections ──
        self.vm_live_maps.multi_profile_data_ready.connect(self.v_live_maps.update_multi_profile_data)
        self.vm_live_maps.map_2d_candidates_changed.connect(self.v_live_maps.update_2d_candidates)
        self.vm_live_maps.live_maps_cleared.connect(self.v_live_maps.clear_all)
        self.v_live_maps.active_2d_map_requested.connect(self.vm_live_maps.set_active_2d_map)
        self.vm_live_maps.spatial_sites_changed.connect(self.v_live_maps.set_spatial_sites)
        self.v_live_maps.spectra_selected.connect(self._on_live_maps_point_selection)

        self.vm_mva.cls_fit_columns_ready.connect(
            self.vm.merge_cls_results_into_fit_results
        )
        self._sync_mva_context()

    def _on_cls_derived_dataset(self, payload: dict):
        """Override: register CLS sum/subtract output as a new non-destructive map."""
        self.vm.ingest_derived_map(payload)

    def _on_mva_spectra_selected(self, fnames: list[str]) -> None:
        """Override: sync MVA Heatmap/Scores selection to Map Viewer, dialogs, Live Maps, and Spectra Viewer."""
        if getattr(self, "_syncing_mva_selection", False):
            return
        src = getattr(self.vm_mva, "_last_source_map_name", None)
        if src is not None and src != self.vm.current_map_name:
            return
        self._syncing_mva_selection = True
        try:
            selected = list(dict.fromkeys(fnames or []))
            pts: list[tuple[float, float]] = []
            seen: set[tuple[float, float]] = set()
            md = (
                self.vm.store.get_map_data(self.vm.current_map_name)
                if self.vm.current_map_name
                else None
            )
            if md is not None and md.coords is not None and selected:
                idx_map = md.fname_to_index_map()
                for fn in selected:
                    idx = idx_map.get(fn)
                    if idx is not None and idx < len(md.coords):
                        x, y = float(md.coords[idx, 0]), float(md.coords[idx, 1])
                        key = (round(x, 4), round(y, 4))
                        if key not in seen:
                            seen.add(key)
                            pts.append((x, y))

            old_state = self.v_map_viewer.blockSignals(True)
            try:
                self.v_map_viewer.set_selected_points(pts)
            finally:
                self.v_map_viewer.blockSignals(old_state)
            for dialog in self.viewer_dialogs:
                d_state = dialog.blockSignals(True)
                try:
                    dialog.set_selected_points(pts)
                finally:
                    dialog.blockSignals(d_state)
            self._sync_selected_points_to_live_maps(pts)
            self.vm.set_selected_fnames(selected)
        finally:
            self._syncing_mva_selection = False

    def _on_mva_spectrum_inspected(self, fname: str):
        """Override: highlight inspected MVA spectrum in both Spectra and Map viewers."""
        self._on_mva_spectra_selected([fname] if fname else [])

    def _sync_mva_context(self):
        """Keep VMMVA synchronized with Maps mode, active SpectraStore, and primary map."""
        if hasattr(self, "vm_mva"):
            self.vm_mva.set_maps_mode(True)
            self.vm_mva.set_store(self.vm.store)
            self.vm_mva.set_current_map_name(self.vm.current_map_name)
        if hasattr(self, "v_mva") and hasattr(self.v_mva, "set_maps_mode"):
            self.v_mva.set_maps_mode(True)

    def _on_selection_changed_for_live_maps(self, selected_data):
        """No-op in Maps workspace: spectra point clicks do not alter map-level Live Maps."""
        pass

    def _push_live_maps_selection(self) -> bool:
        """Push current multi-map selection and primary name into VMLiveMaps."""
        if not hasattr(self, "vm_live_maps"):
            return False
        names = list(getattr(self.vm, "selected_map_names", []))
        if not names and self.vm.current_map_name:
            names = [self.vm.current_map_name]
        mds = [
            self.vm.store.get_map_data(n)
            for n in names
            if self.vm.store.get_map_data(n) is not None
        ]
        return self.vm_live_maps.set_map_datas(mds, primary_name=self.vm.current_map_name)

    def _flush_live_maps_sync(self):
        """Push pending map selection and recalculate active Live Maps when tab becomes visible."""
        recomputed = self._push_live_maps_selection()
        if not recomputed and hasattr(self, "vm_live_maps"):
            self.vm_live_maps.recalculate_active()

    def _sync_live_maps(self):
        """Synchronize Live Maps with selected maps when Live Maps tab is visible, else mark dirty."""
        if not hasattr(self, "vm_live_maps"):
            return
        if not self._is_live_maps_tab_active():
            self._live_maps_dirty = True
            return
        self._live_maps_dirty = False
        self._push_live_maps_selection()

    def _on_live_maps_selection_changed(self, _selected_names: list, _primary_name: object):
        """Update Live Maps when multi-map selection changes in VMWorkspaceMaps."""
        self._sync_live_maps()

    def _on_delete_maps_requested(self):
        """Delete single map directly, or confirm batch deletion when multiple maps are selected."""
        selected = list(getattr(self.vm, "selected_map_names", []))
        if len(selected) > 1:
            reply = QMessageBox.question(
                self,
                tr("Delete Selected Maps"),
                tr_plural(
                    "Delete {count} selected map?",
                    "Delete {count} selected maps?",
                    len(selected),
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self.vm.delete_selected_maps()
        else:
            self.vm.delete_current_map()

    def _on_maps_selection_changed(self, selected_names: list, primary_name: object):
        """Handle single or multi-map selection changes from VMapsList."""
        old_primary = self.vm.current_map_name
        self.vm.select_maps(selected_names, primary_name)
        self._sync_mva_context()
        new_primary = self.vm.current_map_name
        if new_primary and new_primary != old_primary:
            map_metadata = self.vm.maps_metadata.get(new_primary, {})
            self.v_more_tab.show_metadata(map_metadata)
        elif not new_primary:
            self.v_more_tab.clear_metadata()

    def _sync_selected_points_to_live_maps(self, selected_points: list):
        """Mirror selected (X, Y) coordinates onto Live Maps without recalculating."""
        if hasattr(self, "v_live_maps"):
            self.v_live_maps.set_selected_points(
                selected_points,
                map_name=getattr(self.vm, "current_map_name", None),
            )

    def _on_live_maps_point_selection(self, selected_points: list):
        """Handle interactive XY spectrum selection originating from RGB Live Maps."""
        pts = list(selected_points or [])
        target_map = self.v_live_maps.active_site_map_name() if hasattr(self, "v_live_maps") else None
        if target_map and target_map != self.vm.current_map_name:
            names = list(getattr(self.vm, "selected_map_names", []))
            if target_map not in names:
                names.append(target_map)
            self.vm.select_maps(names, primary_name=target_map)

        old_state = self.v_map_viewer.blockSignals(True)
        try:
            self.v_map_viewer.set_selected_points(pts)
        finally:
            self.v_map_viewer.blockSignals(old_state)

        self._on_map_viewer_selection(pts)

    def _on_map_viewer_selection(self, selected_points: list):
        """Handle spectrum selection from map viewer (single source of truth)."""
        if not selected_points or not self.vm.current_map_name:
            self.vm.set_selected_fnames([])
            for dialog in self.viewer_dialogs:
                dialog.set_selected_points([])
            self._sync_selected_points_to_live_maps([])
            return
        
        # Map (x, y) coordinates to spectrum filenames (supports multiple time-steps per site)
        md = self.vm.store.get_map_data(self.vm.current_map_name)
        if md is not None and md.coords is not None:
            coord_map: dict[tuple[float, float], list[str]] = {}
            for i in range(len(md.fnames)):
                key = (round(float(md.coords[i, 0]), 4), round(float(md.coords[i, 1]), 4))
                coord_map.setdefault(key, []).append(md.fnames[i])
            selected_fnames = []
            for x, y in selected_points:
                key = (round(float(x), 4), round(float(y), 4))
                if key in coord_map:
                    selected_fnames.extend(coord_map[key])
                else:
                    selected_fnames.append(f"{self.vm.current_map_name}_({x}, {y})")
        else:
            selected_fnames = [
                f"{self.vm.current_map_name}_({x}, {y})"
                for x, y in selected_points
            ]
        
        self.vm.set_selected_fnames(selected_fnames)
        
        # Sync selected points to all dialog viewers and Live Maps
        for dialog in self.viewer_dialogs:
            dialog.set_selected_points(selected_points)
        self._sync_selected_points_to_live_maps(selected_points)
    
    def _on_add_viewer_requested(self, _count: int):
        """Handle request to open a new floating map viewer window."""
        # Create a new dialog viewer
        dialog = VMapViewerDialog(self, viewer_number=self.next_viewer_number)
        self.next_viewer_number += 1
        if hasattr(self, 'v_spectra_viewer') and hasattr(self.v_spectra_viewer, 'cbb_theme'):
            dialog.map_viewer.apply_plot_style(
                combo_data_or_text(self.v_spectra_viewer.cbb_theme)
            )
        
        # Track the dialog
        self.viewer_dialogs.append(dialog)
        
        # Connect signals from dialog viewer
        dialog.spectra_selected.connect(self._on_dialog_viewer_selection)
        dialog.extract_profile_requested.connect(lambda name, d=dialog: self._on_extract_profile_from_dialog(name, d))
        
        # Connect map type change to centralized handler
        dialog.map_viewer.cbb_map_type.currentIndexChanged.connect(
            lambda _idx, d=dialog: self._on_map_type_changed(
                combo_data_or_text(d.map_viewer.cbb_map_type)
            )
        )

        # Keep this dialog's griddata cache in sync with the same invalidation
        # signal the main viewer listens to (baseline/fit/intensity correction changes, etc.)
        self.vm.clear_map_cache_requested.connect(dialog.clear_cache_for_map)

        # Set current map data in dialog (shared references - no duplication)
        if self._current_map_df is not None and not self._current_map_df.empty and self.vm.current_map_name:
            dialog.set_map_data(
                self._current_map_df,
                self.vm.current_map_name,
                self._current_fit_results,
                selected_points=self.v_map_viewer.selected_points,
            )
        
        # Sync map type with centralized value
        dialog.map_viewer.cbb_map_type.blockSignals(True)
        set_combo_by_data_or_text(dialog.map_viewer.cbb_map_type, self.selected_map_type)
        dialog.map_viewer.cbb_map_type.blockSignals(False)
        dialog.map_viewer._sync_map_type_controls()
        
        # Clean up when dialog is closed
        dialog.finished.connect(lambda: self._on_dialog_closed(dialog))
        
        # Show the dialog (non-modal - user can interact with both windows)
        dialog.show()
    
    def _on_dialog_viewer_selection(self, selected_points: list):
        """Handle selection from a dialog viewer - sync with main viewer and list."""
        # Same logic as main viewer selection (updates list and ViewModel)
        self._on_map_viewer_selection(selected_points)
        
        # Update main viewer with selected points
        self.v_map_viewer.set_selected_points(selected_points)
        
        # Update all dialog viewers
        for dialog in self.viewer_dialogs:
            dialog.set_selected_points(selected_points)
    
    def _on_dialog_closed(self, dialog):
        """Clean up when a dialog viewer is closed."""
        if dialog in self.viewer_dialogs:
            self.viewer_dialogs.remove(dialog)
        try:
            self.vm.clear_map_cache_requested.disconnect(dialog.clear_cache_for_map)
        except (RuntimeError, TypeError):
            pass
        # The viewer's Figure was registered with matplotlib's global Gcf
        # figure manager (plt.figure(...) in VMapViewer._create_canvas) and
        # is never released otherwise, leaking the whole widget tree.
        plt.close(dialog.map_viewer.figure)
    
    def _refresh_more_tab_metadata(self):
        """Refresh the More tab metadata table for the active map or selected spectrum."""
        if not self.vm or not self.vm.current_map_name or not hasattr(self, "v_more_tab"):
            return
        from spectroview.model.spectra.spectra_store import SpectrumProxy

        map_name = self.vm.current_map_name
        md = self.vm.store.get_map_data(map_name)
        selected_fnames = getattr(self.vm, "selected_fnames", None) or []
        if md is not None and selected_fnames:
            idx = md.get_fname_index(selected_fnames[0])
            if idx is not None:
                self.v_more_tab.show_metadata(SpectrumProxy(md, idx, md.fnames[idx]))
                return
        map_metadata = self.vm.maps_metadata.get(map_name, {})
        self.v_more_tab.show_metadata(map_metadata)

    def _sync_map_type_ui(self, map_type: str):
        """Sync selected_map_type and all viewer comboboxes without notifying ViewModel."""
        self.selected_map_type = map_type

        self.v_map_viewer.cbb_map_type.blockSignals(True)
        set_combo_by_data_or_text(self.v_map_viewer.cbb_map_type, map_type)
        self.v_map_viewer.cbb_map_type.blockSignals(False)
        self.v_map_viewer._sync_map_type_controls()
        self.v_map_viewer.plot_heatmap()

        for dialog in self.viewer_dialogs:
            dialog.map_viewer.cbb_map_type.blockSignals(True)
            set_combo_by_data_or_text(dialog.map_viewer.cbb_map_type, map_type)
            dialog.map_viewer.cbb_map_type.blockSignals(False)
            dialog.map_viewer._sync_map_type_controls()
            dialog.map_viewer.plot_heatmap()

        self._refresh_more_tab_metadata()

    def _on_vm_map_type_changed(self, map_type: str):
        """Handle automatic or loaded map type change emitted from ViewModel."""
        self._sync_map_type_ui(map_type)

    def _on_map_type_changed(self, map_type: str):
        """Handle map type change - update centralized value, VM memory, and sync all comboboxes."""
        if hasattr(self.vm, "set_map_type"):
            self.vm.set_map_type(map_type)
        else:
            self.vm.map_type = map_type
        self._sync_map_type_ui(map_type)
    
    def _get_selected_points_from_vm(self) -> list[tuple[float, float]]:
        """Derive deduplicated active (X, Y) coordinates from ViewModel selection."""
        if not self.vm or not self.vm.current_map_name:
            return []
        selected_fnames = getattr(self.vm, "selected_fnames", None) or []
        if not selected_fnames:
            return []
        md = self.vm.store.get_map_data(self.vm.current_map_name)
        if md is None or md.coords is None:
            return []
        idx_map = md.fname_to_index_map()
        is_active = getattr(md, "is_active", None)
        check_active = is_active is not None and len(is_active) == md.n_spectra
        pts: list[tuple[float, float]] = []
        seen: set[tuple[float, float]] = set()
        for fn in selected_fnames:
            idx = idx_map.get(fn)
            if idx is None or idx >= len(md.coords):
                continue
            if check_active and not bool(is_active[idx]):
                continue
            x, y = float(md.coords[idx, 0]), float(md.coords[idx, 1])
            key = (round(x, 4), round(y, 4))
            if key not in seen:
                seen.add(key)
                pts.append((x, y))
                if len(pts) > 500:
                    return []
        return pts

    def _on_map_data_changed(self):
        """Update map viewer when map data changes."""
        # Get current map data and fit results ONCE (shared references)
        self._current_map_df = self.vm.get_current_map_dataframe()
        self._current_fit_results = self.vm.get_fit_results_dataframe()
        
        # Update main map viewer
        old_state = self.v_map_viewer.blockSignals(True)
        try:
            if self._current_map_df is not None and not self._current_map_df.empty and self.vm.current_map_name:
                selected_pts = self._get_selected_points_from_vm()
                self.v_map_viewer.set_map_data(
                    self._current_map_df,
                    self.vm.current_map_name,
                    self._current_fit_results,
                    selected_points=selected_pts,
                )
            else:
                # Clear map plot when no map data (all maps deleted or map removed)
                self.v_map_viewer.set_map_data(None, None, None)
        finally:
            # Restore signal state
            self.v_map_viewer.blockSignals(old_state)
        
        # Sync maps list UI selection (block signals to avoid redundant ViewModel re-entry)
        selected = getattr(self.vm, "selected_map_names", None) or (
            [self.vm.current_map_name] if self.vm.current_map_name else []
        )
        old_list_state = self.v_maps_list.blockSignals(True)
        try:
            self.v_maps_list.set_selected_maps(selected, self.vm.current_map_name)
        finally:
            self.v_maps_list.blockSignals(old_list_state)

        # Update all dialog viewers (they share the same dataframe references - no duplication)
        initial_points = self.v_map_viewer.selected_points
        for dialog in self.viewer_dialogs:
            dialog_old_state = dialog.blockSignals(True)
            try:
                if self._current_map_df is not None and not self._current_map_df.empty and self.vm.current_map_name:
                    dialog.set_map_data(
                        self._current_map_df,
                        self.vm.current_map_name,
                        self._current_fit_results,
                        selected_points=initial_points,
                    )
                else:
                    dialog.set_map_data(None, None, None)
            finally:
                dialog.blockSignals(dialog_old_state)

        # Update Live Maps (deferred cleanly when Live Maps tab is hidden; clears on empty)
        self._sync_live_maps()
        self._sync_selected_points_to_live_maps(initial_points)
        self._sync_mva_context()

        # Refresh any open non-modal Map Data table dialogs (zero-copy)
        for mname, df_dlg in list(self._map_df_dialogs.items()):
            if mname not in self.vm.maps:
                df_dlg.close()
                continue
            mode_cb = getattr(df_dlg, "_mode_combo", None)
            processed = combo_data_or_text(mode_cb) != "raw" if mode_cb is not None else True
            updated_df = self.vm.get_map_table_dataframe(mname, processed=processed)
            df_dlg.set_dataframe(updated_df, preserve_view_state=True)

    def _on_fit_results_edited(self, df_fit_results):
        """Sync direct Fit Results edits to MapViewer heatmaps without resetting the table."""
        df_safe = df_fit_results if df_fit_results is not None else pd.DataFrame()
        self.v_map_viewer.df_fit_results = df_safe
        self.v_map_viewer._update_parameter_lists()
        self.v_map_viewer.plot_heatmap()
        for dialog in self.viewer_dialogs:
            dialog.map_viewer.df_fit_results = df_safe
            dialog.map_viewer._update_parameter_lists()
            dialog.map_viewer.plot_heatmap()
        self._sync_live_maps()

    def _on_locate_fit_result_rows(self, row_indices: list):
        """Override: highlight spectrum row(s) from Fit Results in VMapViewer and VSpectraViewer."""
        df = getattr(self.vm, "df_fit_results", None)
        if df is None or df.empty or "X" not in df.columns or "Y" not in df.columns:
            super()._on_locate_fit_result_rows(row_indices)
            return
        pts: list[tuple[float, float]] = []
        for r in row_indices:
            if 0 <= int(r) < len(df):
                pts.append((float(df.iloc[int(r)]["X"]), float(df.iloc[int(r)]["Y"])))
        if not pts:
            return
        self.v_map_viewer.set_selected_points(pts)
        self._on_map_viewer_selection(pts)
    
    def _on_fit_results_updated(self, df_fit_results):
        """Update map viewer parameter lists when fit results change.
        
        This supplements the parent class's _update_fit_results() which updates
        the fit results table. Here we update the map viewer comboboxes with
        new parameter choices (e.g., when computed columns are added).
        """
        # Update parameter lists in main viewer
        self.v_map_viewer.df_fit_results = df_fit_results if df_fit_results is not None else pd.DataFrame()
        self.v_map_viewer._update_parameter_lists()
        
        # Update parameter lists in all dialog viewers
        for dialog in self.viewer_dialogs:
            dialog.map_viewer.df_fit_results = df_fit_results if df_fit_results is not None else pd.DataFrame()
            dialog.map_viewer._update_parameter_lists()

        # Update Live Maps with updated fit results
        self._sync_live_maps()

    def _get_map_metadata(self, item_or_map_name):
        """Retrieve metadata for a map item or map name."""
        map_name = item_or_map_name.text() if hasattr(item_or_map_name, "text") else str(item_or_map_name)
        if self.vm:
            if hasattr(self.vm, "maps_metadata") and map_name in self.vm.maps_metadata:
                return self.vm.maps_metadata[map_name]
            if hasattr(self.vm, "store") and self.vm.store:
                md = self.vm.store.get_map_data(map_name)
                if md:
                    return getattr(md, "map_metadata", {})
        if hasattr(item_or_map_name, "data"):
            return item_or_map_name.data(Qt.UserRole + 2) or {}
        return {}
    
    def _on_view_map_requested(self):
        """Display the full hyperspectral map DataFrame in a non-modal read-only dialog."""
        map_name = self.vm.current_map_name
        if not map_name:
            return
        existing = self._map_df_dialogs.get(map_name)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return existing

        df = self.vm.get_map_table_dataframe(map_name, processed=True)
        if df is None:
            return

        dialog = VDataframeDialog(
            parent=self,
            title=tr("Map Data: {name}", name=map_name),
            policy=TableEditPolicy.read_only(),
            frozen_columns=2,
            allow_locate_rows=True,
            allow_save_subset=True,
            fill_colors=False,
        )
        mode_cb = QComboBox(dialog)
        bind_combo_items(
            mode_cb,
            [(tr("Processed"), "processed"), (tr("Raw"), "raw")],
        )
        bind_tooltip(
            mode_cb, "Switch between processed (x, Y) and raw immutable (x0, Y0) map data"
        )
        dialog._mode_combo = mode_cb
        dialog.df_table.toolbar_extra_layout.addWidget(mode_cb)

        def _on_mode_changed(_idx: int, mname: str = map_name, dlg: VDataframeDialog = dialog):
            is_proc = combo_data_or_text(dlg._mode_combo) != "raw"
            refreshed = self.vm.get_map_table_dataframe(mname, processed=is_proc)
            if refreshed is not None:
                dlg.set_dataframe(refreshed, preserve_view_state=True)

        mode_cb.currentIndexChanged.connect(_on_mode_changed)

        def _on_locate_rows(row_indices: list, mname: str = map_name):
            pts = self.vm.select_map_rows_by_indices(mname, row_indices)
            if pts:
                old_state = self.v_map_viewer.blockSignals(True)
                try:
                    self.v_map_viewer.set_selected_points(pts)
                finally:
                    self.v_map_viewer.blockSignals(old_state)
                for vd in self.viewer_dialogs:
                    vd.set_selected_points(pts)
                self._sync_selected_points_to_live_maps(pts)

        dialog.df_table.locate_rows_requested.connect(_on_locate_rows)

        def _on_save_subset(subset_df: pd.DataFrame, mname: str = map_name):
            name, ok = QInputDialog.getText(
                dialog,
                tr("Save View as New DataFrame"),
                tr("DataFrame name:"),
                text=f"{mname}_subset",
            )
            if ok and name.strip():
                self._send_df_to_graphs(name.strip(), subset_df, force_replace=False)

        dialog.df_table.save_subset_requested.connect(_on_save_subset)

        def _on_closed(_result: int = 0, mname: str = map_name):
            dlg_ref = self._map_df_dialogs.pop(mname, None)
            if dlg_ref is not None:
                dlg_ref.deleteLater()

        dialog.finished.connect(_on_closed)
        self._map_df_dialogs[map_name] = dialog
        dialog.set_dataframe(df)
        dialog.show()
        return dialog
    
    def _on_save_map_requested(self):
        """Save all selected maps as CSV files in a chosen directory."""
        if not self.vm.get_selected_map_names():
            self._show_notification(tr("No map selected."))
            return

        last_dir = self.vm.settings.get_last_directory()
        dir_path = QFileDialog.getExistingDirectory(
            self,
            tr("Select Directory to Save Map Data"),
            last_dir,
        )

        if dir_path:
            self.vm.save_selected_maps_to_csv(dir_path)
    
    def _on_select_all_spectra(self):
        """Select all spectra in the current map."""
        if not self.vm.current_map_name:
            return
        
        self.vm.select_all_current_map_spectra()
        
        md = self.vm.store.get_map_data(self.vm.current_map_name)
        if md is not None and md.coords is not None:
            # Skip drawing individual box overlays for large maps (>500 spectra) to prevent rendering lag
            if len(md.coords) > 500:
                all_pts = []
            else:
                all_pts = [(float(c[0]), float(c[1])) for c in md.coords]
            self.v_map_viewer.set_selected_points(all_pts)
            for dialog in self.viewer_dialogs:
                dialog.set_selected_points(all_pts)
            self._sync_selected_points_to_live_maps(all_pts)
    
    def _on_reinit_spectra(self):
        """Reinitialize selected spectra (Ctrl for all maps)."""
        self._apply_with_ctrl(self.vm.reinit_current_map_spectra)
    
    def _on_send_to_spectra(self):
        """Send selected spectra to the Spectra workspace."""
        self.vm.send_selected_spectra_to_spectra_workspace()

    def _extract_and_send_profile(self, profile_name: str, viewer: VMapViewer):
        """Extract a spatial profile from `viewer` and forward it to Graphs."""
        profile_df = viewer._extract_profile()
        if profile_df is None or profile_df.empty:
            msg = (
                tr("No profile data available")
                if self.selected_map_type == "Line Profile"
                else tr("Select exactly 2 points in 2D map mode to extract a profile.")
            )
            self._show_notification(msg, notification_type="warning")
            return
        self.vm.extract_and_send_profile_to_graphs(profile_name, profile_df)
    
    def _on_extract_profile_requested(self, profile_name: str):
        """Handle profile extraction request from map viewer."""
        self._extract_and_send_profile(profile_name, self.v_map_viewer)
    
    def _on_extract_profile_from_dialog(self, profile_name: str, dialog):
        """Handle profile extraction request from dialog viewer."""
        self._extract_and_send_profile(profile_name, dialog.map_viewer)
    
    def clear_workspace(self):
        """Clear the Maps workspace (called from main window)."""
        # Clear griddata cache in map viewer
        if hasattr(self, 'v_map_viewer'):
            if self.v_map_viewer:
                self.v_map_viewer._griddata_cache.clear()
        
        # Clear cache in all dialog viewers
        for dialog in self.viewer_dialogs:
            dialog.clear_cache_for_map("")

        # Reset old MVA results and re-bind to newly loaded store/map
        if hasattr(self, "vm_mva"):
            self.vm_mva.clear()
        if hasattr(self, "v_mva"):
            self.v_mva.clear()
        if hasattr(self, "v_spectra_viewer"):
            self.v_spectra_viewer.set_mva_overlay(None, redraw=False)
        self._sync_mva_context()
        
        # Close all dialog viewers
        for dialog in list(self.viewer_dialogs):  # Copy list to avoid modification during iteration
            dialog.close()
        self.viewer_dialogs.clear()
        for df_dlg in list(self._map_df_dialogs.values()):
            df_dlg.close()
        self._map_df_dialogs.clear()
        self.next_viewer_number = 2

        # Reset cached map data and fit results references
        self._current_map_df = None
        self._current_fit_results = None
        
        # Delegate to ViewModel for data clearing
        self.vm.clear_workspace()
        if hasattr(self, 'vm_live_maps'):
            self.vm_live_maps.set_map_datas([])
        self._sync_selected_points_to_live_maps([])
        if hasattr(self, 'vm_mva'):
            self.vm_mva.set_store(self.vm.store)

    def load_work(self, file_path: str):
        """Trigger load work in ViewModel and restore any persisted MVA state."""
        if hasattr(self, "vm_mva"):
            self.vm_mva.shutdown()

        # Delegate to ViewModel
        self.vm.load_work(file_path)
        
        # Clear griddata cache since we loaded new data
        if hasattr(self, 'v_map_viewer'):
            if self.v_map_viewer:
                self.v_map_viewer._griddata_cache.clear()
        
        # Clear cache in all dialog viewers
        for dialog in self.viewer_dialogs:
            dialog.clear_cache_for_map("")

        # Rebind to loaded store and restore persisted CLS refs & active map MVA results
        if hasattr(self, "vm_mva"):
            self.vm_mva.set_maps_mode(True)
            self.vm_mva.sync_from_store(
                self.vm.store, self.vm.current_map_name, load_cls_refs=True
            )
        if hasattr(self, "v_mva") and hasattr(self.v_mva, "set_maps_mode"):
            self.v_mva.set_maps_mode(True)
        self._refresh_mva_overlay_on_viewer()