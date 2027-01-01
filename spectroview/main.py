# main.py
import sys
import os
import importlib.util
import threading
from pathlib import Path

# ── Windows taskbar identity ─────────────────────────────────────────────────
from spectroview.winapi import apply_windows_taskbar_icon, set_current_process_app_id
set_current_process_app_id()
# ─────────────────────────────────────────────────────────────────────────────

# ── macOS Matplotlib font discovery fix ──────────────────────────────────────
from spectroview.model.system.m_macos_font_patch import apply_macos_font_cache_fix
apply_macos_font_cache_fix()
# ─────────────────────────────────────────────────────────────────────────────

import matplotlib as mpl

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*Glyph.*")

from typing import Optional
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QTabWidget, QFileDialog, QMessageBox
from PySide6.QtCore import Qt, QFileInfo, QUrl, QTimer, QThread
from PySide6.QtGui import QDesktopServices


def _configure_matplotlib_qt_backend() -> None:
    """Configure the ``qtagg`` backend only when Qt or a GUI display is active.

    Prevents ``ImportError: Cannot load backend 'qtagg' ... as 'headless' is
    currently running`` on headless Linux CI when ``matplotlib.pyplot`` was
    already imported with ``Agg`` (or will be imported before a ``QApplication``
    exists).
    """
    if "matplotlib.pyplot" in sys.modules:
        return
    if QApplication.instance() is None:
        try:
            from matplotlib import _c_internal_utils
            if not _c_internal_utils.display_is_valid():
                return
        except Exception:
            if sys.platform.startswith("linux") and not (
                os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
            ):
                return
    mpl.use("qtagg", force=False)


_configure_matplotlib_qt_backend()

from spectroview.i18n import (
    TranslationManager,
    bind_tab_text,
    bind_window_title,
    combo_data_or_text,
    get_language,
    tr,
)
from spectroview.model.io.m_io import detect_file_type
from spectroview.settings import MSettings, VMSettings, VSettingsDialog
from spectroview.settings.m_settings import resolve_peak_profile_xaxis
from spectroview.model.system.m_update_manager import (
    UnifiedUpdateCheckWorker,
    UnifiedUpdateDownloadWorker,
    UpdateCheckResult,
    UpdateManager,
    WindowsPortableUpdater,
)


from spectroview.view.components.common.v_update_banner import VUpdateBanner
from spectroview.view.components.common.v_quick_calculators import MQuickCalc
from spectroview.view.components.common.v_menubar import VMenuBar
from spectroview.view.components.common.v_notification import NotificationManager
from spectroview.view.workspaces.v_workspace_spectra import VWorkspaceSpectra
from spectroview.view.workspaces.v_workspace_maps import VWorkspaceMaps
from spectroview.view.workspaces.graphs.v_workspace_graphs import VWorkspaceGraphs
from spectroview.view.theme import ThemeManager, setup_application_font
from spectroview.welcome.m_welcome_state import (
    WelcomeMode,
    apply_silent_startup_bookkeeping,
    resolve_startup_welcome,
)
from spectroview.welcome.ui.v_welcome_dialog import VWelcomeDialog
from spectroview.welcome.vm_welcome import VMWelcome

from spectroview import VERSION, get_app_icon

try:
    LLM_AVAILABLE = importlib.util.find_spec("spectroview.ai_features.chat.v_chat_panel") is not None
    LLM_ERROR_MSG = "" if LLM_AVAILABLE else "spectroview.ai_features.chat.v_chat_panel not found"
except ImportError as e:      # the ai_features package itself is absent
    LLM_AVAILABLE = False
    LLM_ERROR_MSG = str(e)

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        setup_application_font()
        self.settings = MSettings()
        # Restore configuration from working folder if config.json exists
        self.settings.import_config()
        # Evaluate first-install vs. legacy/version upgrade BEFORE ThemeManager writes default keys
        self._has_existing_user_settings = self.settings.has_existing_user_settings()
        self._startup_welcome_decision = resolve_startup_welcome(
            self.settings,
            VERSION,
            has_existing_footprint=self._has_existing_user_settings,
        )
        self._welcome_dispatched = False
        self._pending_welcome_action: Optional[dict] = None
        self.i18n_mgr = TranslationManager.instance()
        self.i18n_mgr.bind_settings(self.settings)
        self.i18n_mgr.set_language(self.settings.get_language(), persist=False)
        self.theme_mgr = ThemeManager(self.settings)

        # Apply global application style BEFORE creating widgets to avoid expensive unpolish/polish
        self.theme_mgr.apply(self.settings.get_theme())
        
        self.init_ui()
        self.setup_connections()
        self._propagate_theme(self.settings.get_theme())
        self.tabWidget.setCurrentWidget(self.v_maps_workspace)
        
        # Lazy chat window (created on first use)
        self._chat_panel = None
        self._chat_window_positioned = False

        # One domain-oriented facade over the running application. 
        from spectroview.application.dispatch import QtMainThreadDispatcher
        from spectroview.application.service import SpectroviewApplicationAPI
        self._application_dispatcher = QtMainThreadDispatcher(self)
        self.application_api = SpectroviewApplicationAPI(
            self, dispatcher=self._application_dispatcher
        )
        self._mcp_runtime = None
        self._mcp_error = ""
        self._sync_mcp_runtime()

        # Pre-warm AI chat panel in background after main window is idle
        if LLM_AVAILABLE:
            QTimer.singleShot(1500, self, self._prewarm_ai_chat)


    def init_ui(self):
        bind_window_title(
            self,
            "SPECTROview (Tool for Spectroscopic Data Processing and Visualization)",
        )
        self.setGeometry(100, 100, 1400, 930)
        self.setWindowIcon(get_app_icon())

        # Central widget
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)

        # ── Update notification banner (created lazily when an update is detected) ──
        self._update_banner = None
        self._update_download_worker = None
        self._update_manager = None
        self._pending_release = None
        self._manual_check_worker = None
        self._startup_check_worker = None

        # Main Tab Widget
        self.tabWidget = QTabWidget(central)

        self.v_spectra_workspace = VWorkspaceSpectra()
        self.v_graphs_workspace = VWorkspaceGraphs()
        self.v_maps_workspace = VWorkspaceMaps()

        self.tabWidget.addTab(self.v_spectra_workspace, tr("Spectra"))
        self.tabWidget.addTab(self.v_maps_workspace, tr("Maps"))
        self.tabWidget.addTab(self.v_graphs_workspace, tr("Graphs"))
        bind_tab_text(self.tabWidget, self.v_spectra_workspace, "Spectra")
        bind_tab_text(self.tabWidget, self.v_maps_workspace, "Maps")
        bind_tab_text(self.tabWidget, self.v_graphs_workspace, "Graphs")

        # Enable Drag & Drop
        self.setAcceptDrops(True)

        layout.addWidget(self.tabWidget)
        self.setCentralWidget(central)

        # Toolbar
        self.menu_bar = VMenuBar()
        self.addToolBar(Qt.TopToolBarArea, self.menu_bar)
        NotificationManager.instance().set_area(self.menu_bar.notification_area)
        
    def setup_connections(self):
        self.menu_bar.open_requested.connect(self.open_files)
        self.menu_bar.save_requested.connect(self.save)
        self.menu_bar.clear_requested.connect(self.clear_workspace)
        self.menu_bar.settings_requested.connect(self._open_settings)
        self.menu_bar.calc_requested.connect(self.quick_calc)

        self.menu_bar.about_requested.connect(self.about)
        self.menu_bar.manual_requested.connect(self.manual) 
        self.menu_bar.github_requested.connect(self.open_github_repo)
        self.menu_bar.version_requested.connect(self.open_releases)
        self.menu_bar.whats_new_requested.connect(self.open_whats_new)
        self.menu_bar.onboarding_requested.connect(self.open_onboarding)
        self.menu_bar.check_update_requested.connect(self._manual_update_check)
        self.menu_bar.theme_selected.connect(self.toggle_theme)
        self.menu_bar.ai_chat_requested.connect(self.open_ai_chat)
        
        self.v_spectra_workspace.fit_settings_requested.connect(
            lambda: self._open_settings(section="fit", highlight="peak_limits")
        )
        self.v_maps_workspace.fit_settings_requested.connect(
            lambda: self._open_settings(section="fit", highlight="peak_limits")
        )
        self.v_spectra_workspace.peak_profile_changed.connect(
            lambda _name: self.v_maps_workspace.refresh_peak_profiles()
        )
        self.v_maps_workspace.peak_profile_changed.connect(
            lambda _name: self.v_spectra_workspace.refresh_peak_profiles()
        )

        # Inject Graphs workspace into Maps ViewModel for cross-workspace communication
        self.v_maps_workspace.vm.set_graphs_workspace(self.v_graphs_workspace)

        # Maps → Spectra: ingest spectra sent from the Maps workspace
        self.v_maps_workspace.vm.send_spectra_to_workspace.connect(
            self.v_spectra_workspace.vm.receive_spectra
        )

        # Connect Maps to Main: tab switching
        self.v_maps_workspace.vm.switch_to_graphs_tab.connect(
            lambda: self.tabWidget.setCurrentWidget(self.v_graphs_workspace)
        )
        
        # Synchronize plot style between SpectraViewer and MapViewer
        def update_map_viewers():
            style_name = combo_data_or_text(self.v_maps_workspace.v_spectra_viewer.cbb_theme)
            self.v_maps_workspace.v_map_viewer.apply_plot_style(style_name)
            for dialog in getattr(self.v_maps_workspace, 'viewer_dialogs', []):
                if hasattr(dialog, 'map_viewer'):
                    dialog.map_viewer.apply_plot_style(style_name)
        
        if hasattr(self.v_maps_workspace, 'v_spectra_viewer'):
            self.v_maps_workspace.v_spectra_viewer.plotStyleChanged.connect(update_map_viewers)
            
        # Synchronize options between Spectra and Maps workspaces
        if hasattr(self.v_spectra_workspace, 'v_spectra_viewer') and hasattr(self.v_maps_workspace, 'v_spectra_viewer'):
            self.v_spectra_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(
                self.v_maps_workspace.v_spectra_viewer.set_options_state
            )
            self.v_maps_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(
                self.v_spectra_workspace.v_spectra_viewer.set_options_state
            )
            
            # Load persisted view options and apply them
            persisted_view_options = self.settings.load_view_options()
            self.v_spectra_workspace.v_spectra_viewer.set_options_state(persisted_view_options)
            # The above will sync to the maps workspace automatically, but we can do it explicitly just in case
            self.v_maps_workspace.v_spectra_viewer.set_options_state(persisted_view_options)
            update_map_viewers()
            
            # Save view options whenever they change in either workspace
            self.v_spectra_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(self.settings.save_view_options)
            self.v_maps_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(self.settings.save_view_options)

        # Synchronize & persist Live Maps view options between Spectra and Maps workspaces
        self._pending_live_maps_view_options = None
        self._live_maps_save_timer = QTimer(self)
        self._live_maps_save_timer.setSingleShot(True)
        self._live_maps_save_timer.setInterval(250)
        self._live_maps_save_timer.timeout.connect(self._flush_live_maps_view_options)

        lm_widgets = [
            ws.v_live_maps
            for ws in (getattr(self, 'v_spectra_workspace', None), getattr(self, 'v_maps_workspace', None))
            if ws is not None and hasattr(ws, 'v_live_maps')
        ]
        if lm_widgets:
            persisted_lm_options = self.settings.load_live_maps_view_options()
            for lm in lm_widgets:
                lm.set_view_options(persisted_lm_options, emit_signal=False)
                lm.view_options_changed.connect(self._schedule_live_maps_view_options_save)
            if len(lm_widgets) == 2:
                spec_lm, maps_lm = lm_widgets[0], lm_widgets[1]
                spec_lm.view_options_changed.connect(
                    lambda opts, target=maps_lm: target.set_view_options(opts, emit_signal=False)
                )
                maps_lm.view_options_changed.connect(
                    lambda opts, target=spec_lm: target.set_view_options(opts, emit_signal=False)
                )

    def _schedule_live_maps_view_options_save(self, options: dict):
        """Debounce Live Maps view-option disk writes so spinbox ticks never stall the UI."""
        self._pending_live_maps_view_options = dict(options or {})
        if hasattr(self, '_live_maps_save_timer'):
            self._live_maps_save_timer.start()

    def _flush_live_maps_view_options(self):
        """Write pending (or current) Live Maps view options to persistent settings."""
        if hasattr(self, '_live_maps_save_timer') and self._live_maps_save_timer.isActive():
            self._live_maps_save_timer.stop()
        opts = self._pending_live_maps_view_options
        if opts is None:
            for ws in (getattr(self, 'v_spectra_workspace', None), getattr(self, 'v_maps_workspace', None)):
                if ws is not None and hasattr(ws, 'v_live_maps'):
                    opts = ws.v_live_maps.get_view_options()
                    break
        if opts is not None:
            self.settings.save_live_maps_view_options(opts)
            self._pending_live_maps_view_options = None
        

    def show_notification(
        self,
        message: str,
        notification_type: str | None = None,
        duration: int = 3500,
        title: str | None = None,
    ):
        """Display a floating notification in the application toolbar."""
        return NotificationManager.instance().show(
            message=message,
            notification_type=notification_type,
            duration=duration,
            title=title,
        )

    def open_files(self):
        """Universal file opener supporting all SPECTROview formats."""
        last_dir = self.settings.get_last_directory()
        paths, _ = QFileDialog.getOpenFileNames(
            None,
            tr("Open file(s)"),
            last_dir,
            tr("SPECTROview formats (*.csv *.txt *.dat *.wdf *.spc *.l6s *.l6m *.ngs *.ngc *.spectra *.maps *.graphs *.xlsx *.xls *.json)")
        )
        
        if not paths:
            return
        
        self._load_files_by_paths(paths)
    
    def _load_files_by_paths(self, paths: list):
        """Load files from a list of paths into appropriate workspaces.
        
        This method is called by both the file dialog (open_files) and drag-and-drop operations.
        """
        if not paths:
            return
        
        # Save last directory
        last_dir = QFileInfo(paths[0]).absolutePath()
        self.settings.set_last_directory(last_dir)
        
        # Categorize files by type via Model-layer header/sample inspection
        spectra_files = []
        hyperspectral_files = []
        dataframes = []
        fit_model_files = []
        spectra_work_file = None
        maps_work_file = None
        graphs_work_file = None
        
        for file_path in paths:
            path = Path(file_path)
            try:
                file_kind = detect_file_type(path)
            except Exception as e:
                QMessageBox.warning(
                    self,
                    tr("File Load Error"),
                    tr("Failed to read {filename}: {error}", filename=path.name, error=e),
                )
                continue

            if file_kind == "spectra":
                spectra_files.append(str(path))
            elif file_kind == "map":
                hyperspectral_files.append(str(path))
            elif file_kind == "dataframe":
                dataframes.append(str(path))
            elif file_kind == "fit_model":
                fit_model_files.append(str(path))
            elif file_kind == "spectra_workspace":
                spectra_work_file = str(path)
            elif file_kind == "maps_workspace":
                maps_work_file = str(path)
            elif file_kind == "graphs_workspace":
                graphs_work_file = str(path)
        
        # Load files into appropriate workspaces
        if spectra_files:
            self.v_spectra_workspace.vm.load_files(spectra_files)
            self.tabWidget.setCurrentWidget(self.v_spectra_workspace)
        
        if hyperspectral_files:
            self.v_maps_workspace.vm.load_map_files(hyperspectral_files)
            self.tabWidget.setCurrentWidget(self.v_maps_workspace)
        
        if dataframes:
            self.v_graphs_workspace.vm.load_dataframes(dataframes)
            self.tabWidget.setCurrentWidget(self.v_graphs_workspace)
        
        # Load fit model files
        if fit_model_files:
            current_tab = self.tabWidget.currentWidget()
            target_workspace = (
                current_tab
                if current_tab in (self.v_spectra_workspace, self.v_maps_workspace)
                else self.v_spectra_workspace
            )
            for f in fit_model_files:
                target_workspace.load_fit_model_file(f)
            self.tabWidget.setCurrentWidget(target_workspace)
        
        # Load saved work files
        if spectra_work_file:
            self.v_spectra_workspace.load_work(spectra_work_file)
            self.tabWidget.setCurrentWidget(self.v_spectra_workspace)
        
        if maps_work_file:
            self.v_maps_workspace.load_work(maps_work_file)
            self.tabWidget.setCurrentWidget(self.v_maps_workspace)
        
        if graphs_work_file:
            self.v_graphs_workspace.load_workspace(graphs_work_file)
            self.tabWidget.setCurrentWidget(self.v_graphs_workspace)

    def save(self):
        """Save current workspace based on active tab."""
        current_tab = self.tabWidget.currentWidget()
        
        if current_tab == self.v_spectra_workspace:
            self.v_spectra_workspace.save_work()
        elif current_tab == self.v_maps_workspace:
            self.v_maps_workspace.save_work()
        elif current_tab == self.v_graphs_workspace:
            self.v_graphs_workspace.save_workspace()
        else:
            QMessageBox.warning(
                self,
                tr("No Tab Selected"),
                tr("No valid tab is selected for saving."),
            )

    def clear_workspace(self):
        """Clear current workspace based on active tab without confirmation."""
        current_tab = self.tabWidget.currentWidget()
        
        if current_tab == self.v_spectra_workspace:
            self.v_spectra_workspace.clear_workspace()
        elif current_tab == self.v_maps_workspace:
            self.v_maps_workspace.clear_workspace()
        elif current_tab == self.v_graphs_workspace:
            self.v_graphs_workspace.clear_workspace()
        else:
            QMessageBox.warning(self, tr("No Tab Selected"), tr("Nothing to clear."))

    def _open_settings(self, section: str = "general", highlight: str = ""):
        """Open settings dialog, optionally selecting a specific section."""
        if not isinstance(section, str):
            section = "general"
        vm = VMSettings()
        dlg = VSettingsDialog(vm, self)
        dlg.select_section(section)
        if highlight == "peak_limits":
            dlg.highlight_peak_limits()
        dlg.check_updates_requested.connect(self._manual_update_check)
        dlg.open_whats_new_requested.connect(
            lambda: QTimer.singleShot(0, self, self.open_whats_new)
        )
        dlg.open_onboarding_requested.connect(
            lambda: QTimer.singleShot(0, self, self.open_onboarding)
        )
        dlg.theme_selected.connect(self.toggle_theme)
        dlg.language_selected.connect(self.set_language)

        def _refresh_workspace_peak_profiles() -> None:
            for ws in (
                getattr(self, "v_spectra_workspace", None),
                getattr(self, "v_maps_workspace", None),
            ):
                if ws is not None and hasattr(ws, "refresh_peak_profiles"):
                    ws.refresh_peak_profiles()

        dlg.peak_profiles_changed.connect(_refresh_workspace_peak_profiles)

        def _refresh_ai_skills() -> None:
            if hasattr(self, "application_api") and self.application_api is not None:
                self.application_api.refresh_skill_registry()
            if self._chat_panel is not None:
                self._chat_panel.vm.refresh_skill_registry()

        dlg.skills_changed.connect(_refresh_ai_skills)

        def _refresh_stt() -> None:
            if self._chat_panel is not None:
                if hasattr(self._chat_panel, "on_stt_models_changed"):
                    self._chat_panel.on_stt_models_changed()
                self._chat_panel.reload_settings()

        dlg.stt_models_changed.connect(_refresh_stt)
        initial_theme = self.settings.get_theme()
        initial_language = self.settings.get_language()
        initial_xaxis = ""
        spec_ws = getattr(self, "v_spectra_workspace", None)
        spec_sv = getattr(spec_ws, "v_spectra_viewer", None) if spec_ws is not None else None
        if spec_sv is not None and hasattr(spec_sv, "get_options_state"):
            initial_xaxis = str(spec_sv.get_options_state().get("xaxis", "") or "")
        if not initial_xaxis:
            initial_xaxis = str(self.settings.load_view_options().get("xaxis", "") or "")
        pending_xaxis: list[Optional[str]] = [None]

        def _apply_viewer_xaxis(xaxis_value: str) -> None:
            if not xaxis_value:
                return
            for ws in (
                getattr(self, "v_spectra_workspace", None),
                getattr(self, "v_maps_workspace", None),
            ):
                sv = getattr(ws, "v_spectra_viewer", None) if ws is not None else None
                if sv is not None and hasattr(sv, "set_xaxis_label"):
                    sv.set_xaxis_label(xaxis_value, emit_sync=False)

        def _on_peak_profile_selected(profile_name: str) -> None:
            mapped = resolve_peak_profile_xaxis(profile_name)
            if mapped:
                pending_xaxis[0] = mapped
                _apply_viewer_xaxis(mapped)

        dlg.peak_profile_selected.connect(_on_peak_profile_selected)
        if dlg.exec():
            if pending_xaxis[0]:
                self.settings.save_view_options({"xaxis": pending_xaxis[0]})
            persisted_xaxis = str(self.settings.load_view_options().get("xaxis", "") or "")
            _apply_viewer_xaxis(persisted_xaxis)
            # Refresh viewers to reflect settings changes (e.g. coef_noise)
            if hasattr(self, 'v_spectra_workspace') and hasattr(self.v_spectra_workspace, 'v_spectra_viewer'):
                self.v_spectra_workspace.v_spectra_viewer._plot()
            if hasattr(self, 'v_maps_workspace') and hasattr(self.v_maps_workspace, 'v_spectra_viewer'):
                self.v_maps_workspace.v_spectra_viewer._plot()
            self._sync_mcp_runtime()
            _refresh_ai_skills()
            if self._chat_panel is not None:
                self._chat_panel.reload_settings()
        else:
            if pending_xaxis[0] is not None:
                _apply_viewer_xaxis(initial_xaxis)
            if self.settings.get_theme() != initial_theme:
                self.toggle_theme(initial_theme)
            if self.settings.get_language() != initial_language:
                self.set_language(initial_language)
        _refresh_workspace_peak_profiles()

    def _sync_mcp_runtime(self):
        """Apply the opt-in localhost MCP setting without restarting the app."""
        config = self.settings.load_mcp_settings()
        enabled = bool(config["mcp_enabled"])
        port = int(config["mcp_port"])

        if not enabled:
            if self._mcp_runtime is not None:
                self._mcp_runtime.stop()
                self._mcp_runtime = None
            self._mcp_error = ""
            return

        if (self._mcp_runtime is not None
                and self._mcp_runtime.port == port
                and self._mcp_runtime.running):
            return

        if self._mcp_runtime is not None:
            self._mcp_runtime.stop()
            self._mcp_runtime = None

        try:
            # Lazy: mcp + uvicorn stay off the normal startup import path.
            from spectroview.ai_features.mcp.runtime import LocalMCPRuntime
            runtime = LocalMCPRuntime(self.application_api, port=port)
            runtime.start()
            self._mcp_runtime = runtime
            self._mcp_error = ""
            self.statusBar().showMessage(
                tr("Local MCP server enabled: {endpoint}", endpoint=runtime.endpoint),
                8000,
            )
        except Exception as exc:
            self._mcp_error = str(exc)
            self.statusBar().showMessage(
                tr("Local MCP server failed: {error}", error=exc),
                15000,
            )

    def quick_calc(self):
        """Open quick calculation dialog."""
        if not hasattr(self, '_quick_calc_dlg'):
            self._quick_calc_dlg = MQuickCalc(self)
            self._quick_calc_dlg.setWindowFlags(self._quick_calc_dlg.windowFlags() | Qt.WindowStaysOnTopHint)
        self._quick_calc_dlg.show()
        self._quick_calc_dlg.raise_()
        self._quick_calc_dlg.activateWindow()

    def _ensure_chat_panel(self) -> bool:
        """Create and wire the standalone AI chat window if not already created."""
        if self._chat_panel is not None:
            return True
        try:
            if not LLM_AVAILABLE:
                raise ImportError(LLM_ERROR_MSG)
            from spectroview.ai_features.chat.v_chat_panel import VChatPanel
        except ImportError:
            return False

        self._chat_panel = VChatPanel(None, application_api=self.application_api)
        self._chat_panel.plot_requested.connect(self._on_chat_plot_requested)
        self._chat_panel.graph_citation_clicked.connect(
            self._on_chat_graph_citation_clicked
        )
        self._chat_panel.open_stt_settings_requested.connect(
            lambda: self._open_settings(section="stt")
        )

        # Keep chat window in sync with workspace dataframes
        def sync_chat_dfs_full(*args):
            """Called when dataframes are added/removed."""
            vm_graphs = self.v_graphs_workspace.vm
            self._chat_panel.set_dataframes(vm_graphs.dataframes, vm_graphs.selected_df_name or "")
            self._chat_panel.vm.set_graphs(vm_graphs.graphs)

        def sync_chat_active(*args):
            """Called when the user selects a different dataframe — preserve history."""
            vm_graphs = self.v_graphs_workspace.vm
            active = vm_graphs.selected_df_name or ""
            self._chat_panel.vm.update_active_df_name(active)

        def sync_chat_graphs(*args):
            """Called when graphs are added/removed/updated."""
            vm_graphs = self.v_graphs_workspace.vm
            self._chat_panel.vm.set_graphs(vm_graphs.graphs)

        self.v_graphs_workspace.vm.dataframes_changed.connect(sync_chat_dfs_full)
        self.v_graphs_workspace.vm.dataframe_columns_changed.connect(sync_chat_active)
        self.v_graphs_workspace.vm.graph_state_changed.connect(sync_chat_graphs)
        return True

    def _position_chat_window(self) -> None:
        """Size and place the standalone AI chat window next to the main window."""
        if self._chat_panel is None:
            return
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self._chat_window_positioned = True
            return
        avail = screen.availableGeometry()
        width = min(540, max(420, int(avail.width() * 0.35)))
        height = min(max(600, self.height()), max(420, avail.height() - 40))
        main_geo = self.frameGeometry()
        x = max(avail.left(), min(main_geo.right() + 8, max(avail.left(), avail.right() - width)))
        y = max(avail.top(), min(main_geo.top(), max(avail.top(), avail.bottom() - height)))
        self._chat_panel.resize(width, height)
        self._chat_panel.move(x, y)
        self._chat_window_positioned = True

    def _prewarm_ai_chat(self):
        """Asynchronously pre-create the AI Chat window when the app is idle
        so that when the user clicks the AI Chat toolbar button, it opens instantly."""
        try:
            self._ensure_chat_panel()
        except Exception:
            pass

    def open_ai_chat(self):
        """Open (or raise and focus) the standalone SPECTROview AI Agent window.

        The window is created lazily on first use (or pre-warmed during idle)
        as an independent top-level OS window.
        """
        if not self._ensure_chat_panel():
            QMessageBox.information(
                self,
                tr("SPECTROview AI Agent — Not Available"),
                tr(
                    "The AI Chat module could not be imported.\nError: {error}\n\n"
                    "Please install the optional dependencies:\n"
                    "    pip install ollama mcp\n\n"
                    "Then restart SPECTROview.",
                    error=LLM_ERROR_MSG,
                ),
            )
            return

        # Force a sync right now when opening/focusing
        vm_graphs = self.v_graphs_workspace.vm
        self._chat_panel.set_dataframes(vm_graphs.dataframes, vm_graphs.selected_df_name or "")
        self._chat_panel.vm.set_graphs(vm_graphs.graphs)

        if not getattr(self, "_chat_window_positioned", False):
            self._position_chat_window()

        was_visible = self._chat_panel.isVisible()
        if self._chat_panel.isMinimized():
            self._chat_panel.showNormal()
        elif not was_visible:
            self._chat_panel.show()
        if was_visible:
            self._chat_panel.reload_settings()
        self._chat_panel.raise_()
        self._chat_panel.activateWindow()
        if hasattr(self._chat_panel, "focus_input"):
            self._chat_panel.focus_input()

    def _on_chat_graph_citation_clicked(self, graph_id: int) -> None:
        """Switch to Graphs workspace and focus the cited graph MDI subwindow."""
        ws = getattr(self, "v_graphs_workspace", None)
        if ws is not None and int(graph_id) in getattr(ws, "graph_widgets", {}):
            self.tabWidget.setCurrentWidget(ws)
            if ws.activate_graph(int(graph_id)):
                if self.isMinimized():
                    self.showNormal()
                self.raise_()
                self.activateWindow()
                return
        msg = tr(
            "Graph #{graph_id} is no longer open in the Graphs workspace.",
            graph_id=graph_id,
        )
        if self._chat_panel is not None and hasattr(
            self._chat_panel, "show_transient_notice"
        ):
            self._chat_panel.show_transient_notice(msg)
        self.show_notification(msg, notification_type="warning")

    def _on_chat_plot_requested(self, plot_config: dict):
        """Apply the AI-suggested plot configuration or graph update to the Graphs workspace.

        Normalizes the AI's JSON output so it matches the MGraph model's
        expected types (e.g. y must be a list, limits must be float|None).
        """
        # ── Handle graph UPDATE (existing graph by ID) ───────────────
        if "_graph_update" in plot_config:
            self._apply_graph_update(plot_config["_graph_update"])
            return

        # ── Handle graph DELETE ──────────────────────────────────────
        if "_graph_delete" in plot_config:
            self._apply_graph_delete(plot_config["_graph_delete"])
            return
        import copy
        ws = self.v_graphs_workspace
        # Switch to Graphs tab
        self.tabWidget.setCurrentWidget(ws)

        df_name = plot_config.get("df_name")
        if not df_name:
            df_name = ws.vm.selected_df_name
        if not df_name:
            return

        # Deep copy so we don't mutate the original. Types/structures were
        # already normalised by VMChat before the config was emitted.
        cfg = copy.deepcopy(plot_config)
        cfg['df_name'] = df_name

        # Create the plot directly via the workspace API
        try:
            self.application_api.create_graph(cfg)
        except Exception as exc:
            ws.vm.notify.emit(tr("AI graph creation failed: {error}", error=exc))
            return

        # Update the sidebar combo boxes to reflect last plot config
        def _set_combo(cbb, value):
            if value:
                idx = cbb.findData(value)
                if idx < 0:
                    idx = cbb.findText(str(value))
                if idx >= 0:
                    cbb.setCurrentIndex(idx)

        if hasattr(ws, 'cbb_x'):
            _set_combo(ws.cbb_x, plot_config.get("x"))
        if hasattr(ws, 'cbb_y'):
            _set_combo(ws.cbb_y, plot_config.get("y"))
        if hasattr(ws, 'cbb_z'):
            _set_combo(ws.cbb_z, plot_config.get("z"))
        if hasattr(ws, 'cbb_plot_style'):
            _set_combo(ws.cbb_plot_style, plot_config.get("plot_style"))

    def _apply_graph_update(self, update_payload: dict):
        """Apply one validated AI/MCP patch through the Graph workspace API."""
        ws = self.v_graphs_workspace
        graph_id = update_payload.get("graph_id")
        properties = update_payload.get("properties", {})

        if graph_id is None or not isinstance(properties, dict):
            return

        try:
            self.application_api.update_graph(graph_id, properties)
        except Exception as exc:
            ws.vm.notify.emit(tr("AI graph update failed: {error}", error=exc))
            return

        # Switch to Graphs tab to show the result
        self.tabWidget.setCurrentWidget(ws)

    def _apply_graph_delete(self, delete_payload: dict):
        """Delete requested graphs based on the AI instructions."""
        delete_all = delete_payload.get("delete_all", False)
        target_ids = delete_payload.get("graph_ids", [])
        try:
            self.application_api.delete_graphs(delete_all, target_ids)
        except Exception as exc:
            self.v_graphs_workspace.vm.notify.emit(
                tr("AI graph deletion failed: {error}", error=exc)
            )

    def about(self):
        """Show About section within the Settings dialog."""
        self._open_settings(section="about")

    def manual(self):
        """Open online User Manual web documentation."""
        from spectroview import docs_url

        QDesktopServices.openUrl(QUrl(docs_url("user_manual/", get_language())))

    def open_github_repo(self):
        """Open the project's GitHub repository."""
        url = QUrl("https://github.com/CEA-MetroCarac/SPECTROview/")
        QDesktopServices.openUrl(url)

    def open_releases(self):
        """Open the project's releases page."""
        url = QUrl("https://github.com/CEA-MetroCarac/SPECTROview/releases")
        QDesktopServices.openUrl(url)

    # ── Welcome / Onboarding & What's New ─────────────────────────────────────
    @staticmethod
    def _should_suppress_auto_welcome() -> bool:
        """Avoid auto-launching modal welcome dialogs during CI/headless/smoke runs."""
        if "--smoke-test" in sys.argv or "--no-welcome" in sys.argv:
            return True
        if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
            return True
        return False

    def _maybe_show_startup_welcome(self, *, allow_offscreen: bool = False) -> None:
        """Evaluate and present first-run Onboarding or version-aware What's New once."""
        if getattr(self, "_welcome_dispatched", False):
            return
        if not allow_offscreen and self._should_suppress_auto_welcome():
            self._welcome_dispatched = True
            return

        self._welcome_dispatched = True
        decision = getattr(self, "_startup_welcome_decision", None)
        if decision is None:
            decision = resolve_startup_welcome(
                self.settings,
                VERSION,
                has_existing_footprint=getattr(self, "_has_existing_user_settings", False),
            )
            self._startup_welcome_decision = decision

        if decision.mode == WelcomeMode.NONE:
            apply_silent_startup_bookkeeping(self.settings, VERSION, decision)
            return

        self.show_welcome_dialog(
            mode=decision.mode,
            release=decision.release,
            is_startup=True,
            is_legacy_upgrade=decision.is_legacy_upgrade,
            start_step=decision.resume_step,
            follow_up_mode=decision.follow_up_mode,
        )

    def open_onboarding(self) -> None:
        """Reopen the 5-step Setup Guide manually from the toolbar or Settings."""
        self.show_welcome_dialog(mode=WelcomeMode.ONBOARDING, is_startup=False, start_step=0)

    def open_whats_new(self) -> None:
        """Reopen the version-aware What's New dialog manually."""
        self.show_welcome_dialog(mode=WelcomeMode.WHATS_NEW, is_startup=False)

    def show_welcome_dialog(
        self,
        *,
        mode: WelcomeMode = WelcomeMode.ONBOARDING,
        release=None,
        is_startup: bool = False,
        is_legacy_upgrade: bool = False,
        start_step: int = 0,
        follow_up_mode: WelcomeMode = WelcomeMode.NONE,
    ) -> int:
        """Host the shared Welcome / Onboarding / What's New dialog and sync live state."""
        vm = VMWelcome(settings=self.settings, parent=self)
        dlg = VWelcomeDialog(
            vm,
            mode=mode,
            current_version=VERSION,
            release=release,
            is_startup=is_startup,
            is_legacy_upgrade=is_legacy_upgrade,
            start_step=start_step,
            follow_up_mode=follow_up_mode,
            parent=self,
        )
        self._pending_welcome_action = None
        dlg.theme_selected.connect(self.toggle_theme)
        dlg.language_selected.connect(self.set_language)
        dlg.settings_applied.connect(self._apply_welcome_settings_refresh)
        dlg.action_requested.connect(self._capture_welcome_action)
        try:
            result = dlg.exec()
        finally:
            pending_action = self._pending_welcome_action
            self._pending_welcome_action = None
            dlg.deleteLater()
            vm.deleteLater()

        if pending_action:
            self._dispatch_welcome_action(pending_action)
        return result

    def _capture_welcome_action(self, action: dict) -> None:
        self._pending_welcome_action = dict(action or {})

    def _apply_welcome_settings_refresh(self) -> None:
        """Synchronize live workspaces after onboarding choices are persisted."""
        persisted_view_options = self.settings.load_view_options()
        for ws in (
            getattr(self, "v_spectra_workspace", None),
            getattr(self, "v_maps_workspace", None),
        ):
            if ws is None:
                continue
            sv = getattr(ws, "v_spectra_viewer", None)
            if sv is not None and hasattr(sv, "set_options_state"):
                sv.set_options_state(persisted_view_options)
            if hasattr(ws, "refresh_peak_profiles"):
                ws.refresh_peak_profiles()
        self._sync_mcp_runtime()
        if hasattr(self, "application_api") and self.application_api is not None:
            self.application_api.refresh_skill_registry()
        if self._chat_panel is not None:
            self._chat_panel.vm.refresh_skill_registry()
            self._chat_panel.reload_settings()

    def _dispatch_welcome_action(self, action: dict) -> None:
        """Route deep-link buttons from What's New or Onboarding Quick Actions."""
        action_type = str(action.get("type", "") or "").strip().lower()
        target = str(action.get("target", "") or "").strip()
        if action_type == "workspace":
            if target == "spectra":
                self.tabWidget.setCurrentWidget(self.v_spectra_workspace)
            elif target == "maps":
                self.tabWidget.setCurrentWidget(self.v_maps_workspace)
            elif target == "graphs":
                self.tabWidget.setCurrentWidget(self.v_graphs_workspace)
        elif action_type == "settings":
            self._open_settings(section=target or "general")
        elif action_type == "ai_chat":
            self.open_ai_chat()
        elif action_type == "open_files":
            self.open_files()
        elif action_type == "docs":
            from spectroview import docs_url

            QDesktopServices.openUrl(QUrl(docs_url(target, get_language())))
        elif action_type == "url" and target.startswith(("https://", "http://")):
            QDesktopServices.openUrl(QUrl(target))

    def set_language(self, language: str):
        """Apply and persist the active GUI language across all live components."""
        norm = self.i18n_mgr.set_language(language, persist=True)
        self._propagate_language(norm)

    def _propagate_language(self, _language: str):
        """Refresh active matplotlib viewers and canvases whose rendered text depends on language."""
        for ws in (
            getattr(self, "v_spectra_workspace", None),
            getattr(self, "v_maps_workspace", None),
        ):
            if ws is None:
                continue
            sv = getattr(ws, "v_spectra_viewer", None)
            if sv is not None and hasattr(sv, "_plot"):
                try:
                    sv._plot()
                except Exception:
                    pass
            mv = getattr(ws, "v_map_viewer", None)
            if mv is not None and hasattr(mv, "_do_plot_heatmap") and getattr(mv, "map_df", None) is not None:
                try:
                    mv._do_plot_heatmap()
                except Exception:
                    pass
            for dlg in getattr(ws, "viewer_dialogs", []) or []:
                dmv = getattr(dlg, "map_viewer", None)
                if dmv is not None and hasattr(dmv, "_do_plot_heatmap") and getattr(dmv, "map_df", None) is not None:
                    try:
                        dmv._do_plot_heatmap()
                    except Exception:
                        pass

    def toggle_theme(self, theme=None):
        if theme is None:
            theme = "light" if self.theme_mgr.is_dark else "gray"

        # Apply palette + QSS + Fusion refresh via the manager
        self.theme_mgr.apply(theme)
        self._propagate_theme(theme)

    def _propagate_theme(self, theme):
        # Keep menubar checkmark and icons in sync
        if hasattr(self, 'menu_bar'):
            self.menu_bar.set_current_theme(theme)
            if hasattr(self.menu_bar, 'apply_theme'):
                self.menu_bar.apply_theme(theme)

        # Propagate to workspaces (icons, stylesheets)
        for ws in (getattr(self, 'v_spectra_workspace', None),
                   getattr(self, 'v_maps_workspace', None)):
            if ws is None:
                continue
            if hasattr(ws, 'v_spectra_viewer') and hasattr(ws.v_spectra_viewer, 'apply_global_theme'):
                ws.v_spectra_viewer.apply_global_theme(theme)
            if hasattr(ws, 'apply_theme'):
                ws.apply_theme(theme)

        if hasattr(self, 'v_graphs_workspace'):
            self.v_graphs_workspace.apply_theme(theme)

        # Keep update banner in sync with the current theme
        if self._update_banner is not None:
            self._update_banner.apply_theme(theme)

        # Propagate to AI chat panel if already instantiated
        chat_panel = getattr(self, '_chat_panel', None)
        if chat_panel is not None and hasattr(chat_panel, 'apply_theme'):
            chat_panel.apply_theme(theme)

    def dragEnterEvent(self, event):
        """Accept dragging files into the application."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Handle dropped files."""
        if event.mimeData().hasUrls():
            paths = [url.toLocalFile() for url in event.mimeData().urls()]
            self._load_files_by_paths(paths)
            event.acceptProposedAction()

    # ── Update checker ────────────────────────────────────────────────────────
    def _get_update_manager(self) -> UpdateManager:
        """Return (and lazily create) the centralized multi-platform UpdateManager."""
        if self._update_manager is None:
            from spectroview import VERSION
            self._update_manager = UpdateManager(
                current_version=VERSION,
                settings=self.settings,
            )
        return self._update_manager

    @staticmethod
    def _is_worker_running(worker: Optional[QThread]) -> bool:
        """Safely determine if a QThread worker is still alive and actively running."""
        if worker is None:
            return False
        try:
            from shiboken6 import isValid

            if not isValid(worker):
                return False
            return bool(worker.isRunning())
        except (RuntimeError, ReferenceError):
            return False

    def _start_update_check(self):
        """Launch a background thread to query GitHub for the latest release."""
        if getattr(self, "_has_checked_for_updates", False):
            return
        if not self.settings.get_check_for_updates():
            return
        if self._is_worker_running(self._startup_check_worker):
            return
        self._startup_check_worker = None

        self._has_checked_for_updates = True
        worker = UnifiedUpdateCheckWorker(self._get_update_manager(), force=False, parent=self)
        worker.check_succeeded.connect(self._on_startup_check_succeeded)
        worker.check_finished.connect(worker.deleteLater)
        worker.destroyed.connect(lambda *_: setattr(self, "_startup_check_worker", None))
        self._startup_check_worker = worker
        worker.start()

    def _on_startup_check_succeeded(self, result: UpdateCheckResult) -> None:
        """Show the update banner on startup only if newer and not skipped."""
        if not result.update_available or result.release is None:
            return
        if self.settings.get_skipped_version() == result.release.tag:
            return
        if self._update_banner is not None:
            return
        self._show_update_banner_from_result(result)

    def _show_update_banner_from_result(self, result: UpdateCheckResult) -> None:
        """Create and insert the single update banner above the workspace tabs."""
        release = result.release
        if release is None:
            return
        self._pending_release = release
        asset = result.selected_asset
        asset_url = asset.url if asset is not None else ""
        asset_sha256 = asset.sha256 if asset is not None else ""

        # Allow action whenever there is a downloadable platform asset
        on_update_cb = self._download_and_install_update if asset_url else None
        self._show_update_banner(
            release.tag,
            release.html_url,
            asset_url,
            asset_sha256,
            on_update=on_update_cb,
            action_label=result.action_label,
            action_tooltip=result.action_tooltip or result.message,
            current_version=result.current_version,
        )

    def _show_update_banner(
        self,
        tag: str,
        html_url: str,
        wheel_url: str,
        wheel_sha256: str,
        *,
        on_update=None,
        action_label: str = "Update",
        action_tooltip: str = "",
        current_version: str = "",
    ) -> None:
        """Create and insert the single update banner above the workspace tabs."""
        banner = VUpdateBanner(
            tag=tag,
            html_url=html_url,
            on_skip=self.settings.set_skipped_version,
            on_dismiss=self._hide_banner,
            on_update=on_update if on_update is not None else self._download_and_install_update,
            wheel_url=wheel_url,
            wheel_sha256=wheel_sha256,
            parent=self.centralWidget(),
            action_label=action_label,
            action_tooltip=action_tooltip,
            current_version=current_version,
        )
        banner.apply_theme(self.settings.get_theme())
        self.centralWidget().layout().insertWidget(0, banner)
        self._update_banner = banner

    def _hide_banner(self):
        """Remove and dispose of the current update banner."""
        banner = self._update_banner
        self._update_banner = None
        if banner is not None:
            self.centralWidget().layout().removeWidget(banner)
            banner.deleteLater()

    def _set_menubar_update_checking(self, checking: bool) -> None:
        menu_bar = getattr(self, "menu_bar", None)
        if menu_bar is not None and hasattr(menu_bar, "set_update_checking"):
            menu_bar.set_update_checking(checking)

    def _manual_update_check(self):
        """User clicked 'Check for updates' — forces an uncached check with clear feedback."""
        if self._is_worker_running(self._manual_check_worker):
            return
        self._manual_check_worker = None
        self._manual_check_found_update = False
        self._manual_check_error = ""
        worker = UnifiedUpdateCheckWorker(self._get_update_manager(), force=True, parent=self)
        worker.check_succeeded.connect(self._on_manual_check_succeeded)
        worker.check_failed.connect(self._on_manual_check_failed)
        worker.check_finished.connect(self._on_manual_check_done)
        worker.check_finished.connect(worker.deleteLater)
        worker.destroyed.connect(lambda *_: setattr(self, "_manual_check_worker", None))
        self._manual_check_worker = worker
        self._set_menubar_update_checking(True)
        worker.start()

    def _on_manual_check_succeeded(self, result: UpdateCheckResult) -> None:
        if result.update_available and result.release is not None:
            self._manual_check_found_update = True
            if self._update_banner is None:
                self._show_update_banner_from_result(result)

    def _on_manual_check_failed(self, error: str) -> None:
        self._manual_check_error = error

    def _download_and_install_update(
        self, _tag: str, _asset_url: str, _asset_sha256: str
    ) -> None:
        """Download and verify the active platform update package."""
        if self._is_worker_running(self._update_download_worker):
            return
        self._update_download_worker = None
        if self._pending_release is None:
            QMessageBox.warning(
                self,
                tr("Update unavailable"),
                tr("Release metadata is no longer available. Please run Check for updates again."),
            )
            return

        if self._update_banner is not None:
            self._update_banner.set_download_progress(-1)
        worker = UnifiedUpdateDownloadWorker(
            self._get_update_manager(),
            self._pending_release,
            parent=self,
        )
        worker.progress_changed.connect(self._on_update_download_progress)
        worker.download_finished.connect(self._on_update_download_finished)
        worker.download_failed.connect(self._on_update_download_failed)
        worker.destroyed.connect(lambda *_: setattr(self, "_update_download_worker", None))
        self._update_download_worker = worker
        worker.start()

    def _on_update_download_progress(self, percent: int) -> None:
        if self._update_banner is not None:
            self._update_banner.set_download_progress(percent)

    def _on_update_download_finished(self, artifact_path: str) -> None:
        """Apply automatic install + restart, or guide user through downloaded installer."""
        self._release_update_download_worker()
        mgr = self._get_update_manager()
        try:
            install_result = mgr.install_update(Path(artifact_path), release=self._pending_release)
        except Exception as error:
            self._show_update_download_error(str(error))
            return

        if install_result.restart_required:
            try:
                self.settings.settings.sync()
            except Exception:
                pass
            mgr.restart_application()
            self.close()
            return

        if self._update_banner is not None:
            self._update_banner.hide()
            self._hide_banner()

        if install_result.requires_manual_action:
            self._show_guided_update_dialog(install_result)
        elif install_result.message:
            QMessageBox.information(self, tr("SPECTROview Update"), install_result.message)

    def _show_guided_update_dialog(self, install_result) -> None:
        """Present platform-specific instructions and convenience actions for guided updates."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle(tr("SPECTROview Update Ready"))
        box.setText(install_result.instructions or install_result.message)

        artifact = Path(install_result.artifact_path) if install_result.artifact_path else None
        open_file_btn = None
        open_folder_btn = None
        extract_btn = None
        copy_cmd_btn = None

        if artifact is not None and artifact.exists():
            if artifact.suffix.lower() in (".exe", ".dmg"):
                open_file_btn = box.addButton(tr("Open Installer"), QMessageBox.AcceptRole)
            open_folder_btn = box.addButton(tr("Open Folder"), QMessageBox.ActionRole)
        if getattr(install_result, "can_extract_zip", False) and artifact is not None:
            extract_btn = box.addButton(tr("Extract to Folder..."), QMessageBox.ActionRole)
        if getattr(install_result, "command", ""):
            copy_cmd_btn = box.addButton(tr("Copy Command"), QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()

        clicked = box.clickedButton()
        if clicked is None:
            return
        if clicked is open_file_btn and artifact is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(artifact)))
        elif clicked is open_folder_btn and artifact is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(artifact.parent)))
        elif clicked is extract_btn and artifact is not None:
            dest = QFileDialog.getExistingDirectory(
                self,
                tr("Choose Folder to Extract Portable SPECTROview"),
                str(artifact.parent),
            )
            if dest:
                try:
                    extracted_root = WindowsPortableUpdater.extract_portable_archive(
                        artifact, Path(dest) / artifact.stem
                    )
                    QMessageBox.information(
                        self,
                        tr("Extraction Complete"),
                        tr(
                            "SPECTROview was extracted to:\n{path}\n\n"
                            "You can close this instance and launch the new SPECTROview.exe directly.",
                            path=extracted_root,
                        ),
                    )
                    QDesktopServices.openUrl(QUrl.fromLocalFile(str(extracted_root)))
                except Exception as exc:
                    QMessageBox.warning(self, tr("Extraction Failed"), str(exc))
        elif clicked is copy_cmd_btn and install_result.command:
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(install_result.command)
                self.show_notification(tr("Update command copied to clipboard."), notification_type="info")

    def _on_update_download_failed(self, error: str) -> None:
        self._release_update_download_worker()
        self._show_update_download_error(error)

    def _release_update_download_worker(self) -> None:
        worker = self._update_download_worker
        self._update_download_worker = None
        if worker is not None:
            try:
                from shiboken6 import isValid

                if isValid(worker):
                    worker.deleteLater()
            except (RuntimeError, ReferenceError):
                pass

    def _show_update_download_error(self, error: str) -> None:
        if self._update_banner is not None:
            self._update_banner.set_update_error()
        QMessageBox.warning(
            self,
            tr("Update download failed"),
            tr(
                "SPECTROview could not download the update. Please try again or install it manually.\n\n{error}",
                error=error,
            ),
        )

    def _on_manual_check_done(self):
        """Show result after a user-initiated check finishes."""
        self._manual_check_worker = None
        self._set_menubar_update_checking(False)
        from spectroview import VERSION
        if self._manual_check_error:
            QMessageBox.warning(
                self,
                tr("Update Check Failed"),
                tr(
                    "SPECTROview could not check for updates:\n\n{error}",
                    error=self._manual_check_error,
                ),
            )
        elif not self._manual_check_found_update:
            QMessageBox.information(
                self,
                tr("No Update Available"),
                tr(
                    "You are already using the latest version of SPECTROview (v{version}).",
                    version=VERSION,
                ),
            )

    def showEvent(self, event):
        """Start the update check and the import prewarm once the window is up."""
        super().showEvent(event)
        apply_windows_taskbar_icon(int(self.winId()))
        # Use a short single-shot timer so the UI paints before the thread starts
        from PySide6.QtCore import QTimer
        QTimer.singleShot(250, self, self._maybe_show_startup_welcome)
        QTimer.singleShot(2000, self, self._start_update_check)
        QTimer.singleShot(0, self, self._prewarm_heavy_imports)

    _prewarmed = False

    def _prewarm_heavy_imports(self):
        """Load scipy into ``sys.modules`` on a background thread.

        scipy is deliberately off the startup import path — it would add ~1.3 s
        before the first window paint. But the first histogram / wafer render
        must not pay for it either (that made opening a saved .graphs workspace
        noticeably slower), so it is warmed here while the user reads the UI.
        Importing is thread-safe; the worst case is that a render arriving mid
        prewarm simply waits for the same import it would have done itself.
        """
        if Main._prewarmed:
            return
        Main._prewarmed = True

        def _warm():
            for name in ("scipy.stats", "scipy.interpolate", "scipy.linalg"):
                try:
                    importlib.import_module(name)
                except Exception:           # noqa: BLE001 - prewarm is best-effort
                    pass
            try:
                from spectroview.settings.ui.tab_about import get_runtime_package_versions
                get_runtime_package_versions()
            except Exception:
                pass

        threading.Thread(target=_warm, name="prewarm-scipy", daemon=True).start()

    def closeEvent(self, event):
        """Clean up on application exit to prevent Matplotlib C++ threading crashes."""
        try:
            import matplotlib.pyplot as plt
            plt.close('all')
            if hasattr(self, 'v_spectra_workspace') and hasattr(self.v_spectra_workspace.vm, '_cancel_fit_thread'):
                self.v_spectra_workspace.vm._cancel_fit_thread()
            if hasattr(self, 'v_maps_workspace') and hasattr(self.v_maps_workspace.vm, '_cancel_fit_thread'):
                self.v_maps_workspace.vm._cancel_fit_thread()
            if hasattr(self, 'v_spectra_workspace') and hasattr(self.v_spectra_workspace, 'vm_live_maps'):
                self.v_spectra_workspace.vm_live_maps.shutdown()
            if hasattr(self, 'v_maps_workspace') and hasattr(self.v_maps_workspace, 'vm_live_maps'):
                self.v_maps_workspace.vm_live_maps.shutdown()
        except Exception:
            pass

        # Persist view options on application close
        try:
            if hasattr(self, 'v_spectra_workspace') and hasattr(self.v_spectra_workspace, 'v_spectra_viewer'):
                self.settings.save_view_options(self.v_spectra_workspace.v_spectra_viewer.get_options_state())
            elif hasattr(self, 'v_maps_workspace') and hasattr(self.v_maps_workspace, 'v_spectra_viewer'):
                self.settings.save_view_options(self.v_maps_workspace.v_spectra_viewer.get_options_state())
            self._flush_live_maps_view_options()
        except Exception:
            pass

        # Reject new local requests, then stop the HTTP endpoint before Qt's
        # objects disappear.
        if hasattr(self, "application_api"):
            self.application_api.close()
        if self._mcp_runtime is not None:
            try:
                self._mcp_runtime.stop()
            except Exception:
                pass
            self._mcp_runtime = None

        # Close the standalone AI chat window and stop its MCP sessions/loop thread —
        # a stdio server would otherwise leave an orphaned child process.
        if self._chat_panel is not None:
            try:
                self._chat_panel.close()
            except Exception:
                pass
            try:
                self._chat_panel.vm.shutdown()
            except Exception:
                pass
            try:
                self._chat_panel.deleteLater()
            except Exception:
                pass
        event.accept()

def _run_velopack_bootstrap() -> None:
    """Execute Velopack install/update hooks before QApplication when frozen under Velopack."""
    try:
        from spectroview.model.system.m_installation import InstallationManager
        if not InstallationManager.should_run_velopack_hook():
            return
        import velopack
        velopack.App().run()
    except Exception:
        pass


def launcher():
    _run_velopack_bootstrap()

    if "--version" in sys.argv:
        from spectroview import VERSION
        print(f"SPECTROview {VERSION}")
        sys.exit(0)

    app = QApplication(sys.argv)
    _configure_matplotlib_qt_backend()
    app.setApplicationName("SPECTROview")
    app.setWindowIcon(get_app_icon())
    app.setStyle("Fusion")
    setup_application_font(app)

    window = Main()
    if "--smoke-test" in sys.argv:
        # Offscreen / CI smoke test: verify full UI and workspace hierarchy load cleanly, then exit 0
        QTimer.singleShot(500, app.quit)
        code = app.exec()
        sys.exit(code)

    window.show()
    code = app.exec()
    os._exit(code)

if __name__ == "__main__":
    launcher()
