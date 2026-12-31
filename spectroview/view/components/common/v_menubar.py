# view/toolbar.py
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel, QMenu, QSizePolicy, QToolBar

from spectroview import VERSION
from spectroview.i18n import bind_text, bind_tooltip, tr
from spectroview.view.components.common.v_notification import VNotificationArea
from spectroview.view.theme import Icons, current_tokens, is_dark_theme_key, normalize_theme_key

# Available themes: internal key → display label
THEME_OPTIONS = [
    ("dark", "Modern Dark"),
    ("gray", "Modern Gray"),
    ("light", "Modern Light"),
    ("---", ""),  # separator
    ("classic_dark", "Classic Dark"),
    ("classic_light", "Classic Light"),
]

_UPDATE_CHECK_ANIM_FRAMES = (0, 1, 2, 3, 2, 1)
_UPDATE_CHECK_ANIM_INTERVAL_MS = 130


class VMenuBar(QToolBar):
    # ───── View → ViewModel signals ─────
    open_requested = Signal()
    save_requested = Signal()
    clear_requested = Signal()
    calc_requested = Signal()
    ai_chat_requested = Signal()       # opens the SPECTROview AI Agent panel
    settings_requested = Signal()
    github_requested = Signal()
    theme_selected = Signal(str)       # emits theme key, e.g. "dark" / "light" / "modern_warm" / "classic_dark" / "classic_light"
    manual_requested = Signal()
    about_requested = Signal()
    version_requested = Signal()
    whats_new_requested = Signal()
    onboarding_requested = Signal()
    check_update_requested = Signal()

    def __init__(self):
        super().__init__()
        self._current_theme = "gray"
        self._default_icons = {}
        self._update_checking = False
        self._update_check_frame_idx = 0
        self._update_check_timer = QTimer(self)
        self._update_check_timer.setInterval(_UPDATE_CHECK_ANIM_INTERVAL_MS)
        self._update_check_timer.timeout.connect(self._advance_update_check_frame)
        self.init_ui()

    def init_ui(self):
        self.setMovable(False)
        self.setFloatable(False)
        self.setIconSize(QSize(22, 22))

        self.actionOpen = self.addAction(Icons.open(size=22), "")
        bind_text(self.actionOpen, "Open")
        self.actionOpen.triggered.connect(self.open_requested.emit)

        self.actionSave = self.addAction(Icons.save(size=22), "")
        bind_text(self.actionSave, "Save")
        self.actionSave.triggered.connect(self.save_requested.emit)

        self.actionClearWS = self.addAction(Icons.clear(size=22), "")
        bind_text(self.actionClearWS, "Clear current workspace")
        self.actionClearWS.triggered.connect(self.clear_requested.emit)

        self.addSeparator()
        self.actionCalc = self.addAction(Icons.calc(size=22), "")
        bind_text(self.actionCalc, "Quick Calculators")
        self.actionCalc.setShortcut("Ctrl+Shift+C")
        self.actionCalc.triggered.connect(self.calc_requested.emit)

        self.addSeparator()
        self.actionSettings = self.addAction(Icons.settings(size=22), "")
        bind_text(self.actionSettings, "Settings")
        self.actionSettings.setShortcut("Ctrl+Shift+S")
        self.actionSettings.triggered.connect(self.settings_requested.emit)

        # ----- Floating Notification Area (expanding blank space) -----
        self.notification_area = VNotificationArea(self)
        self.notification_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.addWidget(self.notification_area)

        # ----- SPECTROview AI Agent -----
        self.actionAIChat = self.addAction(Icons.sparkles(size=22), "")
        bind_text(self.actionAIChat, "SPECTROview AI Agent")
        self.actionAIChat.setShortcut("Ctrl+Shift+A")
        bind_tooltip(
            self.actionAIChat,
            "Toggle SPECTROview AI Agent (Ctrl+Shift+A)\n"
            "Query your fit results using natural language and get instant answers.\n",
        )
        self.actionAIChat.triggered.connect(self.ai_chat_requested.emit)

        # ----- Check for updates -----
        self.actionCheckUpdate = self.addAction(Icons.check_update(size=22), "")
        bind_text(self.actionCheckUpdate, "Check for updates")
        bind_tooltip(self.actionCheckUpdate, "Check for updates")
        self.actionCheckUpdate.triggered.connect(self._on_check_update_triggered)

        # ----- Theme dropdown button -----
        self.actionTheme = self.addAction(Icons.theme(self._current_theme, size=22), "")
        bind_text(self.actionTheme, "Select Theme")
        bind_tooltip(
            self.actionTheme,
            "Select Theme (Modern Dark / Modern Gray / Modern Light / Classic)",
        )
        self.actionTheme.triggered.connect(self._show_theme_menu)

        self.actionManual = self.addAction(Icons.manual(size=22), "")
        bind_text(self.actionManual, "Open User Manual")
        self.actionManual.setShortcut("Ctrl+Shift+M")
        bind_tooltip(self.actionManual, "Open Online User Manual (Ctrl+Shift+M)")
        self.actionManual.triggered.connect(self.manual_requested.emit)

        self.actionGithub = self.addAction(Icons.github(size=22), "")
        bind_text(self.actionGithub, "Open Github repository")
        self.actionGithub.triggered.connect(self.github_requested.emit)

        self.actionAbout = self.addAction(Icons.about(size=22), "")
        bind_text(self.actionAbout, "About SPECTROview")
        self.actionAbout.triggered.connect(self.about_requested.emit)
        self.addSeparator()

        self.version_label = QLabel(f" v{VERSION} ")
        bind_tooltip(self.version_label, "Click for What's New, Setup Guide, or Releases")
        self.version_label.setStyleSheet(
            f"color: {current_tokens().text_muted}; font-size: 11px; padding-right: 5px;"
        )
        self.version_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.version_label.mousePressEvent = self._on_version_label_clicked
        self.addWidget(self.version_label)

        # Store baseline icons for dynamic theme switching
        self._default_icons = {
            self.actionOpen: Icons.open(size=22),
            self.actionSave: Icons.save(size=22),
            self.actionClearWS: Icons.clear(size=22),
            self.actionCalc: Icons.calc(size=22),
            self.actionAIChat: Icons.sparkles(size=22),
            self.actionSettings: Icons.settings(size=22),
            self.actionCheckUpdate: Icons.check_update(size=22),
            self.actionTheme: Icons.theme(self._current_theme, size=22),
            self.actionManual: Icons.manual(size=22),
            self.actionGithub: Icons.github(size=22),
            self.actionAbout: Icons.about(size=22),
        }
        self._update_theme_icon()

    # ── Update checking indicator ────────────────────────────
    @property
    def is_update_checking(self) -> bool:
        return self._update_checking

    def _on_check_update_triggered(self) -> None:
        if self._update_checking:
            return
        self.check_update_requested.emit()

    def _apply_update_check_icon(self) -> None:
        frame_num = _UPDATE_CHECK_ANIM_FRAMES[self._update_check_frame_idx]
        icon = Icons.check_update_busy(
            frame=frame_num,
            color=current_tokens().accent,
            size=22,
        )
        self.actionCheckUpdate.setIcon(icon)

    def _advance_update_check_frame(self) -> None:
        try:
            if not self._update_checking:
                self._update_check_timer.stop()
                return
            self._update_check_frame_idx = (
                self._update_check_frame_idx + 1
            ) % len(_UPDATE_CHECK_ANIM_FRAMES)
            self._apply_update_check_icon()
        except (RuntimeError, AttributeError):
            return

    def set_update_checking(self, checking: bool) -> None:
        """Toggle the active animated checking state on the Check for updates button."""
        checking = bool(checking)
        if checking:
            self._update_checking = True
            self._update_check_frame_idx = 0
            bind_text(self.actionCheckUpdate, "Checking for updates...")
            bind_tooltip(self.actionCheckUpdate, "Checking for updates...")
            self._apply_update_check_icon()
            if not self._update_check_timer.isActive():
                self._update_check_timer.start()
        else:
            self._update_checking = False
            self._update_check_timer.stop()
            bind_text(self.actionCheckUpdate, "Check for updates")
            bind_tooltip(self.actionCheckUpdate, "Check for updates")
            self.actionCheckUpdate.setIcon(self._default_icons[self.actionCheckUpdate])

    # ── Theme dropdown ────────────────────────────────────────
    def _update_theme_icon(self) -> None:
        """Update theme action icon based on active theme (moon for dark, sun for light)."""
        is_dark = is_dark_theme_key(self._current_theme)
        icon = Icons.moon(size=22) if is_dark else Icons.sun(size=22)
        self.actionTheme.setIcon(icon)
        self._default_icons[self.actionTheme] = icon

    def set_current_theme(self, theme_key: str):
        """Update internal state so the checkmark appears on the right item."""
        theme_key = normalize_theme_key(theme_key)
        self._current_theme = theme_key
        self._update_theme_icon()
        if hasattr(self, "notification_area") and self.notification_area is not None:
            self.notification_area.set_theme(theme_key)

    def apply_theme(self, theme_key: str) -> None:
        """Update top menubar icons across theme switches."""
        self.set_current_theme(theme_key)
        for action, icon in self._default_icons.items():
            if action is self.actionTheme:
                continue
            if action is self.actionCheckUpdate and self._update_checking:
                continue
            action.setIcon(icon)
        if self._update_checking:
            self._apply_update_check_icon()
        if hasattr(self, "version_label") and self.version_label is not None:
            self.version_label.setStyleSheet(
                f"color: {current_tokens().text_muted}; font-size: 11px; padding-right: 5px;"
            )

    def _show_theme_menu(self, checked=False):
        """Build and display a popup menu below the theme toolbar button."""
        menu = QMenu(self)
        for key, label in THEME_OPTIONS:
            if key == "---":
                menu.addSeparator()
                continue
            action = menu.addAction(tr(label))
            action.setCheckable(True)
            action.setChecked(key == self._current_theme)
            # Capture `key` in the lambda default argument
            action.triggered.connect(lambda checked=False, k=key: self._on_theme_chosen(k))

        # Position the menu just below the toolbar button
        btn = self.widgetForAction(self.actionTheme)
        if btn:
            pos = btn.mapToGlobal(btn.rect().bottomLeft())
        else:
            pos = self.mapToGlobal(self.rect().bottomLeft())
        menu.exec(pos)

    def _build_version_menu(self) -> QMenu:
        """Create the popup menu attached to the toolbar version badge."""
        menu = QMenu(self)
        act_whats_new = menu.addAction(tr("What's New in v{version}", version=VERSION))
        act_whats_new.setIcon(Icons.sparkles(size=15))
        act_whats_new.triggered.connect(self.whats_new_requested.emit)

        act_setup = menu.addAction(tr("Setup Guide…"))
        act_setup.setIcon(Icons.settings(size=15))
        act_setup.triggered.connect(self.onboarding_requested.emit)

        menu.addSeparator()

        act_releases = menu.addAction(tr("View Releases on GitHub"))
        act_releases.setIcon(Icons.github(size=15))
        act_releases.triggered.connect(self.version_requested.emit)
        return menu

    def _on_version_label_clicked(self, event) -> None:
        if event is not None and hasattr(event, "button") and event.button() != Qt.MouseButton.LeftButton:
            return
        menu = self._build_version_menu()
        pos = self.version_label.mapToGlobal(self.version_label.rect().bottomLeft())
        menu.exec(pos)

    def _on_theme_chosen(self, theme_key: str):
        self.set_current_theme(theme_key)
        self.theme_selected.emit(theme_key)
