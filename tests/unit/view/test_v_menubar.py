from PySide6.QtCore import QSize
from spectroview.view.theme import GRAY_TOKENS, Icons, ThemeManager
from spectroview.model.m_settings import MSettings
from spectroview.view.components.common.v_menubar import VMenuBar, THEME_OPTIONS


def test_v_menubar_actions_and_icons(qtbot):
    """Verify that VMenuBar initializes with all actions, shortcuts, and valid icons."""
    menubar = VMenuBar()
    qtbot.addWidget(menubar)

    # Verify AI Chat action
    ai_action = menubar.actionAIChat
    assert ai_action is not None
    assert ai_action.text() == "SPECTROview AI Agent"
    assert ai_action.shortcut().toString() == "Ctrl+Shift+A"
    assert not ai_action.icon().isNull()

    # Pixmap rendering check
    pixmap = ai_action.icon().pixmap(QSize(30, 30))
    assert not pixmap.isNull()
    assert pixmap.width() == 30
    assert pixmap.height() == 30

    # Ensure vector icon exists and renders
    assert not Icons.get("llm_ai").isNull()

    # Clear current workspace uses dedicated 'clear' icon (distinct from 'trash')
    assert menubar.actionClearWS is not None
    assert menubar.actionClearWS.text() == "Clear current workspace"
    assert not menubar.actionClearWS.icon().isNull()
    assert menubar.actionClearWS.icon().name() == "clear"

    # Ensure theme options contains the 5 canonical themes
    theme_keys = {key for key, _ in THEME_OPTIONS if key != "---"}
    assert theme_keys == {"dark", "gray", "light", "classic_dark", "classic_light"}
    assert len(theme_keys) == 5


def test_v_menubar_theme_icon_switching(qtbot):
    """Verify that theme button shows moon for dark themes and sun for light themes."""
    menubar = VMenuBar()
    qtbot.addWidget(menubar)

    # Initial default is gray -> moon icon
    assert menubar._current_theme == "gray"
    assert menubar.actionTheme.icon().name() == "moon"

    # Switching to light -> sun icon
    menubar.set_current_theme("light")
    assert menubar.actionTheme.icon().name() == "sun"

    # Switching to classic_light -> sun icon
    menubar.set_current_theme("classic_light")
    assert menubar.actionTheme.icon().name() == "sun"

    # Switching to dark -> moon icon
    menubar.set_current_theme("dark")
    assert menubar.actionTheme.icon().name() == "moon"

    # Switching to classic_dark -> moon icon
    menubar.set_current_theme("classic_dark")
    assert menubar.actionTheme.icon().name() == "moon"

    # Switching to gray -> moon icon & updated version label color
    mgr = ThemeManager(MSettings())
    mgr.apply("gray")
    menubar.apply_theme("gray")
    assert menubar._current_theme == "gray"
    assert menubar.actionTheme.icon().name() == "moon"
    assert GRAY_TOKENS.text_muted in menubar.version_label.styleSheet()

    # apply_theme propagates and maintains proper moon/sun icon
    menubar.apply_theme("light")
    assert menubar.actionTheme.icon().name() == "sun"

    menubar.apply_theme("dark")
    assert menubar.actionTheme.icon().name() == "moon"


def test_v_menubar_aichat_position(qtbot):
    """Verify that actionAIChat is positioned on the right side just before actionCheckUpdate."""
    menubar = VMenuBar()
    qtbot.addWidget(menubar)
    actions = menubar.actions()
    idx_ai = actions.index(menubar.actionAIChat)
    idx_update = actions.index(menubar.actionCheckUpdate)
    assert idx_ai == idx_update - 1


def test_v_menubar_manual_action_opens_online_docs(qtbot, monkeypatch):
    """Verify that clicking User Manual triggers manual_requested and Main.manual opens the MkDocs URL."""
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    from spectroview.main import Main

    menubar = VMenuBar()
    qtbot.addWidget(menubar)

    assert menubar.actionManual.shortcut().toString() == "Ctrl+Shift+M"
    assert menubar.actionManual.toolTip() == "Open Online User Manual (Ctrl+Shift+M)"

    with qtbot.waitSignal(menubar.manual_requested, timeout=1000):
        menubar.actionManual.trigger()

    opened_urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened_urls.append(url) or True)

    Main.manual(None)
    assert opened_urls == [QUrl("https://cea-metrocarac.github.io/SPECTROview/user_manual/")]


