"""Unit tests for view options synchronization and persistence between workspaces."""

import pytest


@pytest.fixture(scope="module")
def _shared_main_window(qapp):
    from PySide6.QtCore import QEvent
    import spectroview.main as main_mod
    original_prewarm = getattr(main_mod.Main, "_prewarm_ai_chat", None)
    main_mod.Main._prewarm_ai_chat = lambda self: None
    window = main_mod.Main()
    window._initial_settings_format = window.settings.settings.format()
    window._initial_settings_file = window.settings.settings.fileName()

    # Reconnect to route save_view_options dynamically through current window.settings
    try:
        window.v_spectra_workspace.v_spectra_viewer.allOptionsSyncChanged.disconnect()
        window.v_maps_workspace.v_spectra_viewer.allOptionsSyncChanged.disconnect()
    except (RuntimeError, TypeError):
        pass
    window.v_spectra_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(
        window.v_maps_workspace.v_spectra_viewer.set_options_state
    )
    window.v_maps_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(
        window.v_spectra_workspace.v_spectra_viewer.set_options_state
    )
    window.v_spectra_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(
        lambda opts: window.settings.save_view_options(opts)
    )
    window.v_maps_workspace.v_spectra_viewer.allOptionsSyncChanged.connect(
        lambda opts: window.settings.save_view_options(opts)
    )

    yield window
    window.close()
    window.deleteLater()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()
    if original_prewarm:
        main_mod.Main._prewarm_ai_chat = original_prewarm


@pytest.fixture
def main_window(_shared_main_window):
    # Rebind to current test's isolated QSettings store
    from spectroview.model.m_settings import MSettings
    _shared_main_window.settings = MSettings()
    if hasattr(_shared_main_window, 'theme_mgr'):
        _shared_main_window.theme_mgr._settings = _shared_main_window.settings
    _shared_main_window.settings.save_view_options({"bestfit": True, "legend_outside": False})
    
    # Reset controls to default state before each test
    _shared_main_window.v_maps_workspace.v_spectra_viewer.btn_bestfit.setChecked(True)
    _shared_main_window.v_spectra_workspace.v_spectra_viewer.btn_bestfit.setChecked(True)
    _shared_main_window.v_maps_workspace.v_spectra_viewer.act_legend_outside.setChecked(False)
    _shared_main_window.v_spectra_workspace.v_spectra_viewer.act_legend_outside.setChecked(False)
    return _shared_main_window


def test_shared_main_window_uses_isolated_qsettings(_shared_main_window):
    """Confirm module-scoped Main() fixtures never touch the host OS QSettings store."""
    from PySide6.QtCore import QSettings

    assert _shared_main_window._initial_settings_format == QSettings.IniFormat
    assert "qsettings_module" in _shared_main_window._initial_settings_file


def test_fresh_main_window_defaults_to_modern_gray(qapp, monkeypatch):
    """Confirm a fresh Main instance initializes with Modern Gray by default."""
    from PySide6.QtCore import QEvent, QSettings
    import spectroview.main as main_mod
    from spectroview.view.theme import ThemeManager

    monkeypatch.setattr(main_mod.Main, "_prewarm_ai_chat", lambda self: None)
    prev_instance = ThemeManager._instance
    win = main_mod.Main()
    try:
        assert win.settings.settings.format() == QSettings.IniFormat
        assert win.theme_mgr.current_theme == "gray"
        assert win.settings.get_theme() == "gray"
        assert win.menu_bar._current_theme == "gray"
    finally:
        win.close()
        win.deleteLater()
        qapp.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()
        ThemeManager._instance = prev_instance


def test_maps_workspace_view_options_saved_to_settings(main_window):
    """Confirm changes in Maps workspace spectra viewer are saved to settings and synced."""
    maps_viewer = main_window.v_maps_workspace.v_spectra_viewer
    spectra_viewer = main_window.v_spectra_workspace.v_spectra_viewer
    settings = main_window.settings

    # Verify initial default state is True
    assert maps_viewer.btn_bestfit.isChecked() is True
    assert spectra_viewer.btn_bestfit.isChecked() is True
    assert settings.load_view_options()["bestfit"] is True

    # User toggles bestfit in Maps workspace
    maps_viewer.btn_bestfit.setChecked(False)

    # Both workspaces should sync and settings should persist False
    assert maps_viewer.btn_bestfit.isChecked() is False
    assert spectra_viewer.btn_bestfit.isChecked() is False
    assert settings.load_view_options()["bestfit"] is False

    # Toggle back to True from Maps workspace
    maps_viewer.btn_bestfit.setChecked(True)
    assert maps_viewer.btn_bestfit.isChecked() is True
    assert spectra_viewer.btn_bestfit.isChecked() is True
    assert settings.load_view_options()["bestfit"] is True


def test_spectra_workspace_view_options_saved_to_settings(main_window):
    """Confirm changes in Spectra workspace spectra viewer are saved to settings and synced."""
    maps_viewer = main_window.v_maps_workspace.v_spectra_viewer
    spectra_viewer = main_window.v_spectra_workspace.v_spectra_viewer
    settings = main_window.settings

    # User toggles bestfit in Spectra workspace
    spectra_viewer.btn_bestfit.setChecked(False)

    # Both workspaces should sync and settings should persist False
    assert maps_viewer.btn_bestfit.isChecked() is False
    assert spectra_viewer.btn_bestfit.isChecked() is False
    assert settings.load_view_options()["bestfit"] is False

    # Toggle back to True from Spectra workspace
    spectra_viewer.btn_bestfit.setChecked(True)
    assert maps_viewer.btn_bestfit.isChecked() is True
    assert spectra_viewer.btn_bestfit.isChecked() is True
    assert settings.load_view_options()["bestfit"] is True


def test_legend_outside_view_options_saved_and_synced(main_window):
    """Confirm changes to 'Move legend box outside' sync between workspaces and persist."""
    maps_viewer = main_window.v_maps_workspace.v_spectra_viewer
    spectra_viewer = main_window.v_spectra_workspace.v_spectra_viewer
    settings = main_window.settings

    # Verify initial default state is False
    assert maps_viewer.act_legend_outside.isChecked() is False
    assert spectra_viewer.act_legend_outside.isChecked() is False
    assert settings.load_view_options()["legend_outside"] is False

    # Toggle in Spectra workspace
    spectra_viewer.act_legend_outside.setChecked(True)

    # Both workspaces should sync and settings should persist True
    assert maps_viewer.act_legend_outside.isChecked() is True
    assert spectra_viewer.act_legend_outside.isChecked() is True
    assert settings.load_view_options()["legend_outside"] is True

    # Toggle back to False from Maps workspace
    maps_viewer.act_legend_outside.setChecked(False)
    assert maps_viewer.act_legend_outside.isChecked() is False
    assert spectra_viewer.act_legend_outside.isChecked() is False
    assert settings.load_view_options()["legend_outside"] is False



def test_plot_theme_defaults_to_light_mode(main_window):
    """Confirm plot background defaults to 'Light Mode' ('Light') regardless of global app theme."""
    from spectroview.i18n import combo_data_or_text

    settings = main_window.settings
    settings.set_theme("dark")
    settings.save_view_options({})
    persisted_view_options = settings.load_view_options()
    main_window.v_spectra_workspace.v_spectra_viewer.set_options_state(persisted_view_options)
    main_window.v_maps_workspace.v_spectra_viewer.set_options_state(persisted_view_options)
    main_window.v_maps_workspace.v_map_viewer.apply_plot_style(
        combo_data_or_text(main_window.v_maps_workspace.v_spectra_viewer.cbb_theme)
    )
    main_window._propagate_theme(settings.get_theme())

    assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"
    assert combo_data_or_text(main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme) == "Light Mode"
    assert main_window.v_maps_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"
    assert combo_data_or_text(main_window.v_maps_workspace.v_spectra_viewer.cbb_theme) == "Light Mode"
    assert main_window.v_maps_workspace.v_map_viewer.current_style == "Light Mode"


def test_plot_theme_persists_across_app_restart(main_window):
    """Confirm user-selected plot background persists across application startup even when app theme is different."""
    from spectroview.i18n import combo_data_or_text

    settings = main_window.settings
    settings.set_theme("dark")
    settings.save_view_options({"theme": "Dark Mode"})

    # Simulate application startup sequence without duplicating signal connections
    persisted_view_options = settings.load_view_options()
    main_window.v_spectra_workspace.v_spectra_viewer.set_options_state(persisted_view_options)
    main_window.v_maps_workspace.v_spectra_viewer.set_options_state(persisted_view_options)
    main_window.v_maps_workspace.v_map_viewer.apply_plot_style(
        combo_data_or_text(main_window.v_maps_workspace.v_spectra_viewer.cbb_theme)
    )
    main_window._propagate_theme(settings.get_theme())

    assert main_window.settings.get_theme() == "dark"
    assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Dark"
    assert combo_data_or_text(main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme) == "Dark Mode"
    assert main_window.v_maps_workspace.v_spectra_viewer.cbb_theme.currentText() == "Dark"
    assert combo_data_or_text(main_window.v_maps_workspace.v_spectra_viewer.cbb_theme) == "Dark Mode"
    assert main_window.v_maps_workspace.v_map_viewer.current_style == "Dark Mode"
    assert main_window.settings.load_view_options()["theme"] == "Dark Mode"


def test_plot_background_gray_syncs_and_persists(main_window):
    """Confirm 'Gray' ('Gray Mode') syncs across workspaces and MapViewer, persists, and stays independent."""
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    spectra_viewer = main_window.v_spectra_workspace.v_spectra_viewer
    maps_viewer = main_window.v_maps_workspace.v_spectra_viewer
    map_viewer = main_window.v_maps_workspace.v_map_viewer

    set_combo_by_data_or_text(spectra_viewer.cbb_theme, "Gray Mode")
    assert spectra_viewer.cbb_theme.currentText() == "Gray"
    assert combo_data_or_text(spectra_viewer.cbb_theme) == "Gray Mode"
    assert maps_viewer.cbb_theme.currentText() == "Gray"
    assert combo_data_or_text(maps_viewer.cbb_theme) == "Gray Mode"
    assert map_viewer.current_style == "Gray Mode"
    assert main_window.settings.load_view_options()["theme"] == "Gray Mode"

    # Global app theme switches leave plot background untouched
    for app_theme in ("dark", "light", "gray"):
        main_window.toggle_theme(app_theme)
        assert combo_data_or_text(spectra_viewer.cbb_theme) == "Gray Mode"
        assert combo_data_or_text(maps_viewer.cbb_theme) == "Gray Mode"
        assert map_viewer.current_style == "Gray Mode"


def test_app_theme_toggle_does_not_change_plot_theme(main_window):
    """Confirm toggling application theme leaves plot background completely independent."""
    from spectroview.i18n import combo_data_or_text, set_combo_by_data_or_text

    # Initial state: plot background is Light Mode
    set_combo_by_data_or_text(main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme, "Light Mode")
    assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"

    # Toggle app theme to dark: plot background must remain Light Mode
    main_window.toggle_theme("dark")
    assert main_window.settings.get_theme() == "dark"
    assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"
    assert main_window.v_maps_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"
    assert main_window.v_maps_workspace.v_map_viewer.current_style == "Light Mode"

    # User explicitly changes plot background to Dark Mode
    set_combo_by_data_or_text(main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme, "Dark Mode")
    assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Dark"
    assert combo_data_or_text(main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme) == "Dark Mode"
    assert main_window.v_maps_workspace.v_spectra_viewer.cbb_theme.currentText() == "Dark"
    assert main_window.v_maps_workspace.v_map_viewer.current_style == "Dark Mode"

    # Toggle app theme to light: plot background must remain Dark Mode
    main_window.toggle_theme("light")
    assert main_window.settings.get_theme() == "light"
    assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Dark"
    assert main_window.v_maps_workspace.v_spectra_viewer.cbb_theme.currentText() == "Dark"
    assert main_window.v_maps_workspace.v_map_viewer.current_style == "Dark Mode"


def test_runtime_theme_switch_across_dark_gray_light_preserves_plot_theme(main_window):
    """Verify runtime switching dark -> gray -> light -> gray updates app theme without changing plot background."""
    from spectroview.i18n import set_combo_by_data_or_text

    set_combo_by_data_or_text(main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme, "Light Mode")

    for expected in ("dark", "gray", "light", "gray"):
        main_window.toggle_theme(expected)
        assert main_window.theme_mgr.current_theme == expected
        assert main_window.settings.get_theme() == expected
        assert main_window.menu_bar._current_theme == expected
        assert main_window.v_spectra_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"
        assert main_window.v_maps_workspace.v_spectra_viewer.cbb_theme.currentText() == "Light"

    # Default toggle from gray switches to light since Modern Gray is a dark-family theme
    main_window.toggle_theme()
    assert main_window.theme_mgr.current_theme == "light"
    assert main_window.settings.get_theme() == "light"

    # Default toggle from light switches back to Modern Gray
    main_window.toggle_theme()
    assert main_window.theme_mgr.current_theme == "gray"
    assert main_window.settings.get_theme() == "gray"


