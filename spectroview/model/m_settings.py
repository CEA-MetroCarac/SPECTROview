# spectroview/model/m_settings.py
"""Backward-compatible re-export. The settings model has moved to spectroview.settings.m_settings."""

from PySide6.QtCore import QSettings  # noqa: F401

from spectroview.settings.m_settings import (  # noqa: F401
    BUILTIN_PEAK_PROFILES,
    BUILTIN_PEAK_PROFILE_XAXIS,
    MSettings,
    LIVE_MAPS_VIEW_OPTION_DEFAULTS,
    _WORKING_SUBFOLDERS,
    CONFIG_FILENAME,
    AI_SETTING_KEYS,
    resolve_peak_profile_xaxis,
)
