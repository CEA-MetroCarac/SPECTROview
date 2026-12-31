# spectroview/welcome/__init__.py
"""Unified Welcome / Onboarding & version-aware What's New package."""

from spectroview.welcome.m_welcome_state import (
    WelcomeDecision,
    WelcomeMode,
    apply_silent_startup_bookkeeping,
    resolve_startup_welcome,
)
from spectroview.welcome.m_whats_new import (
    HighlightAction,
    HighlightItem,
    ReleaseNotes,
    WhatsNewRepository,
    localize_list,
    localize_text,
    resolve_welcome_image,
)
from spectroview.welcome.ui.v_onboarding_view import VOnboardingView
from spectroview.welcome.ui.v_welcome_dialog import VWelcomeDialog
from spectroview.welcome.ui.v_whats_new_view import VWhatsNewView
from spectroview.welcome.vm_welcome import VMWelcome

__all__ = [
    "HighlightAction",
    "HighlightItem",
    "ReleaseNotes",
    "VMWelcome",
    "VOnboardingView",
    "VWelcomeDialog",
    "VWhatsNewView",
    "WelcomeDecision",
    "WelcomeMode",
    "WhatsNewRepository",
    "apply_silent_startup_bookkeeping",
    "localize_list",
    "localize_text",
    "resolve_startup_welcome",
    "resolve_welcome_image",
]
