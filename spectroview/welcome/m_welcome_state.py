# spectroview/welcome/m_welcome_state.py
"""Pure Model: startup welcome decision matrix and silent bookkeeping helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from spectroview.model.system.m_update_manager import is_newer_version, parse_semver
from spectroview.welcome.m_whats_new import ReleaseNotes, WhatsNewRepository


class WelcomeMode(str, Enum):
    """Startup dialog mode resolved for the current launch."""

    NONE = "none"
    ONBOARDING = "onboarding"
    WHATS_NEW = "whats_new"


@dataclass(frozen=True)
class WelcomeDecision:
    """Immutable outcome of evaluating startup welcome rules."""

    mode: WelcomeMode
    reason: str
    release: Optional[ReleaseNotes] = None
    is_legacy_upgrade: bool = False
    resume_step: int = 0


def _norm_ver(version: str) -> str:
    return str(version or "").strip().lstrip("vV")


def _has_unseen_release(
    release: Optional[ReleaseNotes],
    last_seen_version: str,
) -> bool:
    if release is None:
        return False
    seen = _norm_ver(last_seen_version)
    if not seen:
        return True
    return is_newer_version(release.version, seen)


def resolve_startup_welcome(
    settings: Any,
    current_version: str,
    repository: Optional[WhatsNewRepository] = None,
    *,
    has_existing_footprint: Optional[bool] = None,
) -> WelcomeDecision:
    """Determine whether startup should show Onboarding, What's New, or nothing.

    ``has_existing_footprint`` should be captured right after ``MSettings()``
    is constructed and **before** ``ThemeManager.apply()`` writes default keys
    such as ``theme``.
    """
    curr_ver = _norm_ver(current_version)
    last_launched = _norm_ver(settings.get_last_launched_version())
    last_seen = _norm_ver(settings.get_last_seen_whats_new_version())
    status = settings.get_onboarding_status()
    last_step = settings.get_onboarding_last_step()
    show_whats_new = bool(settings.get_show_whats_new_on_update())
    existing = (
        bool(has_existing_footprint)
        if has_existing_footprint is not None
        else bool(settings.has_existing_user_settings())
    )
    repo = repository if repository is not None else WhatsNewRepository()

    if not last_launched:
        if status == "in_progress" and not existing:
            return WelcomeDecision(
                mode=WelcomeMode.ONBOARDING,
                reason="resume_onboarding",
                resume_step=last_step,
            )
        if status == "not_started" and not existing:
            return WelcomeDecision(
                mode=WelcomeMode.ONBOARDING,
                reason="first_install",
                resume_step=0,
            )
        if status in ("completed", "skipped") and not existing:
            return WelcomeDecision(
                mode=WelcomeMode.NONE,
                reason="onboarding_already_finished",
            )
        # Legacy installation (existing user keys, no welcome/last_launched_version yet)
        if not show_whats_new:
            return WelcomeDecision(
                mode=WelcomeMode.NONE,
                reason="disabled_by_user",
                is_legacy_upgrade=True,
            )
        rel = repo.resolve_release_for_version(curr_ver)
        if _has_unseen_release(rel, last_seen):
            return WelcomeDecision(
                mode=WelcomeMode.WHATS_NEW,
                reason="legacy_upgrade",
                release=rel,
                is_legacy_upgrade=True,
            )
        return WelcomeDecision(
            mode=WelcomeMode.NONE,
            reason="legacy_upgrade_no_highlights",
            is_legacy_upgrade=True,
        )

    curr_key = parse_semver(curr_ver)
    last_key = parse_semver(last_launched)

    if curr_key > last_key:
        if not show_whats_new:
            return WelcomeDecision(
                mode=WelcomeMode.NONE,
                reason="disabled_by_user",
            )
        rel = repo.resolve_release_for_version(curr_ver)
        if _has_unseen_release(rel, last_seen):
            return WelcomeDecision(
                mode=WelcomeMode.WHATS_NEW,
                reason="version_upgrade",
                release=rel,
            )
        return WelcomeDecision(
            mode=WelcomeMode.NONE,
            reason="no_new_highlights",
        )

    if curr_key < last_key:
        return WelcomeDecision(
            mode=WelcomeMode.NONE,
            reason="downgrade",
        )

    return WelcomeDecision(
        mode=WelcomeMode.NONE,
        reason="already_current",
    )


def apply_silent_startup_bookkeeping(
    settings: Any,
    current_version: str,
    decision: WelcomeDecision,
) -> None:
    """Persist startup bookkeeping when no dialog is shown or for legacy upgrades.

    Never lowers ``last_seen_whats_new_version`` so downgrades cannot replay
    older release highlights on a subsequent upgrade back to the same release.
    """
    curr_ver = _norm_ver(current_version)
    if decision.is_legacy_upgrade and settings.get_onboarding_status() == "not_started":
        settings.set_onboarding_status("completed")

    if decision.mode == WelcomeMode.NONE and curr_ver:
        settings.set_last_launched_version(curr_ver)
