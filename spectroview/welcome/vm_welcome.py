# spectroview/welcome/vm_welcome.py
"""ViewModel for the Welcome / Onboarding wizard and What's New dialog."""

from __future__ import annotations

import os
from typing import Any, Optional

from PySide6.QtCore import QObject, Signal

from spectroview.model.system.m_update_manager import is_newer_version
from spectroview.settings.m_settings import BUILTIN_PEAK_PROFILES, MSettings
from spectroview.settings.vm_settings import VMSettings
from spectroview.welcome.m_whats_new import ReleaseNotes, WhatsNewRepository

_PROVIDER_API_KEY_FIELD = {
    "Custom": "api_key_Custom",
    "OpenAI": "api_key_OpenAI",
    "Anthropic": "api_key_Anthropic",
    "Gemini": "api_key_Gemini",
    "DeepSeek": "api_key_DeepSeek",
    "Mistral": "api_key_Mistral",
}


def _norm_ver(version: str) -> str:
    return str(version or "").strip().lstrip("vV")


def _advance_seen_version(settings: MSettings, candidate: str) -> None:
    """Update ``last_seen_whats_new_version`` strictly forward (never downgrade it)."""
    clean_candidate = _norm_ver(candidate)
    if not clean_candidate:
        return
    current_seen = _norm_ver(settings.get_last_seen_whats_new_version())
    if not current_seen or is_newer_version(clean_candidate, current_seen):
        settings.set_last_seen_whats_new_version(clean_candidate)


class VMWelcome(QObject):
    """Orchestrates onboarding configuration and version-aware What's New state.

    Delegates persistence, working-folder config restoration, credential vault
    writes, and async LLM connection tests to ``MSettings`` and ``VMSettings``.
    """

    state_loaded = Signal(dict)
    working_folder_restored = Signal(str, bool)  # (folder_path, had_existing_config)
    connection_test_started = Signal()
    connection_test_finished = Signal(bool, str)
    onboarding_completed = Signal()
    onboarding_skipped = Signal()
    whats_new_acknowledged = Signal(str)

    def __init__(
        self,
        settings: Optional[MSettings] = None,
        vm_settings: Optional[VMSettings] = None,
        repository: Optional[WhatsNewRepository] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings if settings is not None else MSettings()
        if vm_settings is not None:
            self.vm_settings = vm_settings
        else:
            self.vm_settings = VMSettings(parent=self)
            self.vm_settings.settings = self.settings
        self.repository = repository if repository is not None else WhatsNewRepository()

        self.vm_settings.connection_test_started.connect(self.connection_test_started.emit)
        self.vm_settings.connection_test_finished.connect(self.connection_test_finished.emit)

    # ── Initial state ─────────────────────────────────────────────────────
    def load_initial_data(self) -> dict[str, Any]:
        """Assemble current settings snapshot for hydrating onboarding controls."""
        fit = self.settings.load_fit_settings()
        view_opts = self.settings.load_view_options()
        ai = self.settings.load_ai_settings()
        mcp = self.settings.load_mcp_settings()
        welcome = self.settings.load_welcome_state()
        working_folder = self.settings.get_working_folder()

        active_profile = self.settings.get_active_peak_profile_name(working_folder)
        if not active_profile:
            preferred = str(fit.get("peak_profile", "") or "")
            if preferred in BUILTIN_PEAK_PROFILES:
                active_profile = preferred

        data: dict[str, Any] = {
            "theme": self.settings.get_theme(),
            "language": self.settings.get_language(),
            "working_folder": working_folder,
            "check_updates_startup": self.settings.get_check_for_updates(),
            "show_whats_new_on_update": welcome["show_whats_new_on_update"],
            "peak_profiles": {k: dict(v) for k, v in BUILTIN_PEAK_PROFILES.items()},
            "peak_profile": active_profile,
            "fit_negative": bool(fit.get("fit_negative", False)),
            "plot_background": str(view_opts.get("theme", "Light Mode") or "Light Mode"),
            "ai_settings": dict(ai),
            "mcp_enabled": bool(mcp.get("mcp_enabled", False)),
            "mcp_port": int(mcp.get("mcp_port", 8765)),
            "onboarding_status": welcome["onboarding_status"],
            "onboarding_last_step": welcome["onboarding_last_step"],
            "last_launched_version": welcome["last_launched_version"],
            "last_seen_whats_new_version": welcome["last_seen_whats_new_version"],
        }
        self.state_loaded.emit(data)
        return data

    # ── Working folder ────────────────────────────────────────────────────
    def apply_working_folder(self, path: str) -> bool:
        """Set working folder (auto-creating subfolders / restoring config.json).

        Returns ``True`` when an existing ``config.json`` or
        ``spectroview_config.json`` was found inside *path*.
        """
        clean_path = str(path or "").strip()
        if not clean_path:
            return False
        had_config = os.path.isfile(
            os.path.join(clean_path, self.settings.CONFIG_FILENAME)
        ) or os.path.isfile(os.path.join(clean_path, "spectroview_config.json"))
        self.settings.set_working_folder(clean_path)
        self.working_folder_restored.emit(clean_path, had_config)
        return had_config

    # ── Persistence actions ───────────────────────────────────────────────
    def save_onboarding_choices(
        self,
        data: dict[str, Any],
        *,
        current_version: str,
        last_step: int = 4,
    ) -> None:
        """Persist configured onboarding options and mark setup as completed."""
        if "theme" in data and data["theme"]:
            self.settings.set_theme(str(data["theme"]))
        if "language" in data and data["language"]:
            self.settings.set_language(str(data["language"]))

        if "check_updates_startup" in data:
            self.settings.set_check_for_updates(bool(data["check_updates_startup"]))
        if "show_whats_new_on_update" in data:
            self.settings.set_show_whats_new_on_update(bool(data["show_whats_new_on_update"]))

        # Only touch working_folder when newly provided or changed to avoid redundant imports.
        new_folder = str(data.get("working_folder", "") or "").strip()
        old_folder = self.settings.get_working_folder().strip()
        if new_folder and (
            not old_folder
            or os.path.normpath(new_folder) != os.path.normpath(old_folder)
        ):
            self.settings.set_working_folder(new_folder)

        profile = str(data.get("peak_profile", "") or "").strip()
        if profile and profile in self.settings.get_all_peak_profiles():
            self.settings.apply_peak_profile(profile)

        if "fit_negative" in data:
            self.settings.save_fit_settings({"fit_negative": bool(data["fit_negative"])})

        plot_bg = str(data.get("plot_background", "") or "").strip()
        if plot_bg:
            self.settings.save_view_options({"theme": plot_bg})

        ai_payload: dict[str, Any] = {}
        provider = str(data.get("ai_provider", "") or "").strip()
        api_key = str(data.get("ai_api_key", "") or "").strip()
        key_field = _PROVIDER_API_KEY_FIELD.get(provider)
        if key_field and api_key:
            ai_payload[key_field] = api_key
        if provider == "Custom":
            for field_key in ("custom_base_url", "custom_models", "custom_label"):
                if field_key in data:
                    val = str(data.get(field_key, "") or "").strip()
                    if val:
                        ai_payload[field_key] = val
        if ai_payload:
            self.settings.save_ai_settings(ai_payload)

        if "mcp_enabled" in data:
            current_mcp = self.settings.load_mcp_settings()
            port = int(data.get("mcp_port", current_mcp["mcp_port"]))
            if 1024 <= port <= 65535:
                self.settings.save_mcp_settings(bool(data["mcp_enabled"]), port)

        self.settings.set_onboarding_status(self.settings.ONBOARDING_STATUS_COMPLETED)
        self.settings.set_onboarding_last_step(last_step)
        clean_ver = _norm_ver(current_version)
        if clean_ver:
            self.settings.set_last_launched_version(clean_ver)
            _advance_seen_version(self.settings, clean_ver)

        self.onboarding_completed.emit()

    def skip_onboarding(
        self,
        current_version: str,
        *,
        last_step: int = 0,
        language: str = "",
        theme: str = "",
        is_reopened: bool = False,
    ) -> None:
        """Record a skipped first-run setup without overwriting completed state."""
        if not is_reopened:
            if theme:
                self.settings.set_theme(str(theme))
            if language:
                self.settings.set_language(str(language))
            if self.settings.get_onboarding_status() != self.settings.ONBOARDING_STATUS_COMPLETED:
                self.settings.set_onboarding_status(self.settings.ONBOARDING_STATUS_SKIPPED)
            self.settings.set_onboarding_last_step(last_step)
            clean_ver = _norm_ver(current_version)
            if clean_ver:
                self.settings.set_last_launched_version(clean_ver)
                if not self.settings.get_last_seen_whats_new_version():
                    self.settings.set_last_seen_whats_new_version(clean_ver)
        self.onboarding_skipped.emit()

    def record_progress_step(self, step: int, *, is_startup: bool) -> None:
        """Track partial progress when stepping through first-run onboarding."""
        if not is_startup:
            return
        if self.settings.get_onboarding_status() in (
            self.settings.ONBOARDING_STATUS_NOT_STARTED,
            self.settings.ONBOARDING_STATUS_IN_PROGRESS,
        ):
            self.settings.set_onboarding_status(self.settings.ONBOARDING_STATUS_IN_PROGRESS)
            self.settings.set_onboarding_last_step(step)

    def acknowledge_whats_new(
        self,
        current_version: str,
        release_version: str = "",
        *,
        is_legacy_upgrade: bool = False,
        set_last_launched: bool = True,
        mark_onboarding_skipped: bool = False,
    ) -> None:
        """Mark the current release and What's New entry as seen."""
        del is_legacy_upgrade  # retained for signature compatibility
        clean_curr = _norm_ver(current_version)
        clean_rel = _norm_ver(release_version) or clean_curr

        if (
            mark_onboarding_skipped
            and self.settings.get_onboarding_status() == self.settings.ONBOARDING_STATUS_NOT_STARTED
        ):
            self.settings.set_onboarding_status(self.settings.ONBOARDING_STATUS_SKIPPED)

        if set_last_launched and clean_curr:
            self.settings.set_last_launched_version(clean_curr)
        if clean_rel:
            _advance_seen_version(self.settings, clean_rel)

        self.whats_new_acknowledged.emit(clean_rel)

    # ── Delegated LLM testing & cleanup ───────────────────────────────────
    def test_ai_connection(
        self,
        provider: str,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
    ) -> None:
        """Delegate async AI provider connection probing to ``VMSettings``."""
        self.vm_settings.test_connection(provider, api_key, base_url, model)

    def cancel_workers(self) -> None:
        """Detach any running background worker owned by the settings ViewModel."""
        self.vm_settings.cancel_test_connection()

    # ── Release notes lookup ──────────────────────────────────────────────
    def get_releases(self) -> list[ReleaseNotes]:
        return self.repository.list_releases()

    def get_release_for_version(self, version: str) -> Optional[ReleaseNotes]:
        return self.repository.resolve_release_for_version(version)
