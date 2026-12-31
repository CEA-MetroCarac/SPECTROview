"""Unit tests for Welcome / Onboarding startup decision matrix and bookkeeping."""

from __future__ import annotations

import json

from spectroview.welcome.m_welcome_state import (
    WelcomeMode,
    apply_silent_startup_bookkeeping,
    resolve_startup_welcome,
)
from spectroview.welcome.m_whats_new import WhatsNewRepository


def _write_manifest(tmp_path, releases):
    manifest = tmp_path / "releases.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "releases": releases}),
        encoding="utf-8",
    )
    return WhatsNewRepository(manifest_path=manifest, images_dir=tmp_path)


class TestStartupWelcomeDecisionMatrix:
    def test_first_install_shows_onboarding(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [{"version": "27.1.1", "headline": {"en": "Release 27.1.1"}}],
        )
        decision = resolve_startup_welcome(settings, "27.1.1", repo)
        assert decision.mode == WelcomeMode.ONBOARDING
        assert decision.reason == "first_install"
        assert decision.is_legacy_upgrade is False
        assert decision.resume_step == 0

    def test_interrupted_onboarding_resumes_at_saved_step(self, settings, tmp_path):
        repo = _write_manifest(tmp_path, [{"version": "27.1.1", "headline": {"en": "Hi"}}])
        settings.set_onboarding_status("in_progress")
        settings.set_onboarding_last_step(2)

        decision = resolve_startup_welcome(settings, "27.1.1", repo)
        assert decision.mode == WelcomeMode.ONBOARDING
        assert decision.reason == "resume_onboarding"
        assert decision.resume_step == 2

    def test_completed_or_skipped_same_version_shows_nothing(self, settings, tmp_path):
        repo = _write_manifest(tmp_path, [{"version": "27.1.1", "headline": {"en": "Hi"}}])
        for status in ("completed", "skipped"):
            settings.reset_welcome_state()
            settings.set_onboarding_status(status)
            settings.set_last_launched_version("27.1.1")
            settings.set_last_seen_whats_new_version("27.1.1")

            decision = resolve_startup_welcome(settings, "27.1.1", repo)
            assert decision.mode == WelcomeMode.NONE
            assert decision.reason == "already_current"

    def test_legacy_upgrade_chains_whats_new_into_onboarding(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [{"version": "27.1.1", "headline": {"en": "What's New"}}],
        )
        # Simulate pre-onboarding user who already saved a preference (e.g. theme or working folder)
        settings.set_theme("dark")
        assert settings.has_existing_user_settings() is True

        decision = resolve_startup_welcome(settings, "27.1.1", repo)
        assert decision.mode == WelcomeMode.WHATS_NEW
        assert decision.follow_up_mode == WelcomeMode.ONBOARDING
        assert decision.reason == "legacy_upgrade"
        assert decision.is_legacy_upgrade is True
        assert decision.release is not None and decision.release.version == "27.1.1"

    def test_legacy_upgrade_without_highlights_or_opted_out_shows_onboarding_only(
        self, settings, tmp_path
    ):
        empty_repo = _write_manifest(tmp_path, [])
        settings.set_theme("light")

        decision = resolve_startup_welcome(settings, "27.1.1", empty_repo)
        assert decision.mode == WelcomeMode.ONBOARDING
        assert decision.follow_up_mode == WelcomeMode.NONE
        assert decision.reason == "legacy_upgrade_onboarding"
        assert decision.is_legacy_upgrade is True
        assert decision.resume_step == 0

        apply_silent_startup_bookkeeping(settings, "27.1.1", decision)
        assert settings.get_onboarding_status() == "not_started"
        assert settings.get_last_launched_version() == ""

        # Opting out of What's New still runs first-run onboarding once on legacy upgrade
        repo_with_notes = _write_manifest(
            tmp_path,
            [{"version": "27.1.1", "headline": {"en": "What's New"}}],
        )
        settings.set_show_whats_new_on_update(False)
        opted_out = resolve_startup_welcome(settings, "27.1.1", repo_with_notes)
        assert opted_out.mode == WelcomeMode.ONBOARDING
        assert opted_out.follow_up_mode == WelcomeMode.NONE
        assert opted_out.reason == "legacy_upgrade_onboarding"
        assert opted_out.is_legacy_upgrade is True

    def test_legacy_upgrade_in_progress_resumes_onboarding_without_replaying_whats_new(
        self, settings, tmp_path
    ):
        repo = _write_manifest(
            tmp_path,
            [{"version": "27.1.1", "headline": {"en": "What's New"}}],
        )
        settings.set_theme("dark")
        settings.set_onboarding_status("in_progress")
        settings.set_onboarding_last_step(2)
        settings.set_last_seen_whats_new_version("27.1.1")

        decision = resolve_startup_welcome(settings, "27.1.1", repo)
        assert decision.mode == WelcomeMode.ONBOARDING
        assert decision.follow_up_mode == WelcomeMode.NONE
        assert decision.reason == "resume_onboarding"
        assert decision.is_legacy_upgrade is True
        assert decision.resume_step == 2

    def test_version_upgrade_shows_whats_new_once(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [
                {"version": "28.0.0", "headline": {"en": "Major 28"}},
                {"version": "27.1.1", "headline": {"en": "Release 27.1.1"}},
            ],
        )
        settings.set_onboarding_status("completed")
        settings.set_last_launched_version("27.1.1")
        settings.set_last_seen_whats_new_version("27.1.1")

        decision = resolve_startup_welcome(settings, "28.0.0", repo)
        assert decision.mode == WelcomeMode.WHATS_NEW
        assert decision.follow_up_mode == WelcomeMode.NONE
        assert decision.reason == "version_upgrade"
        assert decision.release is not None and decision.release.version == "28.0.0"

    def test_patch_upgrade_without_new_highlights_stays_silent(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [{"version": "27.1.1", "headline": {"en": "Release 27.1.1"}}],
        )
        settings.set_onboarding_status("completed")
        settings.set_last_launched_version("27.1.1")
        settings.set_last_seen_whats_new_version("27.1.1")

        decision = resolve_startup_welcome(settings, "27.1.2", repo)
        assert decision.mode == WelcomeMode.NONE
        assert decision.reason == "no_new_highlights"

        apply_silent_startup_bookkeeping(settings, "27.1.2", decision)
        assert settings.get_last_launched_version() == "27.1.2"
        assert settings.get_last_seen_whats_new_version() == "27.1.1"

    def test_multi_version_jump_shows_latest_shipped_highlights(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [
                {"version": "28.0.0", "headline": {"en": "Major 28"}},
                {"version": "27.1.1", "headline": {"en": "Release 27.1.1"}},
            ],
        )
        settings.set_onboarding_status("completed")
        settings.set_last_launched_version("26.48.3")
        settings.set_last_seen_whats_new_version("26.48.3")

        decision = resolve_startup_welcome(settings, "28.0.2", repo)
        assert decision.mode == WelcomeMode.WHATS_NEW
        assert decision.release is not None and decision.release.version == "28.0.0"

    def test_downgrade_does_not_lower_last_seen_whats_new(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [
                {"version": "28.0.0", "headline": {"en": "Major 28"}},
                {"version": "27.1.1", "headline": {"en": "Release 27.1.1"}},
            ],
        )
        settings.set_onboarding_status("completed")
        settings.set_last_launched_version("28.0.0")
        settings.set_last_seen_whats_new_version("28.0.0")

        decision = resolve_startup_welcome(settings, "27.1.1", repo)
        assert decision.mode == WelcomeMode.NONE
        assert decision.reason == "downgrade"

        apply_silent_startup_bookkeeping(settings, "27.1.1", decision)
        assert settings.get_last_launched_version() == "27.1.1"
        assert settings.get_last_seen_whats_new_version() == "28.0.0"

        # Upgrading back to 28.0.0 must NOT replay already-seen highlights
        reupgrade = resolve_startup_welcome(settings, "28.0.0", repo)
        assert reupgrade.mode == WelcomeMode.NONE

    def test_user_opt_out_suppresses_whats_new(self, settings, tmp_path):
        repo = _write_manifest(
            tmp_path,
            [{"version": "28.0.0", "headline": {"en": "Major 28"}}],
        )
        settings.set_onboarding_status("completed")
        settings.set_last_launched_version("27.1.1")
        settings.set_last_seen_whats_new_version("27.1.1")
        settings.set_show_whats_new_on_update(False)

        decision = resolve_startup_welcome(settings, "28.0.0", repo)
        assert decision.mode == WelcomeMode.NONE
        assert decision.reason == "disabled_by_user"
