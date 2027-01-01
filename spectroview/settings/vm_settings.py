# spectroview/settings/vm_settings.py
"""ViewModel for application settings."""

from __future__ import annotations

import os
import threading
from typing import Optional

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import QFileDialog

from spectroview.i18n import tr
from spectroview.settings.m_settings import MSettings, resolve_peak_profile_xaxis

# Retains parentless QThreads until Qt emits finished() so closing Settings
# while a download/probe is in flight never triggers QThread destruction aborts.
_ACTIVE_SETTINGS_WORKERS: set[QThread] = set()


def _retain_worker(worker: QThread) -> None:
    _ACTIVE_SETTINGS_WORKERS.add(worker)

    def _release() -> None:
        _ACTIVE_SETTINGS_WORKERS.discard(worker)
        try:
            from shiboken6 import isValid

            if isValid(worker):
                worker.deleteLater()
        except (RuntimeError, ReferenceError):
            pass

    worker.finished.connect(_release)


class _ConnectionTestWorker(QThread):
    """Background worker to probe AI provider connectivity without blocking Qt main thread."""
    result_ready = Signal(bool, str)

    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

    def run(self) -> None:
        try:
            from spectroview.ai_features.llm.m_llm_client import test_provider_connection
            success, msg = test_provider_connection(
                self.provider, self.api_key, self.base_url, self.model
            )
        except Exception as exc:  # noqa: BLE001
            success, msg = False, str(exc)
        self.result_ready.emit(success, msg)


class _STTDownloadWorker(QThread):
    """Background worker downloading and validating a TinyASR model pack."""

    progress_updated = Signal(str, int, int, int)  # (lang_code, percent, bytes_done, total_bytes)
    finished_download = Signal(str, bool, str)  # (lang_code, success, message)

    def __init__(
        self,
        lang_code: str,
        stt_root: str,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.lang_code = lang_code
        self.stt_root = stt_root
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        from spectroview.ai_features.stt.m_stt_downloader import (
            DownloadCancelledError,
            DownloadError,
            download_model,
        )
        from spectroview.ai_features.stt.m_stt_models import get_model_spec

        spec = get_model_spec(self.lang_code)

        def _on_progress(done: int, total: int, _filename: str) -> None:
            pct = int(min(100, round(done * 100 / max(1, total))))
            self.progress_updated.emit(self.lang_code, pct, done, total)

        try:
            download_model(
                spec,
                self.stt_root,
                progress_callback=_on_progress,
                cancel_event=self._cancel_event,
            )
        except DownloadCancelledError:
            self.finished_download.emit(self.lang_code, False, tr("Download cancelled."))
        except DownloadError as exc:
            self.finished_download.emit(self.lang_code, False, str(exc))
        except Exception as exc:  # noqa: BLE001
            self.finished_download.emit(
                self.lang_code,
                False,
                tr("Failed to download model: {error}", error=exc),
            )
        else:
            self.finished_download.emit(
                self.lang_code,
                True,
                tr("Installed {language} TinyASR model ({model_id}).", language=tr(spec.display_name), model_id=spec.model_id),
            )


class VMSettings(QObject):
    """ViewModel for application settings."""
    # ───── ViewModel → View signals ─────
    settings_loaded = Signal(dict)
    settings_saved = Signal()
    working_folder_changed = Signal(str)
    skills_changed = Signal()
    stt_models_changed = Signal()
    stt_download_progress = Signal(str, int, int, int)
    stt_download_finished = Signal(str, bool, str)
    connection_test_started = Signal()
    connection_test_finished = Signal(bool, str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.settings = MSettings()
        self._test_worker: Optional[_ConnectionTestWorker] = None
        self._stt_workers: dict[str, _STTDownloadWorker] = {}
        self._skill_registry = None

    def _get_skill_registry(self):
        if self._skill_registry is None:
            from spectroview.ai_features.skills.m_skill_registry import SkillRegistry

            self._skill_registry = SkillRegistry.from_settings(self.settings)
        return self._skill_registry

    # ---------- Load ----------
    def load(self):
        data = self.settings.load_fit_settings()
        working_folder = self.settings.get_working_folder()
        data["working_folder"] = working_folder
        data["peak_profiles"] = self.settings.get_all_peak_profiles(working_folder)
        data["user_peak_profiles"] = sorted(self.settings.load_user_peak_profiles(working_folder).keys())
        ai_data = self.settings.load_ai_settings()
        data.update(ai_data)
        data.update(self.settings.load_mcp_settings())
        data["check_updates_startup"] = self.settings.get_check_for_updates()
        data["include_prereleases"] = self.settings.get_update_include_prereleases()
        data["show_whats_new_on_update"] = self.settings.get_show_whats_new_on_update()
        data["theme"] = self.settings.get_theme()
        data["language"] = self.settings.get_language()
        data["stt_language"] = self.settings.get_stt_language()
        data["stt_silence_timeout"] = self.settings.get_stt_silence_timeout()
        data["disabled_skills"] = self.settings.get_disabled_skills()
        self.settings_loaded.emit(data)

    # ---------- Save ----------
    def save(self, data: dict):
        working_folder = data.pop("working_folder", "")
        data.pop("history_folder", None)
        data.pop("peak_profiles", None)
        data.pop("user_peak_profiles", None)
        data.pop("disabled_skills", None)

        if "check_updates_startup" in data:
            self.settings.set_check_for_updates(bool(data.pop("check_updates_startup")))

        if "include_prereleases" in data:
            self.settings.set_update_include_prereleases(bool(data.pop("include_prereleases")))

        if "show_whats_new_on_update" in data:
            self.settings.set_show_whats_new_on_update(bool(data.pop("show_whats_new_on_update")))

        if "theme" in data:
            self.settings.set_theme(str(data.pop("theme")))

        if "language" in data:
            self.settings.set_language(str(data.pop("language")))

        if "stt_language" in data:
            self.settings.set_stt_language(str(data.pop("stt_language")))

        if "stt_silence_timeout" in data:
            self.settings.set_stt_silence_timeout(data.pop("stt_silence_timeout"))

        current_mcp = self.settings.load_mcp_settings()
        mcp_enabled = bool(data.pop("mcp_enabled", current_mcp["mcp_enabled"]))
        mcp_port = int(data.pop("mcp_port", current_mcp["mcp_port"]))

        ai_keys = ["api_key_OpenAI", "api_key_Anthropic", "api_key_Gemini",
                   "api_key_DeepSeek", "api_key_Mistral", "api_key_Custom",
                   "custom_base_url", "custom_models", "custom_label",
                   "max_agent_turns"]
        ai_data = {k: data.pop(k, "") for k in ai_keys if k in data}

        prev_profile = self.settings.get_active_peak_profile_name()
        self.settings.save_fit_settings(data)
        new_profile = str(data.get("peak_profile", "") or "").strip()
        if new_profile and new_profile != prev_profile:
            mapped_xaxis = resolve_peak_profile_xaxis(new_profile)
            if mapped_xaxis:
                self.settings.save_view_options({"xaxis": mapped_xaxis})
        self.settings.save_ai_settings(ai_data)
        self.settings.save_mcp_settings(mcp_enabled, mcp_port)

        if working_folder:
            self.settings.set_working_folder(working_folder)
        else:
            self.settings.export_config()

        if self._skill_registry is not None:
            self._skill_registry.reload()
        self.settings_saved.emit()

    # ---------- AI Skills Management ----------
    def get_skills_folder(self, working_folder: Optional[str] = None) -> str:
        """Return ``<working_folder>/skills`` for user-defined AI skills."""
        return self.settings.get_skills_folder(working_folder)

    def _require_skills_folder(self, working_folder: Optional[str] = None) -> str:
        folder = self.get_skills_folder(working_folder)
        if not folder:
            raise ValueError(
                tr("Please configure a SPECTROview Working Folder in the General tab first.")
            )
        return folder

    def list_skills(self, working_folder: Optional[str] = None):
        """Return ``(all_skill_specs, diagnostics)`` including disabled and shadowed entries."""
        reg = self._get_skill_registry()
        if working_folder is not None:
            skills_dir = self.settings.get_skills_folder(working_folder)
            reg.set_user_skills_dir(skills_dir or None)
        reg.reload()
        return (
            reg.list_skills(include_disabled=True, include_shadowed=True),
            reg.list_diagnostics(),
        )

    def set_skill_enabled(self, skill_name: str, enabled: bool) -> None:
        """Enable or disable a skill persistently and notify listeners."""
        self.settings.set_skill_enabled(skill_name, enabled)
        self._get_skill_registry().reload()
        self.skills_changed.emit()

    def read_skill_file(self, skill_dir, rel_path: str = "SKILL.md") -> str:
        """Read a skill's ``SKILL.md`` or an allowlisted resource file safely."""
        from pathlib import Path
        from spectroview.ai_features.skills.m_skill_registry import _is_within_dir

        base = Path(skill_dir).resolve()
        clean = (rel_path or "SKILL.md").strip().replace("\\", "/")
        target = (base / clean).resolve()
        if not _is_within_dir(target, base) or not target.is_file():
            raise FileNotFoundError(f"Resource not found: {rel_path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def create_user_skill(
        self,
        name: str,
        description: str,
        *,
        category: str = "general",
        workspaces=(),
        triggers=(),
        body: str = "",
        template: str = "blank",
        overwrite: bool = False,
        working_folder: Optional[str] = None,
    ):
        from spectroview.ai_features.skills.m_skill_manager import create_user_skill as _create

        skills_dir = self._require_skills_folder(working_folder)
        created = _create(
            skills_dir,
            name,
            description,
            category=category,
            workspaces=workspaces,
            triggers=triggers,
            body=body,
            template=template,
            overwrite=overwrite,
        )
        self._get_skill_registry().reload()
        self.skills_changed.emit()
        return created

    def save_user_skill(
        self,
        skill_dir,
        raw_text: str,
        *,
        working_folder: Optional[str] = None,
    ):
        from spectroview.ai_features.skills.m_skill_manager import save_user_skill_markdown

        skills_dir = self._require_skills_folder(working_folder)
        diag = save_user_skill_markdown(skill_dir, skills_dir, raw_text)
        self._get_skill_registry().reload()
        self.skills_changed.emit()
        return diag

    def duplicate_skill_to_user(
        self,
        skill_name: str,
        *,
        new_name: Optional[str] = None,
        overwrite: bool = False,
        working_folder: Optional[str] = None,
    ):
        from spectroview.ai_features.skills.m_skill_manager import duplicate_skill_to_user as _dup

        skills_dir = self._require_skills_folder(working_folder)
        reg = self._get_skill_registry()
        reg.reload()
        spec = reg.get_skill_spec(skill_name, include_disabled=True)
        if spec is None:
            raise KeyError(f"Unknown skill: {skill_name}")
        created = _dup(spec, skills_dir, new_name=new_name, overwrite=overwrite)
        reg.reload()
        self.skills_changed.emit()
        return created

    def import_skill_from_folder(
        self,
        folder_path: str,
        *,
        overwrite: bool = False,
        working_folder: Optional[str] = None,
    ):
        from spectroview.ai_features.skills.m_skill_manager import import_skill_from_folder as _imp

        skills_dir = self._require_skills_folder(working_folder)
        installed, warnings = _imp(folder_path, skills_dir, overwrite=overwrite)
        self._get_skill_registry().reload()
        self.skills_changed.emit()
        return installed, warnings

    def import_skill_from_zip(
        self,
        zip_path: str,
        *,
        overwrite: bool = False,
        working_folder: Optional[str] = None,
    ):
        from spectroview.ai_features.skills.m_skill_manager import import_skill_from_zip as _imp

        skills_dir = self._require_skills_folder(working_folder)
        installed, warnings = _imp(zip_path, skills_dir, overwrite=overwrite)
        self._get_skill_registry().reload()
        self.skills_changed.emit()
        return installed, warnings

    def delete_user_skill(
        self,
        skill_name: str,
        *,
        working_folder: Optional[str] = None,
    ) -> bool:
        from spectroview.ai_features.skills.m_skill_manager import delete_user_skill as _del

        skills_dir = self._require_skills_folder(working_folder)
        deleted = _del(skill_name, skills_dir)
        if deleted:
            # Drop stale disabled flag for the deleted skill
            if not self.settings.is_skill_enabled(skill_name):
                self.settings.set_skill_enabled(skill_name, True)
            self._get_skill_registry().reload()
            self.skills_changed.emit()
        return deleted

    def add_skill_resource(
        self,
        skill_dir,
        src_path: str,
        *,
        subdir: str = "data",
        overwrite: bool = False,
        working_folder: Optional[str] = None,
    ):
        from spectroview.ai_features.skills.m_skill_manager import add_resource_file

        skills_dir = self._require_skills_folder(working_folder)
        dst = add_resource_file(skill_dir, skills_dir, src_path, subdir=subdir, overwrite=overwrite)
        self._get_skill_registry().reload()
        self.skills_changed.emit()
        return dst

    def remove_skill_resource(
        self,
        skill_dir,
        rel_path: str,
        *,
        working_folder: Optional[str] = None,
    ) -> bool:
        from spectroview.ai_features.skills.m_skill_manager import remove_resource_file

        skills_dir = self._require_skills_folder(working_folder)
        removed = remove_resource_file(skill_dir, skills_dir, rel_path)
        if removed:
            self._get_skill_registry().reload()
            self.skills_changed.emit()
        return removed

    def list_user_skills_in_folder(self, working_folder: str) -> list[str]:
        from spectroview.ai_features.skills.m_skill_manager import list_user_skill_dirs

        return [p.name for p in list_user_skill_dirs(working_folder)]

    def migrate_user_skills(
        self,
        old_working_folder: str,
        new_working_folder: str,
        *,
        overwrite: bool = False,
    ) -> dict:
        from spectroview.ai_features.skills.m_skill_manager import migrate_user_skills as _mig

        report = _mig(old_working_folder, new_working_folder, overwrite=overwrite)
        self._get_skill_registry().reload()
        self.skills_changed.emit()
        return report

    # ---------- STT (TinyASR) Model Management ----------
    def get_stt_model_folder(self, working_folder: Optional[str] = None) -> str:
        """Return ``<working_folder>/stt_model`` for local TinyASR models."""
        return self.settings.get_stt_model_folder(working_folder)

    def get_stt_language(self) -> str:
        return self.settings.get_stt_language()

    def set_stt_language(self, lang_code: str) -> None:
        self.settings.set_stt_language(lang_code)

    def get_stt_silence_timeout(self) -> float:
        return self.settings.get_stt_silence_timeout()

    def set_stt_silence_timeout(self, seconds: float) -> None:
        self.settings.set_stt_silence_timeout(seconds)

    def list_stt_models(self, working_folder: Optional[str] = None):
        """Return ``list[STTModelStatus]`` for all supported TinyASR languages."""
        from spectroview.ai_features.stt.m_stt_models import list_model_statuses

        stt_root = self.get_stt_model_folder(working_folder)
        return list_model_statuses(stt_root)

    def is_stt_downloading(self, lang_code: str) -> bool:
        worker = self._stt_workers.get(lang_code)
        if worker is None:
            return False
        try:
            from shiboken6 import isValid

            return isValid(worker) and worker.isRunning()
        except (RuntimeError, ReferenceError):
            return False

    def download_stt_model(
        self, lang_code: str, working_folder: Optional[str] = None
    ) -> bool:
        """Start downloading the TinyASR model for *lang_code* on a background thread."""
        if self.is_stt_downloading(lang_code):
            return False
        stt_root = self.get_stt_model_folder(working_folder)
        if not stt_root:
            self.stt_download_finished.emit(
                lang_code,
                False,
                tr("Please configure a SPECTROview Working Folder in the General tab first."),
            )
            return False

        os.makedirs(stt_root, exist_ok=True)
        worker = _STTDownloadWorker(lang_code, stt_root, parent=None)
        self._stt_workers[lang_code] = worker
        worker.progress_updated.connect(self.stt_download_progress.emit)

        def _on_done(code: str, success: bool, message: str, w=worker) -> None:
            if self._stt_workers.get(code) is w:
                self._stt_workers.pop(code, None)
            if success:
                self.stt_models_changed.emit()
            self.stt_download_finished.emit(code, success, message)

        worker.finished_download.connect(_on_done)
        _retain_worker(worker)
        worker.start()
        return True

    def cancel_stt_download(self, lang_code: Optional[str] = None) -> None:
        """Cancel one or all active TinyASR model download workers."""
        keys = [lang_code] if lang_code is not None else list(self._stt_workers.keys())
        for key in keys:
            worker = self._stt_workers.pop(key, None)
            if worker is None:
                continue
            try:
                from shiboken6 import isValid

                if isValid(worker):
                    worker.cancel()
                    try:
                        worker.progress_updated.disconnect()
                        worker.finished_download.disconnect()
                    except (RuntimeError, TypeError):
                        pass
                    if not worker.isRunning():
                        _ACTIVE_SETTINGS_WORKERS.discard(worker)
                        worker.deleteLater()
            except (RuntimeError, ReferenceError):
                pass

    def delete_stt_model(
        self, lang_code: str, working_folder: Optional[str] = None
    ) -> bool:
        """Unload any cached session for *lang_code* and remove its files from disk."""
        from spectroview.ai_features.stt.m_stt_models import delete_model_dir, get_model_spec
        from spectroview.ai_features.stt.m_tinyasr_engine import TinyASREngineCache

        self.cancel_stt_download(lang_code)
        stt_root = self.get_stt_model_folder(working_folder)
        if not stt_root:
            return False
        spec = get_model_spec(lang_code)
        TinyASREngineCache.instance().unload(spec.model_id)
        removed = delete_model_dir(spec, stt_root)
        if removed:
            self.stt_models_changed.emit()
        return removed

    # ---------- Peak Profiles ----------
    def get_peak_profiles(
        self, working_folder: Optional[str] = None
    ) -> tuple[dict[str, dict[str, float]], list[str]]:
        """Return `(all_profiles, user_profile_names)` for the configured working folder."""
        all_profiles = self.settings.get_all_peak_profiles(working_folder)
        user_profiles = sorted(self.settings.load_user_peak_profiles(working_folder).keys())
        return all_profiles, user_profiles

    def save_peak_profile(
        self,
        name: str,
        maxshift: float,
        minfwhm: float,
        maxfwhm: float,
        default_fwhm: Optional[float] = None,
        working_folder: Optional[str] = None,
    ) -> str:
        """Save a custom peak profile under `<working_folder>/peak_profile/`."""
        return self.settings.save_peak_profile(
            name=name,
            maxshift=maxshift,
            minfwhm=minfwhm,
            maxfwhm=maxfwhm,
            default_fwhm=default_fwhm,
            working_folder=working_folder,
        )

    def delete_peak_profile(self, name: str, working_folder: Optional[str] = None) -> bool:
        """Delete a custom peak profile from `<working_folder>/peak_profile/`."""
        return self.settings.delete_peak_profile(name=name, working_folder=working_folder)

    # ---------- Folder picker ----------
    def pick_working_folder(self):
        """Persists immediately and auto-imports config.json if present in the picked folder."""
        folder = QFileDialog.getExistingDirectory(
            None, tr("Select SPECTROview Working Folder"), ""
        )
        if folder:
            self.settings.set_working_folder(folder)
            self.working_folder_changed.emit(folder)
            self.load()

    # ---------- Config Import / Export dialogs ----------
    def export_config_dialog(self, parent=None) -> Optional[str]:
        default_dir = self.settings.get_working_folder() or self.settings.get_last_directory()
        default_file = os.path.join(default_dir, "spectroview_config.json")
        filepath, _ = QFileDialog.getSaveFileName(
            parent, tr("Export SPECTROview Settings"), default_file, tr("JSON Files (*.json)")
        )
        if filepath:
            return self.settings.export_config(filepath)
        return None

    def import_config_dialog(self, parent=None) -> bool:
        default_dir = self.settings.get_working_folder() or self.settings.get_last_directory()
        filepath, _ = QFileDialog.getOpenFileName(
            parent, tr("Restore SPECTROview Settings"), default_dir, tr("JSON Files (*.json)")
        )
        if filepath:
            success = self.settings.import_config(filepath)
            if success:
                self.load()
            return success
        return False

    # ---------- Test Connection ----------
    def test_connection(
        self,
        provider: str,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
    ) -> None:
        """Trigger an asynchronous connectivity test for the selected provider."""
        self.cancel_test_connection()

        # Fast client-side validation
        if provider == "Custom":
            if not str(base_url or "").strip():
                self.connection_test_finished.emit(
                    False,
                    tr("Base URL is required to test Custom provider."),
                )
                return
        elif provider != "Ollama" and not api_key:
            self.connection_test_finished.emit(
                False,
                tr("API key is required to test {provider}.", provider=provider),
            )
            return

        self.connection_test_started.emit()

        worker = _ConnectionTestWorker(provider, api_key, base_url, model, parent=None)
        self._test_worker = worker

        def _on_finished(success: bool, message: str) -> None:
            if self._test_worker is worker:
                self._test_worker = None
            self.connection_test_finished.emit(success, message)

        worker.result_ready.connect(_on_finished)
        _retain_worker(worker)
        worker.start()

    def cancel_test_connection(self) -> None:
        """Detach and schedule cleanup for any running connection probe worker."""
        worker = self._test_worker
        self._test_worker = None
        if worker is not None:
            try:
                from shiboken6 import isValid

                if isValid(worker):
                    try:
                        worker.result_ready.disconnect()
                    except (RuntimeError, TypeError):
                        pass
                    if not worker.isRunning():
                        worker.deleteLater()
            except (RuntimeError, ReferenceError):
                pass

