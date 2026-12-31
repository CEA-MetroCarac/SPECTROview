# spectroview/welcome/ui/v_welcome_dialog.py
"""Shared themed host dialog uniting First-Run Onboarding and What's New."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEvent, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QDialog, QStackedWidget, QVBoxLayout, QWidget

from spectroview import VERSION, get_app_icon
from spectroview.i18n import bind_window_title
from spectroview.welcome.m_welcome_state import WelcomeMode
from spectroview.welcome.m_whats_new import ReleaseNotes
from spectroview.welcome.ui.v_onboarding_view import VOnboardingView
from spectroview.welcome.ui.v_whats_new_view import VWhatsNewView
from spectroview.welcome.vm_welcome import VMWelcome


class VWelcomeDialog(QDialog):
    """Unified modal dialog hosting Onboarding and version-aware What's New views."""

    theme_selected = Signal(str)
    language_selected = Signal(str)
    settings_applied = Signal()
    action_requested = Signal(dict)

    def __init__(
        self,
        vm: VMWelcome,
        *,
        mode: WelcomeMode = WelcomeMode.ONBOARDING,
        current_version: str = VERSION,
        release: Optional[ReleaseNotes] = None,
        is_startup: bool = False,
        is_legacy_upgrade: bool = False,
        start_step: int = 0,
        follow_up_mode: WelcomeMode = WelcomeMode.NONE,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.vm = vm
        self._current_version = str(current_version or VERSION).strip()
        self._is_startup = bool(is_startup)
        self._is_legacy_upgrade = bool(is_legacy_upgrade)
        self._mode = mode if mode != WelcomeMode.NONE else WelcomeMode.WHATS_NEW
        self._follow_up_mode = follow_up_mode
        self._completed_normally = False
        self._refreshing_theme = False
        self._initializing = True
        self._initial_style_applied = False

        self._initial_theme = self.vm.settings.get_theme()
        self._initial_language = self.vm.settings.get_language()

        self.setWindowIcon(get_app_icon())
        self.setModal(True)
        self._apply_responsive_size()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._stack = QStackedWidget(self)
        self.onboarding_view = VOnboardingView(self)
        self.whats_new_view = VWhatsNewView(
            repository=self.vm.repository,
            release=release,
            current_version=self._current_version,
            parent=self,
        )
        self._stack.addWidget(self.onboarding_view)
        self._stack.addWidget(self.whats_new_view)
        layout.addWidget(self._stack)

        self._connect_signals()

        initial_data = self.vm.load_initial_data()
        self.onboarding_view.apply_initial_data(initial_data, start_step=start_step)
        self.whats_new_view.set_chain_to_onboarding(
            self._mode == WelcomeMode.WHATS_NEW
            and self._follow_up_mode == WelcomeMode.ONBOARDING
        )
        self.set_mode(self._mode, is_startup=self._is_startup)
        self._initializing = False

    def _apply_responsive_size(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        target_w, target_h = 940, 640
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = max(720, min(target_w, avail.width() - 60))
            target_h = max(520, min(target_h, avail.height() - 60))
        self.resize(target_w, target_h)
        self.setMinimumSize(min(720, target_w), min(520, target_h))

    @property
    def mode(self) -> WelcomeMode:
        return self._mode

    def set_mode(
        self,
        mode: WelcomeMode,
        *,
        is_startup: Optional[bool] = None,
        release: Optional[ReleaseNotes] = None,
    ) -> None:
        """Switch between ``ONBOARDING`` and ``WHATS_NEW`` within the shared dialog."""
        if mode == WelcomeMode.NONE:
            return
        self._mode = mode
        if is_startup is not None:
            self._is_startup = bool(is_startup)
        if mode == WelcomeMode.ONBOARDING:
            bind_window_title(self, "Welcome to SPECTROview — Setup Guide")
            self._stack.setCurrentWidget(self.onboarding_view)
        else:
            if release is not None:
                self.whats_new_view.set_release(release)
            bind_window_title(self, "What's New in SPECTROview")
            self._stack.setCurrentWidget(self.whats_new_view)

    def _connect_signals(self) -> None:
        # Onboarding signals
        self.onboarding_view.theme_preview_requested.connect(self.theme_selected.emit)
        self.onboarding_view.language_preview_requested.connect(self.language_selected.emit)
        self.onboarding_view.working_folder_selected.connect(self.vm.apply_working_folder)
        self.onboarding_view.test_connection_requested.connect(self.vm.test_ai_connection)
        self.onboarding_view.step_changed.connect(self._on_onboarding_step_changed)
        self.onboarding_view.finish_requested.connect(self._on_onboarding_finished)
        self.onboarding_view.skip_requested.connect(self._on_onboarding_skipped)
        self.onboarding_view.quick_action_requested.connect(self._on_quick_action)

        # What's New signals
        self.whats_new_view.continue_requested.connect(self._on_whats_new_continued)
        self.whats_new_view.switch_to_onboarding_requested.connect(
            self._on_switch_to_onboarding
        )
        self.whats_new_view.action_requested.connect(self._on_whats_new_action)

        # ViewModel signals
        self.vm.working_folder_restored.connect(
            self.onboarding_view.set_working_folder_restored
        )
        self.vm.connection_test_finished.connect(
            self.onboarding_view.set_connection_test_result
        )
        self.finished.connect(self._cleanup_workers)

    # ── Onboarding handlers ───────────────────────────────────────────────
    def _on_onboarding_step_changed(self, step: int) -> None:
        if self._initializing or self._mode != WelcomeMode.ONBOARDING:
            return
        self.vm.record_progress_step(step, is_startup=self._is_startup)

    def _on_onboarding_finished(self, data: dict) -> None:
        self._completed_normally = True
        self.vm.save_onboarding_choices(
            data,
            current_version=self._current_version,
            last_step=self.onboarding_view.current_step,
        )
        self.settings_applied.emit()
        self.accept()

    def _on_onboarding_skipped(self) -> None:
        self._handle_onboarding_dismiss()
        self.reject()

    def _handle_onboarding_dismiss(self) -> None:
        if self._completed_normally:
            return
        self._completed_normally = True
        choices = self.onboarding_view.collect_choices()
        if self._is_startup:
            self.vm.skip_onboarding(
                self._current_version,
                last_step=self.onboarding_view.current_step,
                language=choices["language"],
                theme=choices["theme"],
                is_reopened=False,
            )
            self.settings_applied.emit()
        else:
            # Reopened Setup Guide dismissed via X/Skip: roll back live previews.
            if self.vm.settings.get_theme() != self._initial_theme:
                self.theme_selected.emit(self._initial_theme)
            if self.vm.settings.get_language() != self._initial_language:
                self.language_selected.emit(self._initial_language)
            self.vm.skip_onboarding(self._current_version, is_reopened=True)

    def _on_quick_action(self, action: dict) -> None:
        self._completed_normally = True
        self.vm.save_onboarding_choices(
            self.onboarding_view.collect_choices(),
            current_version=self._current_version,
            last_step=self.onboarding_view.current_step,
        )
        self.settings_applied.emit()
        self.action_requested.emit(dict(action))
        self.accept()

    # ── What's New handlers ───────────────────────────────────────────────
    def _acknowledge_current_release(
        self,
        *,
        set_last_launched: bool = True,
        mark_onboarding_skipped: bool = False,
    ) -> None:
        rel = self.whats_new_view.current_release
        rel_ver = rel.version if rel is not None else self._current_version
        self.vm.acknowledge_whats_new(
            self._current_version,
            release_version=rel_ver,
            is_legacy_upgrade=self._is_legacy_upgrade,
            set_last_launched=set_last_launched,
            mark_onboarding_skipped=mark_onboarding_skipped,
        )

    def _on_whats_new_continued(self) -> None:
        if self._follow_up_mode == WelcomeMode.ONBOARDING:
            self._follow_up_mode = WelcomeMode.NONE
            self.whats_new_view.set_chain_to_onboarding(False)
            self._acknowledge_current_release(
                set_last_launched=False,
                mark_onboarding_skipped=False,
            )
            self._is_legacy_upgrade = False
            self._initial_theme = self.vm.settings.get_theme()
            self._initial_language = self.vm.settings.get_language()
            self._initializing = True
            try:
                self.onboarding_view.apply_initial_data(
                    self.vm.load_initial_data(), start_step=0
                )
            finally:
                self._initializing = False
            self.vm.record_progress_step(0, is_startup=self._is_startup)
            self.set_mode(WelcomeMode.ONBOARDING, is_startup=self._is_startup)
            return
        self._completed_normally = True
        self._acknowledge_current_release(
            set_last_launched=True,
            mark_onboarding_skipped=False,
        )
        self.accept()

    def _on_whats_new_action(self, action: dict) -> None:
        self._completed_normally = True
        self._acknowledge_current_release(
            mark_onboarding_skipped=(self._follow_up_mode == WelcomeMode.ONBOARDING),
        )
        self.action_requested.emit(dict(action))
        self.accept()

    def _on_switch_to_onboarding(self) -> None:
        self._follow_up_mode = WelcomeMode.NONE
        self.whats_new_view.set_chain_to_onboarding(False)
        self._acknowledge_current_release()
        self._is_legacy_upgrade = False
        self._initial_theme = self.vm.settings.get_theme()
        self._initial_language = self.vm.settings.get_language()
        self.onboarding_view.apply_initial_data(self.vm.load_initial_data(), start_step=0)
        self.set_mode(WelcomeMode.ONBOARDING, is_startup=False)

    # ── Close / Lifecycle / Theme ─────────────────────────────────────────
    def reject(self) -> None:
        if not self._completed_normally:
            if self._mode == WelcomeMode.ONBOARDING:
                self._handle_onboarding_dismiss()
            else:
                self._completed_normally = True
                self._acknowledge_current_release(
                    mark_onboarding_skipped=(
                        self._follow_up_mode == WelcomeMode.ONBOARDING
                    ),
                )
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._completed_normally:
            if self._mode == WelcomeMode.ONBOARDING:
                self._handle_onboarding_dismiss()
            else:
                self._completed_normally = True
                self._acknowledge_current_release(
                    mark_onboarding_skipped=(
                        self._follow_up_mode == WelcomeMode.ONBOARDING
                    ),
                )
        super().closeEvent(event)

    def _cleanup_workers(self, *_args) -> None:
        self.vm.cancel_workers()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_style_applied:
            self._initial_style_applied = True
            self.refresh_theme_styles()

    def refresh_theme_styles(self) -> None:
        self.onboarding_view.refresh_theme_styles()
        self.whats_new_view.refresh_theme_styles()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.PaletteChange
            and not getattr(self, "_refreshing_theme", False)
        ):
            self._refreshing_theme = True
            try:
                self.refresh_theme_styles()
            finally:
                self._refreshing_theme = False
