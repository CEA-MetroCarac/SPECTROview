# spectroview/settings/ui/tab_stt.py
"""STT (Speech-to-Text) settings tab: manage local TinyASR models and storage."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from spectroview.ai_features.stt.m_stt_models import (
    SUPPORTED_STT_MODELS,
    STTModelSpec,
    STTModelStatus,
)
from spectroview.ai_features.stt.m_tinyasr_engine import is_onnxruntime_available
from spectroview.i18n import (
    bind_combo_items,
    bind_text,
    bind_title,
    bind_tooltip,
    combo_data_or_text,
    on_language_changed,
    set_combo_by_data_or_text,
    tr,
)
from spectroview.view.theme import Icons, current_tokens


def _highlight_group_style() -> str:
    return (
        "QGroupBox { border: 1.5px solid #3B82F6; border-radius: 6px; margin-top: 10px; font-weight: bold; } "
        "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 4px; color: #3B82F6; }"
    )


def _format_size_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


class _STTModelCard(QFrame):
    """Row card presenting one downloadable TinyASR language pack."""

    download_requested = Signal(str)
    cancel_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, spec: STTModelSpec, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._status: Optional[STTModelStatus] = None
        self._downloading = False
        self._has_working_folder = False
        self._progress_pct = 0
        self._progress_done = 0
        self._progress_total = 0

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(self._reset_copy_link_btn)

        self.setObjectName(f"sttModelCard_{spec.lang_code}")
        self.setFrameShape(QFrame.StyledPanel)
        self._init_ui()
        self.refresh_theme_styles()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(10)

        # Compact language badge (EN / FR)
        self.lbl_badge = QLabel(self.spec.badge)
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        self.lbl_badge.setFixedSize(36, 36)
        top.addWidget(self.lbl_badge)

        # Language name + model metadata
        meta_col = QVBoxLayout()
        meta_col.setSpacing(2)

        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        self.lbl_name = QLabel()
        self.lbl_name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        name_row.addWidget(self.lbl_name)

        self.lbl_status_pill = QLabel()
        self.lbl_status_pill.setAlignment(Qt.AlignCenter)
        name_row.addWidget(self.lbl_status_pill)
        name_row.addStretch(1)
        meta_col.addLayout(name_row)

        self.lbl_details = QLabel()
        self.lbl_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        meta_col.addWidget(self.lbl_details)

        top.addLayout(meta_col, 1)

        # Action buttons
        self.btn_copy_link = QPushButton()
        self.btn_copy_link.setIcon(Icons.copy())
        self.btn_copy_link.setCursor(Qt.PointingHandCursor)
        bind_text(self.btn_copy_link, "Copy HF Link")
        bind_tooltip(
            self.btn_copy_link,
            "Copy Hugging Face link to clipboard ({url})",
            url=self.spec.huggingface_url,
        )
        self.btn_copy_link.clicked.connect(self._on_copy_link_clicked)
        top.addWidget(self.btn_copy_link)

        self.btn_download = QPushButton()
        self.btn_download.setIcon(Icons.download())
        self.btn_download.setCursor(Qt.PointingHandCursor)
        self.btn_download.clicked.connect(lambda: self.download_requested.emit(self.spec.lang_code))
        top.addWidget(self.btn_download)

        self.btn_cancel = QPushButton()
        self.btn_cancel.setIcon(Icons.close())
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        bind_text(self.btn_cancel, "Cancel")
        self.btn_cancel.clicked.connect(lambda: self.cancel_requested.emit(self.spec.lang_code))
        self.btn_cancel.setVisible(False)
        top.addWidget(self.btn_cancel)

        self.btn_delete = QPushButton()
        self.btn_delete.setIcon(Icons.trash())
        self.btn_delete.setCursor(Qt.PointingHandCursor)
        bind_text(self.btn_delete, "Remove")
        bind_tooltip(self.btn_delete, "Delete this downloaded TinyASR model from disk")
        self.btn_delete.clicked.connect(lambda: self.delete_requested.emit(self.spec.lang_code))
        self.btn_delete.setVisible(False)
        top.addWidget(self.btn_delete)

        root.addLayout(top)

        # Download progress bar + status note (visible during download)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(16)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        self.lbl_progress_note = QLabel("")
        self.lbl_progress_note.setWordWrap(True)
        self.lbl_progress_note.setVisible(False)
        root.addWidget(self.lbl_progress_note)

    def update_state(
        self,
        status: STTModelStatus,
        *,
        has_working_folder: bool,
        downloading: bool = False,
        progress_pct: int = 0,
        bytes_done: int = 0,
        total_bytes: int = 0,
        note_text: str = "",
        note_is_error: bool = False,
    ) -> None:
        self._status = status
        self._has_working_folder = has_working_folder
        self._downloading = downloading
        self._progress_pct = progress_pct
        self._progress_done = bytes_done
        self._progress_total = total_bytes

        self.lbl_name.setText(f"<b>{tr(self.spec.display_name)}</b>")
        size_text = (
            _format_size_mb(status.installed_bytes)
            if status.valid and status.installed_bytes > 0
            else f"~{self.spec.approx_size_mb:.1f} MB"
        )
        self.lbl_details.setText(
            f"TinyASR {self.spec.quantization} · {self.spec.model_id} · {size_text}"
        )

        if downloading:
            self.lbl_status_pill.setText(tr("Downloading…"))
            self.btn_download.setVisible(False)
            self.btn_cancel.setVisible(True)
            self.btn_delete.setVisible(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(max(0, min(100, int(progress_pct))))
            if total_bytes > 0:
                self.lbl_progress_note.setText(
                    f"{_format_size_mb(bytes_done)} / {_format_size_mb(total_bytes)}"
                )
                self.lbl_progress_note.setVisible(True)
            else:
                self.lbl_progress_note.setVisible(bool(note_text))
                self.lbl_progress_note.setText(note_text)
        elif status.valid:
            self.lbl_status_pill.setText(f"✓ {tr('Installed')}")
            self.btn_download.setVisible(False)
            self.btn_cancel.setVisible(False)
            self.btn_delete.setVisible(True)
            self.progress_bar.setVisible(False)
            self.lbl_progress_note.setVisible(bool(note_text))
            self.lbl_progress_note.setText(note_text)
        elif status.installed:
            self.lbl_status_pill.setText(tr("Incomplete"))
            bind_text(self.btn_download, "Download")
            bind_tooltip(self.btn_download, "Repair or re-download missing/corrupted model files")
            self.btn_download.setVisible(True)
            self.btn_download.setEnabled(has_working_folder)
            self.btn_cancel.setVisible(False)
            self.btn_delete.setVisible(True)
            self.progress_bar.setVisible(False)
            if note_text:
                self.lbl_progress_note.setText(note_text)
                self.lbl_progress_note.setVisible(True)
            else:
                self.lbl_progress_note.setText(
                    tr("Model files are incomplete or invalid. Click Download to repair.")
                )
                self.lbl_progress_note.setVisible(True)
                note_is_error = True
        else:
            self.lbl_status_pill.setText(tr("Not installed"))
            bind_text(self.btn_download, "Download")
            bind_tooltip(
                self.btn_download,
                "Download the official TinyASR INT4 model from Hugging Face",
            )
            self.btn_download.setVisible(True)
            self.btn_download.setEnabled(has_working_folder)
            self.btn_cancel.setVisible(False)
            self.btn_delete.setVisible(False)
            self.progress_bar.setVisible(False)
            self.lbl_progress_note.setVisible(bool(note_text))
            self.lbl_progress_note.setText(note_text)

        self._apply_pill_and_note_style(note_is_error=note_is_error)

    def _apply_pill_and_note_style(self, *, note_is_error: bool = False) -> None:
        tok = current_tokens()
        if self._downloading:
            fg, bg = "#FFA726", "rgba(255, 167, 38, 0.16)"
        elif self._status is not None and self._status.valid:
            fg, bg = "#1E9E5A", "rgba(30, 158, 90, 0.16)"
        elif self._status is not None and self._status.installed:
            fg, bg = "#D14343", "rgba(209, 67, 67, 0.16)"
        else:
            fg, bg = tok.text_muted, "rgba(128, 128, 128, 0.14)"

        self.lbl_status_pill.setStyleSheet(
            f"color: {fg}; background: {bg}; border: 1px solid {fg}; "
            "border-radius: 9px; padding: 1px 8px; font-size: 10px; font-weight: 600;"
        )
        note_color = "#D14343" if note_is_error else tok.text_muted
        self.lbl_progress_note.setStyleSheet(f"color: {note_color}; font-size: 11px;")

    def _on_copy_link_clicked(self) -> None:
        """Copy this model's Hugging Face URL to clipboard with brief feedback."""
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.spec.huggingface_url)
        self.btn_copy_link.setIcon(Icons.check())
        bind_text(self.btn_copy_link, "Copied!")
        bind_tooltip(self.btn_copy_link, "Copied!")
        self._copy_reset_timer.start(1500)

    def _reset_copy_link_btn(self) -> None:
        self.btn_copy_link.setIcon(Icons.copy())
        bind_text(self.btn_copy_link, "Copy HF Link")
        bind_tooltip(
            self.btn_copy_link,
            "Copy Hugging Face link to clipboard ({url})",
            url=self.spec.huggingface_url,
        )

    def refresh_theme_styles(self) -> None:
        tok = current_tokens()
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{ "
            f"background: {tok.surface}; border: 1px solid {tok.border}; border-radius: 6px; }}"
        )
        self.lbl_badge.setStyleSheet(
            f"background: {tok.surface_elevated}; color: {tok.text_primary}; "
            f"border: 1px solid {tok.border_strong}; border-radius: 6px; "
            "font-weight: bold; font-size: 12px;"
        )
        self.lbl_name.setStyleSheet(f"color: {tok.text_primary}; font-size: 13px; border: none;")
        self.lbl_details.setStyleSheet(f"color: {tok.text_muted}; font-size: 11px; border: none;")
        self._apply_pill_and_note_style(note_is_error=False)


class STTTabPage(QWidget):
    """Settings tab for managing local TinyASR Speech-to-Text models."""

    configure_working_folder_requested = Signal()

    KEYWORDS = [
        "stt", "speech", "speech-to-text", "voice", "dictation", "tinyasr", "asr",
        "mic", "microphone", "audio", "transcribe", "transcription", "offline",
        "model", "models", "download", "stt_model", "english", "french", "onnx",
        "huggingface", "hugging face", "link",
        "voix", "dictée", "parole", "modèle", "télécharger", "français", "anglais",
        "sprache", "diktat", "mikrofon", "modell", "herunterladen",
        "речь", "диктовка", "голос", "микрофон", "модель", "скачать",
        "语音", "听写", "麦克风", "模型", "下载", "离线",
    ]

    def __init__(self, vm, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.vm = vm
        self._working_folder = ""
        self._cards: Dict[str, _STTModelCard] = {}
        self._statuses: Dict[str, STTModelStatus] = {}
        self._messages: Dict[str, tuple[str, bool]] = {}
        self._init_ui()
        self._connect_vm()
        on_language_changed(self, self._retranslate_dynamic, slot_key="stt_dynamic")

    def _init_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # ── STT Models Directory Bar (mirrors AISkillsTabPage) ──────────
        self.grp_folder = QGroupBox()
        bind_title(self.grp_folder, "STT Models Directory")
        folder_layout = QHBoxLayout(self.grp_folder)
        folder_layout.setContentsMargins(8, 6, 8, 6)
        folder_layout.setSpacing(6)

        self.lbl_folder_path = QLabel("")
        self.lbl_folder_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_folder_path.setStyleSheet("font-size: 11px;")
        folder_layout.addWidget(self.lbl_folder_path, 1)

        self.btn_configure_folder = QPushButton()
        bind_text(self.btn_configure_folder, "Configure Working Folder…")
        self.btn_configure_folder.clicked.connect(self.configure_working_folder_requested.emit)
        folder_layout.addWidget(self.btn_configure_folder)

        self.btn_open_folder = QPushButton()
        bind_text(self.btn_open_folder, "Open Folder")
        self.btn_open_folder.setIcon(Icons.open())
        bind_tooltip(self.btn_open_folder, "Open the STT models folder in the system file manager")
        self.btn_open_folder.clicked.connect(self._on_open_folder)
        folder_layout.addWidget(self.btn_open_folder)

        self.btn_reload = QPushButton()
        bind_text(self.btn_reload, "Reload")
        self.btn_reload.setIcon(Icons.refresh())
        bind_tooltip(self.btn_reload, "Scan disk and re-validate installed TinyASR models")
        self.btn_reload.clicked.connect(self.refresh_models)
        folder_layout.addWidget(self.btn_reload)

        layout.addWidget(self.grp_folder)

        # ── Dictation Preferences ───────────────────────────────────────
        self.grp_prefs = QGroupBox()
        bind_title(self.grp_prefs, "Dictation Preferences")
        prefs_layout = QHBoxLayout(self.grp_prefs)
        prefs_layout.setContentsMargins(8, 8, 8, 8)
        prefs_layout.setSpacing(8)

        self.lbl_default_lang = QLabel()
        bind_text(self.lbl_default_lang, "Default language:")
        prefs_layout.addWidget(self.lbl_default_lang)

        self.cbb_stt_language = QComboBox()
        bind_combo_items(
            self.cbb_stt_language,
            [(spec.display_name, spec.lang_code) for spec in SUPPORTED_STT_MODELS],
        )
        bind_tooltip(
            self.cbb_stt_language,
            "Select the default language used for AI Chat voice dictation",
        )
        prefs_layout.addWidget(self.cbb_stt_language)

        prefs_layout.addSpacing(16)

        self.lbl_silence_timeout = QLabel()
        bind_text(self.lbl_silence_timeout, "Silence pause:")
        prefs_layout.addWidget(self.lbl_silence_timeout)

        self.spin_stt_silence = QDoubleSpinBox()
        self.spin_stt_silence.setRange(0.3, 3.0)
        self.spin_stt_silence.setSingleStep(0.1)
        self.spin_stt_silence.setDecimals(1)
        self.spin_stt_silence.setValue(0.8)
        self.spin_stt_silence.setSuffix(" s")
        bind_tooltip(
            self.spin_stt_silence,
            "Pause duration before transcribing the current speech segment automatically",
        )
        prefs_layout.addWidget(self.spin_stt_silence)

        prefs_layout.addStretch(1)
        layout.addWidget(self.grp_prefs)

        # ── Runtime Warning Banner (hidden when onnxruntime is installed) ─
        self.lbl_runtime_warn = QLabel()
        self.lbl_runtime_warn.setWordWrap(True)
        self.lbl_runtime_warn.setStyleSheet(
            "color: #FFA726; font-size: 11px; padding: 6px 8px; "
            "border: 1px solid rgba(255, 167, 38, 0.45); border-radius: 5px;"
        )
        self.lbl_runtime_warn.setVisible(not is_onnxruntime_available())
        bind_text(
            self.lbl_runtime_warn,
            "ONNX Runtime is not installed. Install it with: pip install onnxruntime",
        )
        layout.addWidget(self.lbl_runtime_warn)

        # ── Available TinyASR Models ────────────────────────────────────
        self.grp_models = QGroupBox()
        bind_title(self.grp_models, "Available TinyASR Models")
        models_layout = QVBoxLayout(self.grp_models)
        models_layout.setContentsMargins(8, 8, 8, 8)
        models_layout.setSpacing(8)

        for spec in SUPPORTED_STT_MODELS:
            card = _STTModelCard(spec, self.grp_models)
            card.download_requested.connect(self._on_download_requested)
            card.cancel_requested.connect(self._on_cancel_requested)
            card.delete_requested.connect(self._on_delete_requested)
            self._cards[spec.lang_code] = card
            models_layout.addWidget(card)

        layout.addWidget(self.grp_models)

        # ── Local & Offline Info Note ───────────────────────────────────
        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bind_text(
            self.lbl_info,
            "Models are downloaded directly from Hugging Face (TinyASR INT4 ONNX exports) "
            "and stored locally inside stt_model/. Transcription runs 100% offline on CPU — "
            "no audio ever leaves your computer. Models are not bundled with SPECTROview installers.",
        )
        self.lbl_info.setStyleSheet(
            f"color: {current_tokens().text_muted}; font-style: italic; font-size: 11px;"
        )
        layout.addWidget(self.lbl_info)

        layout.addSpacerItem(QSpacerItem(20, 10, QSizePolicy.Minimum, QSizePolicy.Expanding))

        self._scroll.setWidget(container)
        outer.addWidget(self._scroll)

    def _connect_vm(self) -> None:
        self.vm.stt_download_progress.connect(self._on_download_progress)
        self.vm.stt_download_finished.connect(self._on_download_finished)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_working_folder(self, folder: str) -> None:
        self._working_folder = (folder or "").strip()
        self.refresh_models()

    def apply_settings(self, data: dict) -> None:
        self._working_folder = (data.get("working_folder", "") or "").strip()
        set_combo_by_data_or_text(
            self.cbb_stt_language,
            str(data.get("stt_language", "en") or "en"),
        )
        try:
            silence_val = float(data.get("stt_silence_timeout", 0.8))
        except (TypeError, ValueError):
            silence_val = 0.8
        self.spin_stt_silence.setValue(max(0.3, min(3.0, silence_val)))
        self.refresh_models()

    def get_settings(self) -> dict:
        return {
            "stt_language": combo_data_or_text(self.cbb_stt_language) or "en",
            "stt_silence_timeout": round(float(self.spin_stt_silence.value()), 2),
        }

    def refresh_models(self) -> None:
        wf = self._working_folder or self.vm.settings.get_working_folder()
        self._working_folder = (wf or "").strip()
        self._update_folder_bar()
        statuses: List[STTModelStatus] = self.vm.list_stt_models(self._working_folder)
        has_folder = bool(self.vm.get_stt_model_folder(self._working_folder))
        self._statuses = {st.spec.lang_code: st for st in statuses}
        for st in statuses:
            card = self._cards.get(st.spec.lang_code)
            if card is None:
                continue
            note_text, note_err = self._messages.get(st.spec.lang_code, ("", False))
            card.update_state(
                st,
                has_working_folder=has_folder,
                downloading=self.vm.is_stt_downloading(st.spec.lang_code),
                note_text=note_text,
                note_is_error=note_err,
            )

    def highlight_search(self, query: str) -> None:
        q = (query or "").strip().lower()
        terms = (
            "stt", "speech", "voice", "dictat", "tinyasr", "asr", "mic", "audio",
            "transcri", "offline", "stt_model", "voix", "sprache", "речь", "语音",
        )
        if q and any(term in q or q in term for term in terms):
            self.grp_models.setStyleSheet(_highlight_group_style())
            self._scroll.ensureWidgetVisible(self.grp_models, 0, 30)
        else:
            self.grp_models.setStyleSheet("")

    def _on_copy_link_clicked(self) -> None:
        """Copy this model's Hugging Face URL to clipboard with brief feedback."""
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.spec.huggingface_url)
        self.btn_copy_link.setIcon(Icons.check())
        bind_text(self.btn_copy_link, "Copied!")
        bind_tooltip(self.btn_copy_link, "Copied!")
        self._copy_reset_timer.start(1500)

    def _reset_copy_link_btn(self) -> None:
        self.btn_copy_link.setIcon(Icons.copy())
        bind_text(self.btn_copy_link, "Copy HF Link")
        bind_tooltip(
            self.btn_copy_link,
            "Copy Hugging Face link to clipboard ({url})",
            url=self.spec.huggingface_url,
        )

    def refresh_theme_styles(self) -> None:
        muted = current_tokens().text_muted
        self.lbl_info.setStyleSheet(f"color: {muted}; font-style: italic; font-size: 11px;")
        self._update_folder_bar()
        for card in self._cards.values():
            card.refresh_theme_styles()

    # ------------------------------------------------------------------
    # Internal Helpers & Slots
    # ------------------------------------------------------------------

    def _update_folder_bar(self) -> None:
        stt_dir = self.vm.get_stt_model_folder(self._working_folder)
        has_folder = bool(stt_dir)
        self.btn_configure_folder.setVisible(not has_folder)
        self.btn_open_folder.setEnabled(has_folder)
        if has_folder:
            self.lbl_folder_path.setText(stt_dir)
            self.lbl_folder_path.setStyleSheet(
                f"color: {current_tokens().text_secondary}; font-size: 11px;"
            )
        else:
            self.lbl_folder_path.setText(
                tr("No Working Folder configured. Set one in General to store STT models.")
            )
            self.lbl_folder_path.setStyleSheet("color: #FFA726; font-size: 11px;")

    def _retranslate_dynamic(self) -> None:
        self._update_folder_bar()
        self.refresh_models()

    def _on_open_folder(self) -> None:
        stt_dir = self.vm.get_stt_model_folder(self._working_folder)
        if not stt_dir:
            return
        os.makedirs(stt_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(stt_dir))

    def _on_download_requested(self, lang_code: str) -> None:
        self._messages.pop(lang_code, None)
        started = self.vm.download_stt_model(lang_code, working_folder=self._working_folder)
        if started:
            status = self._statuses.get(lang_code)
            card = self._cards.get(lang_code)
            if status is not None and card is not None:
                card.update_state(
                    status,
                    has_working_folder=True,
                    downloading=True,
                    progress_pct=0,
                    note_text=tr("Connecting to Hugging Face…"),
                )

    def _on_cancel_requested(self, lang_code: str) -> None:
        self.vm.cancel_stt_download(lang_code)
        self._messages[lang_code] = (tr("Download cancelled."), False)
        self.refresh_models()

    def _on_download_progress(
        self, lang_code: str, percent: int, bytes_done: int, total_bytes: int
    ) -> None:
        status = self._statuses.get(lang_code)
        card = self._cards.get(lang_code)
        if status is None or card is None:
            return
        card.update_state(
            status,
            has_working_folder=bool(self.vm.get_stt_model_folder(self._working_folder)),
            downloading=True,
            progress_pct=percent,
            bytes_done=bytes_done,
            total_bytes=total_bytes,
        )

    def _on_download_finished(self, lang_code: str, success: bool, message: str) -> None:
        self._messages[lang_code] = (message, not success)
        self.refresh_models()

    def _on_delete_requested(self, lang_code: str) -> None:
        card = self._cards.get(lang_code)
        if card is None:
            return
        ans = QMessageBox.question(
            self,
            tr("Remove TinyASR Model"),
            tr(
                "Remove the downloaded {language} TinyASR model ({model_id}) from disk?",
                language=tr(card.spec.display_name),
                model_id=card.spec.model_id,
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        try:
            self.vm.delete_stt_model(lang_code, working_folder=self._working_folder)
            self._messages.pop(lang_code, None)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Remove Model Failed"), str(exc))
        self.refresh_models()
