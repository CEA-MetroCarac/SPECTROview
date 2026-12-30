"""
spectroview/ai_agent/v_chat_panel.py
--------------------------------
View layer: Standalone AI Chat window.

Opens as an independent top-level window from the toolbar button so users
can query their data from any workspace tab and position it freely (even
on a secondary monitor).

UI layout

MVVM contract
-------------
This file imports VMChat but NEVER imports any other ViewModel.
All data comes in through signals; all actions go out through method calls.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Optional, Dict, List

import pandas as pd
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QScrollArea, QFrame, QComboBox, QSizePolicy,
    QApplication, QInputDialog, QMessageBox,
    QPlainTextEdit
)
from PySide6.QtCore import Qt, Signal, QTimer, QSize, QThread, QObject
from PySide6.QtGui import QFont, QKeyEvent, QTextCursor

from spectroview import get_app_icon
from spectroview.view.theme import Icons, current_tokens
from spectroview.model.m_settings import MSettings
from spectroview.i18n import (
    bind_placeholder,
    bind_plural_text,
    bind_text,
    bind_tooltip,
    bind_window_title,
    get_language,
    on_language_changed,
    tr,
    tr_plural,
)
from spectroview.ai_agent.vm_chat import VMChat, ChatResult
from spectroview.ai_agent.stt.m_stt_models import SUPPORTED_STT_MODELS, get_model_spec
from spectroview.ai_agent.stt.v_audio_waveform import VAudioWaveformWidget
from spectroview.ai_agent.stt.vm_stt import VMSTT
from spectroview.ai_agent.m_llm_client import (
    ANTHROPIC_AVAILABLE, API_PROVIDERS, LLMClient, OPENAI_AVAILABLE, OLLAMA_AVAILABLE,
)
from spectroview.ai_agent.v_history_dialog import VHistoryDialog
from spectroview.ai_agent.v_chat_widgets import (
    _AgentStepsSection,
    _MarkdownView,
)


# ═══════════════════════════════════════════════════════════════════════════
# Helper widgets
# ═══════════════════════════════════════════════════════════════════════════


def _preview(text: str, limit: int = 80) -> str:
    """One-line, length-capped excerpt used in reply banners."""
    flat = text.replace("\n", " ")
    return flat[:limit] + "..." if len(flat) > limit else flat


class _MessageCard(QFrame):
    """A single chat message card with Markdown rendering, tool activity, and actions."""

    reply_clicked = Signal(str) # emits the raw text when reply is clicked
    graph_citation_clicked = Signal(int)

    def __init__(self, text: str, role: str, timestamp: str = "", parent=None) -> None:
        super().__init__(parent)
        self._role = role
        self._raw_text = text or ""
        self._final_text = text or ""
        self._reply_msg_index: Optional[int] = None
        self.steps_section: Optional[_AgentStepsSection] = None
        self._steps_divider: Optional[QFrame] = None
        self.setObjectName(f"card_{role}")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        # Header: Role, Timestamp, Actions
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)

        role_label = QLabel()
        if role == "user":
            bind_text(role_label, "You")
        elif role == "error":
            bind_text(role_label, "Error")
        else:
            bind_text(role_label, "SPECTROview AI Agent")
        role_font = QFont()
        role_font.setBold(True)
        role_font.setPointSize(10)
        role_label.setFont(role_font)
        header_layout.addWidget(role_label)

        self._ts_label: Optional[QLabel] = None
        if timestamp:
            self._ts_label = QLabel(timestamp)
            header_layout.addWidget(self._ts_label)
            
        header_layout.addStretch()

        self._btn_reply: Optional[QPushButton] = None
        if role == "assistant":
            self._btn_reply = QPushButton()
            bind_text(self._btn_reply, "Reply")
            bind_tooltip(self._btn_reply, "Reply to this message")
            self._btn_reply.setCursor(Qt.PointingHandCursor)
            self._btn_reply.clicked.connect(lambda: self.reply_clicked.emit(self._raw_text))
            header_layout.addWidget(self._btn_reply)

        self._btn_copy = QPushButton()
        bind_text(self._btn_copy, "Copy")
        bind_tooltip(self._btn_copy, "Copy message text")
        self._btn_copy.setCursor(Qt.PointingHandCursor)
        self._btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(self._raw_text))
        header_layout.addWidget(self._btn_copy)

        layout.addLayout(header_layout)

        # Content
        if role == "user":
            self.content_view = QLabel(self._final_text)
            self.content_view.setWordWrap(True)
            self.content_view.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.content_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            self.content_view.setMinimumWidth(10)
            layout.addWidget(self.content_view)
        elif role == "assistant":
            self.steps_section = _AgentStepsSection(self)
            self.steps_section.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
            layout.addWidget(self.steps_section)

            self._steps_divider = QFrame(self)
            self._steps_divider.setObjectName("chatStepsDivider")
            self._steps_divider.setFrameShape(QFrame.HLine)
            self._steps_divider.setFixedHeight(1)
            self._steps_divider.hide()
            layout.addWidget(self._steps_divider)

            self.content_view = _MarkdownView(self, is_muted=False)
            self.content_view.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
            layout.addWidget(self.content_view)
            self.set_text(self._final_text)
        else:
            self.content_view = _MarkdownView(self, is_muted=False)
            self.content_view.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
            self.content_view.set_markdown(self._final_text)
            layout.addWidget(self.content_view)

        self.setMinimumWidth(10)
        self.apply_theme()

    @property
    def current_streaming_text(self) -> str:
        """The active turn's final-answer Markdown (excludes promoted step narrations)."""
        return self._final_text

    def apply_theme(self) -> None:
        """Refresh card background fallback, timestamp, action labels, icons, steps, and Markdown colors."""
        tok = current_tokens()
        app = QApplication.instance()
        has_qss = bool(app is not None and app.styleSheet())
        if has_qss:
            self.setStyleSheet("")
        else:
            if self._role == "user":
                bg, border = tok.card_user_bg, tok.card_user_border
            elif self._role == "error":
                bg, border = tok.error_tint, tok.error
            else:
                bg, border = tok.card_assistant_bg, tok.card_assistant_border
            self.setStyleSheet(
                f"QFrame#card_{self._role} {{ background: {bg}; "
                f"border: 1px solid {border}; border-radius: 6px; }}"
            )
        if self._ts_label is not None:
            self._ts_label.setStyleSheet(f"color: {tok.text_muted}; font-size: 10px;")
        if self._btn_reply is not None:
            self._btn_reply.setIcon(Icons.reply(size=13))
            self._btn_reply.setStyleSheet(
                f"color: {tok.accent}; border: none; font-size: 10px; font-weight: bold; background: transparent;"
            )
        if self._btn_copy is not None:
            self._btn_copy.setIcon(Icons.copy(size=13))
            self._btn_copy.setStyleSheet(
                f"color: {tok.text_muted}; border: none; font-size: 10px; background: transparent;"
            )
        if self.steps_section is not None:
            self.steps_section.apply_theme()
        if self._steps_divider is not None:
            if has_qss:
                self._steps_divider.setStyleSheet("")
            else:
                self._steps_divider.setStyleSheet(
                    f"background: {tok.border_subtle}; border: none;"
                )
        if isinstance(self.content_view, _MarkdownView):
            self.content_view.apply_theme()

    def _sync_layout_state(self) -> None:
        """Keep divider, empty answer view, and Copy text consistent with step state."""
        if self._role != "assistant":
            self._raw_text = self._final_text
            return
        has_steps = self.steps_section is not None and self.steps_section.has_steps()
        has_final = bool(self._final_text.strip())
        self.content_view.setVisible(has_final or not has_steps)
        if self._steps_divider is not None:
            self._steps_divider.setVisible(has_steps and has_final)
        if has_final:
            self._raw_text = self._final_text
        elif has_steps and self.steps_section is not None:
            self._raw_text = "\n\n".join(self.steps_section.narration_texts())
        else:
            self._raw_text = ""

    def set_text(self, text: str) -> None:
        self._final_text = text or ""
        if self._role == "user":
            self.content_view.setText(self._final_text)
        elif isinstance(self.content_view, _MarkdownView):
            self.content_view.set_markdown(self._final_text)
        self._sync_layout_state()

    def promote_streaming_to_step(self, text: str) -> None:
        """Move an intermediate turn's narration into the collapsible steps timeline."""
        if self.steps_section is None:
            return
        if text and text.strip():
            self.steps_section.add_narration(text)
        self._final_text = ""
        if isinstance(self.content_view, _MarkdownView):
            self.content_view.set_markdown("")
        self._sync_layout_state()

    def start_tool_call(self, call_id: str, name: str, arguments: Any) -> None:
        if self.steps_section is not None:
            self.steps_section.start_tool_call(call_id, name, arguments)
            self._sync_layout_state()

    def finish_tool_call(
        self,
        call_id: str,
        name: str,
        arguments: Any,
        result_text: str,
        is_error: bool,
        duration_ms: Optional[int],
    ) -> None:
        if self.steps_section is not None:
            self.steps_section.finish_tool_call(
                call_id, name, arguments, result_text, is_error, duration_ms
            )
            self._sync_layout_state()

    def finalize_steps(self, cancelled: bool = False) -> None:
        if self.steps_section is not None:
            self.steps_section.mark_all_finished(cancelled=cancelled)
            self._sync_layout_state()

    def set_token_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        if self.steps_section is not None:
            self.steps_section.set_token_usage(usage)
            self._sync_layout_state()

    def has_content(self) -> bool:
        """True if the card holds final text, narration steps, or tool calls."""
        if self._raw_text.strip():
            return True
        return self.steps_section is not None and self.steps_section.has_steps()


class _ThinkingDots(QLabel):
    """Animated '...' label shown while the LLM is thinking."""

    def __init__(self, parent=None) -> None:
        super().__init__(f"{tr('Thinking')} .", parent)
        self.setObjectName("chatThinkingDots")
        self._dots = 1
        self._use_default_prefix = True
        self._text_prefix = tr("Thinking")
        self._timer = QTimer(self)
        self._timer.setInterval(400)
        self._timer.timeout.connect(self._tick)
        self.setStyleSheet("font-style: italic; padding: 2px 6px;")
        on_language_changed(self, self._retranslate_thinking)

    def start(self, text_prefix: Optional[str] = None):
        if text_prefix is None:
            self._use_default_prefix = True
            self._text_prefix = tr("Thinking")
        else:
            self._use_default_prefix = False
            self._text_prefix = text_prefix
        self._dots = 1
        self._timer.start()
        self.show()

    def stop(self):
        self._timer.stop()
        self.hide()

    def _retranslate_thinking(self):
        if self._use_default_prefix:
            self._text_prefix = tr("Thinking")
            self.setText(f"{self._text_prefix} {'.' * self._dots}")

    def _tick(self):
        self._dots = (self._dots % 3) + 1
        self.setText(f"{self._text_prefix} {'.' * self._dots}")


class _ChatLineEdit(QPlainTextEdit):
    """A QPlainTextEdit that emits ``send_requested`` on Enter / Return (Shift+Enter adds newline)
    and dynamically resizes its height based on its content."""

    send_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._min_height = 30
        self._max_height = 140
        self.document().setDocumentMargin(2)
        self.setFixedHeight(self._min_height)
        self.textChanged.connect(self._adjust_height)
        self.document().documentLayout().documentSizeChanged.connect(
            self._on_document_size_changed
        )

    def _on_document_size_changed(self, _size) -> None:
        self._adjust_height()

    def _adjust_height(self) -> None:
        doc = self.document()
        # QPlainTextDocumentLayout reports document height in visual (wrapped) lines.
        doc_lines = int(math.ceil(doc.size().height()))
        if doc_lines <= 0:
            lines = 0
            for i in range(self.blockCount()):
                block = doc.findBlockByNumber(i)
                layout = block.layout()
                if layout is not None and layout.lineCount() > 0:
                    lines += layout.lineCount()
                else:
                    lines += 1
        else:
            lines = doc_lines
        lines = max(1, lines)
        line_height = self.fontMetrics().lineSpacing()
        total_height = lines * line_height + 10
        new_height = max(self._min_height, min(total_height, self._max_height))
        if self.height() != new_height:
            self.setFixedHeight(new_height)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._adjust_height()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if event.modifiers() & Qt.ShiftModifier:
                super().keyPressEvent(event)
            else:
                event.accept()
                self.send_requested.emit()
        else:
            super().keyPressEvent(event)


class _ComposerFrame(QFrame):
    """Card frame hosting the prompt composer that focuses the editor on click."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.editor: Optional[QWidget] = None

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        if self.editor is not None and self.editor.isEnabled():
            self.editor.setFocus()


# ═══════════════════════════════════════════════════════════════════════════
# Main floating dialog
# ═══════════════════════════════════════════════════════════════════════════

# Provider entries shown in the combobox (Ollama first)
_PROVIDER_ENTRIES = ["Ollama (local)"] + list(API_PROVIDERS.keys())
# Map display name → internal provider key
_DISPLAY_TO_PROVIDER = {
    "Ollama (local)": "Ollama",
    **{k: k for k in API_PROVIDERS.keys()},
}
_PROVIDER_TO_DISPLAY = {v: k for k, v in _DISPLAY_TO_PROVIDER.items()}


class _StatusWorker(QThread):
    """Background worker to probe provider availability and fetch model list
    without blocking the Qt main thread."""
    status_ready = Signal(str, bool, list)  # provider_key, is_available, models

    def __init__(
        self,
        vm: VMChat,
        provider_key: str,
        parent: Optional[QObject] = None,
        force_refresh: bool = False,
    ) -> None:
        super().__init__(parent)
        self.vm = vm
        self.provider_key = provider_key
        self.force_refresh = force_refresh

    def run(self) -> None:
        try:
            available = self.vm.is_available()
            models = list(self.vm.get_models(force_refresh=self.force_refresh)) if available else []
        except Exception:
            available = False
            models = []
        self.status_ready.emit(self.provider_key, available, models)


class VChatPanel(QWidget):
    """Standalone AI Chat window — opened from the main toolbar button.

    Signals
    -------
    plot_requested(dict)
        Emitted when the AI suggests a plot.  The dict contains keys
        compatible with ``VWorkspaceGraphs`` plot configuration.
    close_requested()
        Emitted when the chat window is closed.
    """

    plot_requested = Signal(dict)
    close_requested = Signal()
    graph_citation_clicked = Signal(int)
    open_stt_settings_requested = Signal()

    def __init__(self, parent=None, application_api: Optional[Any] = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.Window)
        self.setWindowIcon(get_app_icon())
        bind_window_title(self, "SPECTROview AI Agent")
        self.setMinimumSize(340, 420)
        self.resize(520, 760)

        self.vm = VMChat(self, application_api=application_api)
        self._settings = MSettings()
        self._active_card: Optional[_MessageCard] = None  # streaming target
        self._reply_to_index: Optional[int] = None
        self._stt = VMSTT(self, settings=self._settings)
        self._stt_state = "idle"
        self._stt_elapsed_sec = 0
        self._stt_partial_start: Optional[int] = None
        self._stt_partial_len: int = 0
        self._stt_updating_input: bool = False
        self._last_mic_ui_key: Optional[tuple] = None
        self._status_worker: Optional[_StatusWorker] = None
        self._status_state: Optional[tuple] = None

        # Streaming re-render throttle: markdown parsing + HTML re-layout
        # is too expensive to redo on every single streamed token, so
        # fragments are buffered and flushed at a capped rate instead.
        self._stream_buffer: str = ""
        self._chunk_flush_timer = QTimer(self)
        self._chunk_flush_timer.setSingleShot(True)
        self._chunk_flush_timer.timeout.connect(self._flush_chunk_buffer)

        self._build_ui()
        self._connect_signals()
        self._load_settings()          # restore persisted provider/key
        on_language_changed(self, self._retranslate_panel)
        self._refresh_status()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Header bar ──────────────────────────────────────────────
        header = self._make_header()
        root.addWidget(header)

        # ── Chat scroll area ────────────────────────────────────────
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.messages_container = QWidget()
        self.messages_layout = QVBoxLayout(self.messages_container)
        self.messages_layout.setContentsMargins(4, 4, 4, 4)
        self.messages_layout.setSpacing(4)
        self.messages_layout.addStretch()   # pushes messages to top initially

        self.scroll_area.setWidget(self.messages_container)
        root.addWidget(self.scroll_area, stretch=1)

        # ── Scroll-to-bottom floating button ──────────────────────────
        # Shown only once the user has scrolled away from the bottom
        # while a response streams in below the visible area.
        self.btn_scroll_to_bottom = QPushButton("↓", self.scroll_area)
        self.btn_scroll_to_bottom.setObjectName("scrollToBottomBtn")
        self.btn_scroll_to_bottom.setFixedSize(32, 32)
        self.btn_scroll_to_bottom.setCursor(Qt.PointingHandCursor)
        bind_tooltip(self.btn_scroll_to_bottom, "Scroll to bottom")
        self.btn_scroll_to_bottom.clicked.connect(self._on_scroll_to_bottom_clicked)
        self.btn_scroll_to_bottom.hide()
        self.scroll_area.verticalScrollBar().valueChanged.connect(
            self._update_scroll_to_bottom_visibility
        )
        self.scroll_area.verticalScrollBar().rangeChanged.connect(
            self._update_scroll_to_bottom_visibility
        )

        # ── Thinking dots ───────────────────────────────────────────
        self.thinking_dots = _ThinkingDots(self)
        root.addWidget(self.thinking_dots)
        self.thinking_dots.hide()

        # ── Transient notice banner (e.g. closed/missing graph citation) ──
        self.lbl_notice = QLabel(self)
        self.lbl_notice.setObjectName("chatNoticeBanner")
        self.lbl_notice.setWordWrap(True)
        self.lbl_notice.hide()
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self.lbl_notice.hide)
        self._apply_notice_theme()
        root.addWidget(self.lbl_notice)

        # ── Input Area ──────────────────────────────────────────────
        self.input_container = QWidget()
        self.input_container.setObjectName("chatComposerContainer")
        input_vbox = QVBoxLayout(self.input_container)
        input_vbox.setContentsMargins(4, 2, 4, 4)
        input_vbox.setSpacing(2)

        self.reply_preview = self._make_reply_preview()
        self.reply_preview.hide()
        input_vbox.addWidget(self.reply_preview)

        composer_frame = self._make_composer()
        input_vbox.addWidget(composer_frame)

        root.addWidget(self.input_container)

    def _make_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("chatHeader")
        header.setFixedHeight(36)

        main_layout = QHBoxLayout(header)
        main_layout.setContentsMargins(6, 2, 6, 2)
        main_layout.setSpacing(4)

        # Retained as internal attributes for signal compatibility without polluting the header UI
        self.lbl_status = QLabel("")
        self.lbl_no_data = QLabel("")

        # ── Conversation title (stretches to take available width) ───
        self.edit_title = QLineEdit()
        self.edit_title.setObjectName("chatTitleEdit")
        bind_placeholder(self.edit_title, "New Conversation")
        self.edit_title.setStyleSheet("font-size: 13px; font-weight: bold; padding: 2px 6px; border-radius: 4px;")
        self.edit_title.editingFinished.connect(self._on_title_edited)
        main_layout.addWidget(self.edit_title, stretch=1)

        # ── Action buttons in the same line ─────────────────────────
        self.btn_history = QPushButton("")
        self.btn_history.setObjectName("btn_history")
        self.btn_history.setIcon(Icons.history(size=16))
        self.btn_history.setIconSize(QSize(16, 16))
        self.btn_history.setFixedSize(28, 28)
        bind_tooltip(self.btn_history, "Chat History")

        self.btn_new_chat = QPushButton("")
        self.btn_new_chat.setObjectName("btn_new_chat")
        self.btn_new_chat.setIcon(Icons.plus(size=16))
        self.btn_new_chat.setIconSize(QSize(16, 16))
        self.btn_new_chat.setFixedSize(28, 28)
        bind_tooltip(self.btn_new_chat, "New Chat")

        self.btn_clear = QPushButton("")
        self.btn_clear.setObjectName("btn_clear")
        self.btn_clear.setIcon(Icons.trash(size=16))
        self.btn_clear.setIconSize(QSize(16, 16))
        self.btn_clear.setFixedSize(28, 28)
        bind_tooltip(self.btn_clear, "Clear Chat")

        for btn in (self.btn_history, self.btn_new_chat, self.btn_clear):
            btn.setCursor(Qt.PointingHandCursor)
            main_layout.addWidget(btn)

        return header

    def _make_reply_preview(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("replyPreview")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(6, 3, 6, 3)

        self.lbl_reply_text = QLabel()
        self.lbl_reply_text.setStyleSheet("font-size: 11px;")
        self.lbl_reply_text.setWordWrap(True)
        layout.addWidget(self.lbl_reply_text, stretch=1)
        
        self._btn_reply_close = QPushButton("")
        self._btn_reply_close.setIcon(Icons.close(size=12))
        self._btn_reply_close.setFixedSize(20, 20)
        self._btn_reply_close.setCursor(Qt.PointingHandCursor)
        self._btn_reply_close.setStyleSheet("QPushButton { background: transparent; border: none; }")
        self._btn_reply_close.clicked.connect(self._clear_reply_state)
        layout.addWidget(self._btn_reply_close)
        
        return frame

    def _apply_composer_theme(self) -> None:
        """Let Modern themes style #chatComposerFrame via QSS; apply fallback in Classic themes."""
        app = QApplication.instance()
        if app is not None and app.styleSheet():
            self.composer_frame.setStyleSheet("")
        else:
            tok = current_tokens()
            self.composer_frame.setStyleSheet(
                f"QFrame#chatComposerFrame {{ background: {tok.surface}; border: 1px solid {tok.border_strong}; border-radius: 6px; }}"
            )

    def _make_composer(self) -> QFrame:
        """Create the modern composer frame embedding the text input,
        provider & model selectors, voice dictation, and send/stop button."""
        self.composer_frame = _ComposerFrame()
        self.composer_frame.setObjectName("chatComposerFrame")
        self._apply_composer_theme()

        composer_layout = QVBoxLayout(self.composer_frame)
        composer_layout.setContentsMargins(6, 4, 6, 4)
        composer_layout.setSpacing(2)

        # Auto-resizing multi-line text input (always enabled so users can compose prompts)
        self.edit_input = _ChatLineEdit()
        self.edit_input.setObjectName("chatComposerInput")
        bind_placeholder(self.edit_input, "Ask a question about your data…")
        self.edit_input.setStyleSheet("""
            QPlainTextEdit, QTextEdit {
                border: none;
                background: transparent;
                padding: 0px;
            }
        """)
        font = self.edit_input.font()
        font.setPointSize(max(10, font.pointSize()))
        self.edit_input.setFont(font)
        self.composer_frame.editor = self.edit_input
        composer_layout.addWidget(self.edit_input)

        # Collapsible live dictation bar (waveform + state + stop button)
        self.dictation_bar = QFrame(self.composer_frame)
        self.dictation_bar.setObjectName("chatDictationBar")
        self.dictation_bar.setFixedHeight(30)
        dict_layout = QHBoxLayout(self.dictation_bar)
        dict_layout.setContentsMargins(6, 2, 4, 2)
        dict_layout.setSpacing(6)

        self.lbl_stt_dot = QLabel("●")
        self.lbl_stt_dot.setObjectName("lbl_stt_dot")
        self.lbl_stt_dot.setFixedWidth(10)
        dict_layout.addWidget(self.lbl_stt_dot, 0, Qt.AlignVCenter)

        self.lbl_stt_state = QLabel()
        self.lbl_stt_state.setObjectName("lbl_stt_state")
        self.lbl_stt_state.setMinimumWidth(68)
        dict_layout.addWidget(self.lbl_stt_state, 0, Qt.AlignVCenter)

        self.waveform_widget = VAudioWaveformWidget(self.dictation_bar)
        dict_layout.addWidget(self.waveform_widget, 1, Qt.AlignVCenter)

        self.btn_stt_stop = QPushButton("")
        self.btn_stt_stop.setObjectName("btn_stt_stop")
        self.btn_stt_stop.setFixedSize(22, 22)
        self.btn_stt_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stt_stop.setIcon(Icons.stop(size=10))
        bind_tooltip(self.btn_stt_stop, "Stop dictation")
        self.btn_stt_stop.clicked.connect(self._on_stt_stop_clicked)
        dict_layout.addWidget(self.btn_stt_stop, 0, Qt.AlignVCenter)

        self._apply_dictation_bar_theme()
        self.dictation_bar.hide()
        composer_layout.addWidget(self.dictation_bar)

        # Embedded bottom toolbar inside composer
        composer_toolbar = QHBoxLayout()
        composer_toolbar.setContentsMargins(0, 0, 0, 0)
        composer_toolbar.setSpacing(4)

        # Provider selector dropdown
        self.cbb_provider = QComboBox()
        self.cbb_provider.setObjectName("cbb_provider")
        self._populate_providers()
        self.cbb_provider.setMinimumWidth(80)
        self.cbb_provider.setMaximumWidth(125)
        self.cbb_provider.setFixedHeight(23)
        bind_tooltip(self.cbb_provider, "Select AI provider")
        self.cbb_provider.setCursor(Qt.PointingHandCursor)
        composer_toolbar.addWidget(self.cbb_provider, 0, Qt.AlignVCenter)

        # Model selector dropdown (editable)
        self.cbb_model = QComboBox()
        self.cbb_model.setObjectName("cbb_model")
        self.cbb_model.setMinimumWidth(110)
        self.cbb_model.setMaximumWidth(180)
        self.cbb_model.setFixedHeight(23)
        self.cbb_model.setEditable(True)
        self.cbb_model.setInsertPolicy(QComboBox.NoInsert)
        self.cbb_model.setToolTip(tr("Select or type a model name"))
        self.cbb_model.setCursor(Qt.PointingHandCursor)
        composer_toolbar.addWidget(self.cbb_model, 0, Qt.AlignVCenter)

        # Refresh models / test connection button
        self.btn_refresh_models = QPushButton("")
        self.btn_refresh_models.setObjectName("btn_refresh_models")
        self.btn_refresh_models.setIcon(Icons.refresh(size=14))
        self.btn_refresh_models.setIconSize(QSize(14, 14))
        self.btn_refresh_models.setFixedSize(23, 23)
        self.btn_refresh_models.setCursor(Qt.PointingHandCursor)
        bind_tooltip(self.btn_refresh_models, "Refresh model list / re-check connection")
        composer_toolbar.addWidget(self.btn_refresh_models, 0, Qt.AlignVCenter)

        # Spacer pushing actions to right
        composer_toolbar.addStretch(1)

        # Compact STT dictation language selector (EN / FR)
        self.cbb_stt_lang = QComboBox()
        self.cbb_stt_lang.setObjectName("cbb_stt_lang")
        for spec in SUPPORTED_STT_MODELS:
            self.cbb_stt_lang.addItem(spec.badge, userData=spec.lang_code)
        self.cbb_stt_lang.setFixedHeight(23)
        self.cbb_stt_lang.setFixedWidth(50)
        self.cbb_stt_lang.setCursor(Qt.PointingHandCursor)
        lang_idx = self.cbb_stt_lang.findData(self._stt.get_language())
        if lang_idx >= 0:
            self.cbb_stt_lang.setCurrentIndex(lang_idx)
        bind_tooltip(self.cbb_stt_lang, "Select voice dictation language (local TinyASR)")
        self.cbb_stt_lang.currentIndexChanged.connect(self._on_stt_language_changed)
        composer_toolbar.addWidget(self.cbb_stt_lang, 0, Qt.AlignVCenter)

        # Microphone button (local TinyASR voice dictation)
        self.btn_mic = QPushButton("")
        self.btn_mic.setIcon(Icons.mic(size=14))
        self.btn_mic.setObjectName("btn_mic")
        self.btn_mic.setFixedSize(24, 23)
        self.btn_mic.setCheckable(True)
        self.btn_mic.setCursor(Qt.PointingHandCursor)
        self.btn_mic.clicked.connect(self._on_mic_toggle)
        self._update_mic_button_ui()
        composer_toolbar.addWidget(self.btn_mic, 0, Qt.AlignVCenter)

        # Send / Stop button
        self.btn_send = QPushButton()
        self.btn_send.setIcon(Icons.send(color="#FFFFFF", size=13))
        self.btn_send.setObjectName("btn_send")
        self.btn_send.setFixedHeight(23)
        self.btn_send.setMinimumWidth(55)
        self.btn_send.setCursor(Qt.PointingHandCursor)
        self._apply_send_button_style()
        composer_toolbar.addWidget(self.btn_send, 0, Qt.AlignVCenter)

        composer_layout.addLayout(composer_toolbar)
        return self.composer_frame

    def _make_input_bar(self) -> QFrame:
        """Backward compatibility alias for _make_composer."""
        return self._make_composer()

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        # Input — use a dispatcher so the button can send OR stop
        self.btn_send.clicked.connect(self._on_send_or_stop)
        self.edit_input.send_requested.connect(self._on_send_or_stop)
        self.edit_input.textChanged.connect(self._on_input_text_changed)
        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_history.clicked.connect(self._on_history_clicked)
        self.btn_new_chat.clicked.connect(self._on_new_chat_clicked)
        self.btn_refresh_models.clicked.connect(lambda: self._refresh_status(force_refresh=True))
        self.cbb_model.currentTextChanged.connect(self.vm.set_model)
        self.cbb_provider.currentTextChanged.connect(self._on_provider_changed)
        self.cbb_model.currentTextChanged.connect(lambda _: self._save_settings())

        # Local TinyASR dictation signals
        self._stt.state_changed.connect(self._on_stt_state_changed)
        self._stt.audio_level_changed.connect(self._on_stt_audio_level)
        self._stt.elapsed_changed.connect(self._on_stt_elapsed_changed)
        if hasattr(self._stt, "partial_text_updated"):
            self._stt.partial_text_updated.connect(self._on_voice_partial)
        self._stt.text_ready.connect(self._on_voice_text)
        self._stt.error_occurred.connect(self._on_voice_error)
        self._stt.missing_model_detected.connect(self._on_stt_missing_model)
        self._stt.language_changed.connect(self._on_stt_vm_language_changed)

        # ViewModel → View
        self.vm.thinking_changed.connect(self._on_thinking_changed)
        self.vm.chunk_received.connect(self._on_chunk)
        self.vm.result_ready.connect(self._on_result_ready)
        self.vm.error_occurred.connect(self._on_error)
        self.vm.conversation_changed.connect(self._on_conversation_changed)
        self.vm.tool_execution_received.connect(self._on_tool_execution)
        self.vm.assistant_step_finalized.connect(self._on_assistant_step_finalized)
        self.vm.tool_call_started.connect(self._on_tool_call_started)
        self.vm.tool_call_finished.connect(self._on_tool_call_finished)
        self.vm.turn_usage_updated.connect(self._on_turn_usage_updated)

    # ------------------------------------------------------------------
    # Send / Stop button — toggles between blue "Send ▶" and red "Stop ■"
    # ------------------------------------------------------------------

    _SEND_STYLE = """
        QPushButton#btn_send {
            background-color: #1976D2;
            color: white;
            border: none;
            border-radius: 5px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 600;
            min-height: 20px;
            max-height: 23px;
        }
        QPushButton#btn_send:hover   { background-color: #2196F3; }
        QPushButton#btn_send:pressed { background-color: #0D47A1; }
        QPushButton#btn_send:disabled { background-color: rgba(128, 128, 128, 0.35); color: rgba(255, 255, 255, 0.5); }
    """

    _SEND_ACTIVE_STYLE = """
        QPushButton#btn_send {
            background-color: #1565C0;
            color: white;
            border: none;
            border-radius: 5px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 600;
            min-height: 20px;
            max-height: 23px;
        }
        QPushButton#btn_send:hover   { background-color: #1E88E5; }
        QPushButton#btn_send:pressed { background-color: #0D47A1; }
        QPushButton#btn_send:disabled { background-color: rgba(128, 128, 128, 0.35); color: rgba(255, 255, 255, 0.5); }
    """

    _STOP_STYLE = """
        QPushButton#btn_send {
            background-color: #D32F2F;
            color: white;
            border: none;
            border-radius: 5px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 600;
            min-height: 20px;
            max-height: 23px;
        }
        QPushButton#btn_send:hover   { background-color: #E53935; }
        QPushButton#btn_send:pressed { background-color: #B71C1C; }
        QPushButton#btn_send:disabled { background-color: rgba(128, 128, 128, 0.35); color: rgba(255, 255, 255, 0.5); }
    """

    def _apply_send_button_style(self) -> None:
        """Switch the action button to 'Send' mode."""
        self.btn_send.setIcon(Icons.send(color="#FFFFFF", size=13))
        self.btn_send.setText(tr("Send"))
        has_text = bool(self.edit_input.toPlainText().strip()) if hasattr(self, "edit_input") else False
        self.btn_send.setStyleSheet(self._SEND_ACTIVE_STYLE if has_text else self._SEND_STYLE)
        self.btn_send.setEnabled(True)

    def _apply_stop_button_style(self) -> None:
        """Switch the action button to 'Stop' mode (red)."""
        self.btn_send.setIcon(Icons.stop(color="#FFFFFF", size=13))
        self.btn_send.setText(tr("Stop"))
        self.btn_send.setStyleSheet(self._STOP_STYLE)
        self.btn_send.setEnabled(True)

    def _on_input_text_changed(self) -> None:
        """Dynamically update Send button appearance and clear stale partial span on manual edit."""
        if not self._stt_updating_input:
            self._stt_partial_start = None
            self._stt_partial_len = 0
        if not self.vm.is_busy():
            self._apply_send_button_style()

    def _on_send_or_stop(self) -> None:
        """Dispatch to send or stop depending on whether the AI is busy."""
        if self.vm.is_busy():
            self._chunk_flush_timer.stop()
            if self._active_card and self._stream_buffer:
                current = self._active_card.current_streaming_text
                self._active_card.set_text(current + self._stream_buffer)
                self._stream_buffer = ""
            else:
                self._stream_buffer = ""
            if self._active_card:
                self._active_card.finalize_steps(cancelled=True)
                self._active_card = None
            self.vm.cancel()
            # _on_thinking_changed(False) will be emitted by the VM
            # and will restore the send button appearance.
        else:
            self._on_send()

    # ------------------------------------------------------------------
    # Public API — called from main.py / VWorkspaceGraphs
    # ------------------------------------------------------------------

    def _refresh_data_indicator(self) -> None:
        """Show a hint only when no datasets are loaded across any attached workspace."""
        has_data = bool(self.vm._dfs)
        api = self.vm.application_api
        if not has_data and api is not None:
            try:
                counts = (api.get_application_state() or {}).get("counts", {})
                has_data = bool(
                    counts.get("spectra_datasets", 0)
                    or counts.get("map_datasets", 0)
                    or counts.get("dataframes", 0)
                )
            except Exception:  # noqa: BLE001
                pass
        if has_data:
            self.lbl_no_data.clear()
        elif api is not None:
            self.lbl_no_data.setText(tr("ⓘ No datasets loaded"))
            self.lbl_no_data.setStyleSheet("color: #FFA726; font-size: 11px;")
        else:
            self.lbl_no_data.setText(tr("ⓘ No DataFrames available"))
            self.lbl_no_data.setStyleSheet("color: #FFA726; font-size: 11px;")

    def set_dataframes(self, dfs: Dict[str, pd.DataFrame], active_name: str = "") -> None:
        """Update the available DataFrames the chat can query."""
        self.vm.set_dataframes(dfs, active_name)
        self._refresh_data_indicator()

    def set_application_api(self, application_api: Optional[Any]) -> None:
        """Attach or detach the live :class:`SpectroviewApplicationAPI`."""
        self.vm.set_application_api(application_api)
        self._refresh_data_indicator()

    # ------------------------------------------------------------------
    # Provider mapping with custom label support
    # ------------------------------------------------------------------

    def _get_custom_label(self) -> str:
        """Return user-configured display label for Custom provider, or translated 'Custom'."""
        self._settings.settings.sync()
        label = self._settings.get_ai_value("custom_label", "", str).strip()
        return label if label else tr("Custom")

    def _display_to_provider(self, display_name: str) -> str:
        """Map combo display text to canonical provider key."""
        custom_label = self._get_custom_label()
        if display_name in (custom_label, "Custom", tr("Custom")):
            return "Custom"
        if display_name in ("Ollama (local)", tr("Ollama (local)"), "Ollama"):
            return "Ollama"
        return _DISPLAY_TO_PROVIDER.get(display_name, "Ollama")

    def _provider_to_display(self, provider_key: str) -> str:
        """Map canonical provider key to combo display text."""
        if provider_key == "Custom":
            return self._get_custom_label()
        if provider_key == "Ollama":
            return tr("Ollama (local)")
        return _PROVIDER_TO_DISPLAY.get(provider_key, tr("Ollama (local)"))

    def _populate_providers(self) -> None:
        """Fill cbb_provider with display names honoring custom_label."""
        self.cbb_provider.blockSignals(True)
        self.cbb_provider.clear()
        for entry in _PROVIDER_ENTRIES:
            canonical_key = "Ollama" if entry == "Ollama (local)" else entry
            display = self._provider_to_display(canonical_key)
            self.cbb_provider.addItem(display, userData=canonical_key)
        self.cbb_provider.blockSignals(False)

    # ------------------------------------------------------------------
    # Settings persistence & live reload
    # ------------------------------------------------------------------

    def reload_settings(self) -> None:
        """Reload configuration from MSettings and refresh provider/model state."""
        self._settings.settings.sync()
        self.vm.sync_settings()

        # Determine currently selected provider key
        current_data = self.cbb_provider.currentData()
        current_display = self.cbb_provider.currentText()
        current_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(current_display)
        )

        # Refresh provider items in combobox with latest custom_label
        self._populate_providers()

        # Restore provider selection
        idx = self.cbb_provider.findData(current_key)
        if idx < 0:
            idx = self.cbb_provider.findText(self._provider_to_display(current_key))
        if idx >= 0:
            self.cbb_provider.blockSignals(True)
            self.cbb_provider.setCurrentIndex(idx)
            self.cbb_provider.blockSignals(False)
        else:
            self._load_settings()
            return

        # Re-apply credentials / endpoints / models
        if current_key == "Ollama":
            saved_model = self._settings.get_ai_value("model_Ollama", "", str)
            self.vm.set_provider("Ollama", model=saved_model)
        else:
            api_key = self._settings.get_ai_value(f"api_key_{current_key}", "", str)
            base_url = (
                self._settings.get_ai_value("custom_base_url", "", str)
                if current_key == "Custom"
                else ""
            )
            saved_model = self._settings.get_ai_value(f"model_{current_key}", "", str)
            self.vm.set_provider(
                current_key, api_key=api_key, base_url=base_url, model=saved_model
            )

        self.vm.refresh_recipe_store()
        self.vm.refresh_history_store()
        self.vm.refresh_skill_registry()
        self._stt.sync_from_settings()
        self._sync_stt_lang_combo()
        self._update_mic_button_ui()
        self._refresh_data_indicator()
        self._refresh_status()

    def on_stt_models_changed(self) -> None:
        """Evict cached TinyASR session and dismiss stale missing-model banners."""
        self._stt.on_models_changed()
        self._clear_missing_model_cards()
        self._update_mic_button_ui()

    def _clear_missing_model_cards(self) -> None:
        if not hasattr(self, "messages_container"):
            return
        for card in list(self.messages_container.findChildren(QFrame, "sttMissingModelCard")):
            self.messages_layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()

    def focus_input(self) -> None:
        """Set keyboard focus to the prompt composer."""
        if hasattr(self, "edit_input") and self.edit_input is not None:
            self.edit_input.setFocus()

    def showEvent(self, event) -> None:
        """Reload settings whenever the dialog is displayed and focus the composer."""
        super().showEvent(event)
        self.reload_settings()
        if hasattr(self, "edit_input") and self.edit_input is not None:
            QTimer.singleShot(50, self.edit_input, self.edit_input.setFocus)

    def _load_settings(self) -> None:
        """Restore provider and model from the app settings."""
        self._settings.settings.sync()
        self.vm.sync_settings()
        self._populate_providers()
        saved_provider = self._settings.get_ai_value("provider", "Ollama (local)", str)
        provider_key = self._display_to_provider(saved_provider)
        idx = self.cbb_provider.findData(provider_key)
        if idx < 0:
            idx = self.cbb_provider.findText(self._provider_to_display(provider_key))
        if idx >= 0:
            self.cbb_provider.blockSignals(True)
            self.cbb_provider.setCurrentIndex(idx)
            self.cbb_provider.blockSignals(False)

        # Apply the loaded provider directly without triggering redundant status refreshes
        if provider_key == "Ollama":
            saved_model = self._settings.get_ai_value("model_Ollama", "", str)
            self.vm.set_provider("Ollama", model=saved_model)
        else:
            api_key = self._settings.get_ai_value(f"api_key_{provider_key}", "", str)
            base_url = (self._settings.get_ai_value("custom_base_url", "", str)
                        if provider_key == "Custom" else "")
            saved_model = self._settings.get_ai_value(f"model_{provider_key}", "", str)
            self.vm.set_provider(provider_key, api_key=api_key, base_url=base_url, model=saved_model)

        # Default small-model handling to automatic detection
        self.vm.set_small_model_mode(None)

        saved_model = self._settings.get_ai_value(f"model_{provider_key}", "", str)
        if saved_model:
            self.cbb_model.blockSignals(True)
            if self.cbb_model.findText(saved_model) < 0:
                self.cbb_model.addItem(saved_model)
            self.cbb_model.setCurrentText(saved_model)
            self.cbb_model.blockSignals(False)

    def _save_settings(self) -> None:
        """Persist current provider and model."""
        current_data = self.cbb_provider.currentData()
        provider_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(self.cbb_provider.currentText())
        )

        self._settings.set_ai_value("provider", provider_key)

        current_model = self.cbb_model.currentText()
        if current_model:
            self._settings.set_ai_value(f"model_{provider_key}", current_model)

    def _fit_model_popup_width(self) -> None:
        """Widen the model dropdown to fit its longest entry"""
        count = self.cbb_model.count()
        if not count:
            return
        fm = self.cbb_model.view().fontMetrics()
        longest = max(fm.horizontalAdvance(self.cbb_model.itemText(i)) for i in range(count))
        # + frame, item padding and a possible vertical scrollbar
        self.cbb_model.view().setMinimumWidth(min(longest + 44, 640))

        for i in range(count):
            self.cbb_model.setItemData(i, self.cbb_model.itemText(i), Qt.ToolTipRole)

    def _custom_model_names(self, provider_key: str) -> list[str]:
        """User-defined model names for the Custom provider.

        Stored (Settings ▸ AI ▸ Custom Models) as a comma-separated string;
        only applied for the Custom provider, whose endpoint often lacks a
        model-listing API. Returns an empty list for every other provider.
        """
        if provider_key != "Custom":
            return []
        raw = self._settings.get_ai_value("custom_models", "", str)
        return [m.strip() for m in raw.split(",") if m.strip()]

    def _on_prompt_tier_changed(self, index: int) -> None:
        """Apply manual prompt-tier override (compatibility helper)."""
        self.vm.set_small_model_mode({0: None, 1: False, 2: True}.get(index))
        self._refresh_status()

    # ------------------------------------------------------------------
    # Provider change handler
    # ------------------------------------------------------------------

    def _on_provider_changed(self, display_name: str) -> None:
        """Update the ViewModel provider."""
        current_data = self.cbb_provider.currentData()
        provider_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(display_name)
        )

        if provider_key == "Ollama":
            self.vm.set_provider("Ollama")
            self._refresh_status()
        else:
            self._apply_cloud_provider(provider_key)

    def _apply_cloud_provider(self, provider_key: str) -> None:
        """Push provider config to ViewModel and refresh the model list."""
        api_key = self._settings.get_ai_value(f"api_key_{provider_key}", "", str)
        base_url = (self._settings.get_ai_value("custom_base_url", "", str)
                    if provider_key == "Custom" else "")
        model = self.cbb_model.currentText()

        self.vm.set_provider(provider_key, api_key=api_key, base_url=base_url, model=model)
        self._refresh_status()

    # ------------------------------------------------------------------
    # Refresh helpers
    # ------------------------------------------------------------------

    def _retranslate_panel(self) -> None:
        """Refresh provider labels and status text after a live language switch."""
        current_data = self.cbb_provider.currentData()
        current_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(self.cbb_provider.currentText())
        )
        self._populate_providers()
        idx = self.cbb_provider.findData(current_key)
        if idx >= 0:
            self.cbb_provider.blockSignals(True)
            self.cbb_provider.setCurrentIndex(idx)
            self.cbb_provider.blockSignals(False)

        if self.vm.is_busy():
            self._apply_stop_button_style()
        else:
            self._apply_send_button_style()

        self._refresh_data_indicator()

        current_model = self.cbb_model.currentText()
        if current_model:
            self.cbb_model.setToolTip(
                tr("{model}\n\nSelect or type a model name", model=current_model)
            )
        else:
            self.cbb_model.setToolTip(tr("Select or type a model name"))

        self._apply_status_state()
        self._update_mic_button_ui()

    def _apply_status_state(self) -> None:
        """Render the current status indicator and send tooltip in active language."""
        state = self._status_state
        if not state:
            return
        kind = state[0]
        if kind == "missing_ollama":
            self.lbl_status.setText(tr("●  ollama package missing — run: pip install ollama"))
            self.lbl_status.setStyleSheet("color: #EF5350; font-size: 11px;")
            self.btn_send.setToolTip(tr("ollama package missing — run: pip install ollama"))
        elif kind == "missing_openai":
            self.lbl_status.setText(tr("●  openai package missing — run: pip install openai"))
            self.lbl_status.setStyleSheet("color: #EF5350; font-size: 11px;")
            self.btn_send.setToolTip(tr("openai package missing — run: pip install openai"))
        elif kind == "missing_anthropic":
            self.lbl_status.setText(tr("●  anthropic package missing — run: pip install anthropic"))
            self.lbl_status.setStyleSheet("color: #EF5350; font-size: 11px;")
            self.btn_send.setToolTip(tr("anthropic package missing — run: pip install anthropic"))
        elif kind == "missing_base_url":
            self.lbl_status.setText(tr("○  Custom — configure Base URL in Settings (AI Tab)"))
            self.lbl_status.setStyleSheet("color: #FFA726; font-size: 11px;")
            self.btn_send.setToolTip(tr("Custom — configure Base URL in Settings (AI Tab)"))
        elif kind == "confidential_blocked":
            provider_key = state[1]
            self.lbl_status.setText(
                tr("○  {provider} blocked by confidential-data mode", provider=provider_key)
            )
            self.lbl_status.setStyleSheet("color: #FFA726; font-size: 11px;")
            self.btn_send.setToolTip(
                tr("Switch to Ollama or your self-hosted Custom endpoint.")
            )
        elif kind == "missing_key":
            provider_key = state[1]
            self.lbl_status.setText(
                tr("○  {provider} — configure API key in Settings (AI Tab)", provider=provider_key)
            )
            self.lbl_status.setStyleSheet("color: #FFA726; font-size: 11px;")
            self.btn_send.setToolTip(
                tr("{provider} — configure API key in Settings (AI Tab)", provider=provider_key)
            )
        elif kind == "checking_ollama":
            self.lbl_status.setText(tr("●  Checking Ollama connection…"))
            self.lbl_status.setStyleSheet("color: #FFA726; font-size: 11px;")
        elif kind == "checking_provider":
            provider_key = state[1]
            self.lbl_status.setText(
                tr("●  Checking {provider} connection…", provider=provider_key)
            )
            self.lbl_status.setStyleSheet("color: #FFA726; font-size: 11px;")
        elif kind == "connected":
            provider_key, is_small = state[1], state[2]
            if provider_key == "Ollama":
                status_text = tr("●  Ollama connected")
            elif provider_key == "Custom":
                status_text = tr("●  {provider} API connected", provider=self._get_custom_label())
            else:
                status_text = tr("●  {provider} API connected", provider=provider_key)
            if is_small:
                status_text += "  ·  " + tr("Simplified prompts")
            self.lbl_status.setText(status_text)
            self.lbl_status.setStyleSheet("color: #66BB6A; font-size: 11px;")
            self.btn_send.setToolTip(tr("Send query (Enter, Shift+Enter for newline)"))
        elif kind == "error_ollama":
            self.lbl_status.setText(tr("●  Ollama not running — run: ollama serve"))
            self.lbl_status.setStyleSheet("color: #EF5350; font-size: 11px;")
            self.btn_send.setToolTip(tr("Ollama not running (run: ollama serve)"))
        elif kind == "error_provider":
            provider_key = state[1]
            self.lbl_status.setText(
                tr(
                    "●  {provider} API — could not connect or invalid key",
                    provider=provider_key,
                )
            )
            self.lbl_status.setStyleSheet("color: #EF5350; font-size: 11px;")
            self.btn_send.setToolTip(tr("Could not connect to {provider}", provider=provider_key))

    def _refresh_status(self, force_refresh: bool = False) -> None:
        """Check availability, update status bar and model list asynchronously."""
        current_data = self.cbb_provider.currentData()
        provider_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(self.cbb_provider.currentText())
        )
        is_ollama = (provider_key == "Ollama")
        is_anthropic = (provider_key == "Anthropic")
        is_custom = (provider_key == "Custom")

        # ── Confidential-data mode guard ────────────────────────────────
        if self._settings.get_ai_confidential_mode() and provider_key not in ("Ollama", "Custom"):
            self._status_state = ("confidential_blocked", provider_key)
            self._apply_send_button_style()
            self._apply_status_state()
            return

        # ── Package availability guard ──────────────────────────────────
        if is_ollama and not OLLAMA_AVAILABLE:
            self._status_state = ("missing_ollama",)
            self._apply_send_button_style()
            self._apply_status_state()
            return

        if is_anthropic and not ANTHROPIC_AVAILABLE:
            self._status_state = ("missing_anthropic",)
            self._apply_send_button_style()
            self._apply_status_state()
            return

        if not is_ollama and not is_anthropic and not OPENAI_AVAILABLE:
            self._status_state = ("missing_openai",)
            self._apply_send_button_style()
            self._apply_status_state()
            return

        # ── Endpoint / API key missing ──────────────────────────────────
        if is_custom:
            has_url = bool(self._settings.get_ai_value("custom_base_url", "", str).strip())
            if not has_url:
                self._status_state = ("missing_base_url",)
                self._apply_send_button_style()
                self._apply_status_state()
                return
        elif not is_ollama:
            has_key = bool(self._settings.get_ai_value(f"api_key_{provider_key}", "", str))
            if not has_key:
                self._status_state = ("missing_key", provider_key)
                self._apply_send_button_style()
                self._apply_status_state()
                return

        # Cancel any pending worker safely
        worker = self._status_worker
        self._status_worker = None
        if worker is not None:
            try:
                if worker.isRunning():
                    try:
                        worker.status_ready.disconnect()
                    except (RuntimeError, TypeError):
                        pass
                    worker.quit()
                    worker.wait(300)
            except RuntimeError:
                pass

        # Update status UI immediately to indicate checking without freezing
        self._status_state = (
            ("checking_ollama",) if is_ollama else ("checking_provider", provider_key)
        )
        self._apply_status_state()

        # Pre-populate model combo with saved or fallback model if currently empty
        if self.cbb_model.count() == 0:
            saved_model = self._settings.get_ai_value(f"model_{provider_key}", "", str)
            fallback = saved_model or (
                LLMClient.DEFAULT_MODEL
                if is_ollama
                else API_PROVIDERS.get(provider_key, {}).get("default_model", "")
            )
            if fallback:
                self.cbb_model.blockSignals(True)
                self.cbb_model.addItem(fallback)
                self.cbb_model.setCurrentText(fallback)
                self.cbb_model.blockSignals(False)

        # Launch background worker
        new_worker = _StatusWorker(self.vm, provider_key, self, force_refresh=force_refresh)
        self._status_worker = new_worker

        def _cleanup():
            if self._status_worker is new_worker:
                self._status_worker = None
            new_worker.deleteLater()

        new_worker.status_ready.connect(self._on_status_ready)
        new_worker.finished.connect(_cleanup)
        new_worker.start()

    def _on_status_ready(self, provider_key: str, available: bool, models: List[str]) -> None:
        """Handle background status check completion."""
        current_data = self.cbb_provider.currentData()
        current_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(self.cbb_provider.currentText())
        )
        if current_key != provider_key:
            return

        is_ollama = (provider_key == "Ollama")

        if available:
            models = list(models)
            for name in self._custom_model_names(provider_key):
                if name not in models:
                    models.append(name)
            self.cbb_model.blockSignals(True)
            current = self.cbb_model.currentText()
            self.cbb_model.clear()
            if models:
                self.cbb_model.addItems(models)
            else:
                fallback = (
                    LLMClient.DEFAULT_MODEL
                    if is_ollama
                    else API_PROVIDERS.get(provider_key, {}).get("default_model", "")
                )
                if fallback:
                    self.cbb_model.addItem(fallback)

            saved_model = self._settings.get_ai_value(f"model_{provider_key}", "", str)
            target_model = saved_model if saved_model else current
            idx = self.cbb_model.findText(target_model)
            if idx >= 0:
                self.cbb_model.setCurrentIndex(idx)
            elif target_model:
                self.cbb_model.setCurrentText(target_model)
            elif self.cbb_model.findText(current) >= 0:
                self.cbb_model.setCurrentIndex(self.cbb_model.findText(current))
            if self.cbb_model.currentText():
                self.vm.set_model(self.cbb_model.currentText())
                self.cbb_model.setToolTip(
                    tr(
                        "{model}\n\nSelect or type a model name",
                        model=self.cbb_model.currentText(),
                    )
                )
            self.cbb_model.blockSignals(False)
            self._fit_model_popup_width()

            self._status_state = ("connected", provider_key, self.vm.is_small_model_mode())
            self._apply_send_button_style()
            self._apply_status_state()

        else:
            self._status_state = (
                ("error_ollama",) if is_ollama else ("error_provider", provider_key)
            )
            self._apply_send_button_style()
            self._apply_status_state()

    def closeEvent(self, event) -> None:
        """Clean up background workers and persist state on close."""
        worker = self._status_worker
        self._status_worker = None
        if worker is not None:
            try:
                if worker.isRunning():
                    try:
                        worker.status_ready.disconnect()
                    except (RuntimeError, TypeError):
                        pass
                    worker.quit()
                    worker.wait(500)
            except RuntimeError:
                pass
        self._save_settings()
        self._stt.shutdown()
        self.vm.cancel()
        self.close_requested.emit()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Slot handlers
    # ------------------------------------------------------------------

    def _on_send(self) -> None:
        text = self.edit_input.toPlainText().strip()
        if not text or self.vm.is_busy():
            return

        current_data = self.cbb_provider.currentData()
        provider_key = (
            str(current_data)
            if current_data
            else self._display_to_provider(self.cbb_provider.currentText())
        )
        is_ollama = (provider_key == "Ollama")
        is_custom = (provider_key == "Custom")

        if self._settings.get_ai_confidential_mode() and provider_key not in ("Ollama", "Custom"):
            self._on_error(
                tr(
                    "Confidential-data mode blocks cloud provider '{provider}'. "
                    "Switch to Ollama or your self-hosted Custom endpoint.",
                    provider=provider_key,
                )
            )
            return

        if is_ollama and not OLLAMA_AVAILABLE:
            self._on_error(
                tr(
                    "⚠️ The **ollama** Python package is not installed.\n\n"
                    "Please run `pip install ollama` to use local models."
                )
            )
            return

        if provider_key == "Anthropic" and not ANTHROPIC_AVAILABLE:
            self._on_error(
                tr(
                    "⚠️ The **anthropic** Python package is not installed.\n\n"
                    "Please run `pip install anthropic` to use Claude models."
                )
            )
            return

        if not is_ollama and provider_key != "Anthropic" and not OPENAI_AVAILABLE:
            self._on_error(
                tr(
                    "⚠️ The **openai** Python package is not installed.\n\n"
                    "Please run `pip install openai` to use cloud models."
                )
            )
            return

        if is_custom:
            has_url = bool(self._settings.get_ai_value("custom_base_url", "", str).strip())
            if not has_url:
                self._on_error(
                    tr("Custom provider requires a base URL (e.g. your self-hosted or vLLM endpoint).")
                )
                return
        elif not is_ollama:
            has_key = bool(self._settings.get_ai_value(f"api_key_{provider_key}", "", str))
            if not has_key:
                self._on_error(
                    tr(
                        "⚠️ **API key missing for {provider}**\n\n"
                        "Please open **Settings ▸ AI** to configure your API key for {provider}.",
                        provider=provider_key,
                    )
                )
                return

        if not self.vm.is_available():
            if is_ollama:
                self._on_error(
                    tr(
                        "⚠️ **Ollama is not reachable.**\n\n"
                        "Make sure Ollama is running (`ollama serve`) or select another provider in the dropdown below."
                    )
                )
            else:
                self._on_error(
                    tr(
                        "⚠️ **{provider} is not reachable or API key is invalid.**\n\n"
                        "Please check your API key in **Settings ▸ AI** or verify your network connection.",
                        provider=provider_key,
                    )
                )
            return

        if self._stt.state != "idle":
            self._stt_partial_start = None
            self._stt_partial_len = 0
            self._stt.cancel()

        self.edit_input.clear()
        
        reply_idx = self._reply_to_index
        self._clear_reply_state()
        
        self._add_user_card(text, reply_idx, timestamp=datetime.now().isoformat())
        self._active_card = self._add_ai_card("", timestamp=datetime.now().isoformat())  # placeholder for streaming
        
        # The AI message will be added to the conversation at this index once done
        self._active_card._reply_msg_index = self.vm.message_count + 1
        card_ref = self._active_card
        card_ref.reply_clicked.connect(
            lambda txt, c=card_ref: self._on_card_reply_clicked(c, txt)
        )
        
        self.vm.process_query(text, reply_to_index=reply_idx)

    # ------------------------------------------------------------------
    # Local TinyASR voice dictation handlers
    # ------------------------------------------------------------------

    def _sync_stt_lang_combo(self) -> None:
        if not hasattr(self, "cbb_stt_lang"):
            return
        idx = self.cbb_stt_lang.findData(self._stt.get_language())
        if idx >= 0:
            self.cbb_stt_lang.blockSignals(True)
            self.cbb_stt_lang.setCurrentIndex(idx)
            self.cbb_stt_lang.blockSignals(False)

    def _on_stt_language_changed(self, index: int) -> None:
        lang_code = self.cbb_stt_lang.itemData(index)
        if lang_code:
            self._stt.set_language(str(lang_code), persist=True)
            self._update_mic_button_ui()

    def _on_stt_vm_language_changed(self, _lang_code: str) -> None:
        self._sync_stt_lang_combo()
        self._update_mic_button_ui()

    def _on_mic_toggle(self, _checked: bool = False) -> None:
        """Toggle live TinyASR streaming dictation."""
        self._stt.toggle_dictation()
        self._update_mic_button_ui()

    def _on_stt_stop_clicked(self) -> None:
        """Gracefully stop live dictation and flush pending speech."""
        self._stt.stop_dictation()

    def _on_stt_audio_level(self, level: float, speech_active: bool) -> None:
        if hasattr(self, "waveform_widget"):
            self.waveform_widget.push_level(level, speech_active)

    def _on_stt_state_changed(self, state: str) -> None:
        self._stt_state = state
        if state == "idle":
            self._stt_elapsed_sec = 0
        self._update_mic_button_ui()

    def _on_stt_elapsed_changed(self, seconds: int) -> None:
        self._stt_elapsed_sec = int(seconds)
        if self._stt_state == "listening" and hasattr(self, "btn_mic"):
            lang_code = self._stt.get_language()
            try:
                lang_name = tr(get_model_spec(lang_code).display_name)
            except KeyError:
                lang_name = lang_code.upper()
            self.btn_mic.setToolTip(
                tr(
                    "Listening ({language}, {seconds}s) — click to stop dictation",
                    language=lang_name,
                    seconds=self._stt_elapsed_sec,
                )
            )

    def _apply_dictation_bar_theme(self) -> None:
        if not hasattr(self, "dictation_bar"):
            return
        tok = current_tokens()
        self.dictation_bar.setStyleSheet(
            f"QFrame#chatDictationBar {{ background: {tok.surface_sunken}; "
            f"border: 1px solid {tok.border}; border-radius: 5px; }}"
            "QLabel#lbl_stt_dot, QLabel#lbl_stt_state { border: none; background: transparent; }"
        )
        if hasattr(self, "waveform_widget"):
            self.waveform_widget.refresh_theme_styles()
        if hasattr(self, "btn_stt_stop"):
            self.btn_stt_stop.setIcon(Icons.stop(size=10))
            self.btn_stt_stop.setStyleSheet(
                f"QPushButton#btn_stt_stop {{ background: {tok.surface_elevated}; "
                f"border: 1px solid {tok.border_strong}; border-radius: 4px; }}"
                f"QPushButton#btn_stt_stop:hover {{ background: {tok.surface_hover}; }}"
            )

    def _update_mic_button_ui(self) -> None:
        if not hasattr(self, "btn_mic"):
            return
        lang_code = self._stt.get_language()
        try:
            lang_name = tr(get_model_spec(lang_code).display_name)
        except KeyError:
            lang_name = lang_code.upper()

        tok = current_tokens()
        state = self._stt_state
        model_ready = self._stt.is_model_ready(lang_code) if state == "idle" else None
        ui_key = (state, lang_code, get_language(), tok.accent, tok.surface_elevated, model_ready)
        if ui_key == self._last_mic_ui_key:
            return
        self._last_mic_ui_key = ui_key
        self.btn_mic.blockSignals(True)

        if state == "listening":
            self.btn_mic.setChecked(True)
            self.btn_mic.setEnabled(True)
            self.btn_mic.setIcon(Icons.mic(color="#FFFFFF", size=14))
            self.btn_mic.setStyleSheet(
                f"QPushButton#btn_mic {{ background-color: {tok.accent}; "
                f"border: 1px solid {tok.accent}; border-radius: 4px; }}"
                f"QPushButton#btn_mic:hover {{ background-color: {tok.accent_hover}; }}"
            )
            self.btn_mic.setToolTip(
                tr(
                    "Listening ({language}, {seconds}s) — click to stop dictation",
                    language=lang_name,
                    seconds=self._stt_elapsed_sec,
                )
            )
            if hasattr(self, "dictation_bar"):
                self.lbl_stt_dot.setStyleSheet(f"color: {tok.accent}; font-size: 10px;")
                self.lbl_stt_state.setStyleSheet(f"color: {tok.text_primary}; font-size: 11px; font-weight: 600;")
                self.lbl_stt_state.setText(tr("Listening…"))
                self.btn_stt_stop.setEnabled(True)
                self.waveform_widget.set_mode("listening")
                self.dictation_bar.show()
        elif state == "processing":
            self.btn_mic.setChecked(True)
            self.btn_mic.setEnabled(True)
            self.btn_mic.setIcon(Icons.mic(color="#FFFFFF", size=14))
            self.btn_mic.setStyleSheet(
                "QPushButton#btn_mic { background-color: #D97706; border: 1px solid #B45309; border-radius: 4px; }"
                "QPushButton#btn_mic:hover { background-color: #F59E0B; }"
            )
            self.btn_mic.setToolTip(
                tr("Transcribing locally with TinyASR… Click to stop dictation.")
            )
            if hasattr(self, "dictation_bar"):
                self.lbl_stt_dot.setStyleSheet("color: #FFA726; font-size: 10px;")
                self.lbl_stt_state.setStyleSheet("color: #FFA726; font-size: 11px; font-weight: 600;")
                self.lbl_stt_state.setText(tr("Transcribing…"))
                self.btn_stt_stop.setEnabled(True)
                self.waveform_widget.set_mode("processing")
                self.dictation_bar.show()
        elif state == "stopping":
            self.btn_mic.setChecked(False)
            self.btn_mic.setEnabled(True)
            self.btn_mic.setIcon(Icons.mic(color="#FFA726", size=14))
            self.btn_mic.setStyleSheet(
                "QPushButton#btn_mic { border: 1px solid #FFA726; border-radius: 4px; }"
            )
            self.btn_mic.setToolTip(tr("Finishing remaining speech segments… Click again to cancel."))
            if hasattr(self, "dictation_bar"):
                self.lbl_stt_dot.setStyleSheet(f"color: {tok.text_muted}; font-size: 10px;")
                self.lbl_stt_state.setStyleSheet(f"color: {tok.text_muted}; font-size: 11px; font-weight: 600;")
                self.lbl_stt_state.setText(tr("Finishing…"))
                self.btn_stt_stop.setEnabled(False)
                self.waveform_widget.set_mode("stopping")
                self.dictation_bar.show()
        else:
            self.btn_mic.setChecked(False)
            self.btn_mic.setEnabled(True)
            self.btn_mic.setIcon(Icons.mic(size=14))
            self.btn_mic.setStyleSheet("")
            if self._stt.is_model_ready(lang_code):
                self.btn_mic.setToolTip(
                    tr("Start live voice dictation ({language}, TinyASR)", language=lang_name)
                )
            else:
                self.btn_mic.setToolTip(
                    tr("{language} TinyASR model not installed — click to open setup instructions", language=lang_name)
                )
            if hasattr(self, "dictation_bar"):
                self.waveform_widget.set_mode("idle")
                self.dictation_bar.hide()
        self.btn_mic.blockSignals(False)

    @staticmethod
    def _common_prefix_len(a: str, b: str) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _apply_span_diff(self, cur: QTextCursor, doc, start: int, length: int, replacement: str) -> None:
        """Replace only the changed suffix/substring of an active dictation span."""
        cur.setPosition(start)
        cur.setPosition(start + length, QTextCursor.KeepAnchor)
        current_span = cur.selectedText().replace("\u2029", "\n")
        if current_span == replacement:
            return
        prefix_len = self._common_prefix_len(current_span, replacement)
        cur.setPosition(start + prefix_len)
        cur.setPosition(start + length, QTextCursor.KeepAnchor)
        cur.insertText(replacement[prefix_len:])

    def _on_voice_partial(self, text: str) -> None:
        """Update an in-place live preview span during active speech without clobbering edits."""
        clean = str(text or "").strip()
        doc = self.edit_input.document()
        was_at_end = self.edit_input.textCursor().atEnd()
        total_chars = max(0, doc.characterCount() - 1)  # QTextDocument includes trailing paragraph sep
        had_no_text = total_chars == 0

        self._stt_updating_input = True
        try:
            cur = QTextCursor(doc)
            if (
                self._stt_partial_start is not None
                and self._stt_partial_start + self._stt_partial_len <= total_chars
            ):
                if not clean:
                    cur.beginEditBlock()
                    cur.setPosition(self._stt_partial_start)
                    cur.setPosition(
                        self._stt_partial_start + self._stt_partial_len,
                        QTextCursor.KeepAnchor,
                    )
                    cur.removeSelectedText()
                    cur.endEditBlock()
                    self._stt_partial_start = None
                    self._stt_partial_len = 0
                else:
                    need_space = (
                        self._stt_partial_start > 0
                        and not doc.characterAt(self._stt_partial_start - 1).isspace()
                    )
                    replacement = (" " + clean) if need_space else clean
                    cur.setPosition(self._stt_partial_start)
                    cur.setPosition(
                        self._stt_partial_start + self._stt_partial_len,
                        QTextCursor.KeepAnchor,
                    )
                    if cur.selectedText().replace("\u2029", "\n") == replacement:
                        return
                    cur.beginEditBlock()
                    self._apply_span_diff(
                        cur, doc, self._stt_partial_start, self._stt_partial_len, replacement
                    )
                    cur.endEditBlock()
                    self._stt_partial_len = len(replacement)
            elif clean:
                cur.beginEditBlock()
                cur.movePosition(QTextCursor.End)
                start_pos = cur.position()
                need_space = start_pos > 0 and not doc.characterAt(start_pos - 1).isspace()
                insertion = (" " + clean) if need_space else clean
                cur.insertText(insertion)
                cur.endEditBlock()
                self._stt_partial_start = start_pos
                self._stt_partial_len = len(insertion)
        finally:
            self._stt_updating_input = False

        self.edit_input._adjust_height()
        QTimer.singleShot(0, self.edit_input, self.edit_input._adjust_height)
        if was_at_end or had_no_text:
            end_cursor = self.edit_input.textCursor()
            end_cursor.movePosition(QTextCursor.End)
            self.edit_input.setTextCursor(end_cursor)
        self.edit_input.ensureCursorVisible()

    def _on_voice_text(self, text: str) -> None:
        """Commit finalized speech text, replacing any live preview span without clobbering edits."""
        clean = str(text or "").strip()
        if not clean:
            return
        doc = self.edit_input.document()
        was_at_end = self.edit_input.textCursor().atEnd()
        total_chars = max(0, doc.characterCount() - 1)
        had_no_text = total_chars == 0

        self._stt_updating_input = True
        try:
            insert_cursor = QTextCursor(doc)
            if (
                self._stt_partial_start is not None
                and self._stt_partial_start + self._stt_partial_len <= total_chars
            ):
                need_space = (
                    self._stt_partial_start > 0
                    and not doc.characterAt(self._stt_partial_start - 1).isspace()
                )
                replacement = (" " + clean) if need_space else clean
                insert_cursor.beginEditBlock()
                self._apply_span_diff(
                    insert_cursor, doc, self._stt_partial_start, self._stt_partial_len, replacement
                )
                insert_cursor.endEditBlock()
            else:
                insert_cursor.beginEditBlock()
                insert_cursor.movePosition(QTextCursor.End)
                end_pos = insert_cursor.position()
                need_space = end_pos > 0 and not doc.characterAt(end_pos - 1).isspace()
                insert_cursor.insertText((" " + clean) if need_space else clean)
                insert_cursor.endEditBlock()
            self._stt_partial_start = None
            self._stt_partial_len = 0
        finally:
            self._stt_updating_input = False

        self.edit_input._adjust_height()
        QTimer.singleShot(0, self.edit_input, self.edit_input._adjust_height)
        # Only pull cursor to end if the user wasn't actively editing earlier text.
        if was_at_end or had_no_text:
            end_cursor = self.edit_input.textCursor()
            end_cursor.movePosition(QTextCursor.End)
            self.edit_input.setTextCursor(end_cursor)
        self.edit_input.ensureCursorVisible()

    def _on_stt_missing_model(self, _lang_code: str, message: str) -> None:
        """Display an inline setup card (deduplicated) with a shortcut button to Settings ▸ STT."""
        self._clear_missing_model_cards()
        container = QFrame()
        container.setObjectName("sttMissingModelCard")
        tok = current_tokens()
        container.setStyleSheet(
            f"QFrame#sttMissingModelCard {{ background: {tok.surface_elevated}; "
            "border: 1px solid #FFA726; border-radius: 6px; padding: 6px; }}"
        )
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(8, 6, 8, 6)
        vbox.setSpacing(6)

        lbl = QLabel(message)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {tok.text_primary}; font-size: 11px; border: none;")
        vbox.addWidget(lbl)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_open = QPushButton()
        bind_text(btn_open, "Open STT Settings")
        btn_open.setIcon(Icons.settings(size=13))
        btn_open.setCursor(Qt.PointingHandCursor)
        btn_open.clicked.connect(self.open_stt_settings_requested.emit)
        btn_row.addWidget(btn_open)
        btn_row.addStretch(1)

        btn_dismiss = QPushButton()
        bind_text(btn_dismiss, "Dismiss")
        btn_dismiss.setCursor(Qt.PointingHandCursor)
        btn_dismiss.clicked.connect(container.deleteLater)
        btn_row.addWidget(btn_dismiss)
        vbox.addLayout(btn_row)

        self._insert_before_stretch(container)
        self._scroll_to_bottom(force=True)

    def _apply_notice_theme(self) -> None:
        if not hasattr(self, "lbl_notice"):
            return
        tok = current_tokens()
        self.lbl_notice.setStyleSheet(
            f"QLabel#chatNoticeBanner {{ background: {tok.surface_elevated}; "
            f"color: {tok.text_primary}; border: 1px solid {tok.border_strong}; "
            "border-radius: 5px; padding: 4px 8px; margin: 2px 4px; font-size: 11px; }"
        )

    def show_transient_notice(self, message: str, duration_ms: int = 3500) -> None:
        """Display a brief inline banner inside the chat window."""
        self.lbl_notice.setText(message)
        self.lbl_notice.show()
        self._notice_timer.start(max(500, int(duration_ms)))

    def _on_voice_error(self, message: str) -> None:
        """Show voice error as a temporary inline card."""
        card = _MessageCard(message, "error")
        card.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
        self._insert_before_stretch(card)
        self._scroll_to_bottom()
        # Auto-remove after 5 seconds
        def _cleanup_voice_card():
            try:
                card.deleteLater()
            except (RuntimeError, AttributeError):
                pass
        QTimer.singleShot(5000, card, _cleanup_voice_card)

    def _clear_message_cards(self) -> None:
        """Remove every message widget, preserving the trailing stretch."""
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._active_card = None

    def _on_clear(self) -> None:
        self.vm.cancel()
        self.vm.clear_history()
        self._clear_message_cards()

    def _on_history_clicked(self) -> None:
        self.vm.save_active_conversation()
        self.vm.refresh_history_store()
        dialog = VHistoryDialog(self.vm.conversation_store, self)
        dialog.conversation_opened.connect(self._on_conversation_opened)
        dialog.conversation_pinned_changed.connect(self.vm.sync_conversation_pinned)
        dialog.conversation_renamed.connect(self.vm.sync_conversation_renamed)
        dialog.conversation_deleted.connect(self.vm.sync_conversation_deleted)
        dialog.conversations_deleted_all.connect(self.vm.sync_after_delete_all)
        dialog.exec()

    def _on_new_chat_clicked(self) -> None:
        self.vm.new_conversation()

    def _on_conversation_opened(self, conv_id: str) -> None:
        conv = self.vm.conversation_store.load_conversation(conv_id)
        if conv:
            self.vm.load_conversation(conv)
            
    def _on_title_edited(self):
        new_title = self.edit_title.text().strip()
        if new_title and new_title != self.vm.conversation_title:
            self.vm.rename_conversation(new_title)

    def _on_conversation_changed(self, title: str) -> None:
        self.edit_title.setText("" if title == "New Conversation" else title)
        self._clear_message_cards()

        # Rebuild structured entries from conversation history
        for entry in self.vm.conversation_entries():
            kind = entry["kind"]
            if kind == "user":
                self._add_user_card(
                    entry["content"],
                    entry.get("reply_to_index"),
                    timestamp=entry.get("timestamp"),
                )
            elif kind == "assistant":
                card = self._add_ai_card("", timestamp=entry.get("timestamp"))
                card._reply_msg_index = entry["index"]
                card.reply_clicked.connect(
                    lambda txt, c=card: self._on_card_reply_clicked(c, txt)
                )
                steps = entry.get("steps") or []
                for step in steps:
                    if step["kind"] == "narration":
                        if card.steps_section is not None:
                            card.steps_section.add_narration(step["text"])
                    elif step["kind"] == "tool":
                        card.finish_tool_call(
                            step["call_id"],
                            step["name"],
                            step.get("arguments", {}),
                            step.get("result", ""),
                            bool(step.get("is_error", False)),
                            step.get("duration_ms"),
                        )
                if steps and card.steps_section is not None:
                    card.finalize_steps(cancelled=False)
                    # Collapse historical tool timelines by default for fast scanning.
                    card.steps_section.set_expanded(False)
                if entry.get("usage"):
                    card.set_token_usage(entry["usage"])
                card.set_text(entry.get("final_text", ""))
            elif kind == "error":
                card = _MessageCard(
                    entry["content"], "error", timestamp=self._format_timestamp(entry.get("timestamp"))
                )
                card.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
                self._insert_before_stretch(card)

        self._scroll_to_bottom(force=True)

    def _on_card_reply_clicked(self, card: _MessageCard, raw_text: str) -> None:
        if card._reply_msg_index is not None:
            self._on_reply_clicked(card._reply_msg_index, raw_text)

    def _on_reply_clicked(self, idx: int, raw_text: str) -> None:
        self._reply_to_index = idx
        self.lbl_reply_text.setText(tr('Replying to: "{preview}"', preview=_preview(raw_text)))
        self.reply_preview.show()
        self.edit_input.setFocus()
        
    def _clear_reply_state(self) -> None:
        self._reply_to_index = None
        self.reply_preview.hide()

    def _on_thinking_changed(self, is_thinking: bool, status_text: Optional[str] = None) -> None:
        if is_thinking:
            prefix = status_text if status_text and status_text != "Thinking" else None
            self.thinking_dots.start(prefix)
            self._apply_stop_button_style()
        else:
            self.thinking_dots.stop()
            self._apply_send_button_style()

    def _on_chunk(self, fragment: str) -> None:
        """Buffer a streaming fragment; the actual (expensive) markdown
        re-render is throttled by ``_flush_chunk_buffer`` rather than run
        on every single token."""
        if not self._active_card:
            return
        self._stream_buffer += fragment
        if not self._chunk_flush_timer.isActive():
            self._chunk_flush_timer.start(70)  # ~14 re-renders/sec, capped

    def _flush_chunk_buffer(self) -> None:
        if self._active_card and self._stream_buffer:
            current = self._active_card.current_streaming_text
            self._active_card.set_text(current + self._stream_buffer)
            self._stream_buffer = ""
            self._scroll_to_bottom(force=False)

    def _on_assistant_step_finalized(self, full_text: str, has_tool_calls: bool) -> None:
        """Promote an intermediate turn's narration into the collapsible steps timeline."""
        self._chunk_flush_timer.stop()
        buffered = self._stream_buffer
        self._stream_buffer = ""
        if not self._active_card:
            return
        authoritative = full_text or (self._active_card.current_streaming_text + buffered)
        if has_tool_calls:
            self._active_card.promote_streaming_to_step(authoritative)
        elif authoritative:
            self._active_card.set_text(authoritative)
        self._scroll_to_bottom(force=False)

    def _on_tool_call_started(self, call_id: str, name: str, arguments: Any) -> None:
        """Show a live running tool row inside the active assistant card."""
        if self._chunk_flush_timer.isActive():
            self._chunk_flush_timer.stop()
        if self._active_card and self._stream_buffer:
            self._active_card.promote_streaming_to_step(
                self._active_card.current_streaming_text + self._stream_buffer
            )
            self._stream_buffer = ""
        else:
            self._stream_buffer = ""
        if not self._active_card:
            return
        self._active_card.start_tool_call(call_id, name, arguments)
        self._scroll_to_bottom(force=False)

    def _on_tool_call_finished(
        self,
        call_id: str,
        name: str,
        arguments: Any,
        result_text: str,
        is_error: bool,
        duration_ms: int,
    ) -> None:
        """Update the matching tool call row in-place with result, status, and duration."""
        if not self._active_card:
            return
        self._active_card.finish_tool_call(
            call_id, name, arguments, result_text, is_error, duration_ms
        )
        self._scroll_to_bottom(force=False)

    def _on_turn_usage_updated(self, usage: Dict[str, Any]) -> None:
        """Update the active assistant card with normalized token-usage metrics."""
        if self._active_card is not None:
            self._active_card.set_token_usage(usage)

    def _on_result_ready(self, result: ChatResult) -> None:
        """Finalize the active card with the full structured result."""
        self._chunk_flush_timer.stop()
        self._stream_buffer = ""

        if self._active_card:
            self._active_card.finalize_steps(cancelled=False)
            self._active_card.set_text(result.explanation or result.text_summary)
            self._active_card._reply_msg_index = max(0, self.vm.message_count - 1)

        # If a plot was suggested, update requested, or delete requested, automatically apply it
        if result.plot_config and result.action == "plot":
            cfgs = result.plot_config if isinstance(result.plot_config, list) else [result.plot_config]

            if not getattr(result, "already_applied", False):
                for cfg in cfgs:
                    self.plot_requested.emit(cfg)

            # Only genuine new-plot configs are meaningful to save as a
            # reusable recipe — not graph update/delete instructions.
            plot_only_cfgs = [c for c in cfgs if "_graph_update" not in c and "_graph_delete" not in c]
            if plot_only_cfgs:
                btn = QPushButton()
                bind_plural_text(
                    btn,
                    "Save {count} plot as Recipe",
                    "Save {count} plots as Recipe",
                    len(plot_only_cfgs),
                )
                btn.setIcon(Icons.save())
                btn.setObjectName("btnRowPrimary")
                btn.setMaximumWidth(220)
                btn.clicked.connect(lambda: self.prompt_and_save_recipe(plot_only_cfgs))
                self._insert_before_stretch(btn)

        self._active_card = None
        self._scroll_to_bottom()

    def prompt_and_save_recipe(self, configs: list) -> None:
        """Prompt for a name and persist *configs* as a new plot recipe.

        Used by the inline "Save N plot(s) as Recipe" button offered
        after the AI creates plots (see _on_result_ready) — general
        recipe browse/apply/save-all management now lives in the Graphs
        workspace itself (VWorkspaceGraphs), not here.
        """
        if not configs:
            return
        self.vm.refresh_recipe_store()
        name, ok = QInputDialog.getText(self, tr("Save Plot Recipe"), tr("Recipe name:"))
        if ok and name:
            self.vm.recipe_store.save_recipe(name, configs)
            QMessageBox.information(
                self,
                tr("Recipe Saved"),
                tr_plural(
                    "Saved '{name}' with {count} plot.",
                    "Saved '{name}' with {count} plots.",
                    len(configs),
                    name=name,
                ),
            )

    def _on_error(self, message: str) -> None:
        self._chunk_flush_timer.stop()
        if self._active_card and self._stream_buffer:
            current = self._active_card.current_streaming_text
            self._active_card.set_text(current + self._stream_buffer)
        self._stream_buffer = ""
        # Keep placeholder card if it already holds partial text or tool steps.
        if self._active_card:
            self._active_card.finalize_steps(cancelled=True)
            if not self._active_card.has_content():
                self._active_card.deleteLater()
            self._active_card = None
        card = _MessageCard(message, "error")
        card.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
        self._insert_before_stretch(card)
        self._scroll_to_bottom(force=True)

    def _on_tool_execution(self, name: str, result_text: str) -> None:
        # Backward-compatible status update; detailed timeline rows are driven
        # by tool_call_started / tool_call_finished.
        self._on_thinking_changed(True, tr("Executed tool '{name}'...", name=name))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_timestamp(timestamp: Optional[str]) -> str:
        if not timestamp:
            return ""
        try:
            return datetime.fromisoformat(timestamp).strftime("%y-%m-%d %H:%M")
        except ValueError:
            return timestamp

    def _add_card(self, text: str, role: str, timestamp: Optional[str] = None) -> _MessageCard:
        """Add a full-width message card for *role* to the conversation thread."""
        card = _MessageCard(text, role, timestamp=self._format_timestamp(timestamp))
        card.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
        self._insert_before_stretch(card)
        self._scroll_to_bottom()
        return card

    def _add_user_card(self, text: str, reply_to_index: Optional[int] = None, timestamp: Optional[str] = None) -> _MessageCard:
        if reply_to_index is not None:
            replied_content = self.vm.get_message_content(reply_to_index)
            if replied_content is not None:
                text = tr(
                    'Replying to:\n"{preview}"\n\n{message}',
                    preview=_preview(replied_content),
                    message=text,
                )
        return self._add_card(text, "user", timestamp)

    def _add_ai_card(self, text: str, timestamp: Optional[str] = None) -> _MessageCard:
        return self._add_card(text, "assistant", timestamp)

    def _insert_before_stretch(self, widget: QWidget) -> None:
        """Insert a widget just before the trailing stretch."""
        self.messages_layout.insertWidget(self.messages_layout.count() - 1, widget)

    def _is_near_bottom(self) -> bool:
        bar = self.scroll_area.verticalScrollBar()
        return (bar.maximum() - bar.value()) < 48

    def _on_scroll_to_bottom_clicked(self) -> None:
        self._scroll_to_bottom(force=True)

    def _scroll_to_bottom(self, force: bool = True) -> None:
        if not force and not self._is_near_bottom():
            return

        def _do_scroll():
            try:
                if hasattr(self, "scroll_area") and self.scroll_area is not None:
                    bar = self.scroll_area.verticalScrollBar()
                    if bar is not None:
                        bar.setValue(bar.maximum())
            except (RuntimeError, AttributeError):
                pass

        QTimer.singleShot(30, self, _do_scroll)

    def _update_scroll_to_bottom_visibility(self) -> None:
        bar = self.scroll_area.verticalScrollBar()
        near_bottom = bar.maximum() - bar.value() < 40
        self.btn_scroll_to_bottom.setVisible(not near_bottom and bar.maximum() > 0)
        self._reposition_scroll_to_bottom_button()

    def _reposition_scroll_to_bottom_button(self) -> None:
        margin = 10
        sb = self.scroll_area.verticalScrollBar()
        sb_w = sb.width() if sb is not None and sb.isVisible() else 0
        x = self.scroll_area.width() - sb_w - self.btn_scroll_to_bottom.width() - margin
        y = self.scroll_area.height() - self.btn_scroll_to_bottom.height() - margin
        self.btn_scroll_to_bottom.move(max(0, x), max(0, y))
        self.btn_scroll_to_bottom.raise_()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reposition_scroll_to_bottom_button()

    def apply_theme(self, theme: str = "") -> None:
        """Refresh AI chat panel icons, composer, and existing message cards on theme switch."""
        self._apply_composer_theme()
        self._apply_dictation_bar_theme()
        self._apply_notice_theme()
        if hasattr(self, "btn_history"):
            self.btn_history.setIcon(Icons.history(size=16))
        if hasattr(self, "btn_new_chat"):
            self.btn_new_chat.setIcon(Icons.plus(size=16))
        if hasattr(self, "btn_clear"):
            self.btn_clear.setIcon(Icons.trash(size=16))
        if hasattr(self, "btn_refresh_models"):
            self.btn_refresh_models.setIcon(Icons.refresh(size=14))
        if hasattr(self, "btn_mic"):
            self._update_mic_button_ui()
        if hasattr(self, "_btn_reply_close"):
            self._btn_reply_close.setIcon(Icons.close(size=12))
        if self.vm.is_busy():
            self._apply_stop_button_style()
        else:
            self._apply_send_button_style()
        if hasattr(self, "messages_layout"):
            for i in range(self.messages_layout.count()):
                w = self.messages_layout.itemAt(i).widget()
                if w is None:
                    continue
                if isinstance(w, _MessageCard):
                    w.apply_theme()
                else:
                    for card in w.findChildren(_MessageCard):
                        card.apply_theme()




