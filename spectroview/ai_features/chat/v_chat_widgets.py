"""
spectroview/ai_features/chat/v_chat_widgets.py
--------------------------------------
Reusable PySide6 widgets and formatting helpers for the AI Chat panel's
collapsible tool-activity timeline and Markdown rendering.

No ViewModel or Model classes are imported here; widgets are pure View
components styled from ``spectroview.view.theme`` tokens and localized via
``spectroview.i18n``.
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import markdown
from PySide6.QtCore import Qt, QTimer, QSize, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QKeyEvent, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from spectroview.i18n import (
    bind_placeholder,
    bind_text,
    bind_tooltip,
    on_language_changed,
    tr,
    tr_plural,
)
from spectroview.view.components.common.markdown_utils import ensure_markdown_spacing
from spectroview.view.theme import Icons, current_tokens


# ═══════════════════════════════════════════════════════════════════════════
# Pure-Python formatting helpers
# ═══════════════════════════════════════════════════════════════════════════

_PRIORITY_ARG_KEYS: Tuple[str, ...] = (
    "dataset_id",
    "map_name",
    "df_name",
    "workspace",
    "plot_style",
    "x",
    "y",
    "z",
    "xmin",
    "xmax",
    "mode",
    "graph_id",
    "filename",
    "file_path",
    "uri",
    "expression",
    "query",
)


def format_duration(duration_ms: Optional[int]) -> str:
    """Format an elapsed duration in milliseconds as a concise human string."""
    if duration_ms is None:
        return ""
    ms = max(0, int(duration_ms))
    if ms < 1000:
        return f"{ms} ms"
    if ms < 60_000:
        return f"{ms / 1000.0:.1f} s"
    mins, rem_s = divmod(ms // 1000, 60)
    return f"{mins}m {rem_s}s"


def _fmt_tok(count: int) -> str:
    n = max(0, int(count))
    if n >= 1_000_000:
        return f"{n / 1_000_000.0:.1f}M"
    if n >= 1000:
        return f"{n / 1000.0:.1f}k"
    return str(n)


def format_token_usage(usage: Optional[Dict[str, Any]]) -> str:
    """Format normalized token-usage metrics as a concise summary badge."""
    if not isinstance(usage, dict):
        return ""
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    cached_tok = int(usage.get("cached_tokens") or 0)
    if not (in_tok or out_tok):
        return ""
    text = tr("{input} in · {output} out", input=_fmt_tok(in_tok), output=_fmt_tok(out_tok))
    if cached_tok > 0:
        text += " · " + tr("{cached} cached", cached=_fmt_tok(cached_tok))
    return text


def _compact_value(value: Any, max_len: int = 28) -> str:
    """Render a single tool argument value concisely for the collapsed row."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        flat = value.replace("\n", " ").strip()
        if len(flat) > max_len:
            return flat[: max_len - 1] + "…"
        return flat
    if isinstance(value, list):
        if len(value) == 0:
            return "[]"
        if len(value) <= 2 and all(isinstance(v, (str, int, float, bool)) for v in value):
            joined = ", ".join(_compact_value(v, 14) for v in value)
            if len(joined) <= max_len:
                return f"[{joined}]"
        return f"[{len(value)} items]"
    if isinstance(value, dict):
        if len(value) == 0:
            return "{}"
        return f"{{{len(value)} keys}}"
    text = str(value).replace("\n", " ")
    return text[: max_len - 1] + "…" if len(text) > max_len else text


def summarize_tool_args(arguments: Any, max_chars: int = 72) -> str:
    """Produce a compact single-line summary of a tool call's arguments."""
    if arguments is None or arguments == "" or arguments == {}:
        return ""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (TypeError, ValueError):
            flat = arguments.replace("\n", " ").strip()
            return flat[: max_chars - 1] + "…" if len(flat) > max_chars else flat
        arguments = parsed

    if not isinstance(arguments, dict):
        return _compact_value(arguments, max_chars)

    if not arguments:
        return ""

    # Prioritize domain-meaningful keys first, then remaining keys in order.
    ordered_keys: List[str] = [k for k in _PRIORITY_ARG_KEYS if k in arguments]
    ordered_keys.extend(k for k in arguments.keys() if k not in ordered_keys)

    parts: List[str] = []
    for key in ordered_keys:
        val_str = _compact_value(arguments[key])
        parts.append(f"{key}={val_str}")
        if sum(len(p) for p in parts) + 2 * max(0, len(parts) - 1) >= max_chars:
            break

    summary = ", ".join(parts)
    if len(summary) > max_chars:
        return summary[: max_chars - 1] + "…"
    return summary


def format_json_payload(payload: Any, max_chars: int = 4000) -> Tuple[str, bool]:
    """Pretty-print a JSON object/string payload, optionally truncating it.

    Returns ``(display_text, was_truncated)``.
    """
    full_text = _format_json_full(payload)
    if max_chars is not None and max_chars > 0 and len(full_text) > max_chars:
        return full_text[:max_chars], True
    return full_text, False


def _format_json_full(payload: Any) -> str:
    """Return the full pretty-printed string representation of *payload*."""
    if payload is None:
        return ""
    if isinstance(payload, (dict, list)):
        if not payload:
            return ""
        try:
            return json.dumps(payload, indent=2, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(payload)
    if isinstance(payload, str):
        stripped = payload.strip()
        if not stripped:
            return ""
        if stripped[0] in ("{", "["):
            try:
                parsed = json.loads(stripped)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except (TypeError, ValueError):
                pass
        return payload
    return str(payload)


def _auto_fit_plain_text_height(edit: QPlainTextEdit, min_h: int = 36, max_h: int = 200) -> None:
    """Resize a read-only ``QPlainTextEdit`` to fit its lines within ``[min_h, max_h]``."""
    line_count = max(1, edit.blockCount())
    line_h = edit.fontMetrics().lineSpacing()
    doc_margin = int(edit.document().documentMargin() * 2) + 8
    target = max(min_h, min(line_count * line_h + doc_margin, max_h))
    edit.setFixedHeight(target)


def _has_qss_stylesheet() -> bool:
    app = QApplication.instance()
    return bool(app is not None and app.styleSheet())


# ═══════════════════════════════════════════════════════════════════════════
# Compact UI primitives
# ═══════════════════════════════════════════════════════════════════════════

class _ElidedLabel(QLabel):
    """Single-line label that paints right-elided text without widening layouts."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._full_text: str = text
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)

    def setText(self, text: str) -> None:  # type: ignore[override]
        self._full_text = text or ""
        super().setText(self._full_text)
        self.update()

    def text(self) -> str:  # type: ignore[override]
        return self._full_text

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(min(hint.width(), 120), hint.height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.fontMetrics().height())

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        metrics = self.fontMetrics()
        rect = self.contentsRect()
        elided = metrics.elidedText(self._full_text, Qt.ElideRight, max(0, rect.width()))
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment() | Qt.AlignVCenter), elided)


# ═══════════════════════════════════════════════════════════════════════════
# Graph / Figure citation parsing & HTML linkification
# ═══════════════════════════════════════════════════════════════════════════

_GRAPH_CITATION_URL_RE = re.compile(
    r"^(?:plume-)?spectroview://graph/(\d+)(?:/|\?|#|$)",
    re.IGNORECASE,
)

_HTML_TAG_OR_TEXT_RE = re.compile(r"(<[^>]+>)")
_HREF_ATTR_RE = re.compile(
    r"""href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""",
    re.IGNORECASE,
)
_CLASS_ATTR_RE = re.compile(
    r"""class\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""",
    re.IGNORECASE,
)
_GRAPH_TEXT_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:Graphs?|Graphiques?|Diagramme?|Графики?|图表)\s*#?\s*\d+"
    r"(?:\s*(?:,|/|&|\band\b|\bet\b|\bund\b|\bи\b|[–—-])\s*#\s*\d+)*",
    re.IGNORECASE,
)
_SINGLE_GRAPH_NUM_RE = re.compile(r"(\d+)")


def parse_graph_citation_url(url: str) -> Optional[int]:
    """Return the positive integer graph ID from a graph citation URL, or ``None``."""
    if not url:
        return None
    m = _GRAPH_CITATION_URL_RE.match(url.strip())
    if not m:
        return None
    gid = int(m.group(1))
    return gid if gid >= 1 else None


def _ensure_cite_class(open_anchor_tag: str) -> str:
    """Add ``graph-cite`` CSS class to an HTML ``<a>`` opening tag."""
    cm = _CLASS_ATTR_RE.search(open_anchor_tag)
    if cm:
        existing = cm.group(1) if cm.group(1) is not None else (
            cm.group(2) if cm.group(2) is not None else (cm.group(3) or "")
        )
        classes = existing.split()
        if "graph-cite" in classes:
            return open_anchor_tag
        updated = f'class="{existing} graph-cite"'
        return open_anchor_tag[: cm.start()] + updated + open_anchor_tag[cm.end() :]
    return open_anchor_tag[:-1] + ' class="graph-cite">'


def _linkify_graph_text_segment(text: str) -> str:
    """Convert plain-text graph references (e.g. ``Graph #1``, ``Graphs #1, #2``) to anchors."""
    if not text:
        return text

    def _replace_run(match: re.Match[str]) -> str:
        run = match.group(0)
        # Find leading keyword + first number, then any chained `#N` entries.
        first_num = _SINGLE_GRAPH_NUM_RE.search(run)
        if not first_num:
            return run
        parts: List[str] = []
        first_gid = int(first_num.group(1))
        lead_text = run[: first_num.end()]
        if first_gid >= 1:
            parts.append(
                f'<a class="graph-cite" href="spectroview://graph/{first_gid}">{lead_text}</a>'
            )
        else:
            parts.append(lead_text)
        rest = run[first_num.end() :]
        pos = 0
        for cm in re.finditer(r"#\s*(\d+)", rest):
            parts.append(rest[pos : cm.start()])
            gid = int(cm.group(1))
            token = cm.group(0)
            if gid >= 1:
                parts.append(
                    f'<a class="graph-cite" href="spectroview://graph/{gid}">{token}</a>'
                )
            else:
                parts.append(token)
            pos = cm.end()
        parts.append(rest[pos:])
        return "".join(parts)

    return _GRAPH_TEXT_REF_RE.sub(_replace_run, text)


def linkify_graph_citations(html: str) -> str:
    """Decorate graph citation links and auto-link plain-text graph references.

    Skips text inside ``<a>``, ``<code>``, and ``<pre>`` elements so code blocks
    and existing links are never corrupted.
    """
    if not html:
        return html
    tokens = _HTML_TAG_OR_TEXT_RE.split(html)
    out: List[str] = []
    anchor_depth = 0
    code_depth = 0
    pre_depth = 0

    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("<") and tok.endswith(">"):
            lower = tok.lower()
            if lower.startswith("<a ") or lower == "<a>":
                hm = _HREF_ATTR_RE.search(tok)
                if hm:
                    href = (
                        hm.group(1) if hm.group(1) is not None else (
                            hm.group(2) if hm.group(2) is not None else (hm.group(3) or "")
                        )
                    )
                    if parse_graph_citation_url(href) is not None:
                        tok = _ensure_cite_class(tok)
                anchor_depth += 1
            elif lower.startswith("</a"):
                anchor_depth = max(0, anchor_depth - 1)
            elif lower.startswith("<code") and not lower.endswith("/>"):
                code_depth += 1
            elif lower.startswith("</code"):
                code_depth = max(0, code_depth - 1)
            elif lower.startswith("<pre") and not lower.endswith("/>"):
                pre_depth += 1
            elif lower.startswith("</pre"):
                pre_depth = max(0, pre_depth - 1)
            out.append(tok)
        else:
            if anchor_depth == 0 and code_depth == 0 and pre_depth == 0:
                out.append(_linkify_graph_text_segment(tok))
            else:
                out.append(tok)
    return "".join(out)


class _MarkdownView(QTextBrowser):
    """Frameless, auto-sizing Markdown view with width-change caching and graph citations."""

    graph_citation_clicked = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None, is_muted: bool = False) -> None:
        super().__init__(parent)
        self._is_muted = is_muted
        self._raw_markdown: str = ""
        self._last_width: int = -1

        self.setOpenExternalLinks(False)
        self.setOpenLinks(False)
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.setMinimumWidth(10)
        self.setStyleSheet("background: transparent; border: none;")

        self.anchorClicked.connect(self._on_anchor_clicked)
        self.highlighted.connect(self._on_anchor_highlighted)

    @property
    def raw_markdown(self) -> str:
        return self._raw_markdown

    def _on_anchor_clicked(self, url: QUrl) -> None:
        gid = parse_graph_citation_url(url.toString())
        if gid is not None:
            self.graph_citation_clicked.emit(gid)
            return
        if url.scheme().lower() in ("http", "https"):
            QDesktopServices.openUrl(url)

    def _on_anchor_highlighted(self, url: QUrl) -> None:
        gid = parse_graph_citation_url(url.toString())
        if gid is not None:
            self.setToolTip(
                tr("Click to open Graph #{graph_id} in Graphs workspace", graph_id=gid)
            )
        else:
            self.setToolTip("")

    def _build_css(self) -> str:
        tok = current_tokens()
        text_color = tok.text_secondary if self._is_muted else tok.text_primary
        font_size = "11px" if self._is_muted else "12px"
        margin_v = "2px" if self._is_muted else "4px"
        c = QColor(tok.accent)
        cite_alpha = "0.18" if tok.is_dark else "0.12"
        cite_bg = f"rgba({c.red()}, {c.green()}, {c.blue()}, {cite_alpha})"
        return (
            "<style>"
            f"body {{ color: {text_color}; font-size: {font_size}; margin: 0; padding: 0; }}"
            f"p {{ margin: {margin_v} 0; }}"
            f"a {{ color: {tok.accent}; }}"
            f"a.graph-cite {{ color: {tok.accent}; background-color: {cite_bg}; "
            "font-weight: 600; text-decoration: none; }"
            "table { border-collapse: collapse; width: 100%; margin-bottom: 8px; }"
            "th, td { border: 1px solid rgba(128, 128, 128, 0.3); padding: 5px; text-align: left; }"
            "th { background-color: rgba(128, 128, 128, 0.2); }"
            "code { background-color: rgba(128, 128, 128, 0.15); padding: 1px 4px; "
            "border-radius: 3px; font-family: monospace; }"
            "pre { background-color: rgba(128, 128, 128, 0.10); padding: 8px; "
            "border-radius: 5px; overflow-x: auto; }"
            "</style>"
        )

    def set_markdown(self, text: str) -> None:
        from spectroview.ai_features.utils.security import sanitize_chat_html

        self._raw_markdown = text or ""
        normalized = ensure_markdown_spacing(self._raw_markdown)
        html = markdown.markdown(normalized, extensions=["tables", "fenced_code", "codehilite"])
        html = sanitize_chat_html(html)
        html = linkify_graph_citations(html)
        self.setUpdatesEnabled(False)
        try:
            self.setHtml(self._build_css() + html)
            self._sync_height(force=True)
        finally:
            self.setUpdatesEnabled(True)

    def _sync_height(self, force: bool = False) -> None:
        width = self.viewport().width()
        if not force and width == self._last_width:
            return
        self._last_width = width
        if width > 0:
            self.document().setTextWidth(width)
        target_h = max(0, int(self.document().size().height()) + 5)
        self.setFixedHeight(target_h)

    def apply_theme(self) -> None:
        if self._raw_markdown:
            self.set_markdown(self._raw_markdown)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        width = self.viewport().width()
        if width != self._last_width:
            self.setUpdatesEnabled(False)
            try:
                self._sync_height(force=True)
            finally:
                self.setUpdatesEnabled(True)


# ═══════════════════════════════════════════════════════════════════════════
# Single tool call row (lazy expandable drawer)
# ═══════════════════════════════════════════════════════════════════════════

class _ClickableHeader(QFrame):
    """Compact clickable header row emitting ``clicked`` on left-button release."""

    clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _ToolCallItem(QFrame):
    """Compact single-line tool call entry with lazy-constructed detail drawer."""

    toggled = Signal(bool)
    MAX_PREVIEW_CHARS = 4000

    def __init__(
        self,
        call_id: str,
        tool_name: str,
        arguments: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("chatToolItem")
        self.call_id: str = call_id
        self.tool_name: str = tool_name
        self._arguments: Any = arguments
        self._result_text: str = ""
        self.status: str = "running"  # "running" | "success" | "error" | "cancelled"
        self.is_error: bool = False
        self.duration_ms: Optional[int] = None
        self._expanded: bool = False
        self._started_at: float = time.monotonic()
        self._full_output_loaded: bool = False

        # Lazy detail drawer widgets (built only on first expand)
        self._details_container: Optional[QFrame] = None
        self._args_edit: Optional[QPlainTextEdit] = None
        self._result_label: Optional[QLabel] = None
        self._result_edit: Optional[QPlainTextEdit] = None
        self._btn_copy_args: Optional[QPushButton] = None
        self._btn_copy_result: Optional[QPushButton] = None
        self._btn_show_full: Optional[QPushButton] = None

        # Parented timer for live elapsed time while running
        self._run_timer = QTimer(self)
        self._run_timer.setInterval(350)
        self._run_timer.timeout.connect(self._on_run_tick)

        self._build_header()
        self._run_timer.start()
        self.apply_theme()
        on_language_changed(self, self._retranslate)

    def _build_header(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._root_layout = root

        self._header = _ClickableHeader(self)
        self._header.setObjectName("chatToolHeader")
        self._header.setMinimumHeight(26)
        self._header.clicked.connect(self.toggle_expanded)
        bind_tooltip(self._header, "Expand or collapse tool details")

        h = QHBoxLayout(self._header)
        h.setContentsMargins(5, 2, 6, 2)
        h.setSpacing(4)

        self._lbl_chevron = QLabel(self._header)
        self._lbl_chevron.setFixedSize(12, 12)
        self._lbl_chevron.setAlignment(Qt.AlignCenter)
        h.addWidget(self._lbl_chevron)

        self._lbl_status_icon = QLabel(self._header)
        self._lbl_status_icon.setFixedSize(13, 13)
        self._lbl_status_icon.setAlignment(Qt.AlignCenter)
        h.addWidget(self._lbl_status_icon)

        self._lbl_name = QLabel(self.tool_name, self._header)
        name_font = QFont(self._lbl_name.font())
        name_font.setPointSize(9)
        name_font.setWeight(QFont.DemiBold)
        self._lbl_name.setFont(name_font)
        h.addWidget(self._lbl_name)

        self._lbl_args = _ElidedLabel(summarize_tool_args(self._arguments), self._header)
        args_font = QFont(self._lbl_args.font())
        args_font.setPointSize(9)
        self._lbl_args.setFont(args_font)
        h.addWidget(self._lbl_args, stretch=1)

        self._lbl_badge = QLabel(tr("Running…"), self._header)
        self._lbl_badge.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(self._lbl_badge)

        root.addWidget(self._header)

    def _build_details(self) -> None:
        """Lazily construct the Arguments and Result detail drawer."""
        if self._details_container is not None:
            return

        container = QFrame(self)
        container.setObjectName("chatToolDetails")
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(6, 4, 6, 6)
        vbox.setSpacing(3)

        mono_font = QFont()
        mono_font.setStyleHint(QFont.Monospace)
        mono_font.setFamilies(["Menlo", "Consolas", "DejaVu Sans Mono", "monospace"])
        mono_font.setPointSize(8)

        # Arguments header + copy
        args_hdr = QHBoxLayout()
        args_hdr.setContentsMargins(0, 0, 0, 0)
        lbl_args_title = QLabel(container)
        bind_text(lbl_args_title, "Arguments")
        lbl_args_title.setProperty("_chat_section_title", True)
        args_hdr.addWidget(lbl_args_title)
        args_hdr.addStretch(1)

        btn_copy_args = QPushButton(container)
        bind_tooltip(btn_copy_args, "Copy arguments")
        btn_copy_args.setCursor(Qt.PointingHandCursor)
        btn_copy_args.setFixedSize(20, 18)
        btn_copy_args.setFlat(True)
        btn_copy_args.clicked.connect(self._copy_arguments)
        args_hdr.addWidget(btn_copy_args)
        vbox.addLayout(args_hdr)

        args_edit = QPlainTextEdit(container)
        args_edit.setReadOnly(True)
        args_edit.setFont(mono_font)
        args_edit.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        args_edit.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        bind_placeholder(args_edit, "No arguments")
        vbox.addWidget(args_edit)

        # Result / Error header + copy
        res_hdr = QHBoxLayout()
        res_hdr.setContentsMargins(0, 2, 0, 0)
        lbl_res_title = QLabel(container)
        lbl_res_title.setProperty("_chat_section_title", True)
        res_hdr.addWidget(lbl_res_title)
        res_hdr.addStretch(1)

        btn_copy_res = QPushButton(container)
        bind_tooltip(btn_copy_res, "Copy result")
        btn_copy_res.setCursor(Qt.PointingHandCursor)
        btn_copy_res.setFixedSize(20, 18)
        btn_copy_res.setFlat(True)
        btn_copy_res.clicked.connect(self._copy_result)
        res_hdr.addWidget(btn_copy_res)
        vbox.addLayout(res_hdr)

        res_edit = QPlainTextEdit(container)
        res_edit.setReadOnly(True)
        res_edit.setFont(mono_font)
        res_edit.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        res_edit.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        bind_placeholder(res_edit, "No output")
        vbox.addWidget(res_edit)

        btn_show_full = QPushButton(container)
        btn_show_full.setCursor(Qt.PointingHandCursor)
        btn_show_full.setFlat(True)
        btn_show_full.clicked.connect(self._show_full_output)
        btn_show_full.hide()
        vbox.addWidget(btn_show_full, alignment=Qt.AlignLeft)

        self._details_container = container
        self._args_edit = args_edit
        self._result_label = lbl_res_title
        self._result_edit = res_edit
        self._btn_copy_args = btn_copy_args
        self._btn_copy_result = btn_copy_res
        self._btn_show_full = btn_show_full

        self._root_layout.addWidget(container)
        self._populate_details()
        self._style_details()

    def _populate_details(self) -> None:
        if self._details_container is None:
            return
        if self._args_edit is not None:
            formatted_args, _ = format_json_payload(self._arguments, max_chars=8000)
            self._args_edit.setPlainText(formatted_args)
            _auto_fit_plain_text_height(self._args_edit, min_h=36, max_h=150)

        self._refresh_result_title()
        self._populate_result_box()

    def _refresh_result_title(self) -> None:
        if self._result_label is None:
            return
        self._result_label.setText(tr("Error") if self.is_error else tr("Result"))

    def _populate_result_box(self) -> None:
        if self._result_edit is None or self._btn_show_full is None:
            return
        if self.status == "running":
            self._result_edit.setPlainText(tr("Running…"))
            _auto_fit_plain_text_height(self._result_edit, min_h=36, max_h=220)
            self._btn_show_full.hide()
            return

        if self._full_output_loaded:
            full_text = _format_json_full(self._result_text)
            self._result_edit.setPlainText(full_text)
            _auto_fit_plain_text_height(self._result_edit, min_h=36, max_h=220)
            self._btn_show_full.hide()
            return

        preview, truncated = format_json_payload(
            self._result_text, max_chars=self.MAX_PREVIEW_CHARS
        )
        self._result_edit.setPlainText(preview)
        _auto_fit_plain_text_height(self._result_edit, min_h=36, max_h=220)
        if truncated:
            full_len = len(_format_json_full(self._result_text))
            self._btn_show_full.setText(tr("Show full output ({count} chars)", count=full_len))
            self._btn_show_full.show()
        else:
            self._btn_show_full.hide()

    def _show_full_output(self) -> None:
        self._full_output_loaded = True
        self._populate_result_box()

    def _copy_arguments(self) -> None:
        text = _format_json_full(self._arguments)
        QApplication.clipboard().setText(text)

    def _copy_result(self) -> None:
        QApplication.clipboard().setText(self._result_text)

    # ── State transitions ────────────────────────────────────────────

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded and (
            not expanded or self._details_container is not None
        ):
            return
        self._expanded = expanded
        if expanded:
            self._build_details()
            if self._details_container is not None:
                self._details_container.show()
        elif self._details_container is not None:
            self._details_container.hide()
        self._update_chevron()
        self.toggled.emit(self._expanded)

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def set_finished(
        self,
        result_text: str,
        is_error: bool = False,
        duration_ms: Optional[int] = None,
    ) -> None:
        self._run_timer.stop()
        self._result_text = result_text or ""
        self.is_error = bool(is_error)
        self.duration_ms = duration_ms
        self.status = "error" if self.is_error else "success"
        self._full_output_loaded = False
        self._refresh_header_state()
        if self._details_container is not None:
            self._refresh_result_title()
            self._populate_result_box()
            self._style_details()

    def set_cancelled(self) -> None:
        if self.status != "running":
            return
        self._run_timer.stop()
        self.status = "cancelled"
        self._refresh_header_state()
        if self._details_container is not None:
            self._populate_result_box()

    def _on_run_tick(self) -> None:
        try:
            if self.status != "running":
                self._run_timer.stop()
                return
            elapsed = int(time.monotonic() - self._started_at)
            if elapsed >= 1:
                self._lbl_badge.setText(tr("Running ({seconds}s)…", seconds=elapsed))
            else:
                self._lbl_badge.setText(tr("Running…"))
        except (RuntimeError, AttributeError):
            pass

    def _retranslate(self) -> None:
        self._refresh_header_state()
        if self._details_container is not None:
            self._refresh_result_title()
            if self.status == "running" or (
                self._btn_show_full is not None and self._btn_show_full.isVisible()
            ):
                self._populate_result_box()

    # ── Theme & visual helpers ───────────────────────────────────────

    def _update_chevron(self) -> None:
        tok = current_tokens()
        icon_name = "chevron_down" if self._expanded else "chevron_right"
        self._lbl_chevron.setPixmap(Icons.pixmap(icon_name, size=11, color=tok.text_muted))

    def _refresh_header_state(self) -> None:
        tok = current_tokens()
        self._update_chevron()
        if self.status == "running":
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("refresh", size=12, color=tok.accent)
            )
            elapsed = int(time.monotonic() - self._started_at)
            self._lbl_badge.setText(
                tr("Running ({seconds}s)…", seconds=elapsed)
                if elapsed >= 1
                else tr("Running…")
            )
            self._lbl_badge.setStyleSheet(
                f"color: {tok.accent}; font-size: 10px; font-weight: 600;"
            )
        elif self.status == "error":
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("alert_circle", size=12, color=tok.error)
            )
            dur = format_duration(self.duration_ms)
            badge = f"{tr('Failed')} · {dur}" if dur else tr("Failed")
            self._lbl_badge.setText(badge)
            self._lbl_badge.setStyleSheet(
                f"color: {tok.error}; font-size: 10px; font-weight: 600;"
            )
        elif self.status == "cancelled":
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("close", size=11, color=tok.text_muted)
            )
            self._lbl_badge.setText(tr("Stopped"))
            self._lbl_badge.setStyleSheet(f"color: {tok.text_muted}; font-size: 10px;")
        else:
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("check", size=12, color=tok.success)
            )
            self._lbl_badge.setText(format_duration(self.duration_ms))
            self._lbl_badge.setStyleSheet(f"color: {tok.text_muted}; font-size: 10px;")

    def _style_details(self) -> None:
        if self._details_container is None:
            return
        tok = current_tokens()
        if _has_qss_stylesheet():
            self._details_container.setStyleSheet("")
        else:
            self._details_container.setStyleSheet(
                f"QFrame#chatToolDetails {{ background: {tok.surface_sunken}; "
                f"border-top: 1px solid {tok.border_subtle}; "
                "border-bottom-left-radius: 4px; border-bottom-right-radius: 4px; }"
            )
        for lbl in self._details_container.findChildren(QLabel):
            if lbl.property("_chat_section_title"):
                color = tok.error if (lbl is self._result_label and self.is_error) else tok.text_secondary
                lbl.setStyleSheet(f"color: {color}; font-size: 10px; font-weight: 600;")
        edit_css = (
            f"QPlainTextEdit {{ background: {tok.input_bg}; color: {tok.text_primary}; "
            f"border: 1px solid {tok.border_subtle}; border-radius: 4px; padding: 3px; }}"
        )
        if self._args_edit is not None:
            self._args_edit.setStyleSheet(edit_css)
        if self._result_edit is not None:
            self._result_edit.setStyleSheet(edit_css)
        for btn in (self._btn_copy_args, self._btn_copy_result):
            if btn is not None:
                btn.setIcon(Icons.copy(size=11, color=tok.text_muted))
                btn.setStyleSheet("QPushButton { background: transparent; border: none; }")
        if self._btn_show_full is not None:
            self._btn_show_full.setStyleSheet(
                f"QPushButton {{ color: {tok.accent}; background: transparent; "
                "border: none; font-size: 10px; font-weight: 600; padding: 1px 0px; }"
                "QPushButton:hover { text-decoration: underline; }"
            )

    def apply_theme(self) -> None:
        tok = current_tokens()
        if _has_qss_stylesheet():
            self.setStyleSheet("")
        else:
            self.setStyleSheet(
                f"QFrame#chatToolItem {{ background: {tok.surface}; "
                f"border: 1px solid {tok.border_subtle}; border-radius: 5px; }}"
                f"QFrame#chatToolHeader:hover {{ background: {tok.surface_hover}; }}"
            )
        self._lbl_name.setStyleSheet(f"color: {tok.text_primary};")
        self._lbl_args.setStyleSheet(f"color: {tok.text_muted};")
        self._refresh_header_state()
        self._style_details()


# ═══════════════════════════════════════════════════════════════════════════
# Collapsible container for all intermediate narrations & tool calls
# ═══════════════════════════════════════════════════════════════════════════

class _AgentStepsSection(QFrame):
    """Collapsible timeline grouping intermediate narrations and tool calls."""

    graph_citation_clicked = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("chatStepsSection")
        self._expanded: bool = True
        self._items_by_id: Dict[str, _ToolCallItem] = {}
        self._tool_items: List[_ToolCallItem] = []
        self._narration_views: List[_MarkdownView] = []
        self._cancelled: bool = False
        self._token_usage: Optional[Dict[str, Any]] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._header = _ClickableHeader(self)
        self._header.setObjectName("chatStepsHeader")
        self._header.setMinimumHeight(26)
        self._header.clicked.connect(self.toggle_expanded)
        bind_tooltip(self._header, "Expand or collapse agent steps")

        h = QHBoxLayout(self._header)
        h.setContentsMargins(6, 3, 6, 3)
        h.setSpacing(5)

        self._lbl_chevron = QLabel(self._header)
        self._lbl_chevron.setFixedSize(12, 12)
        self._lbl_chevron.setAlignment(Qt.AlignCenter)
        h.addWidget(self._lbl_chevron)

        self._lbl_status_icon = QLabel(self._header)
        self._lbl_status_icon.setFixedSize(13, 13)
        self._lbl_status_icon.setAlignment(Qt.AlignCenter)
        h.addWidget(self._lbl_status_icon)

        self._lbl_summary = _ElidedLabel("", self._header)
        summary_font = QFont(self._lbl_summary.font())
        summary_font.setPointSize(9)
        summary_font.setWeight(QFont.DemiBold)
        self._lbl_summary.setFont(summary_font)
        h.addWidget(self._lbl_summary, stretch=1)

        root.addWidget(self._header)

        self._body = QFrame(self)
        self._body.setObjectName("chatStepsBody")
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(6, 3, 6, 5)
        self._body_layout.setSpacing(3)
        root.addWidget(self._body)

        self.apply_theme()
        self.hide()
        on_language_changed(self, self._retranslate)

    # ── Queries ──────────────────────────────────────────────────────

    def has_steps(self) -> bool:
        return bool(self._tool_items or self._narration_views)

    @property
    def tool_count(self) -> int:
        return len(self._tool_items)

    @property
    def tool_items(self) -> List[_ToolCallItem]:
        return list(self._tool_items)

    def narration_texts(self) -> List[str]:
        return [v.raw_markdown for v in self._narration_views if v.raw_markdown.strip()]

    def is_expanded(self) -> bool:
        return self._expanded

    # ── Mutators ─────────────────────────────────────────────────────

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self._body.setVisible(self._expanded)
        self._refresh_header()

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def add_narration(self, text: str) -> Optional[_MarkdownView]:
        if not text or not text.strip():
            return None
        view = _MarkdownView(self._body, is_muted=True)
        view.graph_citation_clicked.connect(self.graph_citation_clicked.emit)
        view.set_markdown(text)
        self._narration_views.append(view)
        self._body_layout.addWidget(view)
        self.show()
        self._body.setVisible(self._expanded)
        self._refresh_header()
        return view

    def start_tool_call(self, call_id: str, name: str, arguments: Any) -> _ToolCallItem:
        self._cancelled = False
        item = _ToolCallItem(call_id, name, arguments, self._body)
        self._tool_items.append(item)
        if call_id:
            self._items_by_id[call_id] = item
        self._body_layout.addWidget(item)
        self.show()
        self._body.setVisible(self._expanded)
        self._refresh_header()
        return item

    def finish_tool_call(
        self,
        call_id: str,
        name: str,
        arguments: Any,
        result_text: str,
        is_error: bool,
        duration_ms: Optional[int],
    ) -> _ToolCallItem:
        item = self._items_by_id.get(call_id) if call_id else None
        if item is None:
            # History reload or missed start signal — append completed item directly.
            item = _ToolCallItem(call_id, name, arguments, self._body)
            self._tool_items.append(item)
            if call_id:
                self._items_by_id[call_id] = item
            self._body_layout.addWidget(item)
        item.set_finished(result_text, is_error=is_error, duration_ms=duration_ms)
        self.show()
        self._body.setVisible(self._expanded)
        self._refresh_header()
        return item

    def mark_all_finished(self, cancelled: bool = False) -> None:
        if cancelled:
            self._cancelled = True
        for item in self._tool_items:
            if item.status == "running":
                item.set_cancelled()
        self._refresh_header()

    def set_token_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        """Display aggregated token-usage telemetry in the steps header."""
        self._token_usage = dict(usage) if isinstance(usage, dict) else None
        if format_token_usage(self._token_usage):
            self.show()
        self._refresh_header()

    # ── Header summary & theme ───────────────────────────────────────

    def _tool_names_preview(self) -> str:
        seen: List[str] = []
        for item in self._tool_items:
            if item.tool_name and item.tool_name not in seen:
                seen.append(item.tool_name)
        if not seen:
            return ""
        head = seen[:2]
        remaining = len(seen) - len(head)
        return ", ".join(head) + (f", +{remaining}" if remaining > 0 else "")

    def _refresh_header(self) -> None:
        tok = current_tokens()
        chevron = "chevron_down" if self._expanded else "chevron_right"
        self._lbl_chevron.setPixmap(Icons.pixmap(chevron, size=11, color=tok.text_muted))

        running_items = [it for it in self._tool_items if it.status == "running"]
        error_count = sum(1 for it in self._tool_items if it.is_error)
        total_ms_values = [it.duration_ms for it in self._tool_items if it.duration_ms is not None]
        total_ms = sum(total_ms_values) if total_ms_values else None
        count = len(self._tool_items)

        if running_items:
            active = running_items[-1]
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("refresh", size=12, color=tok.accent)
            )
            text = tr("Running '{name}'…", name=active.tool_name)
            if count > 1:
                text += " · " + tr_plural("{count} tool call", "{count} tool calls", count)
            self._lbl_summary.setText(text)
            self._lbl_summary.setStyleSheet(f"color: {tok.accent};")
            return

        if count == 0:
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("close" if self._cancelled else "refresh", size=12, color=tok.text_muted)
            )
            self._lbl_summary.setText(tr("Stopped") if self._cancelled else tr("Working…"))
            self._lbl_summary.setStyleSheet(f"color: {tok.text_secondary};")
            return

        if error_count > 0:
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("alert_circle", size=12, color=tok.error)
            )
            color = tok.error
        elif self._cancelled:
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("close", size=12, color=tok.text_muted)
            )
            color = tok.text_secondary
        else:
            self._lbl_status_icon.setPixmap(
                Icons.pixmap("check", size=12, color=tok.success)
            )
            color = tok.text_secondary

        parts = [tr_plural("{count} tool call", "{count} tool calls", count)]
        if error_count > 0:
            parts.append(tr_plural("{count} error", "{count} errors", error_count))
        if self._cancelled:
            parts.append(tr("Stopped"))
        dur_str = format_duration(total_ms)
        if dur_str:
            parts.append(dur_str)
        tok_str = format_token_usage(self._token_usage)
        if tok_str:
            parts.append(tok_str)

        summary = " · ".join(parts)
        if not self._expanded:
            preview = self._tool_names_preview()
            if preview:
                summary += f" — {preview}"
        self._lbl_summary.setText(summary)
        self._lbl_summary.setStyleSheet(f"color: {color};")

    def _retranslate(self) -> None:
        self._refresh_header()

    def apply_theme(self) -> None:
        tok = current_tokens()
        if _has_qss_stylesheet():
            self.setStyleSheet("")
            self._body.setStyleSheet("")
        else:
            self.setStyleSheet(
                f"QFrame#chatStepsSection {{ background: {tok.surface_sunken}; "
                f"border: 1px solid {tok.border_subtle}; border-radius: 6px; }}"
                f"QFrame#chatStepsHeader:hover {{ background: {tok.surface_hover}; }}"
            )
            self._body.setStyleSheet(
                f"QFrame#chatStepsBody {{ border-left: 2px solid {tok.border_strong}; "
                "margin-left: 4px; padding-left: 4px; }"
            )
        self._refresh_header()
        for view in self._narration_views:
            view.apply_theme()
        for item in self._tool_items:
            item.apply_theme()

# ═══════════════════════════════════════════════════════════════════════════
# Message card, composer, and status indicator widgets
# ═══════════════════════════════════════════════════════════════════════════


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
