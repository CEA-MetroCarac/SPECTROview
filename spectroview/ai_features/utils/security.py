"""spectroview/ai_features/utils/security.py

Centralized application-layer security helpers for SPECTROview AI features:
- Filesystem path and extension boundary validation (blocks UNC paths, null
  bytes, sensitive OS/user directories, secret files, and writes inside the
  installed ``spectroview/`` package).
- Prompt-label and metadata sanitization against indirect prompt injection and
  delimiter breakout.
- Stdlib HTML sanitizer for AI Chat Markdown output (blocks scripts, embeds,
  event handlers, ``javascript:``/``data:`` URLs, and external tracking images).

Pure Python / stdlib only — zero Qt or heavy scientific imports.
"""
from __future__ import annotations

import html
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Optional, Set, Tuple
from urllib.parse import urlsplit


ALLOWED_DATAFRAME_EXTENSIONS: frozenset[str] = frozenset({
    ".csv", ".tsv", ".txt", ".xlsx", ".xls",
})

ALLOWED_LOAD_EXTENSIONS: frozenset[str] = frozenset({
    ".txt", ".csv", ".tsv", ".dat", ".asc",
    ".wdf", ".spc", ".l6s", ".l6m", ".ngs", ".ngc",
    ".xlsx", ".xls",
    ".spectra", ".maps", ".graphs",
    ".json",
})

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

_SENSITIVE_DIR_PARTS: frozenset[str] = frozenset({
    ".ssh", ".aws", ".gnupg", ".kube", ".azure", ".docker",
})

_SENSITIVE_FILENAMES: frozenset[str] = frozenset({
    ".env", ".netrc", ".git-credentials", ".pgpass", ".pypirc", ".npmrc",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "shadow", "passwd", "credentials", "credentials.json",
    "secrets.yaml", "secrets.yml", "secrets.json",
})

_FORBIDDEN_POSIX_PREFIXES: Tuple[str, ...] = (
    "/proc", "/sys", "/dev", "/etc", "/private/etc",
)

_FORBIDDEN_WIN_SUBSTRINGS: Tuple[str, ...] = (
    "\\windows\\system32",
    "\\windows\\syswow64",
    "\\windows\\system\\",
)

_PROMPT_TAG_RE = re.compile(
    r"</?\s*(?:system|assistant|user|tool|instructions|user_skill|external_mcp_result|developer)\b[^>]*>",
    re.IGNORECASE,
)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def is_unc_path(raw: str) -> bool:
    """Return ``True`` for Windows UNC / extended device paths."""
    if not raw:
        return False
    s = str(raw).strip()
    return (
        s.startswith("\\\\")
        or s.startswith("//")
        or s.startswith("\\\\?\\")
        or s.startswith("\\\\.\\")
    )


def _check_path_safety(
    raw: str,
    *,
    purpose: str = "read",
    is_dir: bool = False,
) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Path must be a non-empty string.")
    if "\x00" in raw:
        raise ValueError("Null bytes are not allowed in file paths.")
    if is_unc_path(raw):
        raise ValueError("Network UNC and device paths are not allowed.")

    candidate = Path(raw).expanduser()
    resolved = candidate.resolve()

    for p in (candidate, resolved):
        norm_posix = p.as_posix().lower()
        for prefix in _FORBIDDEN_POSIX_PREFIXES:
            if norm_posix == prefix or norm_posix.startswith(prefix + "/"):
                raise ValueError(f"Access to system path {p} is not allowed.")

        norm_win = str(p).replace("/", "\\").lower()
        for sub in _FORBIDDEN_WIN_SUBSTRINGS:
            if sub in norm_win:
                raise ValueError(f"Access to system path {p} is not allowed.")

        parts_low = {part.lower() for part in p.parts}
        if parts_low & _SENSITIVE_DIR_PARTS:
            raise ValueError(f"Access to sensitive directory in {p} is not allowed.")

        if not is_dir and p.name.lower() in _SENSITIVE_FILENAMES:
            raise ValueError(f"Access to sensitive file {p.name!r} is not allowed.")

    if purpose == "write":
        try:
            if resolved == _PACKAGE_ROOT or resolved.is_relative_to(_PACKAGE_ROOT):
                raise ValueError(
                    "Writing inside the SPECTROview application package is not allowed."
                )
        except ValueError as exc:
            if "not allowed" in str(exc):
                raise

    return resolved


def validate_safe_file_path(
    raw: str | os.PathLike[str],
    *,
    purpose: str = "read",
    allowed_extensions: Optional[Iterable[str]] = None,
    must_exist: bool = False,
) -> Path:
    """Validate and resolve a local file path for AI/MCP operations.

    Raises :class:`ValueError` on policy violations (UNC, null bytes,
    sensitive directories/files, writes inside ``spectroview/``, disallowed
    extensions, or missing required files).
    """
    resolved = _check_path_safety(os.fspath(raw), purpose=purpose, is_dir=False)
    if allowed_extensions is not None:
        allowed: Set[str] = {ext.lower() for ext in allowed_extensions}
        if resolved.suffix.lower() not in allowed:
            raise ValueError(
                f"File extension {resolved.suffix or '(none)'!r} is not allowed. "
                f"Supported: {sorted(allowed)}."
            )
    if must_exist and not resolved.is_file():
        raise ValueError(f"File does not exist: {raw}")
    return resolved


def validate_safe_directory_path(
    raw: str | os.PathLike[str],
    *,
    must_exist: bool = False,
) -> Path:
    """Validate and resolve a local directory path for AI/MCP operations."""
    resolved = _check_path_safety(os.fspath(raw), purpose="read", is_dir=True)
    if must_exist and not resolved.is_dir():
        raise ValueError(f"Directory does not exist: {raw}")
    return resolved


def sanitize_prompt_label(value: object, max_len: int = 120) -> str:
    """Sanitize untrusted dataset/column/graph names embedded in prompts."""
    text = str(value if value is not None else "")
    text = _CTRL_CHARS_RE.sub(" ", text)
    text = _PROMPT_TAG_RE.sub("[tag]", text)
    text = text.replace("```", "'''")
    text = " ".join(text.split())
    if max_len > 0 and len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def sanitize_metadata_value(value: object, max_len: int = 240) -> str:
    """Sanitize and redact untrusted metadata strings before prompt injection."""
    from spectroview.settings.secrets import redact_sensitive_text

    return redact_sensitive_text(sanitize_prompt_label(value, max_len=max_len))


_DROP_WITH_BODY_TAGS: frozenset[str] = frozenset({
    "script", "style", "iframe", "frame", "frameset", "object", "embed",
    "applet", "svg", "math", "form", "input", "button", "select", "textarea",
    "noscript",
})

_DROP_SELF_TAGS: frozenset[str] = frozenset({
    "meta", "link", "base",
})

_ALLOWED_LINK_SCHEMES: frozenset[str] = frozenset({
    "http", "https", "spectroview", "plume-spectroview",
})

_ALLOWED_IMG_SCHEMES: frozenset[str] = frozenset({
    "file", "",
})


class _ChatHTMLSanitizer(HTMLParser):
    """Allowlist-free dangerous-construct scrubber preserving safe Markdown HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._skip_stack: list[str] = []

    def _safe_url(self, value: str, *, allowed_schemes: frozenset[str]) -> Optional[str]:
        cleaned = html.unescape(value or "").strip()
        # Strip ASCII control chars / whitespace tricks used in "java\tscript:".
        compact = re.sub(r"[\x00-\x20\x7f]+", "", cleaned)
        try:
            scheme = urlsplit(compact).scheme.lower()
        except ValueError:
            return None
        if scheme not in allowed_schemes:
            return None
        return cleaned

    def _filter_attrs(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> str:
        rendered: list[str] = []
        for raw_name, raw_val in attrs:
            name = (raw_name or "").lower()
            if not name or name.startswith("on") or name == "srcdoc" or name == "formaction":
                continue
            val = raw_val or ""
            if name in ("href", "xlink:href"):
                safe = self._safe_url(val, allowed_schemes=_ALLOWED_LINK_SCHEMES)
                if safe is None:
                    continue
                val = safe
            elif name == "src":
                schemes = _ALLOWED_IMG_SCHEMES if tag == "img" else frozenset({"file", ""})
                safe = self._safe_url(val, allowed_schemes=schemes)
                if safe is None:
                    continue
                val = safe
            elif name == "style":
                if re.search(r"(?:expression\s*\(|javascript:|url\s*\()", val, re.IGNORECASE):
                    continue
            rendered.append(f' {name}="{html.escape(val, quote=True)}"')
        return "".join(rendered)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _DROP_WITH_BODY_TAGS:
            self._skip_stack.append(t)
            return
        if self._skip_stack or t in _DROP_SELF_TAGS:
            return
        if t == "img":
            # Drop external tracking images completely if src is missing/blocked.
            attr_dict = {(k or "").lower(): (v or "") for k, v in attrs}
            if "src" not in attr_dict or self._safe_url(
                attr_dict["src"], allowed_schemes=_ALLOWED_IMG_SCHEMES
            ) is None:
                return
        self._parts.append(f"<{t}{self._filter_attrs(t, attrs)}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if self._skip_stack or t in _DROP_WITH_BODY_TAGS or t in _DROP_SELF_TAGS:
            return
        if t == "img":
            attr_dict = {(k or "").lower(): (v or "") for k, v in attrs}
            if "src" not in attr_dict or self._safe_url(
                attr_dict["src"], allowed_schemes=_ALLOWED_IMG_SCHEMES
            ) is None:
                return
        self._parts.append(f"<{t}{self._filter_attrs(t, attrs)} />")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack:
            if t == self._skip_stack[-1]:
                self._skip_stack.pop()
            elif t in self._skip_stack:
                while self._skip_stack and self._skip_stack[-1] != t:
                    self._skip_stack.pop()
                if self._skip_stack:
                    self._skip_stack.pop()
            return
        if t in _DROP_SELF_TAGS:
            return
        self._parts.append(f"</{t}>")

    def handle_data(self, data: str) -> None:
        if not self._skip_stack:
            self._parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._skip_stack:
            self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._skip_stack:
            self._parts.append(f"&#{name};")

    def get_html(self) -> str:
        return "".join(self._parts)


def sanitize_chat_html(raw_html: str) -> str:
    """Scrub unsafe HTML tags, event handlers, dangerous URLs, and external images."""
    if not raw_html:
        return ""
    parser = _ChatHTMLSanitizer()
    parser.feed(raw_html)
    parser.close()
    return parser.get_html()
