"""Unified cross-platform credential storage backed by user-private QSettings.

API keys are stored per-user in the operating system's native user configuration store
via QSettings("CEA-Leti", "SPECTROview"):
- Windows: HKEY_CURRENT_USER\\Software\\CEA-Leti\\SPECTROview
- macOS:   ~/Library/Preferences/fr.cea.SPECTROview.plist
- Linux:   ~/.config/CEA-Leti/SPECTROview.conf

Credentials are obfuscated under the internal '_credentials/' namespace and are strictly
excluded from exported or portable config.json files to prevent credential leakage while
avoiding OS Keychain / KWallet permission prompts.
"""

from __future__ import annotations

import base64
import re
from typing import Optional
from urllib.parse import urlsplit, urlunsplit
from PySide6.QtCore import QSettings

SERVICE_NAME = "SPECTROview"

_SENSITIVE_KEY_PATTERNS = (
    # Bearer / authorization headers
    re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)[^\s\"',;]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}"),
    # Common provider key prefixes
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bx-api-key\s*[:=]\s*[^\s\"',;]+", re.IGNORECASE),
    # Query-string / key-value secret params
    re.compile(
        r"(?i)([?&](?:api[_-]?key|token|access[_-]?token|key|secret|password)=)[^&\s\"']+"
    ),
    # Embedded URL credentials scheme://user:pass@host
    re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@"),
)


def redact_sensitive_text(text: str) -> str:
    """Redact API keys, tokens, headers, and URL credentials from text."""
    if not text:
        return ""
    out = str(text)
    for idx, pat in enumerate(_SENSITIVE_KEY_PATTERNS):
        if idx in (0, 1, 5):
            out = pat.sub(r"\1[REDACTED]", out)
        elif idx == 6:
            out = pat.sub(r"\1[REDACTED]:[REDACTED]@", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def sanitize_url_for_storage(url: str) -> str:
    """Strip embedded userinfo and query/fragment credentials from a URL."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        if not parts.scheme or not parts.netloc:
            return redact_sensitive_text(raw)
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{parts.port}" if parts.port is not None else host
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return redact_sensitive_text(raw)


def _obfuscate(text: str) -> str:
    """Lightweight obfuscation for user QSettings storage."""
    if not text:
        return ""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _deobfuscate(data: str) -> str:
    """Decode lightweight obfuscated value."""
    if not data:
        return ""
    try:
        return base64.b64decode(data.encode("ascii")).decode("utf-8")
    except Exception:
        # If legacy plain text was stored, return as-is
        return data


class SecretStore:
    """Cross-platform credential store using user-private QSettings with legacy migration."""

    def __init__(self, service: str = SERVICE_NAME) -> None:
        self._service = service
        self._settings = QSettings("CEA-Leti", "SPECTROview")
        # NOTE: deliberately no per-instance value cache. Several MSettings
        # instances (Settings dialog, AI chat panel, view-model...) each own a
        # SecretStore; a private cache made a key saved by one instance
        # invisible to the others ("API key missing" despite a saved key).

    def get_api_key(self, key_name: str) -> str:
        """Retrieve an API key for key_name (e.g. 'api_key_OpenAI')."""
        # Pick up writes made by other SecretStore / QSettings instances.
        self._settings.sync()

        val: Optional[str] = None

        # Check dedicated credentials storage in QSettings
        stored_val = self._settings.value(f"_credentials/{key_name}", "")
        if stored_val:
            val = _deobfuscate(str(stored_val))

        if not val:
            # Fallback / migration check from legacy ai_chat group in QSettings
            legacy_val = self._settings.value(f"ai_chat/{key_name}", "")
            if legacy_val:
                val = str(legacy_val)
                # Auto-migrate to _credentials and remove from ai_chat
                self._settings.setValue(f"_credentials/{key_name}", _obfuscate(val))
                self._settings.remove(f"ai_chat/{key_name}")
                self._settings.sync()

        return val or ""

    def set_api_key(self, key_name: str, value: str) -> None:
        """Store or delete an API key for key_name."""
        val = str(value).strip() if value else ""
        if val:
            self._settings.setValue(f"_credentials/{key_name}", _obfuscate(val))
            # Clean any legacy cleartext value from QSettings ai_chat
            if self._settings.contains(f"ai_chat/{key_name}"):
                self._settings.remove(f"ai_chat/{key_name}")
            self._settings.sync()
        else:
            self.delete_api_key(key_name)

    def delete_api_key(self, key_name: str) -> None:
        """Remove an API key from storage and cache."""
        self._settings.remove(f"_credentials/{key_name}")
        if self._settings.contains(f"ai_chat/{key_name}"):
            self._settings.remove(f"ai_chat/{key_name}")
        self._settings.sync()

    def has_api_key(self, key_name: str) -> bool:
        return bool(self.get_api_key(key_name))
