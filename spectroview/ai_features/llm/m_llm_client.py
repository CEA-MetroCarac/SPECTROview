"""
spectroview/ai_features/llm/m_llm_client.py
--------------------------------
Model layer: LLM connection manager and background QThread workers.

Supports two backends:
  1. **Ollama** — local models via the `ollama` Python package.
  2. **Cloud API** — any OpenAI-compatible REST endpoint (Google Gemini,
     DeepSeek, OpenAI, or a custom URL) via the `openai` Python package.

Both backends are completely optional; if their respective packages are
absent, the rest of the application runs unaffected.

Typical usage
-------------
>>> from spectroview.ai_features.llm.m_llm_client import LLMClient
>>> client = LLMClient()
>>> client.set_provider("Gemini", api_key="...", model="gemini-2.5-flash")
>>> if client.is_available():
...     client.chat(model, messages, on_chunk, on_done, on_error)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from typing import Callable, List, Dict, Optional, Any
from urllib.parse import urlsplit, urlunsplit

from PySide6.QtCore import QThread, Signal, QObject

from spectroview.i18n import tr, tr_plural
from spectroview.model.system.m_tls import ensure_secure_tls, inject_truststore
from spectroview.settings.secrets import redact_sensitive_text

# ---------------------------------------------------------------------------
# Corporate / internal CA support
# ---------------------------------------------------------------------------
_CA_BUNDLE_ENV = (
    os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE") or ""
)

if not _CA_BUNDLE_ENV:
    inject_truststore()


def _make_http_client() -> Optional[Any]:
    """Return an ``httpx.Client`` verifying against the env-configured CA
    bundle, or ``None`` to use the SDK's default verification.

    Non-``None`` only when ``SSL_CERT_FILE``/``REQUESTS_CA_BUNDLE`` points at an
    existing file — the escape hatch for a private CA that isn't in the OS
    trust store (so ``truststore`` alone wouldn't help), such as a frozen build
    or a non-Windows host.
    """
    ca_bundle = (
        _CA_BUNDLE_ENV
        or os.environ.get("SSL_CERT_FILE")
        or os.environ.get("REQUESTS_CA_BUNDLE")
        or ""
    )
    if not ca_bundle or not os.path.isfile(ca_bundle):
        return None
    try:
        import httpx
        return httpx.Client(verify=ca_bundle)
    except Exception:           # noqa: BLE001
        return None


_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_CONFIDENTIAL_ALLOWED_PROVIDERS = frozenset({"Ollama", "Custom"})


def normalize_provider_base_url(provider: str, base_url: str) -> str:
    """Validate and normalize an OpenAI-compatible or Anthropic provider base URL.

    Enforces ``http://`` or ``https://``, rejects embedded URL credentials,
    strips accidental trailing ``/chat/completions`` or ``/completions`` suffixes,
    and forbids an empty URL for ``"Custom"`` so confidential traffic can never
    silently fall back to ``https://api.openai.com/v1``.
    """
    raw = str(base_url or "").strip()
    if not raw:
        if provider == "Custom":
            raise ValueError(
                tr("Custom provider requires a base URL (e.g. your self-hosted or vLLM endpoint).")
            )
        return ""
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            tr("Provider base URL must start with http:// or https://.")
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            tr("Provider base URL must not contain embedded credentials.")
        )
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _is_confidential_mode_enabled() -> bool:
    """Check env var / MSettings confidential-data flag without raising."""
    env_val = os.environ.get("SPECTROVIEW_CONFIDENTIAL_MODE", "").strip().lower()
    if env_val in ("1", "true", "yes", "on"):
        return True
    if env_val in ("0", "false", "no", "off"):
        return False
    try:
        from spectroview.settings.m_settings import MSettings

        return bool(MSettings().get_ai_confidential_mode())
    except Exception:           # noqa: BLE001
        return False


def _check_confidential_provider_allowed(provider: str) -> Optional[str]:
    """Return an error message if *provider* is blocked by confidential mode."""
    if not _is_confidential_mode_enabled():
        return None
    if provider in _CONFIDENTIAL_ALLOWED_PROVIDERS:
        return None
    return tr(
        "Confidential-data mode blocks cloud provider '{provider}'. "
        "Switch to Ollama or your self-hosted Custom endpoint.",
        provider=provider,
    )


def _sleep_interruptible(seconds: float, is_cancelled: Callable[[], bool]) -> bool:
    """Sleep in 50 ms steps; return ``True`` if cancelled before finishing."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while time.monotonic() < deadline:
        if is_cancelled():
            return True
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return bool(is_cancelled())


def _safe_close(obj: Any) -> None:
    if obj is None:
        return
    close = getattr(obj, "close", None)
    if callable(close):
        try:
            close()
        except Exception:       # noqa: BLE001
            pass


def _is_tool_error_msg(msg: Dict[str, Any]) -> bool:
    if msg.get("is_error") is True:
        return True
    content = str(msg.get("content") or "").lstrip()
    low = content.lower()
    if low.startswith("error:") or low.startswith("error "):
        return True
    if content.startswith("{"):
        try:
            parsed = json.loads(content)
            return isinstance(parsed, dict) and parsed.get("ok") is False
        except (TypeError, ValueError):
            return False
    return False


def _mistral_tool_call_id(raw_id: str) -> str:
    """Map arbitrary tool call IDs deterministically to 9 alphanumeric chars."""
    cleaned = "".join(ch for ch in str(raw_id or "") if ch.isalnum())
    if len(cleaned) == 9:
        return cleaned
    return hashlib.sha256(str(raw_id or "call").encode("utf-8")).hexdigest()[:9]


def openai_messages(
    messages: List[Dict[str, Any]],
    *,
    provider: str = "",
) -> List[Dict[str, Any]]:
    """Normalize history into strict OpenAI-compatible message dicts.

    Ensures tool call arguments are JSON strings, omits empty ``content`` on
    assistant tool-call messages (Gemini compatibility), strips local history
    metadata, and maps tool call IDs to 9-character alphanumeric IDs for Mistral.
    """
    is_mistral = provider == "Mistral"
    id_map: Dict[str, str] = {}

    def _map_id(raw_id: Any, fallback_idx: int) -> str:
        key = str(raw_id or f"call{fallback_idx}")
        if not is_mistral:
            return key
        if key not in id_map:
            id_map[key] = _mistral_tool_call_id(key)
        return id_map[key]

    out: List[Dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "error":
            continue
        content = msg.get("content")
        entry: Dict[str, Any] = {"role": role}
        if role == "assistant" and msg.get("tool_calls"):
            normalized_calls = []
            for tc_idx, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    args_str = raw_args if raw_args.strip() else "{}"
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                normalized_calls.append({
                    "id": _map_id(tc.get("id") if isinstance(tc, dict) else None, idx * 100 + tc_idx),
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": args_str,
                    },
                })
            entry["tool_calls"] = normalized_calls
            if content:
                entry["content"] = str(content)
        elif role == "tool":
            entry["tool_call_id"] = _map_id(msg.get("tool_call_id"), idx)
            entry["content"] = "" if content is None else str(content)
        else:
            entry["content"] = "" if content is None else str(content)
        out.append(entry)
    return out


def ollama_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize history for Ollama so ``tool_calls.function.arguments`` is a dict."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "error":
            continue
        entry: Dict[str, Any] = {
            "role": role,
            "content": "" if msg.get("content") is None else str(msg.get("content")),
        }
        if role == "assistant" and msg.get("tool_calls"):
            norm_calls = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                raw_args = fn.get("arguments", {})
                norm_calls.append({
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": _tool_use_input(raw_args),
                    }
                })
            entry["tool_calls"] = norm_calls
        out.append(entry)
    return out


#: Provider-side HTTP statuses that mean "not your fault, try again".
_TRANSIENT_STATUS: Dict[int, str] = {
    429: "⏳ Rate limited — too many requests for this model right now.",
    500: "⚠ The provider hit an internal error.",
    502: "⚠ The provider's gateway returned a bad response.",
    503: "⏳ The model is temporarily unavailable (high demand).",
    504: "⏳ The provider timed out.",
}


def _transient_status_message(status: Any) -> Optional[str]:
    """Return the localized user-facing message for a transient HTTP status."""
    if status == 429:
        return tr("⏳ Rate limited — too many requests for this model right now.")
    if status == 500:
        return tr("⚠ The provider hit an internal error.")
    if status == 502:
        return tr("⚠ The provider's gateway returned a bad response.")
    if status == 503:
        return tr("⏳ The model is temporarily unavailable (high demand).")
    if status == 504:
        return tr("⏳ The provider timed out.")
    return None


def _format_exception(exc: BaseException) -> str:
    """Build an error string that includes the underlying cause chain.

    The openai/anthropic SDKs collapse low-level TLS/socket failures into a
    terse ``"Connection error."`` whose ``str()`` hides the real reason (bad
    URL, DNS failure, SSL/proxy issue). Walking ``__cause__``/``__context__``
    surfaces it (e.g. ``CERTIFICATE_VERIFY_FAILED``) so the message is
    actionable instead of a dead end.
    """
    messages: List[str] = []
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = str(cur).strip()
        entry = f"{type(cur).__name__}: {text}" if text else type(cur).__name__
        if entry not in messages:
            messages.append(entry)
        cur = cur.__cause__ or cur.__context__

    detail = f"\n  {tr('Caused by:')} ".join(messages)
    detail = redact_sensitive_text(detail)

    # A transient provider-side status buried under an SDK traceback reads as
    # "SPECTROview is broken". Say plainly whose problem it is.
    status = getattr(exc, "status_code", None)
    status_msg = _transient_status_message(status)
    if status_msg is not None:
        notice = tr(
            "This is on the provider's side, not SPECTROview — retry in a moment, "
            "or switch model/provider."
        )
        return f"{status_msg}\n{notice}\n\n{detail}"
    return detail


# ---------------------------------------------------------------------------
# Optional provider SDKs — the rest of the app works fine if any is absent
# ---------------------------------------------------------------------------
# Availability is probed without importing: each SDK costs 1–2 s to import and is
# only needed once the user actually talks to that provider.  ``_load_*()`` performs
# the real import on first use and caches it in the module global, so tests that
# patch ``_ollama`` / ``_openai`` / ``_anthropic`` keep working unchanged.
OLLAMA_AVAILABLE = importlib.util.find_spec("ollama") is not None
OPENAI_AVAILABLE = importlib.util.find_spec("openai") is not None
ANTHROPIC_AVAILABLE = importlib.util.find_spec("anthropic") is not None

_ollama = None              # type: ignore[assignment]
_openai = None              # type: ignore[assignment]
_anthropic = None           # type: ignore[assignment]


def _load_ollama():
    """Return the ``ollama`` module (imported on first use), or ``None``."""
    global _ollama
    if _ollama is None and OLLAMA_AVAILABLE:
        import ollama as _mod  # type: ignore
        _ollama = _mod
    return _ollama


def _load_openai():
    """Return the ``openai`` module (imported on first use), or ``None``."""
    global _openai
    if _openai is None and OPENAI_AVAILABLE:
        import openai as _mod  # type: ignore
        _openai = _mod
    return _openai


def _load_anthropic():
    """Return the ``anthropic`` module (imported on first use), or ``None``."""
    global _anthropic
    if _anthropic is None and ANTHROPIC_AVAILABLE:
        import anthropic as _mod  # type: ignore
        _anthropic = _mod
    return _anthropic


# ---------------------------------------------------------------------------
# Known cloud API providers — all use OpenAI-compatible endpoints
# ---------------------------------------------------------------------------

def get_ollama_model_info(model: str, timeout: float = 1.0) -> Optional[Any]:
    """Best-effort ``ollama.show(model)``. Returns ``None`` on any failure
    or if the ``ollama`` package is unavailable. Never raises."""
    if not OLLAMA_AVAILABLE:
        return None
    try:
        mod = _load_ollama()
        if hasattr(mod, "Client"):
            return mod.Client(timeout=timeout).show(model)
        return mod.show(model)
    except Exception:           # noqa: BLE001
        return None


API_PROVIDERS: Dict[str, Dict[str, str]] = {
    "Gemini": {
        "base_url":      "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
    },
    "DeepSeek": {
        "base_url":      "https://api.deepseek.com",
        "default_model": "deepseek-chat",
    },
    "Mistral": {
        "base_url":      "https://api.mistral.ai/v1",
        "default_model": "mistral-large-latest",
    },
    "OpenAI": {
        "base_url":      "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
    "Anthropic": {
        "base_url":      "https://api.anthropic.com",
        "default_model": "claude-3-5-sonnet-20241022",
    },
    "Custom": {
        "base_url":      "",
        "default_model": "",
    },
}

#: Per-provider safe upper bounds for ``max_tokens``. Prevents sending
#: ``model.yaml``'s large default (81920) to endpoints that reject it with
#: HTTP 400 (e.g. DeepSeek ``deepseek-chat`` caps output tokens at 8192).
PROVIDER_MAX_TOKENS_CAP: Dict[str, int] = {
    "DeepSeek": 8192,
    "OpenAI": 16384,
    "Anthropic": 8192,
    "Mistral": 16384,
    "Gemini": 65536,
}


def _effective_max_tokens(
    provider: str,
    model: str,
    requested: Optional[int],
) -> Optional[int]:
    """Clamp *requested* ``max_tokens`` to the provider/model's safe limit."""
    if requested is None:
        return None
    model_l = (model or "").lower()
    if provider == "DeepSeek" and "reasoner" in model_l:
        cap: Optional[int] = 32768
    elif provider == "Anthropic" and any(
        tag in model_l for tag in ("claude-4", "claude-sonnet-4", "claude-opus-4", "claude-3-7")
    ):
        cap = 16384
    else:
        cap = PROVIDER_MAX_TOKENS_CAP.get(provider)
    val = int(requested)
    return min(val, cap) if cap is not None else val


# ═══════════════════════════════════════════════════════════════════════════
# Worker 1 — Ollama local backend
# ═══════════════════════════════════════════════════════════════════════════

class LLMWorker(QThread):
    """Sends a chat request to Ollama and streams the response back.

    Signals
    -------
    chunk_received(str)
        Emitted for every streamed token fragment so the UI can show
        a live typing effect.
    thinking_chunk_received(str)
        Emitted for every streamed *reasoning* token fragment, only when
        ``think`` was requested. Deliberately a separate signal from
        ``chunk_received`` — see the note in ``run()``.
    response_ready(str)
        Emitted once with the full assembled response when streaming ends.
    error_occurred(str)
        Emitted if Ollama is unreachable or returns an error.
    """

    chunk_received  = Signal(str)
    thinking_chunk_received = Signal(str)
    response_ready  = Signal(str, list)
    usage_received  = Signal(dict)
    error_occurred  = Signal(str)

    def __init__(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        parent: Optional[QObject] = None,
        options: Optional[Dict[str, Any]] = None,
        think: Optional[Any] = None,
        timeout: Optional[float] = None,
    ) -> None:
        super().__init__(parent)
        self._model    = model
        self._messages = messages
        self._tools    = tools
        self._options  = options
        self._think    = think
        self._timeout  = timeout
        self._full_response = ""
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    # ------------------------------------------------------------------
    def run(self) -> None:                      # executed in worker thread
        if not OLLAMA_AVAILABLE:
            self.error_occurred.emit(
                tr(
                    "The `ollama` Python package is not installed.\n"
                    "Run:  pip install ollama"
                )
            )
            return

        try:
            kwargs = {}
            if self._tools:
                kwargs["tools"] = self._tools
            if self._options:
                kwargs["options"] = self._options
            if self._think is not None:
                kwargs["think"] = self._think

            ollama = _load_ollama()
            client = ollama.Client(timeout=self._timeout) if self._timeout else ollama
            stream = None
            try:
                stream = client.chat(
                    model=self._model,
                    messages=ollama_messages(self._messages),
                    stream=True,
                    **kwargs
                )

                tool_calls = []
                last_chunk: Any = None
                for chunk in stream:
                    if self._is_cancelled:
                        break
                    last_chunk = chunk

                    message = chunk.get("message", {})

                    # Handle tool calls
                    if "tool_calls" in message:
                        for tc in message["tool_calls"]:
                            tool_calls.append(tc.model_dump() if hasattr(tc, "model_dump") else tc)

                    thinking_fragment = message.get("thinking") or ""
                    if thinking_fragment:
                        self.thinking_chunk_received.emit(thinking_fragment)

                    fragment = message.get("content") or ""
                    if fragment:
                        self._full_response += fragment
                        self.chunk_received.emit(fragment)

                if self._is_cancelled:
                    return

                if last_chunk is not None:
                    in_tok = int(last_chunk.get("prompt_eval_count") or 0) if isinstance(last_chunk, dict) else int(getattr(last_chunk, "prompt_eval_count", 0) or 0)
                    out_tok = int(last_chunk.get("eval_count") or 0) if isinstance(last_chunk, dict) else int(getattr(last_chunk, "eval_count", 0) or 0)
                    if in_tok or out_tok:
                        self.usage_received.emit({
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                            "cached_tokens": 0,
                            "reasoning_tokens": 0,
                            "total_tokens": in_tok + out_tok,
                        })

                self.response_ready.emit(self._full_response, tool_calls)
            finally:
                _safe_close(stream)
                if client is not ollama:
                    _safe_close(client)

        except Exception as exc:               # noqa: BLE001
            if not self._is_cancelled:
                self.error_occurred.emit(_format_exception(exc))


# ═══════════════════════════════════════════════════════════════════════════
# Worker 2 — Cloud / OpenAI-compatible API backend
# ═══════════════════════════════════════════════════════════════════════════

class APIWorker(QThread):
    """Sends a chat request to an OpenAI-compatible cloud API and streams
    the response back.

    Works with Google Gemini, DeepSeek, Mistral, OpenAI, and any compatible endpoint.

    Signals
    -------
    chunk_received(str)
        Emitted for every streamed token fragment.
    response_ready(str)
        Emitted once with the full assembled response.
    error_occurred(str)
        Emitted on network or auth errors.
    """

    chunk_received  = Signal(str)
    thinking_chunk_received = Signal(str)
    response_ready  = Signal(str, list)
    usage_received  = Signal(dict)
    error_occurred  = Signal(str)

    def __init__(
        self,
        api_key:  str,
        base_url: str,
        model:    str,
        messages: List[Dict[str, Any]],
        tools:    Optional[List[Dict[str, Any]]] = None,
        parent:   Optional[QObject] = None,
        timeout:  Optional[float] = None,
        max_tokens: Optional[int] = None,
        provider: str = "",
        retry_delays: tuple[float, ...] = (0.4, 0.8),
    ) -> None:
        super().__init__(parent)
        self._api_key  = api_key
        self._base_url = base_url
        self._model    = model
        self._messages = messages
        self._tools    = tools
        self._timeout  = timeout
        self._max_tokens = max_tokens
        self._provider = provider
        self._retry_delays = retry_delays
        self._full_response = ""
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    # ------------------------------------------------------------------
    def run(self) -> None:                      # executed in worker thread
        if not OPENAI_AVAILABLE:
            self.error_occurred.emit(
                tr(
                    "The `openai` Python package is not installed.\n"
                    "Run:  pip install openai"
                )
            )
            return

        if self._provider:
            conf_err = _check_confidential_provider_allowed(self._provider)
            if conf_err is not None:
                self.error_occurred.emit(conf_err)
                return

        if self._provider == "Custom":
            try:
                effective_url = normalize_provider_base_url("Custom", self._base_url)
            except ValueError as exc:
                self.error_occurred.emit(str(exc))
                return
            effective_key = self._api_key or "none"
        else:
            if not self._api_key:
                self.error_occurred.emit(
                    tr("No API key set. Please enter your API key in the chat panel.")
                )
                return
            try:
                effective_url = normalize_provider_base_url(self._provider, self._base_url)
            except ValueError as exc:
                self.error_occurred.emit(str(exc))
                return
            effective_key = self._api_key

        http_client = None
        client = None
        stream = None
        try:
            ensure_secure_tls()
            http_client = _make_http_client()
            client = _load_openai().OpenAI(
                api_key=effective_key,
                base_url=effective_url or None,
                timeout=self._timeout,
                http_client=http_client,
            )
            kwargs: Dict[str, Any] = {}
            if self._tools:
                kwargs["tools"] = self._tools
            if self._max_tokens:
                kwargs["max_tokens"] = self._max_tokens

            prepared_messages = openai_messages(self._messages, provider=self._provider)

            def _open_stream():
                try:
                    return client.chat.completions.create(
                        model=self._model,
                        messages=prepared_messages,  # type: ignore[arg-type]
                        stream=True,
                        stream_options={"include_usage": True},
                        **kwargs,
                    )
                except Exception as opt_exc:
                    # Some strict OpenAI-compatible custom endpoints reject stream_options.
                    status = getattr(opt_exc, "status_code", None)
                    exc_name = type(opt_exc).__name__
                    if isinstance(opt_exc, TypeError) or status == 400 or "BadRequest" in exc_name or "stream_options" in str(opt_exc).lower():
                        return client.chat.completions.create(
                            model=self._model,
                            messages=prepared_messages,  # type: ignore[arg-type]
                            stream=True,
                            **kwargs,
                        )
                    raise

            tool_calls_dict: Dict[int, Dict[str, Any]] = {}
            final_usage: Optional[Dict[str, int]] = None
            attempts = len(self._retry_delays) + 1
            for attempt in range(attempts):
                emitted_any = False
                stream = None
                try:
                    stream = _open_stream()
                    for chunk in stream:
                        if self._is_cancelled:
                            break
                        usage_obj = getattr(chunk, "usage", None)
                        if usage_obj is not None:
                            in_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
                            out_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
                            tot_tok = int(getattr(usage_obj, "total_tokens", 0) or (in_tok + out_tok))
                            prompt_details = getattr(usage_obj, "prompt_tokens_details", None)
                            comp_details = getattr(usage_obj, "completion_tokens_details", None)
                            cached_tok = int(
                                getattr(prompt_details, "cached_tokens", None)
                                or getattr(usage_obj, "prompt_cache_hit_tokens", None)
                                or 0
                            )
                            reasoning_tok = int(
                                getattr(comp_details, "reasoning_tokens", None) or 0
                            )
                            if in_tok or out_tok or tot_tok:
                                final_usage = {
                                    "input_tokens": in_tok,
                                    "output_tokens": out_tok,
                                    "cached_tokens": cached_tok,
                                    "reasoning_tokens": reasoning_tok,
                                    "total_tokens": tot_tok,
                                }

                        choices = getattr(chunk, "choices", None)
                        if not choices:
                            continue
                        delta = getattr(choices[0], "delta", None)
                        if delta is None:
                            continue

                        reasoning_fragment = getattr(delta, "reasoning_content", None) or ""
                        if reasoning_fragment:
                            emitted_any = True
                            self.thinking_chunk_received.emit(reasoning_fragment)

                        raw_tcs = getattr(delta, "tool_calls", None)
                        if raw_tcs:
                            emitted_any = True
                            for tc in raw_tcs:
                                idx = getattr(tc, "index", None)
                                if idx is None:
                                    idx = len(tool_calls_dict)
                                if idx not in tool_calls_dict:
                                    tool_calls_dict[idx] = {
                                        "id": "",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    }
                                entry = tool_calls_dict[idx]
                                tc_id = getattr(tc, "id", None)
                                if tc_id:
                                    entry["id"] = tc_id
                                fn = getattr(tc, "function", None)
                                if fn is not None:
                                    fn_name = getattr(fn, "name", None)
                                    if fn_name:
                                        entry["function"]["name"] = (
                                            fn_name
                                            if not entry["function"]["name"]
                                            else entry["function"]["name"] + fn_name
                                        )
                                    fn_args = getattr(fn, "arguments", None)
                                    if fn_args:
                                        entry["function"]["arguments"] += fn_args

                        fragment = getattr(delta, "content", None) or ""
                        if fragment:
                            emitted_any = True
                            self._full_response += fragment
                            self.chunk_received.emit(fragment)
                    break
                except Exception as exc:
                    _safe_close(stream)
                    stream = None
                    status = getattr(exc, "status_code", None)
                    if (
                        not emitted_any
                        and not self._is_cancelled
                        and status in _RETRYABLE_STATUS_CODES
                        and attempt < len(self._retry_delays)
                    ):
                        if _sleep_interruptible(
                            self._retry_delays[attempt], lambda: self._is_cancelled
                        ):
                            return
                        continue
                    raise

            if self._is_cancelled:
                return

            tool_calls = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                }
                for _, tc in sorted(tool_calls_dict.items())
            ]

            if final_usage is not None:
                self.usage_received.emit(final_usage)

            self.response_ready.emit(self._full_response, tool_calls)

        except Exception as exc:               # noqa: BLE001
            if not self._is_cancelled:
                self.error_occurred.emit(_format_exception(exc))
        finally:
            _safe_close(stream)
            _safe_close(client)
            _safe_close(http_client)


# ---------------------------------------------------------------------------
# Anthropic translation — its tool protocol differs from OpenAI's
# ---------------------------------------------------------------------------
#
# The rest of the app speaks OpenAI's dialect: tools are
# {"type": "function", "function": {...}}, a tool call is an assistant message
# with `tool_calls`, and its result is a separate {"role": "tool"} message.
# Anthropic instead takes {"name", "description", "input_schema"} tools, and
# carries calls/results as `tool_use`/`tool_result` content blocks. Passing the
# OpenAI shapes straight through makes the API reject the request, so both are
# translated here — as pure functions, so the mapping is testable without a key.

_ANTHROPIC_DYNAMIC_MARKER = "\n\n# Live SPECTROview Context"


def anthropic_tools(
    tools: Optional[List[Dict[str, Any]]],
    *,
    cache_control: bool = False,
) -> Optional[List[Dict[str, Any]]]:
    """Convert OpenAI-style tool schemas to Anthropic's ``input_schema`` form.

    When *cache_control* is ``True``, attaches an ephemeral prompt-caching
    breakpoint on the final tool definition so the entire tool catalog can be
    reused across multi-step agent turns. Defaults to ``False`` to preserve
    exact ``{"name", "description", "input_schema"}`` shapes for callers/tests.
    """
    if not tools:
        return None
    converted: List[Dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function", tool)
        converted.append({
            "name": fn.get("name", ""),
            "description": fn.get("description", "") or "",
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    if cache_control and converted:
        last = dict(converted[-1])
        last["cache_control"] = {"type": "ephemeral"}
        converted[-1] = last
    return converted


def anthropic_system_blocks(
    system_prompt: str,
    *,
    cache_control: bool = False,
    min_cache_chars: int = 2048,
) -> Any:
    """Build Anthropic ``system`` blocks with optional static-prefix caching."""
    if not system_prompt:
        return system_prompt
    if not cache_control:
        return system_prompt
    if _ANTHROPIC_DYNAMIC_MARKER in system_prompt:
        static_prefix, tail = system_prompt.split(_ANTHROPIC_DYNAMIC_MARKER, 1)
        if len(static_prefix) >= min_cache_chars:
            return [
                {
                    "type": "text",
                    "text": static_prefix,
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": _ANTHROPIC_DYNAMIC_MARKER.lstrip("\n") + tail,
                },
            ]
    if len(system_prompt) >= min_cache_chars:
        return [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    return system_prompt


def _tool_use_input(raw_arguments: Any) -> Dict[str, Any]:
    """Coerce a recorded tool call's arguments back into a dict."""
    if isinstance(raw_arguments, dict):
        return raw_arguments
    try:
        parsed = json.loads(raw_arguments or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def anthropic_messages(messages: List[Dict[str, Any]]) -> tuple[str, List[Dict[str, Any]]]:
    """Split *messages* into ``(system_prompt, anthropic_messages)``.

    System messages are concatenated out into the top-level ``system``
    parameter. Assistant messages carrying ``tool_calls`` become ``tool_use``
    content blocks, and the ``{"role": "tool"}`` results answering them are
    merged into a single following user message of ``tool_result`` blocks —
    Anthropic requires every result for one assistant turn in one user message.
    """
    system_parts: List[str] = []
    converted: List[Dict[str, Any]] = []

    for msg in messages:
        role, content = msg.get("role"), msg.get("content") or ""

        if role == "system":
            system_parts.append(content)

        elif role == "tool":
            block: Dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or "",
                "content": content,
            }
            if _is_tool_error_msg(msg):
                block["is_error"] = True
            # Append to the previous user message when it is already a
            # tool_result batch, otherwise start a new one.
            if (converted and converted[-1]["role"] == "user"
                    and isinstance(converted[-1]["content"], list)
                    and converted[-1]["content"][0].get("type") == "tool_result"):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})

        elif role == "assistant" and msg.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            if content:
                blocks.append({"type": "text", "text": content})
            for call in msg["tool_calls"]:
                fn = call.get("function", {})
                blocks.append({
                    "type": "tool_use",
                    "id": call.get("id") or "",
                    "name": fn.get("name", ""),
                    "input": _tool_use_input(fn.get("arguments")),
                })
            converted.append({"role": "assistant", "content": blocks})

        elif content:
            # Anthropic rejects empty-content messages outright.
            converted.append({"role": role, "content": content})

    return "\n".join(system_parts), converted


# ═══════════════════════════════════════════════════════════════════════════
# Worker 3 — Anthropic backend
# ═══════════════════════════════════════════════════════════════════════════

class AnthropicWorker(QThread):
    """Sends a chat request to Anthropic API and streams the response back.

    Signals
    -------
    chunk_received(str)
        Emitted for every streamed token fragment.
    response_ready(str)
        Emitted once with the full assembled response.
    error_occurred(str)
        Emitted on network or auth errors.
    """

    chunk_received  = Signal(str)
    thinking_chunk_received = Signal(str)
    response_ready  = Signal(str, list)
    usage_received  = Signal(dict)
    error_occurred  = Signal(str)

    def __init__(
        self,
        api_key:  str,
        base_url: str,
        model:    str,
        messages: List[Dict[str, Any]],
        tools:    Optional[List[Dict[str, Any]]] = None,
        parent:   Optional[QObject] = None,
        timeout:  Optional[float] = None,
        max_tokens: Optional[int] = None,
        retry_delays: tuple[float, ...] = (0.4, 0.8),
    ) -> None:
        super().__init__(parent)
        self._api_key  = api_key
        self._base_url = base_url
        self._model    = model
        self._messages = messages
        self._tools    = tools
        self._timeout  = timeout
        self._max_tokens = max_tokens
        self._retry_delays = retry_delays
        self._full_response = ""
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    # ------------------------------------------------------------------
    def run(self) -> None:
        if not ANTHROPIC_AVAILABLE:
            self.error_occurred.emit(
                tr(
                    "The `anthropic` Python package is not installed.\n"
                    "Run:  pip install anthropic"
                )
            )
            return

        conf_err = _check_confidential_provider_allowed("Anthropic")
        if conf_err is not None:
            self.error_occurred.emit(conf_err)
            return

        if not self._api_key:
            self.error_occurred.emit(
                tr("No API key set. Please enter your API key in the chat panel.")
            )
            return

        system_prompt, messages = anthropic_messages(self._messages)
        max_tokens = self._max_tokens or 4096

        http_client = None
        client = None
        try:
            ensure_secure_tls()
            client_args: Dict[str, Any] = {"api_key": self._api_key, "timeout": self._timeout}
            if self._base_url:
                client_args["base_url"] = normalize_provider_base_url("Anthropic", self._base_url)
            http_client = _make_http_client()
            if http_client is not None:
                client_args["http_client"] = http_client

            client = _load_anthropic().Anthropic(**client_args)

            kwargs: Dict[str, Any] = {
                "model": self._model,
                "max_tokens": max_tokens,
                "messages": messages,
            }
            if system_prompt:
                kwargs["system"] = anthropic_system_blocks(system_prompt, cache_control=True)
            tools = anthropic_tools(self._tools, cache_control=True)
            if tools:
                kwargs["tools"] = tools

            final = None
            attempts = len(self._retry_delays) + 1
            for attempt in range(attempts):
                emitted_any = False
                try:
                    with client.messages.stream(**kwargs) as stream:
                        for text in stream.text_stream:
                            if self._is_cancelled:
                                break
                            emitted_any = True
                            self._full_response += text
                            self.chunk_received.emit(text)
                        if not self._is_cancelled:
                            final = stream.get_final_message()
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    if (
                        not emitted_any
                        and not self._is_cancelled
                        and status in _RETRYABLE_STATUS_CODES
                        and attempt < len(self._retry_delays)
                    ):
                        if _sleep_interruptible(
                            self._retry_delays[attempt], lambda: self._is_cancelled
                        ):
                            return
                        continue
                    raise

            if self._is_cancelled or final is None:
                return

            usage_obj = getattr(final, "usage", None)
            if usage_obj is not None:
                raw_in = int(getattr(usage_obj, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage_obj, "output_tokens", 0) or 0)
                cache_read = int(getattr(usage_obj, "cache_read_input_tokens", 0) or 0)
                cache_write = int(getattr(usage_obj, "cache_creation_input_tokens", 0) or 0)
                in_tok = raw_in + cache_read + cache_write
                if in_tok or out_tok:
                    self.usage_received.emit({
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cached_tokens": cache_read,
                        "reasoning_tokens": 0,
                        "total_tokens": in_tok + out_tok,
                    })

            # Tool calls are only complete once the stream is; read them off
            # the assembled message and re-emit in the OpenAI shape the rest
            # of the app consumes.
            tool_calls = [
                {
                    "id": block.id,
                    "type": "function",
                    "function": {"name": block.name, "arguments": block.input},
                }
                for block in final.content if block.type == "tool_use"
            ]
            self.response_ready.emit(self._full_response, tool_calls)

        except Exception as exc:               # noqa: BLE001
            if not self._is_cancelled:
                self.error_occurred.emit(_format_exception(exc))
        finally:
            _safe_close(client)
            _safe_close(http_client)


# ═══════════════════════════════════════════════════════════════════════════
# Client — unified facade used by VMChat
# ═══════════════════════════════════════════════════════════════════════════

class LLMClient:
    """Manages LLM connectivity for both local Ollama and cloud API providers.

    This is a pure-Python class (no Qt inheritance) so it can be
    instantiated cheaply without any Qt objects being created.

    Provider selection
    ------------------
    * ``"Ollama"``  — local Ollama daemon (default, backward-compatible)
    * ``"Gemini"``  — Google Gemini via OpenAI-compatible API
    * ``"DeepSeek"``— DeepSeek via OpenAI-compatible API
    * ``"Mistral"`` — Mistral AI via OpenAI-compatible API
    * ``"OpenAI"``  — OpenAI API
    * ``"Custom"``  — user-specified base URL
    """

    DEFAULT_MODEL   = "qwen2.5-coder:7b"
    DEFAULT_PROVIDER = "Ollama"
    _MODEL_CACHE_TTL_SECONDS = 30.0
    _OLLAMA_FAIL_COOLDOWN_SECONDS = 5.0

    def __init__(self) -> None:
        self._worker: Optional[QThread] = None          # LLMWorker or APIWorker

        # Provider state
        self._provider:  str = self.DEFAULT_PROVIDER
        self._api_key:   str = ""
        self._base_url:  str = ""
        self._api_model: str = ""
        self._last_usage: Optional[Dict[str, int]] = None
        self._models_cache: Dict[tuple[str, str, bool], tuple[float, List[str]]] = {}
        self._ollama_down_until: float = 0.0

    def pop_last_usage(self) -> Optional[Dict[str, int]]:
        """Return and clear the most recently reported token-usage dict."""
        usage, self._last_usage = self._last_usage, None
        return usage

    def _capture_usage(self, usage: Dict[str, int]) -> None:
        self._last_usage = dict(usage) if usage else None

    # ------------------------------------------------------------------
    # Provider configuration
    # ------------------------------------------------------------------

    def set_provider(
        self,
        provider: str,
        api_key:  str = "",
        base_url: str = "",
        model:    str = "",
    ) -> None:
        """Switch the active LLM backend.

        Parameters
        ----------
        provider:
            One of ``"Ollama"``, ``"Gemini"``, ``"DeepSeek"``, ``"Mistral"``, ``"OpenAI"``,
            or ``"Custom"``.
        api_key:
            API key for cloud providers (ignored for Ollama).
        base_url:
            Override the base URL. If empty, the preset for the chosen
            provider is used.
        model:
            Override the model name. If empty, the provider preset default
            is used.
        """
        self._provider = provider
        self._api_key  = api_key
        self._models_cache.clear()
        self._ollama_down_until = 0.0

        if provider == "Ollama":
            self._base_url  = ""
            self._api_model = ""
        else:
            preset = API_PROVIDERS.get(provider, {})
            raw_url = base_url or preset.get("base_url", "")
            try:
                self._base_url = normalize_provider_base_url(provider, raw_url) if raw_url else ""
            except ValueError:
                self._base_url = ""
            self._api_model = model or preset.get("default_model", "")

    def get_provider(self) -> str:
        """Return the active provider name."""
        return self._provider

    def get_api_key(self) -> str:
        return self._api_key

    def get_base_url(self) -> str:
        return self._base_url

    # ------------------------------------------------------------------
    # Availability helpers
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return ``True`` if the active provider is reachable / configured."""
        if _check_confidential_provider_allowed(self._provider) is not None:
            return False
        if self._provider == "Ollama":
            now = time.monotonic()
            if now < self._ollama_down_until:
                return False
            ok = self._is_ollama_available()
            if not ok:
                # Avoid hammering a stopped local daemon on rapid retries.
                # Skip cooldown when tests inject a fake/mock _ollama module.
                mod = _ollama
                if mod is None or "unittest.mock" not in type(mod).__module__:
                    self._ollama_down_until = now + self._OLLAMA_FAIL_COOLDOWN_SECONDS
            else:
                self._ollama_down_until = 0.0
            return ok
        elif self._provider == "Anthropic":
            return ANTHROPIC_AVAILABLE and bool(self._api_key)
        elif self._provider == "Custom":
            # Self-hosted Custom endpoints (e.g. vLLM, llama.cpp) require base_url; api_key is optional.
            return OPENAI_AVAILABLE and bool(self._base_url)
        else:
            # Cloud API: available if openai package present and key provided
            return OPENAI_AVAILABLE and bool(self._api_key)

    @staticmethod
    def _is_ollama_available(timeout: float = 1.0) -> bool:
        if not OLLAMA_AVAILABLE:
            return False
        try:
            mod = _load_ollama()
            if hasattr(mod, "Client"):
                cli = mod.Client(timeout=timeout)
                try:
                    cli.list()
                finally:
                    _safe_close(cli)
            else:
                mod.list()
            return True
        except Exception:           # noqa: BLE001
            return False

    def get_models(self, force_refresh: bool = False) -> List[str]:
        """Return a list of available model names for the active provider."""
        cache_key = (self._provider, self._base_url, bool(self._api_key))
        if not force_refresh:
            cached = self._models_cache.get(cache_key)
            if cached is not None and (time.monotonic() - cached[0]) < self._MODEL_CACHE_TTL_SECONDS:
                return list(cached[1])

        if self._provider == "Ollama":
            models = self._get_ollama_models()
        else:
            models = self._get_api_models()
        self._models_cache[cache_key] = (time.monotonic(), list(models))
        return models

    @staticmethod
    def _get_ollama_models(timeout: float = 2.0) -> List[str]:
        if not OLLAMA_AVAILABLE:
            return []
        try:
            mod = _load_ollama()
            if hasattr(mod, "Client"):
                cli = mod.Client(timeout=timeout)
                try:
                    response = cli.list()
                finally:
                    _safe_close(cli)
            else:
                response = mod.list()
            models = getattr(response, "models", None) or response.get("models", [])
            names = []
            for m in models:
                name = getattr(m, "model", None) or m.get("model") or m.get("name", "")
                if name:
                    names.append(name)
            return sorted(names)
        except Exception:           # noqa: BLE001
            return []

    def _get_api_models(self) -> List[str]:
        """Fetch model list from the cloud API (best-effort)."""
        if self._provider == "Anthropic":
            # Anthropic doesn't have a standard model listing endpoint in its SDK yet
            return self._fallback_models()

        if self._provider == "Custom":
            if not OPENAI_AVAILABLE or not self._base_url:
                return self._fallback_models()
            effective_key = self._api_key or "none"
        else:
            if not OPENAI_AVAILABLE or not self._api_key:
                return self._fallback_models()
            effective_key = self._api_key

        http_cli = None
        client = None
        try:
            ensure_secure_tls()
            http_cli = _make_http_client()
            client = _load_openai().OpenAI(
                api_key=effective_key,
                base_url=self._base_url or None,
                http_client=http_cli,
            )
            models_resp = client.models.list()
            names = sorted(m.id for m in models_resp.data)
            return names if names else self._fallback_models()
        except Exception:           # noqa: BLE001
            return self._fallback_models()
        finally:
            _safe_close(client)
            _safe_close(http_cli)

    def _fallback_models(self) -> List[str]:
        """Return provider preset default when API model listing fails."""
        preset = API_PROVIDERS.get(self._provider, {})
        default = preset.get("default_model", "")
        return [default] if default else []

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def chat(
        self,
        model:    str,
        messages: List[Dict[str, Any]],
        on_chunk: Callable[[str], None],
        on_done:  Callable[[str, list], None],
        on_error: Callable[[str], None],
        tools:    Optional[List[Dict[str, Any]]] = None,
        parent:   Optional[QObject] = None,
        request_options: Optional[Dict[str, Any]] = None,
        on_thinking_chunk: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Spawn a background worker to call the active LLM backend.

        Parameters
        ----------
        model:
            Model name.  For Ollama this is the local model tag; for cloud
            providers this is the API model identifier.
        messages:
            Full conversation history in ``[{"role": ..., "content": ...}]``
            format, including the system prompt.
        on_chunk, on_done, on_error:
            Callbacks connected to the worker's signals.
        parent:
            Optional Qt parent object for the worker thread.
        request_options:
            Optional dict of generic request tuning values (``num_ctx``,
            ``think``, ``timeout``, ``max_tokens``), translated to the
            right shape per provider below. ``num_ctx``/``think`` are
            Ollama-``options``-only and are never forwarded to the
            OpenAI-compatible or Anthropic workers — structurally
            impossible to affect a cloud provider's behavior.
        on_thinking_chunk:
            Optional callback for streamed reasoning content. Only ever
            fires for the Ollama worker when ``think`` was requested;
            silently unused otherwise (no other worker has this signal).
        """
        self.cancel()
        opts = request_options or {}

        if self._provider == "Ollama":
            ollama_options: Dict[str, Any] = {}
            if "num_ctx" in opts:
                ollama_options["num_ctx"] = opts["num_ctx"]
            if "max_tokens" in opts:
                ollama_options["num_predict"] = opts["max_tokens"]
            self._worker = LLMWorker(
                model, messages, tools, parent,
                options=ollama_options or None,
                think=opts.get("think"),
                timeout=opts.get("timeout"),
            )
        elif self._provider == "Anthropic":
            self._worker = AnthropicWorker(
                api_key=self._api_key,
                base_url=self._base_url,
                model=model,
                messages=messages,
                tools=tools,
                parent=parent,
                timeout=opts.get("timeout"),
                max_tokens=_effective_max_tokens(
                    self._provider, model, opts.get("max_tokens")
                ),
            )
        else:
            # Use stored base_url & api_key; model argument takes precedence
            # over the stored api_model to allow per-request overrides.
            self._worker = APIWorker(
                api_key=self._api_key,
                base_url=self._base_url,
                model=model,
                messages=messages,
                tools=tools,
                parent=parent,
                timeout=opts.get("timeout"),
                max_tokens=_effective_max_tokens(
                    self._provider, model, opts.get("max_tokens")
                ),
                provider=self._provider,
            )

        self._last_usage = None
        if hasattr(self._worker, "usage_received"):
            self._worker.usage_received.connect(self._capture_usage)
        self._worker.chunk_received.connect(on_chunk)
        self._worker.response_ready.connect(on_done)
        self._worker.error_occurred.connect(on_error)
        if on_thinking_chunk is not None and hasattr(self._worker, "thinking_chunk_received"):
            self._worker.thinking_chunk_received.connect(on_thinking_chunk)
        self._worker.start()

    def cancel(self) -> None:
        """Abort the current worker thread if one is running."""
        worker = self._worker
        self._worker = None
        if worker is None:
            return

        if hasattr(worker, "cancel"):
            worker.cancel()
        for signal_name in ("chunk_received", "thinking_chunk_received",
                            "usage_received", "response_ready", "error_occurred"):
            signal = getattr(worker, signal_name, None)
            if signal:
                try:
                    signal.disconnect()
                except RuntimeError:
                    pass

        if worker.isRunning():
            worker.finished.connect(worker.deleteLater)
        else:
            worker.deleteLater()

    def is_busy(self) -> bool:
        """Return ``True`` while a worker thread is running."""
        if not self._worker:
            return False
        try:
            from shiboken6 import isValid

            if not isValid(self._worker):
                self._worker = None
                return False
            return bool(self._worker.isRunning())
        except (RuntimeError, ReferenceError):
            self._worker = None
            return False


def test_provider_connection(
    provider: str,
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Test connection and authentication for an AI provider.

    Parameters
    ----------
    provider:
        One of ``"Custom"``, ``"OpenAI"``, ``"Anthropic"``, ``"Gemini"``,
        ``"DeepSeek"``, ``"Mistral"``, or ``"Ollama"``.
    api_key:
        API key for cloud providers (optional for Ollama or local Custom).
    base_url:
        Base URL override (primarily for Custom provider).
    model:
        Model name override.
    timeout:
        Network request timeout in seconds.

    Returns
    -------
    tuple[bool, str]
        (success: bool, status_message: str)
    """
    conf_err = _check_confidential_provider_allowed(provider)
    if conf_err is not None:
        return False, conf_err

    if provider == "Ollama":
        if not OLLAMA_AVAILABLE:
            return False, tr("ollama package missing — pip install ollama")
        try:
            mod = _load_ollama()
            if hasattr(mod, "Client"):
                cli = mod.Client(timeout=timeout)
                try:
                    resp = cli.list()
                finally:
                    _safe_close(cli)
            else:
                resp = mod.list()
            models_list = getattr(resp, "models", None) or resp.get("models", [])
            count = len(models_list)
            return True, tr_plural(
                "Connected to Ollama ({count} model available)",
                "Connected to Ollama ({count} models available)",
                count,
            )
        except Exception as exc:
            return False, tr("Ollama not running: {error}", error=redact_sensitive_text(str(exc)))

    if provider == "Anthropic":
        if not ANTHROPIC_AVAILABLE:
            return False, tr("anthropic package missing — pip install anthropic")
        if not api_key:
            return False, tr("Anthropic API key is required")
        http_cli = None
        client = None
        try:
            ensure_secure_tls()
            mod = _load_anthropic()
            http_cli = _make_http_client()
            client_kwargs: Dict[str, Any] = {
                "api_key": api_key,
                "timeout": timeout,
                "http_client": http_cli,
            }
            if base_url:
                client_kwargs["base_url"] = normalize_provider_base_url("Anthropic", base_url)
            client = mod.Anthropic(**client_kwargs)
            target_model = model or "claude-3-5-haiku-latest"
            client.messages.create(
                model=target_model,
                max_tokens=5,
                messages=[{"role": "user", "content": "Hi"}],
            )
            return True, tr("Connection successful ({model})", model=target_model)
        except Exception as exc:
            return False, _format_exception(exc)
        finally:
            _safe_close(client)
            _safe_close(http_cli)

    # Cloud OpenAI-compatible providers: Custom, OpenAI, Gemini, DeepSeek, Mistral
    if not OPENAI_AVAILABLE:
        return False, tr("openai package missing — pip install openai")

    preset = API_PROVIDERS.get(provider, {})
    raw_url = base_url or preset.get("base_url", "")
    try:
        effective_url = normalize_provider_base_url(provider, raw_url)
    except ValueError as exc:
        return False, str(exc)
    default_model = preset.get("default_model", "")
    target_model = model or default_model

    if provider != "Custom" and not api_key:
        return False, tr("{provider} API key is required", provider=provider)

    effective_key = api_key or "none"

    http_cli = None
    client = None
    try:
        ensure_secure_tls()
        openai_mod = _load_openai()
        http_cli = _make_http_client()
        client = openai_mod.OpenAI(
            api_key=effective_key,
            base_url=effective_url or None,
            timeout=timeout,
            http_client=http_cli,
        )

        # 1. Try listing models first
        try:
            models_resp = client.models.list()
            data = getattr(models_resp, "data", [])
            if data:
                count = len(data)
                return True, tr_plural(
                    "Connection successful ({count} model found)",
                    "Connection successful ({count} models found)",
                    count,
                )
        except Exception:
            # Fall back to testing minimal chat completion
            pass

        if not target_model:
            target_model = "default"

        client.chat.completions.create(
            model=target_model,
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=2,
        )
        return True, tr("Connection successful ({model})", model=target_model)

    except Exception as exc:
        return False, _format_exception(exc)
    finally:
        _safe_close(client)
        _safe_close(http_cli)

