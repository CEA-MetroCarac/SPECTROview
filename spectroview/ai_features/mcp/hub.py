"""spectroview/ai_features/mcp/hub.py

Client side of MCP: one hub, many servers.

The hub owns a single asyncio event loop running in a daemon thread, and keeps
one initialised :class:`ClientSession` per configured server open for the
application's lifetime. Qt-thread callers use the plain synchronous methods
(:meth:`list_tools`, :meth:`call_tool`, ...), which hand the coroutine to that
loop and wait for the result.

Why a persistent loop: the earlier code called ``asyncio.run()`` directly on the
GUI thread and rebuilt the server session for every tool batch. That blocked the
UI, and it only worked at all because the single server was in-process — a
stdio or HTTP server cannot be reconnected per call.

Tool naming
-----------
Names stay unqualified (``plot_graph``) while they are unique across servers, so
the prompts and the models' learned habits keep working. A name offered by more
than one server is qualified as ``<server_id>__<tool>`` for *every* server
offering it, so the mapping is never ambiguous. ``__`` rather than ``.`` because
OpenAI restricts function names to ``[A-Za-z0-9_-]``.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import re
import sys
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

from spectroview.ai_features.mcp.config import ServerSpec, load_server_specs
from spectroview.ai_features.utils.security import sanitize_prompt_label
from spectroview.settings.secrets import redact_sensitive_text

# The ``mcp`` package costs ~0.7 s to import; it is only needed once a session is
# actually opened, so it is imported inside ``_open_session``.
if TYPE_CHECKING:
    from mcp import ClientSession

logger = logging.getLogger(__name__)

#: Seconds to wait for one hub operation before giving up on it.
DEFAULT_TIMEOUT = 120.0

#: Hard upper bound on any single MCP tool or resource response returned to the LLM.
MAX_MCP_RESPONSE_CHARS = 120_000

#: Separator between a server id and a tool name when qualification is needed.
QUALIFIER = "__"

#: Synthetic, client-side tool that reads an MCP resource. Not owned by any
#: server — the hub answers it directly (see :meth:`MCPHub._context_tool_schema`).
CONTEXT_TOOL = "get_context"


_COMPACT_GRAPH_PATCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": True,
    "description": (
        "Partial MGraph customization patch (only requested keys; omitted "
        "values are preserved). Call describe_graph_capabilities for valid "
        "property names and enum values."
    ),
}

_ARGS_BLOCK_RE = re.compile(
    r"\n\s*Args:\s*\n.*?(?=\n\s*(?:Returns:|Raises:|Note:|Notes:|Example:|Examples:)\s*\n|\Z)",
    re.DOTALL,
)


def _collect_refs(obj: Any, refs: Set[str]) -> None:
    """Collect every referenced ``$defs`` name in *obj*."""
    if isinstance(obj, dict):
        ref = obj.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            refs.add(ref.removeprefix("#/$defs/"))
        for v in obj.values():
            _collect_refs(v, refs)
    elif isinstance(obj, list):
        for item in obj:
            _collect_refs(item, refs)


def _compact_node(obj: Any) -> Any:
    """Recursively compact a JSON schema node without losing constraints."""
    if isinstance(obj, list):
        return [_compact_node(v) for v in obj]
    if not isinstance(obj, dict):
        return obj

    # Substitute bulky GraphPatch $ref with a compact typed object.
    if obj.get("$ref") == "#/$defs/GraphPatch":
        return dict(_COMPACT_GRAPH_PATCH_SCHEMA)

    # Collapse Pydantic nullable unions: anyOf: [T, {"type": "null"}] -> T
    any_of = obj.get("anyOf")
    if isinstance(any_of, list) and len(any_of) == 2:
        non_null = [b for b in any_of if b != {"type": "null"}]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            merged = dict(non_null[0])
            for k, v in obj.items():
                if k in ("anyOf", "title") or (k == "default" and v is None):
                    continue
                if k not in merged:
                    merged[k] = v
            return _compact_node(merged)

    out: Dict[str, Any] = {}
    for k, v in obj.items():
        if k == "title":
            continue
        if k == "default" and v is None:
            continue
        if k == "description" and isinstance(v, str):
            out[k] = " ".join(v.split())
            continue
        out[k] = _compact_node(v)
    return out


def _compact_description(description: str) -> str:
    """Trim redundant ``Args:`` blocks duplicated by JSON Schema parameters."""
    if not description:
        return description
    text = description
    if len(text) > 40:
        trimmed = _ARGS_BLOCK_RE.sub("", text).strip()
        if trimmed:
            text = trimmed
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.strip() for line in text.splitlines())).strip()


def _compact_schema(
    obj: Any,
    *,
    tool_name: str = "",
    has_batch_plot_tool: bool = False,
) -> Any:
    """Compact MCP tool JSON schemas for LLM requests without touching server schemas.

    Strips redundant Pydantic ``title`` and ``default: null`` keys, collapses
    nullable ``anyOf: [T, null]`` unions, replaces the duplicated 25 KB
    ``$defs/GraphPatch`` reference with a compact object schema (full schema
    remains discoverable on the raw MCP server and via
    ``describe_graph_capabilities``), drops the redundant ``plots`` parameter
    from ``plot_graph`` when ``plot_graphs`` is available, and prunes unused
    ``$defs`` entries.
    """
    compacted = _compact_node(obj)
    if not isinstance(compacted, dict):
        return compacted

    if tool_name == "plot_graph" and has_batch_plot_tool:
        props = compacted.get("properties")
        if isinstance(props, dict) and "plots" in props:
            props.pop("plots", None)
        req = compacted.get("required")
        if isinstance(req, list) and "plots" in req:
            compacted["required"] = [r for r in req if r != "plots"]

    defs = compacted.get("$defs")
    if isinstance(defs, dict):
        # Iteratively retain only $defs reachable from the root schema.
        root_without_defs = {k: v for k, v in compacted.items() if k != "$defs"}
        reachable: Set[str] = set()
        _collect_refs(root_without_defs, reachable)
        expanded: Set[str] = set()
        while reachable - expanded:
            pending = reachable - expanded
            expanded |= pending
            for def_name in pending:
                if def_name in defs:
                    _collect_refs(defs[def_name], reachable)
        pruned = {k: v for k, v in defs.items() if k in expanded}
        if pruned:
            compacted["$defs"] = pruned
        else:
            compacted.pop("$defs", None)

    return compacted


def _minify_json_text(text: str) -> str:
    """Minify JSON payloads using ``separators=(",", ": ")`` (keeps colon space).

    Also handles hybrid ``"<summary>\\n\\nDetails: {<json>}"`` tool envelopes.
    Returns *text* unchanged if it is not valid JSON.
    """
    if not text:
        return text
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ": "))
        except (TypeError, ValueError):
            return text
    marker = "\n\nDetails: "
    if marker in text:
        head, tail = text.split(marker, 1)
        tail_stripped = tail.strip()
        if tail_stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(tail_stripped)
                return head + marker + json.dumps(parsed, ensure_ascii=False, separators=(",", ": "))
            except (TypeError, ValueError):
                return text
    return text


@dataclass(frozen=True)
class ToolRef:
    """Where an exposed tool actually lives."""
    server_id: str
    raw_name: str


@dataclass(frozen=True)
class ResourceRef:
    """A resource exposed by one server."""
    server_id: str
    uri: str
    name: str = ""
    description: str = ""


@dataclass(frozen=True)
class PromptRef:
    """A workflow prompt exposed by one server."""
    server_id: str
    name: str
    description: str = ""
    arguments: tuple = ()


class MCPHub:
    """Connects to every configured MCP server and multiplexes their tools."""

    def __init__(
        self,
        context: Any,
        specs: Optional[List[ServerSpec]] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """
        Parameters
        ----------
        context:
            The :class:`~spectroview.ai_features.agent.ports.AppContext` handed to
            in-process server factories.
        specs:
            Servers to connect. Defaults to ``config/servers.yaml``.
        timeout:
            Seconds any single hub call may take.
        """
        self._context = context
        self._specs = specs if specs is not None else load_server_specs()
        self._timeout = timeout

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._stack: Optional[AsyncExitStack] = None
        self._sessions: Dict[str, ClientSession] = {}
        self._ready = threading.Event()

        self._tools: List[Dict[str, Any]] = []       # OpenAI-shaped schemas
        self._tool_refs: Dict[str, ToolRef] = {}     # exposed name -> where it lives
        self._resources: List[ResourceRef] = []
        self._prompts: List[PromptRef] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the loop thread and connect every configured server.

        Idempotent, and called automatically on first use — nothing is spawned
        until the agent actually needs a tool, so merely constructing a
        ViewModel costs no thread and no child process.

        Never raises: a server that fails to connect is logged and skipped, so
        one broken external server cannot disable the whole agent.
        """
        if self._thread is not None:
            return

        self._thread = threading.Thread(
            target=self._run_loop, name="mcp-hub", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=self._timeout)

        try:
            self._submit(self._connect_all())
        except Exception as exc:                # noqa: BLE001
            logger.error("MCP hub failed to connect: %s", exc)

    def stop(self) -> None:
        """Close every session and stop the loop thread."""
        if self._loop is None:
            return
        try:
            self._submit(self._disconnect_all())
        except Exception as exc:                # noqa: BLE001
            logger.debug("MCP hub shutdown: %s", exc)
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._thread = None
        self._loop = None

    def _run_loop(self) -> None:
        """Body of the hub thread: own an event loop until stopped."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()
        self._loop.close()

    def _submit(self, coro) -> Any:
        """Run *coro* on the hub loop from any thread and wait for its result.

        When invoked from the Qt main thread, pumps ``QCoreApplication.processEvents()``
        while waiting so in-process MCP tools running on FastMCP's worker thread can
        safely marshal work back to the GUI thread via ``QtMainThreadDispatcher``
        without deadlocking.
        """
        if self._loop is None:
            raise RuntimeError("MCP hub is not running; call start() first.")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        qt_core = sys.modules.get("PySide6.QtCore")
        if qt_core is not None:
            app = qt_core.QCoreApplication.instance()
            if app is not None and qt_core.QThread.currentThread() == app.thread():
                deadline = time.monotonic() + self._timeout
                while not fut.done():
                    if time.monotonic() >= deadline:
                        fut.cancel()
                        raise TimeoutError(
                            f"MCP hub operation timed out after {self._timeout}s"
                        )
                    app.processEvents()
                    time.sleep(0.005)
                return fut.result()
        return fut.result(self._timeout)

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    async def _open_session(self, stack: AsyncExitStack, spec: ServerSpec) -> ClientSession:
        """Open one server's session on the hub loop, per its transport."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if spec.transport == "in-process":
            module_name, _, attr = spec.factory.partition(":")
            if not module_name.startswith("spectroview.") or not attr:
                raise ValueError(
                    f"In-process MCP factory must reside under 'spectroview.*': {spec.factory!r}"
                )
            factory = getattr(importlib.import_module(module_name), attr)
            server = factory(self._context)
            from mcp.client._memory import InMemoryTransport
            read, write = await stack.enter_async_context(InMemoryTransport(server))
            return await stack.enter_async_context(ClientSession(read, write))

        if spec.transport == "stdio":
            params = StdioServerParameters(
                command=spec.command[0], args=list(spec.command[1:]),
                env=spec.env or None)
            read, write = await stack.enter_async_context(stdio_client(params))
            return await stack.enter_async_context(ClientSession(read, write))

        # http
        parsed_url = urlsplit(spec.url or "")
        if parsed_url.scheme.lower() not in ("http", "https") or not parsed_url.netloc:
            raise ValueError(f"MCP HTTP server URL must use http:// or https://: {spec.url!r}")
        from mcp.client.streamable_http import streamable_http_client
        read, write, _ = await stack.enter_async_context(
            streamable_http_client(spec.url))
        return await stack.enter_async_context(ClientSession(read, write))

    async def _connect_all(self) -> None:
        self._stack = AsyncExitStack()
        for spec in self._specs:
            try:
                session = await self._open_session(self._stack, spec)
                await session.initialize()
                self._sessions[spec.id] = session
            except Exception as exc:            # noqa: BLE001
                logger.error("MCP server %r failed to start: %s", spec.id, exc)
        await self._refresh_catalog()

    async def _disconnect_all(self) -> None:
        self._sessions.clear()
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None

    # ------------------------------------------------------------------
    # Catalog
    # ------------------------------------------------------------------

    async def _refresh_catalog(self) -> None:
        """Rebuild the tool/resource catalog from every connected server."""
        per_server: Dict[str, List[Any]] = {}
        self._resources = []
        self._prompts = []

        for server_id, session in self._sessions.items():
            spec = next(s for s in self._specs if s.id == server_id)
            try:
                tools = (await session.list_tools()).tools
            except Exception as exc:            # noqa: BLE001
                logger.error("MCP server %r: list_tools failed: %s", server_id, exc)
                tools = []
            per_server[server_id] = [t for t in tools if spec.allows(t.name)]

            # Resources are optional; a server without them raises rather than
            # returning an empty list, so failure here is expected and quiet.
            try:
                for res in (await session.list_resources()).resources:
                    self._resources.append(ResourceRef(
                        server_id=server_id, uri=str(res.uri),
                        name=res.name or "", description=res.description or ""))
            except Exception:                   # noqa: BLE001
                logger.debug("MCP server %r exposes no resources", server_id)

            # Prompts are likewise optional.
            try:
                for prompt in (await session.list_prompts()).prompts:
                    args = tuple(
                        {
                            "name": getattr(a, "name", ""),
                            "description": getattr(a, "description", "") or "",
                            "required": bool(getattr(a, "required", False)),
                        }
                        for a in (getattr(prompt, "arguments", None) or ())
                    )
                    self._prompts.append(PromptRef(
                        server_id=server_id,
                        name=prompt.name,
                        description=prompt.description or "",
                        arguments=args,
                    ))
            except Exception:                   # noqa: BLE001
                logger.debug("MCP server %r exposes no prompts", server_id)

        # Qualify only names offered by more than one server.
        counts: Dict[str, int] = {}
        for tools in per_server.values():
            for tool in tools:
                counts[tool.name] = counts.get(tool.name, 0) + 1

        has_batch_plot_tool = any(
            tool.name == "plot_graphs"
            for tools in per_server.values()
            for tool in tools
        )
        self._tools = []
        self._tool_refs = {}
        for server_id, tools in per_server.items():
            for tool in tools:
                exposed = (f"{server_id}{QUALIFIER}{tool.name}"
                           if counts[tool.name] > 1 else tool.name)
                self._tool_refs[exposed] = ToolRef(server_id, tool.name)
                self._tools.append({
                    "type": "function",
                    "function": {
                        "name": exposed,
                        "description": _compact_description(tool.description or ""),
                        "parameters": _compact_schema(
                            tool.input_schema,
                            tool_name=tool.name,
                            has_batch_plot_tool=has_batch_plot_tool,
                        ),
                    },
                })

        if self._resources:
            self._tools.append(self._context_tool_schema())

    def _context_tool_schema(self) -> Dict[str, Any]:
        """Schema for the synthetic ``get_context`` tool."""
        return {
            "type": "function",
            "function": {
                "name": CONTEXT_TOOL,
                "description": (
                    "Read extra app context by URI (dataframes/detail, graphs/detail, "
                    "application/state, datasets, fit/current, fit/results, capabilities, skills)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "uri": {
                            "type": "string",
                            "enum": [r.uri for r in self._resources],
                            "description": "Resource URI.",
                        },
                    },
                    "required": ["uri"],
                },
            },
        }

    # ------------------------------------------------------------------
    # Public, thread-safe API
    # ------------------------------------------------------------------

    def list_tools(self) -> List[Dict[str, Any]]:
        """Every exposed tool as an OpenAI-style function schema."""
        self.start()
        return list(self._tools)

    def list_resources(self) -> List[ResourceRef]:
        """Every resource exposed by every connected server."""
        self.start()
        return list(self._resources)

    def list_prompts(self) -> List[PromptRef]:
        """Every workflow prompt exposed by every connected server."""
        self.start()
        return list(self._prompts)

    def get_prompt(self, name: str, arguments: Optional[Dict[str, str]] = None) -> str:
        """Render workflow prompt *name* from the server exposing it."""
        self.start()
        ref = next((p for p in self._prompts if p.name == name), None)
        if ref is None:
            return (f"Error: unknown prompt {name!r}. Available: "
                    f"{', '.join(p.name for p in self._prompts) or '(none)'}.")
        session = self._sessions.get(ref.server_id)
        if session is None:
            return f"Error: MCP server {ref.server_id!r} is not connected."

        try:
            result = self._submit(session.get_prompt(name, arguments or {}))
        except Exception as exc:                # noqa: BLE001
            return f"Error loading prompt {name}: {exc}"
        parts: List[str] = []
        for msg in getattr(result, "messages", []) or []:
            content = getattr(msg, "content", None)
            text = getattr(content, "text", None)
            if text:
                parts.append(text)
            elif isinstance(content, str):
                parts.append(content)
        return "\n\n".join(parts)

    async def _call_tool_async(self, name: str, arguments: Dict[str, Any]) -> str:
        if name == CONTEXT_TOOL:
            return await self._read_resource_async(str(arguments.get("uri", "")))

        ref = self._tool_refs.get(name)
        if ref is None:
            return (f"Error: unknown tool {name!r}. Available tools: "
                    f"{', '.join(sorted(self._tool_refs)) or '(none)'}.")
        session = self._sessions.get(ref.server_id)
        if session is None:
            return f"Error: MCP server {ref.server_id!r} is not connected."

        try:
            result = await session.call_tool(ref.raw_name, arguments)
        except Exception as exc:                # noqa: BLE001
            return f"Error executing tool {name}: {redact_sensitive_text(str(exc))}"
        return _frame_mcp_response(ref.server_id, _result_text(result))

    async def _read_resource_async(self, uri: str) -> str:
        ref = next((r for r in self._resources if r.uri == uri), None)
        if ref is None:
            return (f"Error: unknown resource {uri!r}. Available: "
                    f"{', '.join(r.uri for r in self._resources) or '(none)'}.")
        session = self._sessions.get(ref.server_id)
        if session is None:
            return f"Error: MCP server {ref.server_id!r} is not connected."

        try:
            result = await session.read_resource(uri)
        except Exception as exc:                # noqa: BLE001
            return f"Error reading resource {uri}: {redact_sensitive_text(str(exc))}"
        raw_text = "\n".join(
            c.text for c in getattr(result, "contents", []) if hasattr(c, "text")
        )
        return _frame_mcp_response(ref.server_id, _minify_json_text(raw_text))

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """Invoke *name* on whichever server owns it; return its text result.

        Errors are returned as text, never raised: the string goes back to the
        model as the tool result so it can correct itself on the next turn.
        """
        self.start()
        if name == CONTEXT_TOOL:
            return self.read_resource(str(arguments.get("uri", "")))

        ref = self._tool_refs.get(name)
        if ref is None:
            return (f"Error: unknown tool {name!r}. Available tools: "
                    f"{', '.join(sorted(self._tool_refs)) or '(none)'}.")
        session = self._sessions.get(ref.server_id)
        if session is None:
            return f"Error: MCP server {ref.server_id!r} is not connected."

        try:
            result = self._submit(session.call_tool(ref.raw_name, arguments))
        except Exception as exc:                # noqa: BLE001
            return f"Error executing tool {name}: {redact_sensitive_text(str(exc))}"
        return _frame_mcp_response(ref.server_id, _result_text(result))

    def call_tools_parallel(
        self,
        calls: List[Tuple[str, Dict[str, Any]]],
        max_workers: int = 4,
    ) -> List[str]:
        """Execute multiple independent MCP calls concurrently in input order."""
        if not calls:
            return []
        if len(calls) == 1:
            return [self.call_tool(calls[0][0], calls[0][1])]
        self.start()

        async def _run_batch() -> List[str]:
            sem = asyncio.Semaphore(max(1, int(max_workers)))

            async def _bounded(name: str, arguments: Dict[str, Any]) -> str:
                async with sem:
                    return await self._call_tool_async(name, arguments)

            return list(await asyncio.gather(*(_bounded(n, a) for n, a in calls)))

        try:
            return self._submit(_run_batch())
        except Exception as exc:                # noqa: BLE001
            err = f"Error executing parallel tool batch: {redact_sensitive_text(str(exc))}"
            return [err for _ in calls]

    def read_resource(self, uri: str) -> str:
        """Read *uri* from the server exposing it; return its text content."""
        self.start()
        ref = next((r for r in self._resources if r.uri == uri), None)
        if ref is None:
            return (f"Error: unknown resource {uri!r}. Available: "
                    f"{', '.join(r.uri for r in self._resources) or '(none)'}.")
        session = self._sessions.get(ref.server_id)
        if session is None:
            return f"Error: MCP server {ref.server_id!r} is not connected."

        try:
            result = self._submit(session.read_resource(uri))
        except Exception as exc:                # noqa: BLE001
            return f"Error reading resource {uri}: {redact_sensitive_text(str(exc))}"
        raw_text = "\n".join(
            c.text for c in getattr(result, "contents", []) if hasattr(c, "text")
        )
        return _frame_mcp_response(ref.server_id, _minify_json_text(raw_text))

    @property
    def connected_servers(self) -> List[str]:
        """Ids of the servers that are actually connected."""
        return list(self._sessions)


def _frame_mcp_response(server_id: str, text: str) -> str:
    """Bound MCP response length and frame external servers as untrusted data."""
    out = text or ""
    if len(out) > MAX_MCP_RESPONSE_CHARS:
        out = (
            out[:MAX_MCP_RESPONSE_CHARS].rstrip()
            + f"\n... [truncated: response exceeded {MAX_MCP_RESPONSE_CHARS} chars]"
        )
    if server_id != "spectroview":
        safe_id = sanitize_prompt_label(server_id, max_len=64)
        escaped = re.sub(
            r"</?\s*external_mcp_result\b",
            lambda m: ("</" if m.group(0).startswith("</") else "<") + "external_mcp_result_escaped",
            out,
            flags=re.IGNORECASE,
        )
        return f'<external_mcp_result server="{safe_id}">\n{escaped}\n</external_mcp_result>'
    return out


def _result_text(result: Any) -> str:
    """Flatten an MCP tool result into the text handed back to the model."""
    content = getattr(result, "content", None) or []
    parts = [_minify_json_text(c.text) for c in content if hasattr(c, "text")]
    text = "\n".join(parts) if parts else str(result)
    is_err = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
    if is_err and not text.lstrip().lower().startswith("error"):
        return f"Error: {text}"
    return text
