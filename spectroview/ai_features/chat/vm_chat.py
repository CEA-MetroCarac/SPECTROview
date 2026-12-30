"""
spectroview/ai_features/chat/vm_chat.py
---------------------------
ViewModel layer for the AI Chat feature.

Responsibilities
----------------
* Build a rich system prompt by delegating to ``PromptManager`` which
  loads modular Markdown files from ``ai_features/prompts/``, ``rules/``,
  ``knowledge/``, and ``examples/`` — no large prompt strings are
  hard-coded here.
* Manage the multi-turn conversation history.
* Delegate the actual LLM call to ``LLMClient`` (Ollama or cloud API).
* Run the tool-calling loop against the in-process MCP server and emit a
  strongly-typed :class:`ChatResult` so the View never inspects raw JSON.

Pandas expressions requested by the model go through
``utils.safe_eval.evaluate_pandas_expression``, which prefers
``DataFrame.query()`` and only falls back to a namespace-restricted
``eval()`` for expressions ``.query()`` cannot represent (aggregations,
``groupby``). Builtins are stripped in that fallback.

MVVM contract
-------------
The View calls public methods; the ViewModel responds exclusively through
signals.  No Qt widgets are imported here.

Prompt engineering
------------------
All prompts, rules, knowledge, and examples are defined in Markdown files
under ``ai_features/prompts/``, ``ai_features/rules/``, ``ai_features/knowledge/``,
and ``ai_features/examples/``.  Modify those files to change AI behaviour
without touching this Python file.
"""

from __future__ import annotations

import copy
import json
import re
import time
from typing import Optional, List, Dict, Any

import pandas as pd
from PySide6.QtCore import QObject, Signal

from spectroview.ai_features.llm.m_llm_client import LLMClient, get_ollama_model_info
from spectroview.ai_features.chat.m_conversation import MConversation
from spectroview.ai_features.chat.m_conversation_store import MConversationStore
from spectroview.model.m_settings import MSettings
from spectroview.model.graphs.m_plot_recipe_store import MPlotRecipeStore
from spectroview.ai_features.llm.m_prompt_manager import PromptManager
from spectroview.ai_features.skills.m_skill_registry import SkillRegistry, SkillSpec
from spectroview.ai_features.agent.commands import (
    AgentCommand, CreatePlot, DeletePlots, UpdatePlot,
)
from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.utils.plot_utils import expand_all_plot_configs, normalize_plot_config
from spectroview.ai_features.utils.df_summary import compact_dataframe_schema
from spectroview.ai_features.utils.security import sanitize_prompt_label
from spectroview.ai_features.mcp.hub import MCPHub
from spectroview.settings.secrets import redact_sensitive_text
from spectroview.i18n import get_language, tr


def _parse_param_size_to_billions(size_str: str) -> Optional[float]:
    """Parse an Ollama ``parameter_size`` string (e.g. ``"8.2B"``, ``"600M"``)
    into a billions-of-parameters float. Returns ``None`` if unparseable."""
    match = re.match(r"^\s*([\d.]+)\s*([BMK])\s*$", str(size_str), re.IGNORECASE)
    if not match:
        return None
    value, unit = float(match.group(1)), match.group(2).upper()
    return value * {"B": 1.0, "M": 1e-3, "K": 1e-6}[unit]


# ═══════════════════════════════════════════════════════════════════════════
# Public result dataclasses (plain dicts would work too, but explicit is better)
# ═══════════════════════════════════════════════════════════════════════════

class ChatResult:
    """Carries the outcome of one completed agent turn back to the View."""
    __slots__ = ("action", "explanation", "text_summary", "plot_config", "already_applied")

    def __init__(
        self,
        action: str                 = "answer",
        explanation: str            = "",
        text_summary: str           = "",
        plot_config: Optional[list] = None,
        already_applied: bool       = False,
    ) -> None:
        self.action          = action          # "plot" | "answer"
        self.explanation     = explanation     # human-readable explanation shown in the UI
        self.text_summary    = text_summary    # the model's final prose answer
        self.plot_config     = plot_config     # list of graph create/update/delete configs
        self.already_applied = already_applied # True when executed live via application_api


class VMChatContext(RecordingContext):
    """Exposes a live :class:`VMChat` to the MCP tools as an ``AppContext``.

    When ``vm.application_api`` is attached (the in-app desktop case), reads
    and commands delegate directly to :class:`SpectroviewApplicationAPI` so
    all 70 desktop MCP tools — Spectra, Maps, VBF fitting, MVA/analysis, and
    Graphs — execute live and mid-turn results are immediately visible to
    subsequent tool calls in the same agent loop. When standalone (unit tests
    constructing ``VMChat()`` without an application API), inherits
    :class:`RecordingContext`'s queuing behavior unchanged.
    """

    def __init__(self, vm: "VMChat") -> None:
        super().__init__()
        self._vm = vm
        self._applied_commands: List[AgentCommand] = []

    def _api(self) -> Optional[Any]:
        return getattr(self._vm, "_application_api", None)

    @property
    def skill_registry(self) -> SkillRegistry:
        """Share the live :class:`SkillRegistry` with in-process MCP tools."""
        return self._vm._skill_registry

    def __getattr__(self, name: str) -> Any:
        # Guard against lookups before __init__ completes.
        vm = self.__dict__.get("_vm")
        api = getattr(vm, "_application_api", None) if vm is not None else None
        if api is not None and hasattr(api, name):
            return getattr(api, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def list_dataframes(self) -> List[str]:
        api = self._api()
        if api is not None:
            names = api.list_dataframes()
            if names:
                return names
        return list(self._vm._dfs)

    def active_dataframe_name(self) -> str:
        api = self._api()
        if api is not None:
            name = api.active_dataframe_name()
            if name:
                return name
        return self._vm._active_df_name

    def get_dataframe(self, name: str = "") -> Optional[pd.DataFrame]:
        api = self._api()
        if api is not None:
            df = api.get_dataframe(name)
            if df is not None:
                return df
        return self._vm._dfs.get(name or self._vm._active_df_name)

    def list_graphs(self) -> Dict[int, Dict[str, Any]]:
        api = self._api()
        if api is not None:
            graphs = api.list_graphs()
            if graphs:
                return graphs
        return self._vm._graphs

    def load_dataframes(self, file_paths: List[str]) -> List[str]:
        api = self._api()
        if api is not None:
            return api.load_dataframes(file_paths)
        return super().load_dataframes(file_paths)

    def show_graph(self, graph_id: Optional[int] = None) -> None:
        api = self._api()
        if api is not None:
            api.show_graph(graph_id)
            return
        super().show_graph(graph_id)

    def submit(self, command: AgentCommand) -> Any:
        api = self._api()
        if api is None:
            return super().submit(command)
        outcome = api.submit(command)
        self._applied_commands.append(command)
        if isinstance(command, (CreatePlot, UpdatePlot)):
            try:
                gid = outcome.get("graph_id") if isinstance(outcome, dict) else None
                api.show_graph(gid)
            except Exception:  # noqa: BLE001
                pass
        return outcome

    def drain(self) -> List[AgentCommand]:
        return super().drain()

    def drain_applied(self) -> List[AgentCommand]:
        """Return and clear commands already applied live via application_api."""
        applied, self._applied_commands = self._applied_commands, []
        return applied


# ═══════════════════════════════════════════════════════════════════════════
# ViewModel
# ═══════════════════════════════════════════════════════════════════════════

class VMChat(QObject):
    """Manages one chat session linked to a pandas DataFrame.

    Signals
    -------
    thinking_changed(bool)
        ``True`` while the LLM is processing, ``False`` when done.
    chunk_received(str)
        Streaming token fragment — connect to a typing-animation label.
    result_ready(object)
        A ``ChatResult`` instance with the parsed action result.
    error_occurred(str)
        Human-readable error message.
    """

    thinking_changed = Signal(bool, str)
    chunk_received   = Signal(str)
    result_ready     = Signal(object)       # ChatResult
    error_occurred   = Signal(str)
    conversation_changed = Signal(str)
    tool_execution_received = Signal(str, str) # name, result text
    assistant_step_finalized = Signal(str, bool)  # full_text, has_tool_calls
    tool_call_started = Signal(str, str, object)  # call_id, name, arguments_dict
    tool_call_finished = Signal(str, str, object, str, bool, int)  # call_id, name, arguments_dict, result_text, is_error, duration_ms
    turn_usage_updated = Signal(dict)  # aggregated usage metrics for the active turn

    #: Hard stop on the tool-calling loop, so a model that keeps requesting
    #: tools instead of answering cannot spin forever.
    MAX_AGENT_TURNS = 5
    #: Default extended turn budget when attached to a live SpectroviewApplicationAPI,
    #: allowing multi-step discover → inspect → fit → analyze → plot → export workflows.
    #: Configurable between 50 and 1000 via Settings → AI Settings.
    MAX_APP_AGENT_TURNS = MSettings.DEFAULT_AI_MAX_AGENT_TURNS

    #: Tools exposed on DataFrame/Graphs-only turns (zero spectra/maps loaded
    #: and no spectral/map/fit/MVA/calculator keywords in the request).
    _DATAFRAME_GRAPH_TOOLS = frozenset({
        "analyze_dataframe", "apply_graph_style", "apply_plot_recipe",
        "compose_multipanel_figure", "delete_graph", "describe_graph_capabilities",
        "duplicate_graph", "export_graph", "get_active_graph",
        "get_active_workspace", "get_application_state", "get_context",
        "get_skill", "list_graph_styles_and_recipes", "list_graphs", "load_dataframe",
        "load_files", "plot_graph", "plot_graphs", "query_dataframe", "query_skill_resource",
        "redo_graph_action", "save_graph_style_template", "save_plot_recipe",
        "select_dataframe", "set_active_workspace", "show_graph",
        "transform_dataframe", "undo_graph_action", "update_graph",
    })

    #: Tool calls that expand the active workspace and upgrade the current
    #: turn's tool catalog to the full set.
    _WORKSPACE_EXPANDING_TOOLS = frozenset({
        "load_files", "select_map", "set_active_workspace", "convert_renishaw_map",
    })

    #: Pure read-only tools whose identical results can be reused within one
    #: user turn (cleared on start of turn and after any non-read-only tool call).
    _READ_ONLY_TOOLS = frozenset({
        "get_application_state", "get_active_workspace", "list_datasets",
        "list_spectra", "get_dataset_info", "get_spectrum",
        "get_current_spectrum", "get_active_map", "get_current_selection",
        "detect_peaks", "list_fitting_models", "list_fit_model_templates",
        "get_fit_configuration", "get_fit_status", "get_fit_results",
        "query_dataframe", "get_statistics", "analyze_dataframe",
        "get_map_heatmap", "spectroscopy_calculator", "list_graphs",
        "get_active_graph", "describe_graph_capabilities",
        "list_graph_styles_and_recipes", "get_context", "get_skill", "query_skill_resource",
    })

    #: Keywords that keep the full tool catalog even when only DataFrames are loaded.
    _SPECTRAL_TOOL_KEYWORDS_RE = re.compile(
        r"\b(?:"
        r"spectra|spectrum|spectral|map|maps|hypermap|wafer|wafers|raman|pl|photoluminescence|"
        r"fit|fitting|fitted|peak|peaks|baseline|arpls|airpls|asls|modpoly|lorentz|gauss|voigt|fano|"
        r"mva|pca|nmf|kmeans|cosmic|spike|calibrat|shift|normalize|normalise|smooth|crop|subtract|"
        r"calculator|wavenumber|wavelength|energy|ev|bandgap|strain|doping|trpl|decay|renishaw|"
        r"enrich|extract|heatmap|profile|template|export_spectral|export_results|send_results"
        r")\b",
        re.IGNORECASE,
    )

    # Ollama model-name substrings that trigger small-model mode when the
    # parameter-count check (via `ollama show`) is unavailable/inconclusive.
    _SMALL_MODEL_PATTERNS: List[str] = [
        "qwen2.5-coder:7b", "qwen2.5-coder:3b", "qwen2.5-coder:1.5b",
        "qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b",
        "qwen3:8b", "qwen3:4b", "qwen3:1.7b", "qwen3:0.6b",
        "llama3.2:3b", "llama3.2:1b", "llama3.1:8b",
        "gemma3:4b", "gemma3:1b", "gemma2:9b",
        "phi3:3.8b", "phi3:mini", "phi3.5",
        "deepseek-r1:7b", "deepseek-r1:8b", "deepseek-r1:1.5b",
        "mistral:7b", "codellama:7b", "codellama:13b",
    ]

    # -----------------------------------------------------------------------

    def __init__(
        self,
        parent: Optional[QObject] = None,
        application_api: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)

        self._client   = LLMClient()
        self._model    = LLMClient.DEFAULT_MODEL
        self._provider: str = LLMClient.DEFAULT_PROVIDER
        self._application_api: Optional[Any] = application_api
        self._max_agent_turns: Optional[int] = None

        # Manage multiple dataframes
        self._dfs: Dict[str, pd.DataFrame] = {}
        self._active_df_name: str = ""

        # Track open graphs so the AI knows their IDs
        self._graphs: Dict[int, Dict[str, Any]] = {}   # {graph_id: {"style": ..., "x": ..., "y": ...}}

        # What the MCP tools see of this application, and where they queue the
        # commands drained at the end of each agent turn.
        self._context = VMChatContext(self)
        self._pending_response: str = ""
        self._loop_count: int = 0
        self._cancelled: bool = False
        self._active_turn_tools: Optional[List[Dict[str, Any]]] = None
        self._active_turn_skills: List[SkillSpec] = []
        self._turn_readonly_cache: Dict[tuple[str, str], str] = {}
        self._turn_error_counts: Dict[tuple[str, str], int] = {}
        self._turn_metrics: Dict[str, int] = self._empty_turn_metrics()

        self._settings = MSettings()
        self._history_folder = self._settings.get_history_folder()
        self._recipe_folder = self._settings.get_plot_recipe_folder()

        self.conversation_store = MConversationStore(self._history_folder)
        self._conversation = self.conversation_store.create_conversation()
        self.recipe_store = MPlotRecipeStore(self._recipe_folder)
        self.max_context_messages: Optional[int] = None # None means no cap

        # ── Prompt engineering & progressive domain skills ───────────────
        # PromptManager loads Markdown files from the ai_features/ subdirectories.
        # SkillRegistry discovers built-in skills under skills/ and user skills
        # under <working_folder>/skills/.
        self._prompt_mgr = PromptManager()
        self._skill_registry = SkillRegistry.from_settings(self._settings)

        # ── Small-model mode ──────────────────────────────────────────────
        # None = auto-detect; True/False = manual override (set_small_model_mode).
        self._small_model_override: Optional[bool] = None
        self._is_small_model: bool = False
        self._param_count_cache: Dict[str, Optional[bool]] = {}
        # Not refreshed here — refresh happens on set_model()/set_provider(),
        # once a real model/provider is known, to avoid a network call
        # (ollama show) racing construction against a placeholder model.

        # ── MCP ──────────────────────────────────────────────────────────
        # One hub, one background event loop, sessions held open for every
        # server in config/servers.yaml (SPECTROview's own plus any external
        # ones the user enabled). It connects lazily on first tool use, so
        # opening the panel costs nothing until the user actually chats.
        self._hub = MCPHub(self._context)

    @property
    def _mcp_tools_cache(self) -> List[Dict[str, Any]]:
        """Tool schemas offered to the model, across every connected server."""
        return self._hub.list_tools()

    @staticmethod
    def _empty_turn_metrics() -> Dict[str, int]:
        return {
            "llm_requests": 0,
            "tool_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }

    @property
    def last_turn_metrics(self) -> Dict[str, int]:
        """Return a copy of token/request metrics accumulated for the latest turn."""
        return dict(self._turn_metrics)

    def _accumulate_turn_usage(self, step_usage: Optional[Dict[str, int]]) -> None:
        self._turn_metrics["llm_requests"] += 1
        if step_usage:
            for key in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens", "total_tokens"):
                self._turn_metrics[key] += int(step_usage.get(key) or 0)
        if self._turn_metrics["total_tokens"] > 0:
            self.turn_usage_updated.emit(dict(self._turn_metrics))

    @property
    def application_api(self) -> Optional[Any]:
        """The attached :class:`SpectroviewApplicationAPI`, or ``None``."""
        return self._application_api

    def set_application_api(self, application_api: Optional[Any]) -> None:
        """Attach or detach the live :class:`SpectroviewApplicationAPI`."""
        self._application_api = application_api

    def set_max_agent_turns(self, turns: Optional[int]) -> None:
        """Override the maximum tool-calling turns per request (``None`` resets default)."""
        self._max_agent_turns = int(turns) if turns is not None else None

    def sync_settings(self) -> None:
        """Reload QSettings backing store and refresh user skills immediately."""
        self._settings.settings.sync()
        self.refresh_skill_registry()

    def refresh_skill_registry(self) -> None:
        """Reload built-in and user AI skills from disk and settings."""
        self._skill_registry.reload()

    @property
    def effective_max_agent_turns(self) -> int:
        """Active loop cap for tool-calling turns."""
        if self._max_agent_turns is not None:
            return self._max_agent_turns
        return (
            self._settings.get_ai_max_agent_turns()
            if self._application_api is not None
            else self.MAX_AGENT_TURNS
        )

    def list_mcp_tools(self) -> List[Dict[str, Any]]:
        """Return every tool schema discovered by the MCP hub."""
        return self._hub.list_tools()

    def _has_loaded_dataframes(self) -> bool:
        api = self._application_api
        if api is not None:
            try:
                if api.list_dataframes():
                    return True
            except Exception:  # noqa: BLE001
                pass
        return bool(self._dfs)

    def _has_loaded_spectral_data(self) -> bool:
        api = self._application_api
        if api is None:
            return False
        try:
            counts = (api.get_application_state() or {}).get("counts", {})
            return bool(counts.get("spectra_datasets", 0) or counts.get("map_datasets", 0))
        except Exception:  # noqa: BLE001
            return False

    def select_tools_for_turn(self, user_text: str) -> List[Dict[str, Any]]:
        """Select the turn-stable MCP tool subset for *user_text*.

        Scopes down to the compact Graphs/DataFrame tool set ONLY when
        DataFrames are loaded, zero Spectra/Maps datasets are loaded, and
        neither the current request nor recent user turns mention spectral,
        map, fitting, MVA, or calculator keywords. All other turns expose the
        full MCP catalog so tool accuracy is never compromised.
        """
        all_tools = self._mcp_tools_cache
        if not self._has_loaded_dataframes() or self._has_loaded_spectral_data():
            return all_tools

        combined_parts = [user_text or ""]
        recent_users = [
            m.get("content", "")
            for m in self._conversation.messages[-8:]
            if m.get("role") == "user"
        ]
        combined_parts.extend(recent_users)
        if self._SPECTRAL_TOOL_KEYWORDS_RE.search(" ".join(combined_parts)):
            return all_tools

        scoped = [
            t for t in all_tools
            if t.get("function", {}).get("name") in self._DATAFRAME_GRAPH_TOOLS
        ]
        return scoped if scoped else all_tools

    def list_mcp_resources(self):
        """Return every resource discovered by the MCP hub."""
        return self._hub.list_resources()

    def list_mcp_prompts(self):
        """Return every workflow prompt discovered by the MCP hub."""
        return self._hub.list_prompts()

    @property
    def skill_registry(self) -> SkillRegistry:
        """Return the active :class:`SkillRegistry` backing domain skill lookup."""
        return self._skill_registry

    def list_skills(self) -> List[SkillSpec]:
        """Return all domain skills discovered by the skill registry."""
        return self._skill_registry.list_skills()

    def select_skills_for_turn(self, user_text: str) -> List[SkillSpec]:
        """Select up to 2 relevant domain skills for *user_text* (0 for trivial/small-model turns)."""
        if self._is_small_model:
            return []
        recent_users = [
            m.get("content", "")
            for m in self._conversation.messages[-6:-1]
            if m.get("role") == "user"
        ]
        active_ws = ""
        api = self._application_api
        if api is not None:
            try:
                active_ws = str((api.get_application_state() or {}).get("active_workspace") or "")
            except Exception:  # noqa: BLE001
                active_ws = ""
        return self._skill_registry.select_relevant_skills(
            user_text,
            recent_user_messages=recent_users,
            active_workspace=active_ws,
            max_skills=2,
        )

    def get_mcp_prompt(self, name: str, arguments: Optional[Dict[str, str]] = None) -> str:
        """Render a workflow prompt from the MCP hub."""
        return self._hub.get_prompt(name, arguments)

    def shutdown(self) -> None:
        """Close the MCP sessions and stop the hub thread."""
        self._client.cancel()
        self._hub.stop()



    # ------------------------------------------------------------------
    # Public API — called by VChatPanel
    # ------------------------------------------------------------------

    def refresh_recipe_store(self) -> None:
        """Rebuild self.recipe_store from the *current* Working Folder
        setting -- same fix as VWorkspaceGraphs._refresh_recipe_and_style_stores()
        for the same bug (a store built once in __init__ never saw a
        Working Folder configured afterward). Call before every save, same
        as the Graphs workspace does."""
        self._recipe_folder = self._settings.get_plot_recipe_folder()
        self.recipe_store = MPlotRecipeStore(self._recipe_folder)

    def refresh_history_store(self) -> None:
        """Rebuild self.conversation_store from current Working Folder setting."""
        self._history_folder = self._settings.get_history_folder()
        self.conversation_store = MConversationStore(self._history_folder)

    def set_dataframes(self, dfs: Dict[str, pd.DataFrame], active_name: str = "") -> None:
        """Update the available DataFrames.
        
        The chat history is explicitly preserved across workspace file loads
        and active dataframe changes. The user must explicitly request a new chat.
        """
        self._dfs = dfs.copy() if dfs else {}
        self._active_df_name = active_name

    def update_active_df_name(self, name: str) -> None:
        """Update only the active dataframe name — preserves chat history."""
        self._active_df_name = name

    def set_graphs(self, graphs: Dict[int, Any]) -> None:
        """Snapshot complete live graph state for prompts and MCP resources.

        The system prompt renders only a compact subset, but
        ``spectroview://graphs/detail`` must actually expose every MGraph
        customization so an update can preserve unrelated settings.
        """
        snapshots = {}
        for gid, graph in graphs.items():
            if hasattr(graph, "save"):
                snapshots[gid] = graph.save()
            elif isinstance(graph, dict):
                snapshots[gid] = copy.deepcopy(graph)
            else:
                snapshots[gid] = copy.deepcopy(vars(graph))
        self._graphs = snapshots

    def set_model(self, model: str) -> None:
        self._model = model
        self._refresh_small_model_mode()

    def set_provider(
        self,
        provider: str,
        api_key:  str = "",
        base_url: str = "",
        model:    str = "",
    ) -> None:
        """Switch the active LLM backend and clear conversation history."""
        self._provider = provider
        self._client.set_provider(provider, api_key=api_key,
                                  base_url=base_url, model=model)
        # Update model to provider default when switching
        if provider != "Ollama" and not model:
            from spectroview.ai_features.llm.m_llm_client import API_PROVIDERS
            self._model = API_PROVIDERS.get(provider, {}).get("default_model", self._model)
        self._refresh_small_model_mode()
        self.new_conversation()

    def get_provider(self) -> str:
        """Return the currently active provider name."""
        return self._provider

    # ------------------------------------------------------------------
    # Small-model mode — auto-detection with manual override
    # ------------------------------------------------------------------

    def set_small_model_mode(self, enabled: Optional[bool]) -> None:
        """Force simplified-prompt mode on/off, or resume auto-detection.

        Parameters
        ----------
        enabled:
            ``True`` to force the simplified small-model prompt tier,
            ``False`` to force the full prompt tier, or ``None`` to resume
            auto-detection based on the active model.
        """
        self._small_model_override = enabled
        self._refresh_small_model_mode()

    def is_small_model_mode(self) -> bool:
        """Return ``True`` if the simplified small-model prompt tier is active."""
        return self._is_small_model

    def _refresh_small_model_mode(self) -> None:
        is_small = (
            self._small_model_override
            if self._small_model_override is not None
            else self._auto_detect_small_model()
        )
        self._is_small_model = is_small
        cfg = self._prompt_mgr.model_config
        self.max_context_messages = (
            cfg.get("max_context_messages_small", 6) if is_small
            else cfg.get("max_context_messages")
        )

    def _auto_detect_small_model(self) -> bool:
        """Best-effort small-model detection. Ollama-only; defaults to
        ``False`` (full tier) whenever detection is inconclusive, since
        misclassifying an unknown *large* model as small is more harmful
        than the reverse."""
        if self._provider != "Ollama" or not self._model:
            return False

        by_params = self._detect_small_by_param_count(self._model)
        if by_params is not None:
            return by_params

        key = self._model.lower().replace(" ", "")
        return any(p.replace(" ", "") in key for p in self._SMALL_MODEL_PATTERNS)

    def _detect_small_by_param_count(self, model: str) -> Optional[bool]:
        """Return True/False from the model's reported parameter count via
        ``ollama show``, or None if undeterminable. Cached per model name."""
        if not model:
            return None
        if model in self._param_count_cache:
            return self._param_count_cache[model]

        result: Optional[bool] = None
        info = get_ollama_model_info(model)
        if info is not None:
            size_str = getattr(getattr(info, "details", None), "parameter_size", None) or ""
            billions = _parse_param_size_to_billions(size_str)
            if billions is not None:
                threshold = self._prompt_mgr.model_config.get("small_model_param_threshold_b", 10.0)
                result = billions < threshold

        self._param_count_cache[model] = result
        return result

    def _build_request_options(self) -> Dict[str, Any]:
        """Assemble the generic request-tuning dict passed to ``LLMClient.chat()``.

        ``num_ctx``/``think`` only ever affect the Ollama worker (see
        ``LLMClient.chat()``); ``timeout``/``max_tokens`` apply to whichever
        backend is active. Small-model mode swaps in the smaller-budget
        values so local models get a correctly-sized context window instead
        of Ollama's silent default.
        """
        cfg = self._prompt_mgr.model_config
        opts: Dict[str, Any] = {}
        if cfg.get("request_timeout_seconds") is not None:
            opts["timeout"] = float(cfg["request_timeout_seconds"])

        if self._is_small_model:
            opts["num_ctx"] = cfg.get("ollama_num_ctx_small", 49152)
            opts["max_tokens"] = cfg.get("max_tokens_small", 4096)
            opts["think"] = cfg.get("ollama_think", False)
        else:
            opts["num_ctx"] = cfg.get("ollama_num_ctx_full", 65536)
            opts["max_tokens"] = cfg.get("max_tokens", 81920)

        return opts

    def process_query(self, user_text: str, reply_to_index: Optional[int] = None) -> None:
        """Send *user_text* to the active LLM backend and emit results when done.

        Safe to call from the main thread; all blocking I/O runs in a
        ``QThread`` via ``LLMClient``.
        """
        if not user_text.strip():
            return

        if not self._client.is_available():
            if self._provider == "Ollama":
                self.error_occurred.emit(
                    tr(
                        "Ollama is not reachable.\n\n"
                        "Make sure Ollama is running:\n"
                        "  • macOS / Linux: ollama serve\n"
                        "  • Then pull a model: ollama pull gemma3:4b"
                    )
                )
            else:
                self.error_occurred.emit(
                    tr(
                        "{provider} API is not configured.\n\n"
                        "Please enter your API key in the provider settings above.",
                        provider=self._provider,
                    )
                )
            return

        # A prior cancelled/provider-failed turn must never leak queued write
        # commands into this one.  Normally the queue is empty because a
        # completed turn drains it in _emit_final_result().
        self._context.drain()
        self._context.drain_applied()

        # Track the user turn now; assistant turn added after response
        self._conversation.add_message("user", user_text, reply_to_index=reply_to_index)
        self._pending_response = ""
        self._loop_count = 0
        self._cancelled = False
        self._active_turn_tools = self.select_tools_for_turn(user_text)
        self._skill_registry.sync_from_settings()
        self._active_turn_skills = self.select_skills_for_turn(user_text)
        self._turn_readonly_cache.clear()
        self._turn_error_counts.clear()
        self._turn_metrics = self._empty_turn_metrics()

        # Build the full message list for this request
        messages = self._build_messages()

        self.thinking_changed.emit(True, tr("Thinking"))

        self._client.chat(
            model    = self._model,
            messages = messages,
            on_chunk = self._on_chunk,
            on_done  = self._on_done,
            on_error = self._on_error,
            tools    = self._active_turn_tools,
            parent   = self,
            request_options = self._build_request_options(),
            on_thinking_chunk = self._on_thinking_chunk,
        )

    def cancel(self) -> None:
        """Abort any in-progress LLM request."""
        self._cancelled = True
        self._client.cancel()
        self._context.drain()
        self._context.drain_applied()
        self.thinking_changed.emit(False, tr("Thinking"))
        self._save_history_to_file()

    def clear_history(self) -> None:
        self.new_conversation()

    def load_conversation(self, conv: MConversation) -> None:
        if self._conversation.id != conv.id:
            self._save_history_to_file()
        self._conversation = conv
        self.conversation_changed.emit(conv.title)
        
    def new_conversation(self) -> None:
        self._save_history_to_file()
        self._active_turn_skills = []
        self._conversation = self.conversation_store.create_conversation()
        self.conversation_changed.emit(self._conversation.title)

    # -- Conversation accessors (the View must not reach into _conversation) --

    @property
    def message_count(self) -> int:
        """Number of messages recorded in the active conversation."""
        return self._conversation.message_count

    @property
    def conversation_title(self) -> str:
        return self._conversation.title

    def visible_messages(self) -> List[tuple[int, Dict[str, Any]]]:
        """``(index, message)`` pairs the UI should render, tool traffic excluded.

        The index is into the *full* history, not the filtered list, because
        ``reply_to_index`` refers to full-history positions.
        """
        return [(i, m) for i, m in enumerate(self._conversation.messages)
                if not m.get("is_hidden")]

    def conversation_entries(self) -> List[Dict[str, Any]]:
        """Group conversation messages into structured UI display entries.

        Consecutive ``assistant`` and ``tool`` messages belonging to one
        multi-turn response are combined into a single entry with ordered
        ``steps`` (interleaved ``narration`` and ``tool`` records) and
        ``final_text``. Older saved conversations lacking ``tool_name``,
        ``duration_ms``, or ``is_error`` are supported seamlessly.
        """
        entries: List[Dict[str, Any]] = []
        current_assistant: Optional[Dict[str, Any]] = None
        pending_by_id: Dict[str, Dict[str, Any]] = {}
        pending_fifo: List[Dict[str, Any]] = []

        def _flush_assistant() -> None:
            nonlocal current_assistant, pending_by_id, pending_fifo
            if current_assistant is not None:
                entries.append(current_assistant)
                current_assistant = None
                pending_by_id = {}
                pending_fifo = []

        def _ensure_assistant(index: int, timestamp: str) -> Dict[str, Any]:
            nonlocal current_assistant
            if current_assistant is None:
                current_assistant = {
                    "kind": "assistant",
                    "index": index,
                    "timestamp": timestamp,
                    "steps": [],
                    "final_text": "",
                }
            return current_assistant

        for i, msg in enumerate(self._conversation.messages):
            role = msg.get("role", "")
            content = msg.get("content", "") or ""
            ts = msg.get("timestamp", "") or ""

            if role == "user":
                _flush_assistant()
                entries.append({
                    "kind": "user",
                    "index": i,
                    "content": content,
                    "reply_to_index": msg.get("reply_to_index"),
                    "timestamp": ts,
                })
            elif role == "error":
                _flush_assistant()
                entries.append({
                    "kind": "error",
                    "index": i,
                    "content": content,
                    "timestamp": ts,
                })
            elif role == "assistant":
                group = _ensure_assistant(i, ts)
                group["index"] = i
                msg_usage = msg.get("usage")
                if isinstance(msg_usage, dict):
                    agg = group.setdefault(
                        "usage",
                        {
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cached_tokens": 0,
                            "reasoning_tokens": 0,
                            "total_tokens": 0,
                            "llm_requests": 0,
                        },
                    )
                    agg["llm_requests"] += 1
                    for uk in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens", "total_tokens"):
                        agg[uk] += int(msg_usage.get(uk) or 0)
                tool_calls = msg.get("tool_calls") or []
                if tool_calls:
                    if content.strip():
                        group["steps"].append({"kind": "narration", "text": content})
                    for tc_idx, tc in enumerate(tool_calls):
                        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                        name = fn.get("name", "")
                        raw_args = fn.get("arguments", {})
                        parsed_args, parse_err = self._parse_tool_arguments(raw_args)
                        args_for_ui = (
                            parsed_args if parse_err is None else {"_raw": str(raw_args)}
                        )
                        raw_id = tc.get("id") if isinstance(tc, dict) else None
                        call_id = str(raw_id) if raw_id is not None else f"hist_{i}_{tc_idx}"
                        step: Dict[str, Any] = {
                            "kind": "tool",
                            "call_id": call_id,
                            "name": name,
                            "arguments": args_for_ui,
                            "result": "",
                            "is_error": False,
                            "duration_ms": None,
                            "completed": False,
                        }
                        group["steps"].append(step)
                        if raw_id is not None:
                            pending_by_id[str(raw_id)] = step
                        pending_fifo.append(step)
                else:
                    if content:
                        if group["final_text"]:
                            group["final_text"] += "\n\n" + content
                        else:
                            group["final_text"] = content
            elif role == "tool":
                group = _ensure_assistant(i, ts)
                tc_id = msg.get("tool_call_id")
                target: Optional[Dict[str, Any]] = None
                if tc_id is not None and str(tc_id) in pending_by_id:
                    target = pending_by_id.pop(str(tc_id))
                    if target in pending_fifo:
                        pending_fifo.remove(target)
                elif pending_fifo:
                    target = pending_fifo.pop(0)
                    cid = target.get("call_id")
                    if cid in pending_by_id:
                        pending_by_id.pop(cid, None)

                is_err = (
                    bool(msg["is_error"])
                    if "is_error" in msg and msg["is_error"] is not None
                    else self._is_tool_result_error(content)
                )
                dur = msg.get("duration_ms")
                if target is not None:
                    target["result"] = content
                    target["duration_ms"] = dur
                    target["is_error"] = is_err
                    target["completed"] = True
                    if not target.get("name") and msg.get("tool_name"):
                        target["name"] = msg["tool_name"]
                else:
                    group["steps"].append({
                        "kind": "tool",
                        "call_id": str(tc_id) if tc_id is not None else f"hist_tool_{i}",
                        "name": msg.get("tool_name") or "tool",
                        "arguments": {},
                        "result": content,
                        "is_error": is_err,
                        "duration_ms": dur,
                        "completed": True,
                    })

        _flush_assistant()
        return entries

    def get_message_content(self, index: int) -> Optional[str]:
        """Content of message *index*, or ``None`` if out of range."""
        messages = self._conversation.messages
        if 0 <= index < len(messages):
            return messages[index].get("content", "")
        return None

    def save_active_conversation(self) -> None:
        """Persist the active conversation if it contains messages."""
        self._save_history_to_file()

    def sync_conversation_pinned(self, conv_id: str, pinned: bool) -> None:
        """Keep the active conversation aligned after pinning/unpinning in history."""
        if self._conversation.id != conv_id:
            return
        self._conversation.pinned = bool(pinned)
        summary = self.conversation_store.get_summary(conv_id)
        if summary is not None:
            if summary.filepath:
                self._conversation._filepath = summary.filepath
            if summary.modified_at:
                self._conversation.modified_at = summary.modified_at

    def sync_conversation_renamed(self, conv_id: str, new_title: str) -> None:
        """Keep the active conversation aligned after renaming in history."""
        if self._conversation.id != conv_id:
            return
        self._conversation.title = new_title
        summary = self.conversation_store.get_summary(conv_id)
        if summary is not None:
            if summary.filepath:
                self._conversation._filepath = summary.filepath
            if summary.modified_at:
                self._conversation.modified_at = summary.modified_at
        self.conversation_changed.emit(self._conversation.title)

    def sync_conversation_deleted(self, conv_id: str) -> None:
        """Reset active conversation without resurrecting a file deleted in history."""
        if self._conversation.id != conv_id:
            return
        self._conversation = self.conversation_store.create_conversation()
        self.conversation_changed.emit(self._conversation.title)

    def sync_after_delete_all(self) -> None:
        """Reset active conversation if it was removed by Delete All (unpinned)."""
        if (
            self._conversation.message_count > 0
            and self.conversation_store.get_summary(self._conversation.id) is None
        ):
            self._conversation = self.conversation_store.create_conversation()
            self.conversation_changed.emit(self._conversation.title)

    def rename_conversation(self, title: str) -> None:
        """Rename the active conversation and persist it."""
        self._conversation.rename(title)
        self._save_history_to_file()

    def is_busy(self) -> bool:
        return self._client.is_busy()

    def is_available(self) -> bool:
        return self._client.is_available()

    def get_models(self, force_refresh: bool = False) -> List[str]:
        return self._client.get_models(force_refresh=force_refresh)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    
    def _save_history_to_file(self) -> None:
        """Save the current conversation history to the configured folder."""
        # Only save if there's actual conversation history
        if self._conversation.message_count > 0:
            history_folder = self._settings.get_history_folder()
            self._history_folder = history_folder
            if self._conversation.save(history_folder):
                self.conversation_store.upsert_summary(self._conversation)

    def _build_messages(self) -> List[Dict[str, str]]:
        """Assemble the full message list = system prompt + conversation history."""
        messages = [{"role": "system", "content": self._build_system_prompt()}]
        max_chars = self._prompt_mgr.model_config.get("max_context_chars")
        messages += self._conversation.to_llm_messages(
            self.max_context_messages,
            max_context_chars=int(max_chars) if max_chars else None,
        )
        return messages

    def _build_system_prompt(self) -> str:
        """Assemble the full system prompt with static prefix first for KV/prompt caching."""
        static_prefix, dynamic_context = self._build_system_prompt_parts()
        return static_prefix + dynamic_context

    def _build_system_prompt_parts(self) -> tuple[str, str]:
        """Return ``(static_prefix, dynamic_context)`` for prefix-cache-friendly prompts.

        The ``static_prefix`` contains only Markdown prompt/rule/knowledge/example
        fragments (byte-identical across tool steps and workspace updates). All
        mutable workspace, DataFrame, graph, and language context is appended in
        ``dynamic_context`` at the very end under ``# Live SPECTROview Context``.
        """
        # ── 1. Build dynamic context from live workspaces, DataFrames, graphs ─
        api = self._application_api
        dfs_map: Dict[str, pd.DataFrame] = self._dfs
        active_df_name: str = self._active_df_name
        graphs_map: Dict[int, Dict[str, Any]] = self._graphs
        workspaces_section = "No Spectra or Maps workspace attached (Graphs DataFrame mode)."

        if api is not None:
            try:
                live_names = api.list_dataframes()
                if live_names:
                    dfs_map = {
                        n: df for n in live_names
                        if (df := api.get_dataframe(n)) is not None
                    }
                live_active = api.active_dataframe_name()
                if live_active:
                    active_df_name = live_active
                live_graphs = api.list_graphs()
                if live_graphs:
                    graphs_map = live_graphs
            except Exception:  # noqa: BLE001
                pass
            workspaces_section = self._format_workspaces_section(api)

        dfs_info_parts: list[str] = [
            f"DATAFRAME: {sanitize_prompt_label(name)!r} ({len(df)} rows, {len(df.columns)} columns)\n"
            f"  Columns: {compact_dataframe_schema(df)}"
            for name, df in dfs_map.items()
        ]

        has_spectral_data = False
        if api is not None:
            try:
                counts = (api.get_application_state() or {}).get("counts", {})
                has_spectral_data = bool(
                    counts.get("spectra_datasets", 0) or counts.get("map_datasets", 0)
                )
            except Exception:  # noqa: BLE001
                pass

        if dfs_info_parts:
            dataframes_section = "\n\n".join(dfs_info_parts)
        elif has_spectral_data:
            dataframes_section = (
                "No DataFrames are currently loaded in the Graphs workspace yet "
                "(loaded Spectra/Maps above can be fitted and sent to Graphs in-memory "
                "via get_fit_results or run_batch_fit_workflow)."
            )
        else:
            dataframes_section = "No DataFrames are currently loaded."
        active_df_info = (
            f"\nActive DataFrame: {sanitize_prompt_label(active_df_name)!r}.\n"
            if active_df_name else ""
        )

        # Open-graphs summary
        if graphs_map:
            graph_lines: list[str] = []
            for gid, info in sorted(graphs_map.items()):
                y = info.get('y', [])
                y_str = y[0] if isinstance(y, list) and y else y
                z = info.get('z', '')
                z_str = f", z={sanitize_prompt_label(z)!r}" if z else ""
                filt_str = f", filters={sanitize_prompt_label(info['filters'], max_len=240)!r}" if info.get('filters') else ""
                graph_lines.append(
                    f"  Graph ID {gid}: style={sanitize_prompt_label(info.get('plot_style', info.get('style', '')))!r}, "
                    f"x={sanitize_prompt_label(info.get('x', ''))!r}, y={sanitize_prompt_label(y_str)!r}{z_str}{filt_str}, "
                    f"df={sanitize_prompt_label(info.get('df_name', info.get('df', '')))!r}"
                )
            graphs_info = "CURRENTLY OPEN GRAPHS:\n" + "\n".join(graph_lines) + "\n"
        else:
            graphs_info = "No graphs are currently open.\n"

        # ── 2. Assemble static prompt from Markdown files ────────────
        if self._is_small_model:
            static_prefix = self._prompt_mgr.build_prompt(
                prompts=["system_small"],
                rules=["general"],
                examples=["examples_small"],
            )
        else:
            static_prefix = self._prompt_mgr.build_prompt(
                prompts=["system", "chat", "plotting"],
                rules=["general", "plotting", "spectroview"],
                knowledge=["features"],
                examples=["plotting_examples"],
            )

        # Legacy custom template placeholder support if present.
        if any(
            marker in static_prefix
            for marker in ("{workspaces_section}", "{dataframes_section}", "{active_df_info}", "{graphs_info}")
        ):
            static_prefix = (
                static_prefix
                .replace("{workspaces_section}", workspaces_section)
                .replace("{dataframes_section}", dataframes_section)
                .replace("{active_df_info}", active_df_info)
                .replace("{graphs_info}", graphs_info)
            )
            dynamic_context = ""
        else:
            dynamic_context = (
                "\n\n# Live SPECTROview Context\n\n"
                "## Workspaces (Spectra, Maps, Graphs)\n\n"
                f"{workspaces_section}\n\n"
                "## Graphs Workspace DataFrames\n\n"
                f"{dataframes_section}\n"
                f"{active_df_info}\n"
                f"{graphs_info}"
            )
            if not self._is_small_model:
                user_skills_idx = self._skill_registry.render_user_skills_index(
                    exclude_names=[s.name for s in self._active_turn_skills]
                )
                if user_skills_idx:
                    dynamic_context += f"\n{user_skills_idx}\n"
            if self._active_turn_skills:
                skills_block = self._skill_registry.render_active_skills_block(
                    self._active_turn_skills
                )
                if skills_block:
                    dynamic_context += f"\n{skills_block}\n"

        _LANG_RESPONSE_HINTS = {
            "fr": "French (français)",
            "zh": "Simplified Chinese (简体中文)",
            "de": "German (Deutsch)",
            "ru": "Russian (Русский)",
        }
        active_lang = get_language()
        if active_lang in _LANG_RESPONSE_HINTS:
            lang_label = _LANG_RESPONSE_HINTS[active_lang]
            dynamic_context += (
                f"\nRespond to the user in {lang_label}. Keep scientific "
                "symbols, units, DataFrame column names, plot style identifiers, "
                "and tool arguments unchanged."
            )
        return static_prefix, dynamic_context

    @staticmethod
    def _format_workspaces_section(api: Any) -> str:
        """Build a concise, informative summary of Spectra and Maps workspaces."""
        lines: list[str] = []
        active_map_name = ""
        active_map_type = ""
        try:
            state = api.get_application_state()
            active_ws = state.get("active_workspace", "")
            if active_ws:
                lines.append(f"Active workspace: {active_ws}")
            sel = state.get("selection") or {}
            if sel.get("map_name"):
                active_map_name = str(sel["map_name"])
        except Exception:  # noqa: BLE001
            pass

        try:
            if hasattr(api, "get_active_map"):
                amap = api.get_active_map()
                if isinstance(amap, dict):
                    active_map_name = str(amap.get("map_name") or active_map_name)
                    active_map_type = str(amap.get("map_type") or "")
        except Exception:  # noqa: BLE001
            pass

        if active_map_name:
            mtype_part = f", map_type={sanitize_prompt_label(active_map_type, max_len=64)}" if active_map_type else ""
            lines.append(f"Active map: {sanitize_prompt_label(active_map_name)}{mtype_part}")

        def _detail_suffix(did: str) -> str:
            if not hasattr(api, "get_dataset_info"):
                return ""
            try:
                info = api.get_dataset_info(did)
            except Exception:  # noqa: BLE001
                return ""
            if not isinstance(info, dict):
                return ""
            parts: list[str] = []
            xr = info.get("x_range")
            if isinstance(xr, (list, tuple)) and len(xr) == 2 and xr[0] is not None and xr[1] is not None:
                parts.append(f"X=[{float(xr[0]):.1f}, {float(xr[1]):.1f}]")
            spatial = info.get("spatial")
            if isinstance(spatial, dict):
                sx = spatial.get("x_range")
                sy = spatial.get("y_range")
                if isinstance(sx, (list, tuple)) and len(sx) == 2 and isinstance(sy, (list, tuple)) and len(sy) == 2:
                    parts.append(
                        f"coords X=[{float(sx[0]):.1f}, {float(sx[1]):.1f}] Y=[{float(sy[0]):.1f}, {float(sy[1]):.1f}]"
                    )
                geom = spatial.get("geometry")
                inferred_d = spatial.get("inferred_wafer_diameter")
                if geom == "wafer" and inferred_d is not None:
                    parts.append(f"geometry=wafer, inferred_wafer={int(round(float(inferred_d)))}mm")
                elif geom == "2d_grid":
                    ux = spatial.get("unique_x", "?")
                    uy = spatial.get("unique_y", "?")
                    parts.append(f"geometry=2Dmap ({ux}x{uy} grid)")
                elif geom == "line_scan":
                    parts.append("geometry=line_scan")
                elif geom == "ambiguous":
                    parts.append("geometry=ambiguous (inspect metadata or ask user: 2Dmap vs wafer)")
                elif inferred_d is not None:
                    parts.append(f"inferred_wafer={int(round(float(inferred_d)))}mm")
            if info.get("fit_configured"):
                parts.append("fit_configured=True")
            fit_n = info.get("fit_result_count")
            if fit_n:
                parts.append(f"fit_results={fit_n}")
            return (", " + ", ".join(parts)) if parts else ""

        try:
            datasets = api.list_datasets()
            if isinstance(datasets, list):
                spectra_items = [d for d in datasets if d.get("workspace") == "spectra"]
                map_items = [d for d in datasets if d.get("workspace") == "maps"]
                if spectra_items:
                    lines.append(f"SPECTRA ({len(spectra_items)} loaded):")
                    for item in spectra_items[:15]:
                        did = item.get("dataset_id", "")
                        safe_did = sanitize_prompt_label(did)
                        npts = item.get("point_count", "?")
                        nspec = item.get("spectrum_count", 1)
                        extra = f", {nspec} spectra" if nspec != 1 else ""
                        lines.append(f"  - {safe_did} ({npts} pts{extra}{_detail_suffix(did)})")
                    if len(spectra_items) > 15:
                        lines.append(f"  ... ({len(spectra_items) - 15} more; call list_datasets for full list)")
                else:
                    lines.append("SPECTRA: none loaded.")

                if map_items:
                    lines.append(f"MAPS ({len(map_items)} loaded):")
                    for item in map_items[:10]:
                        did = item.get("dataset_id", "")
                        safe_did = sanitize_prompt_label(did)
                        nspec = item.get("spectrum_count", "?")
                        npts = item.get("point_count", "?")
                        lines.append(f"  - {safe_did} ({nspec} spectra, {npts} pts{_detail_suffix(did)})")
                    if len(map_items) > 10:
                        lines.append(f"  ... ({len(map_items) - 10} more; call list_datasets for full list)")
                else:
                    lines.append("MAPS: none loaded.")
        except Exception:  # noqa: BLE001
            pass

        return "\n".join(lines) if lines else "Workspaces connected; call get_application_state for details."

    # ------------------------------------------------------------------
    # Worker callbacks (called from the worker QThread via Qt signals)
    # ------------------------------------------------------------------

    def _on_chunk(self, fragment: str) -> None:
        self._pending_response += fragment
        self.chunk_received.emit(fragment)

    def _on_thinking_chunk(self, fragment: str) -> None:
        """Discard a model's reasoning ("thinking") fragment — the app
        never surfaces it in the UI. Still passed to LLMClient.chat() as
        on_thinking_chunk so the worker's channel separation keeps any
        model's `message["thinking"]` content from leaking into the
        visible-answer stream, even for a model that emits it unrequested."""
        pass

    def _emit_final_result(self, full_text: str) -> None:
        """End the turn: drain any queued or live-applied graph commands and emit a ChatResult."""
        self.thinking_changed.emit(False, tr("Thinking"))
        commands = self._context.drain()
        applied = self._context.drain_applied()

        if applied:
            result = ChatResult(
                action="plot",
                explanation=full_text or tr("Executing graph commands..."),
                plot_config=self._commands_to_configs(applied),
                text_summary=full_text,
                already_applied=True,
            )
        elif commands:
            result = ChatResult(
                action="plot",
                explanation=full_text or tr("Executing graph commands..."),
                plot_config=self._commands_to_configs(commands),
                text_summary=full_text,
                already_applied=False,
            )
        else:
            result = ChatResult(action="answer", text_summary=full_text)
        self.result_ready.emit(result)

    @staticmethod
    def _commands_to_configs(commands: List[AgentCommand]) -> List[Dict[str, Any]]:
        """Render queued commands as the config dicts the Graphs workspace takes.
        """
        configs: List[Dict[str, Any]] = []
        for cmd in commands:
            if isinstance(cmd, CreatePlot):
                # Also expands multi-style configs ("plot_style": "box, scatter")
                configs.extend(expand_all_plot_configs([cmd.config]))
            elif isinstance(cmd, UpdatePlot):
                configs.append({"_graph_update": {
                    "graph_id": cmd.graph_id,
                    "properties": normalize_plot_config(dict(cmd.properties)),
                }})
            elif isinstance(cmd, DeletePlots):
                configs.append({"_graph_delete": {
                    "delete_all": cmd.delete_all,
                    "graph_ids": cmd.graph_ids,
                }})
        return configs

    @staticmethod
    def _parse_tool_arguments(raw: Any) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Coerce a tool call's arguments to a dict.

        Returns ``(arguments, None)`` or ``(None, reason)``. Providers send
        either a JSON string (OpenAI, Ollama) or an already-decoded dict
        (Anthropic), and a weak model sometimes sends malformed JSON.
        """
        if isinstance(raw, dict):
            return raw, None
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except ValueError as exc:
                return None, str(exc)
            if not isinstance(parsed, dict):
                return None, f"arguments parsed to a {type(parsed).__name__}, not a JSON object"
            return parsed, None
        return None, f"arguments were a {type(raw).__name__}, not a JSON object"

    def _run_tool_call(self, tool_call: Dict[str, Any]) -> tuple[Any, str, str]:
        """Execute one tool call; return ``(call_id, name, result_text)``.

        Never raises — a failure is described in the result text so the model
        can correct itself while it still has turns left.
        """
        function = tool_call.get("function", {})
        name = function.get("name", "")
        arguments, error = self._parse_tool_arguments(function.get("arguments", {}))

        if error is not None:
            text = (
                f"Error: the arguments for '{name}' were not valid JSON ({error}). "
                f"Raw arguments received: {function.get('arguments')!r}. "
                f"Please retry this tool call with a single, well-formed JSON object."
            )
        else:
            cache_key: Optional[tuple[str, str]] = None
            if name in self._READ_ONLY_TOOLS:
                try:
                    cache_key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
                except (TypeError, ValueError):
                    cache_key = None
            if cache_key is not None and cache_key in self._turn_readonly_cache:
                cached = self._turn_readonly_cache[cache_key]
                if len(cached) > 600:
                    text = (
                        f"[Duplicate read-only call in this turn: identical result already returned "
                        f"above for '{name}' ({len(cached)} chars). Reuse the earlier output.]"
                    )
                else:
                    text = cached
            else:
                err_key: Optional[tuple[str, str]] = None
                try:
                    err_key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
                except (TypeError, ValueError):
                    err_key = None
                if err_key is not None and self._turn_error_counts.get(err_key, 0) >= 3:
                    text = (
                        f"Error: '{name}' with identical arguments already failed "
                        f"{self._turn_error_counts[err_key]} times in this turn. "
                        f"Loop breaker stopped further retries; explain the failure or choose a different approach."
                    )
                else:
                    text = self._hub.call_tool(name, arguments)
                    if self._is_tool_result_error(text):
                        if err_key is not None:
                            cnt = self._turn_error_counts.get(err_key, 0) + 1
                            self._turn_error_counts[err_key] = cnt
                            if cnt >= 3:
                                text += (
                                    "\n[Loop breaker: this exact tool call has failed 3 times in this turn. "
                                    "Do NOT retry it again; explain the error to the user or choose a different approach.]"
                                )
                    elif cache_key is not None:
                        self._turn_error_counts.pop(err_key, None)
                        self._turn_readonly_cache[cache_key] = text
                    else:
                        if err_key is not None:
                            self._turn_error_counts.pop(err_key, None)
                        self._turn_readonly_cache.clear()

        return tool_call.get("id"), name, text

    @staticmethod
    def _is_tool_result_error(result_text: str) -> bool:
        """Detect whether a tool result string represents an error outcome."""
        stripped = (result_text or "").strip()
        if not stripped:
            return False
        low = stripped.lower()
        if low.startswith("error:") or low.startswith("error "):
            return True
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except (TypeError, ValueError):
                return False
            if isinstance(parsed, dict) and parsed.get("ok") is False:
                return True
        marker = "\n\nDetails: "
        if marker in stripped:
            tail = stripped.split(marker, 1)[1].strip()
            if tail.startswith("{"):
                try:
                    parsed = json.loads(tail)
                    if isinstance(parsed, dict) and parsed.get("ok") is False:
                        return True
                except (TypeError, ValueError):
                    pass
        return False

    def _on_done(self, full_text: str, tool_calls: list) -> None:
        pop_usage = getattr(self._client, "pop_last_usage", None)
        step_usage = pop_usage() if callable(pop_usage) else None
        self._accumulate_turn_usage(step_usage)

        # Record assistant turn in history
        if full_text or tool_calls:
            self._conversation.add_message(
                "assistant",
                full_text or "",
                tool_calls=tool_calls if tool_calls else None,
                usage=step_usage,
            )
            self._save_history_to_file()

        if tool_calls:
            self._loop_count += 1
            self._turn_metrics["tool_calls"] += len(tool_calls)
            max_turns = self.effective_max_agent_turns
            if self._loop_count > max_turns:
                self.assistant_step_finalized.emit(full_text or "", False)
                self.error_occurred.emit(
                    tr(
                        "Agent loop exceeded maximum turns ({max_turns}).",
                        max_turns=max_turns,
                    )
                )
                self._emit_final_result(full_text)
                return

            self.assistant_step_finalized.emit(full_text or "", True)
            self.thinking_changed.emit(True, tr("Executing tools..."))
            try:
                # Parallel fast-path: only for 2+ distinct, uncached read-only calls
                # when neither _run_tool_call nor hub.call_tool is monkeypatched.
                can_parallel = (
                    len(tool_calls) >= 2
                    and "_run_tool_call" not in self.__dict__
                    and hasattr(self._hub, "call_tools_parallel")
                    and "call_tool" not in getattr(self._hub, "__dict__", {})
                )
                parallel_plan: List[tuple[str, str, Dict[str, Any], tuple[str, str]]] = []
                if can_parallel:
                    seen_keys: set[tuple[str, str]] = set()
                    for idx, tc in enumerate(tool_calls):
                        fn = tc.get("function", {})
                        name = fn.get("name", "")
                        parsed_args, parse_err = self._parse_tool_arguments(fn.get("arguments", {}))
                        if parse_err is not None or name not in self._READ_ONLY_TOOLS:
                            can_parallel = False
                            break
                        try:
                            ck = (name, json.dumps(parsed_args, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
                        except (TypeError, ValueError):
                            can_parallel = False
                            break
                        if ck in seen_keys or ck in self._turn_readonly_cache or self._turn_error_counts.get(ck, 0) >= 3:
                            can_parallel = False
                            break
                        seen_keys.add(ck)
                        call_id = str(tc.get("id") or f"call_{self._loop_count}_{idx}")
                        parallel_plan.append((call_id, name, parsed_args, ck))

                if can_parallel and parallel_plan:
                    for call_id, name, parsed_args, _ in parallel_plan:
                        self.tool_call_started.emit(call_id, name, parsed_args)
                    t0 = time.monotonic()
                    batch_results = self._hub.call_tools_parallel(
                        [(name, parsed_args) for _, name, parsed_args, _ in parallel_plan]
                    )
                    batch_ms = int(round((time.monotonic() - t0) * 1000))
                    for (call_id, name, parsed_args, ck), res_text in zip(parallel_plan, batch_results):
                        if self._cancelled:
                            break
                        is_error = self._is_tool_result_error(res_text)
                        if is_error:
                            cnt = self._turn_error_counts.get(ck, 0) + 1
                            self._turn_error_counts[ck] = cnt
                            if cnt >= 3:
                                res_text += (
                                    "\n[Loop breaker: this exact tool call has failed 3 times in this turn. "
                                    "Do NOT retry it again; explain the error to the user or choose a different approach.]"
                                )
                        else:
                            self._turn_error_counts.pop(ck, None)
                            self._turn_readonly_cache[ck] = res_text
                        self._conversation.add_message(
                            "tool",
                            res_text,
                            is_hidden=True,
                            tool_call_id=call_id,
                            tool_name=name,
                            duration_ms=batch_ms,
                            is_error=is_error,
                        )
                        self.tool_call_finished.emit(
                            call_id, name, parsed_args, res_text, is_error, batch_ms
                        )
                        self.tool_execution_received.emit(name, res_text)
                else:
                    for idx, tc in enumerate(tool_calls):
                        if self._cancelled:
                            break
                        function = tc.get("function", {})
                        name = function.get("name", "")
                        raw_args = function.get("arguments", {})
                        call_id = str(tc.get("id") or f"call_{self._loop_count}_{idx}")
                        parsed_args, parse_err = self._parse_tool_arguments(raw_args)
                        args_for_ui = (
                            parsed_args if parse_err is None else {"_raw": str(raw_args)}
                        )

                        self.thinking_changed.emit(True, tr("Running '{name}'…", name=name))
                        self.tool_call_started.emit(call_id, name, args_for_ui)

                        t0 = time.monotonic()
                        tc_id, name_out, res_text = self._run_tool_call(tc)
                        duration_ms = int(round((time.monotonic() - t0) * 1000))
                        is_error = self._is_tool_result_error(res_text)

                        if name_out in self._WORKSPACE_EXPANDING_TOOLS and not is_error:
                            self._active_turn_tools = self._mcp_tools_cache

                        self._conversation.add_message(
                            "tool",
                            res_text,
                            is_hidden=True,
                            tool_call_id=tc_id,
                            tool_name=name_out,
                            duration_ms=duration_ms,
                            is_error=is_error,
                        )
                        self.tool_call_finished.emit(
                            str(tc_id or call_id),
                            name_out,
                            args_for_ui,
                            res_text,
                            is_error,
                            duration_ms,
                        )
                        self.tool_execution_received.emit(name_out, res_text)

                self._save_history_to_file()
                if self._cancelled:
                    return

                # Trigger the next turn
                self._pending_response = ""
                self.thinking_changed.emit(True, tr("Thinking"))
                messages = self._build_messages()
                self._client.chat(
                    model=self._model,
                    messages=messages,
                    on_chunk=self._on_chunk,
                    on_done=self._on_done,
                    on_error=self._on_error,
                    tools=(
                        self._active_turn_tools
                        if self._active_turn_tools is not None
                        else self._mcp_tools_cache
                    ),
                    parent=self,
                    request_options=self._build_request_options(),
                    on_thinking_chunk=self._on_thinking_chunk,
                )
            except Exception as e:
                self._context.drain()
                self._context.drain_applied()
                self.error_occurred.emit(
                    tr("Error calling MCP tools: {error}", error=e)
                )
                self._emit_final_result(full_text)
            return

        if not full_text.strip() and self._loop_count > 0:
            full_text = tr(
                "Completed tool steps, but the model returned an empty final summary. Ask me to continue or summarize the results."
            )
            self._conversation.add_message("assistant", full_text)
            self._save_history_to_file()
        self._emit_final_result(full_text)

    def _on_error(self, message: str) -> None:
        # Commands are applied only after a completed agent turn.  Discard
        # anything queued before this provider/tool error so it cannot be
        # executed by an unrelated future request.
        self._context.drain()
        self._context.drain_applied()
        safe_msg = redact_sensitive_text(message) if message else ""
        if safe_msg:
            self._conversation.add_message("error", safe_msg)
            self._save_history_to_file()
        self.thinking_changed.emit(False, tr("Thinking"))
        self.error_occurred.emit(safe_msg)


