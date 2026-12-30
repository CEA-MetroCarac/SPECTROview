# SPECTROview AI Agent — Developer Guide

How the **SPECTROview AI Agent** (`spectroview/ai_features/`) is put together, and
where to change what. User-facing documentation lives in
`docs/user_manual/ai_chat.md`, `mcp_tools.md`, and `ai_skills.md`; the architectural overview with
provider setup instructions is in `docs/developer/ai_agent.md`.

---

## Directory Structure

```text
spectroview/ai_features/
│
├── __init__.py                    # Package docstring (no eager heavy/Qt imports)
├── README.md                      # This developer guide
│
├── agent/                         # Qt-free agent contract
│   ├── commands.py                #   CreatePlot / UpdatePlot / DeletePlots
│   └── ports.py                   #   AppContext protocol + RecordingContext fake
│
├── chat/                          # AI Chat feature (strict MVVM)
│   ├── vm_chat.py                 #   ViewModel — prompt assembly + the agent loop
│   ├── v_chat_panel.py            #   View — standalone Qt chat window + _StatusWorker
│   ├── v_chat_widgets.py          #   View — message card, composer, steps timeline, Markdown view
│   ├── v_history_dialog.py        #   View — conversation history dialog
│   ├── m_conversation.py          #   Conversation data model & JSON persistence
│   └── m_conversation_store.py    #   Conversation disk index & lifecycle
│
├── llm/                           # Shared LLM & prompt infrastructure
│   ├── m_llm_client.py            #   LLM backends (Ollama / OpenAI-compatible / Anthropic)
│   └── m_prompt_manager.py        #   Loads, caches, assembles the .md fragments
│
├── skills/                        # Dual-source AI Skills subsystem
│   ├── m_skill_registry.py        #   Skill discovery, routing & data querying
│   └── m_skill_manager.py         #   Safe CRUD, validation, ZIP/folder import & migration
│
├── mcp/
│   ├── server.py                  #   SPECTROview's MCP server (core + desktop factory)
│   ├── desktop_tools.py           #   Full desktop tools, resources & workflow prompts
│   ├── hub.py                     #   MCP client — one loop thread, N servers
│   ├── config.py                  #   servers.yaml -> ServerSpec
│   └── runtime.py                 #   Opt-in loopback Streamable HTTP server
│
├── stt/                           # Local offline Speech-to-Text (TinyASR) subsystem
│   ├── m_stt_models.py            #   Model registry & integrity validation
│   ├── m_stt_downloader.py        #   Streaming HTTPS downloader
│   ├── m_audio_preprocess.py      #   Resampling, chunking & Kaldi fbank
│   ├── m_tinyasr_engine.py        #   Lazy onnxruntime TinyASR decoder
│   ├── m_vad_segmenter.py         #   Adaptive energy VAD segmenter
│   ├── m_audio_recorder.py        #   QtMultimedia microphone capture
│   ├── v_audio_waveform.py        #   Live waveform bar visualizer
│   └── vm_stt.py                  #   STT ViewModel orchestrator
│
├── utils/
│   ├── cache.py                   #   BoundedLRUCache + DataFrame/MapData fingerprints
│   ├── safe_eval.py               #   Sandboxed pandas expression evaluation
│   ├── security.py                #   Path/UNC validation, prompt & HTML sanitizers
│   ├── df_summary.py              #   Token-efficient column summaries
│   └── plot_utils.py              #   Plot config normalisation + multi-style expansion
│
├── prompts/                       # Static instructions
├── rules/                         # Behavioural constraints
├── knowledge/                     # Static domain facts
├── examples/                      # Few-shot examples
└── config/                        # YAML config (model.yaml, settings.yaml, servers.yaml)
```

---

## Layers

```
VChatPanel (View)  ── signals ──  VMChat (ViewModel)
                                    ├── LLMClient   → Ollama / OpenAI-compat / Anthropic
                                    ├── PromptManager
                                    ├── MCPHub      → N MCP servers (config/servers.yaml)
                                    └── VMChatContext ── implements ──> AppContext
                                                                          ▲
                                            mcp/server.py tools ──────────┘
```

The MCP server never imports the ViewModel. It only sees an `AppContext`
(`agent/ports.py`): read the DataFrames/graphs, submit a command. That is what
lets the tools be tested against `RecordingContext`, and what would let the same
server run out-of-process later.

## The agent loop

One user message can take several LLM round trips:

```
process_query(text)
  └─ _build_messages()            system prompt + capped conversation history
  └─ LLMClient.chat(tools=…)      streams into _on_chunk, ends in _on_done
       └─ _on_done(text, tool_calls)
            ├─ no tool calls  → _emit_final_result() → ChatResult → View
            └─ tool calls     → _run_tool_call() each, via MCPHub
                               → append results as role="tool" messages
                               → chat() again (up to VMChat.MAX_AGENT_TURNS)
```

Graph tools do **not** draw anything. They validate inputs through the shared,
Qt-free `spectroview.model.graphs.graph_control` contract and submit a typed command
(`agent/commands.py`) to the context. `_emit_final_result()` drains the queue
and emits a `ChatResult`; the View re-emits each config as `plot_requested`, and
`main.py` routes it through the Graph workspace's atomic update/render path.

Normal completion and the turn cap preserve already-queued commands. Explicit
cancel and provider/tool failure clear the queue so an operation from an
aborted request cannot execute during a later request. A new request also
starts by discarding any stale commands as a defensive boundary.

`GraphPatch` is dynamically generated from every mutable `MGraph` field and
forbids unknown keys. Its nested filters, per-series styles, spines, axis
breaks, and annotations are strongly typed. Common plot options remain named
top-level MCP arguments for weak models; `other_properties: GraphPatch` is the
complete customization surface. One update call can therefore change any
combination of graph properties, and `graph_id="all"` is prevalidated for all
targets before one command is queued.

Conversation history is OpenAI-shaped everywhere. A `role="tool"` message is
only valid directly after the assistant message carrying its `tool_calls`, so
`MConversation.to_llm_messages()` widens the context window rather than slicing
between them, and the Anthropic backend translates the pair into
`tool_use`/`tool_result` blocks (`m_llm_client.anthropic_messages`).

## Token Efficiency & Telemetry

- **Compact MCP schemas (`mcp/hub.py`)**: `_compact_schema()` collapses duplicated `$defs/GraphPatch` refs (raw server schemas stay exhaustive), drops redundant `title`/`default: null`/duplicate `plots`, prunes unused `$defs`, and minifies JSON outputs with `separators=(",", ": ")`.
- **Turn-stable tool selection (`vm_chat.py`)**: `select_tools_for_turn()` scopes pure DataFrame/Graph turns to 29 tools and upgrades to all 74 mid-turn on `load_files`/`select_map`/`set_active_workspace`.
- **Progressive dual-source domain skills (`m_skill_registry.py`, `m_skill_manager.py`)**: `SkillRegistry` merges built-in skills (`skills/`) with user-defined skills (`<working_folder>/skills/`), injects up to 2 compact MCP-mode playbooks into `# Live SPECTROview Context` plus a 1-line user-skills index (skipping trivial and small-model turns), wraps user guidance in `<user_skill>` delimiters, and serves references / peak-matched CSV/JSON queries on demand via `get_skill`, `query_skill_resource`, and `spectroview://skills`.
- **Static-prefix prompt caching**: `_build_system_prompt_parts()` separates the static Markdown prefix (`98.5%`) from `# Live SPECTROview Context`, and `AnthropicWorker` sets ephemeral `cache_control` breakpoints.
- **Usage telemetry & read cache**: All three workers emit normalized `usage_received` dicts accumulated in `VMChat.last_turn_metrics` and rendered in `_AgentStepsSection`. `_turn_readonly_cache` deduplicates repeated read-only calls inside one user turn, and `safe_eval` / `apply_x_correction(apply_all=True)` / `transform_dataframe(new_columns={...})` prevent avoidable retry loops.

---

## MCP servers

`MCPHub` owns one asyncio loop in a background thread and keeps a session open
per server in `config/servers.yaml` (which connects the built-in `spectroview`
server via `create_desktop_mcp_server`, exposing all 74 tools, 11 resources via
`get_context`, and 3 workflow prompts). When invoked from the Qt main thread,
`MCPHub._submit()` pumps `QCoreApplication.processEvents()` so in-process MCP
tools running on FastMCP's worker thread never deadlock
`QtMainThreadDispatcher`. When `VMChat` has `application_api` attached,
`VMChatContext` delegates reads and commands live to
`SpectroviewApplicationAPI` (with `MAX_APP_AGENT_TURNS = 200`, configurable
from `50` to `1000` via `MSettings.get_ai_max_agent_turns()`); standalone unit
tests keep `MAX_AGENT_TURNS = 5` and queued `RecordingContext`.

Connecting another server is a YAML block — `in-process`, `stdio`, or `http`:

```yaml
- id: filesystem
  transport: stdio
  command: [npx, -y, "@modelcontextprotocol/server-filesystem", "~/data"]
  enabled: true
  tools: [read_file, list_directory]     # optional allowlist
```

Tool names stay unqualified while unique; a name offered by two servers becomes
`<id>__<tool>` for both. Keep the total tool count small — it is prompt tokens on
every turn, and small local models degrade quickly past a dozen or so, which is
what the per-server `tools:` allowlist is for.

> An external server's tool descriptions reach the model verbatim and are
> written by someone else. Only enable servers you trust.

## Context: pushed vs pulled

The system prompt always carries the cheap half — DataFrame names, shapes,
every column name with its dtype, and compact open-graph summaries — because a
model that has not seen a column or graph ID will invent one. The bulky half
(sample values, row previews, complete `MGraph.save()` configurations) lives
behind MCP **resources** and is fetched only when needed.

Since no LLM API has a native notion of a resource, the hub exposes reading one
as a synthetic `get_context(uri)` tool whose `uri` enum lists exactly the
resources currently available. Any server's resources appear there automatically.

---

## How the system prompt is assembled

`VMChat._build_system_prompt()` runs on every request:

```
1.  Dynamic context (computed fresh each turn)
    ├── DataFrame schemas (names, shapes, columns, dtypes)
    ├── Active DataFrame name
    └── Open graphs (ID, style, x, y, z, filters, df)

2.  Static fragments via PromptManager.build_prompt(...)
    ├── Full tier:  prompts/{system,chat,plotting} + rules/{general,plotting,
    │               spectroview} + knowledge/features + examples/plotting_examples
    └── Small tier: prompts/system_small + rules/general + examples/examples_small

3.  Substitute {dataframes_section}, {active_df_info}, {graphs_info}
    → final system prompt
```

`str.replace()` is used rather than `str.format()` because the Markdown contains
literal `{` `}` braces in JSON examples.

**Which fragments load is decided in code**, in `_build_system_prompt()` — there
is no intent router. Add a fragment by creating the `.md` file and naming it in
the relevant `build_prompt(...)` call.

### Small-model tier

Local models below `small_model_param_threshold_b` (from `config/model.yaml`,
detected via `ollama show` or model-name patterns) automatically get a much shorter prompt, a smaller `num_ctx`, and a
capped conversation window (overridable programmatically via `VMChat.set_small_model_mode()`). See `docs/developer/ai_agent.md` for the rationale.

### Auto-reload during development

`auto_reload: true` in `config/settings.yaml` (the default) re-reads any `.md`
file whose mtime changed, so prompt edits take effect on the next message with no
application restart.

---

## How to add a tool

1. Add a decorated function in `mcp/server.py`:

```python
@mcp.tool()
def describe_peaks(model_name: str, df_name: str = "") -> str:
    """One-line summary the model reads. Args: documented here."""
    df = context.get_dataframe(df_name)
    ...
    return "…"
```

The docstring and type annotations *are* the schema the LLM sees — MCP derives
the JSON Schema from them. Prefer named, typed parameters over a catch-all dict:
a weak model reliably fills in a documented parameter and reliably fumbles an
undocumented convention.

2. Read the application only through `context` (the `AppContext`) — never import
   the ViewModel.
3. To change something, `context.submit(SomeCommand(...))` rather than touching
   the UI. A new command type means a dataclass in `agent/commands.py`, a branch
   in `VMChat._commands_to_configs`, and a handler in `main.py`.
4. Return an actionable string on failure ("… was NOT created; please retry"),
   so the loop can self-correct while it still has turns left.
5. Cover the schema in `tests/unit/ai_features/test_ai_agent_schema.py` and the
   behaviour in `test_ai_agent_filter_validation.py` (both drive the tools
   through `RecordingContext` — no Qt, no LLM).
6. Mention it in `prompts/system.md`'s tool list.

## How to add a resource

Add an `@mcp.resource("spectroview://…")` function in `mcp/server.py`. It shows
up in `get_context`'s enum automatically — no client change. Use a resource,
rather than more prompt text, for anything bulky that most turns do not need.

## How to add a rule, knowledge file, or example

Create the `.md` file in the matching directory and add its stem to the
corresponding list in `VMChat._build_system_prompt()`. Files not named there are
never loaded. Keep `rules/` to constraints and `knowledge/` to facts.

---

## Configuration reference

### `config/model.yaml`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `default_provider` | str | `Ollama` | Backend when none configured at runtime |
| `default_model` | str | `qwen2.5-coder:7b` | Model for the default provider |
| `max_tokens` / `max_tokens_small` | int | `81920` / `4096` | Generation cap per tier |
| `max_context_messages` / `_small` | int\|null | `null` / `6` | History messages sent per tier |
| `request_timeout_seconds` | int\|null | `120` | Per-call timeout |
| `ollama_num_ctx_full` / `_small` | int | `65536` / `49152` | Ollama context window per tier |
| `ollama_think` | bool\|str | `false` | Hybrid-reasoning mode for e.g. qwen3 |
| `small_model_param_threshold_b` | float | `10.0` | Below this many B params ⇒ small tier |
| `column_detail_threshold` | int | `30` | Above this many columns, group them by prefix |

Runtime settings (API keys, selected provider/model) live in QSettings and always
win; this file only supplies defaults.

### `config/settings.yaml`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enable_cache` | bool | `true` | Cache `.md` contents in memory |
| `auto_reload` | bool | `true` | Re-read modified `.md` files automatically |
| `debug_prompt` | bool | `false` | Log the assembled system prompt |

---

## Tests

```bash
python -m pytest tests/unit/ai_features -q
```

- `test_ai_agent_agent_loop.py` — the loop, driven by a scripted `FakeLLMClient`
  (round-trip counts, tool feedback, the turn cap, failure paths). Start here
  when changing `_on_done`.
- `test_ai_agent_conversation.py` — history → LLM message conversion, including
  the rule that a `role="tool"` message may never be split from its `tool_calls`.
- `test_ai_agent_mcp_hub.py` — server connection, tool-name qualification,
  allowlists, resources, and `servers.yaml` parsing.
- `test_ai_agent_anthropic_translation.py` — the OpenAI → Anthropic tool and
  message mapping.
- `test_ai_agent_schema.py` — the JSON Schema each tool exposes, and that the
  three plot-style lists have not drifted apart.
- `test_ai_agent_filter_validation.py` — filter dry-runs and property merging.
- `test_ai_agent_prompt_assembly.py` — both prompt tiers.
- `test_ai_agent_small_model_detection.py`, `_request_options.py`,
  `_reasoning_toggle.py`, `_safe_eval.py`, `_tls_errors.py`.

Nothing here needs a network, an API key, or a running Ollama.
