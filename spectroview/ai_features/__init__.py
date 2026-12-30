"""
SPECTROview AI Features package
-------------------------------
Modular AI-powered capabilities for SPECTROview, including the AI Data Chat
assistant, multi-provider LLM infrastructure, MCP server/hub, dual-source
domain skills, and local offline speech-to-text (TinyASR).

Package layout
--------------
    agent/          – Qt-free agent contract (AgentCommand types, AppContext port)
    chat/           – AI Chat feature (strict MVVM: VChatPanel, VMChat, MConversation)
    llm/            – Shared LLM client backends (Ollama/OpenAI/Anthropic) & PromptManager
    skills/         – Built-in and user-defined skill discovery, routing & safe CRUD
    mcp/            – MCP server, desktop tools, multi-server hub & local HTTP runtime
    stt/            – Local offline Speech-to-Text (TinyASR) subsystem
    utils/          – Shared pure-Python/pandas helpers (safe_eval, security, cache, plots)
    prompts/        – Core identity and per-topic Markdown prompt fragments
    rules/          – Behavioural constraints
    knowledge/      – Static domain facts
    examples/       – Few-shot conversation examples
    config/         – YAML configuration (model.yaml, settings.yaml, servers.yaml)

Optional / deferred dependencies
--------------------------------
``main.py`` guards the import of AI Chat and defers heavy third-party packages
(``mcp``, ``ollama``, ``openai``, ``anthropic``, ``onnxruntime``) off the
startup import graph. Keep subpackage ``__init__.py`` files free of eager Qt
widget or heavy SDK imports.

Extending AI features
---------------------
Prompt wording lives in the Markdown files under this package and needs no
Python change. Adding a *capability* means adding a tool in ``mcp/server.py``
or ``mcp/desktop_tools.py``. See ``README.md`` in this directory.
"""
