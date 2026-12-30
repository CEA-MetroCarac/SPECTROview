"""Shared multi-provider LLM client and prompt management infrastructure.

Modules
-------
m_llm_client        – LLMClient, Ollama/OpenAI/Anthropic workers, protocol translators
m_prompt_manager    – Loads, caches, and assembles Markdown prompt fragments and YAML config

Keep this package init lightweight: do NOT eagerly import ``m_llm_client`` so
that pure-Python callers importing ``m_prompt_manager`` pay zero Qt/TLS/SDK cost.
"""
