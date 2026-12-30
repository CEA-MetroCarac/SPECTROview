"""AI Chat subpackage (strict MVVM: View / ViewModel / Model).

Modules
-------
m_conversation          – Conversation data model, compaction, and JSON persistence
m_conversation_store    – Disk index and lifecycle management for saved conversations
vm_chat                 – ViewModel: prompt assembly, agent loop, tool dispatch
v_chat_panel            – View: standalone top-level AI Chat window
v_chat_widgets          – Reusable chat widgets, citations, and formatting helpers
v_history_dialog        – View: conversation history browser dialog

Heavy dependencies (LLM SDKs, MCP, Qt widgets) are intentionally NOT imported
eagerly at package import time.
"""
