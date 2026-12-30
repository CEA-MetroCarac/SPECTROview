"""Unit tests for provider max_tokens capping, streaming safety, and workspace UX."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import spectroview.ai_features.llm.m_llm_client as llm_mod
from spectroview.ai_features.chat.v_chat_panel import VChatPanel
from spectroview.ai_features.chat.vm_chat import VMChat


class TestProviderMaxTokensCapping:
    @pytest.mark.parametrize(
        ("provider", "model", "requested", "expected"),
        [
            ("DeepSeek", "deepseek-chat", 81920, 8192),
            ("DeepSeek", "deepseek-flash", 81920, 8192),
            ("DeepSeek", "deepseek-reasoner", 81920, 32768),
            ("OpenAI", "gpt-4o-mini", 81920, 16384),
            ("Anthropic", "claude-3-5-sonnet-20241022", 81920, 8192),
            ("Anthropic", "claude-sonnet-4-20250514", 81920, 16384),
            ("Mistral", "mistral-large-latest", 81920, 16384),
            ("Gemini", "gemini-2.5-flash", 81920, 65536),
            ("Custom", "local-vllm", 81920, 81920),
            ("DeepSeek", "deepseek-chat", 4096, 4096),
            ("Anthropic", "claude-3-5-sonnet-20241022", 4096, 4096),
            ("DeepSeek", "deepseek-chat", None, None),
        ],
    )
    def test_effective_max_tokens_clamps_per_provider(self, provider, model, requested, expected):
        assert llm_mod._effective_max_tokens(provider, model, requested) == expected

    def test_llm_client_clamps_max_tokens_for_deepseek(self):
        with patch.object(llm_mod, "APIWorker") as FakeWorker:
            FakeWorker.return_value = MagicMock()
            client = llm_mod.LLMClient()
            client.set_provider("DeepSeek", api_key="fake-key")
            client.chat(
                model="deepseek-chat",
                messages=[],
                on_chunk=lambda *_: None,
                on_done=lambda *_: None,
                on_error=lambda *_: None,
                request_options={"max_tokens": 81920, "timeout": 120.0},
            )
            _, kwargs = FakeWorker.call_args
            assert kwargs["max_tokens"] == 8192


class TestAPIWorkerStreamingHardening:
    def test_handles_empty_choices_and_incremental_tool_call_deltas(self, monkeypatch):
        chunks = [
            # Heartbeat / empty choices chunk
            SimpleNamespace(choices=[]),
            # Choice with None delta
            SimpleNamespace(choices=[SimpleNamespace(delta=None)]),
            # First tool call fragment: id + name + partial args
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call_1",
                                    function=SimpleNamespace(name="detect_", arguments='{"dataset_id":'),
                                )
                            ],
                        )
                    )
                ]
            ),
            # Second tool call fragment: name continuation + remaining args
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id=None,
                                    function=SimpleNamespace(name="peaks", arguments=' "map:w1"}'),
                                )
                            ],
                        )
                    )
                ]
            ),
            # Trailing text fragment
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Checking peaks.", tool_calls=None))]
            ),
            # Trailing usage chunk with empty choices
            SimpleNamespace(choices=[]),
        ]

        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = iter(chunks)
        fake_openai = MagicMock()
        fake_openai.OpenAI.return_value = fake_client

        monkeypatch.setattr(llm_mod, "OPENAI_AVAILABLE", True)
        monkeypatch.setattr(llm_mod, "_openai", fake_openai)
        monkeypatch.setattr(llm_mod, "ensure_secure_tls", lambda: None)

        captured = {}
        worker = llm_mod.APIWorker(
            api_key="fake-key",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
            messages=[{"role": "user", "content": "hi"}],
        )
        worker.response_ready.connect(lambda text, calls: captured.update(text=text, calls=calls))
        worker.error_occurred.connect(lambda err: captured.update(error=err))
        worker.run()

        assert "error" not in captured
        assert captured["text"] == "Checking peaks."
        assert captured["calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "detect_peaks", "arguments": '{"dataset_id": "map:w1"}'},
            }
        ]


class _FakeAPI:
    def __init__(self, counts, datasets, active_map=None, info_by_id=None):
        self._counts = counts
        self._datasets = datasets
        self._active_map = active_map
        self._info_by_id = info_by_id or {}

    def get_application_state(self):
        return {
            "active_workspace": "maps",
            "selection": {"map_name": self._active_map["map_name"]} if self._active_map else {},
            "counts": self._counts,
        }

    def list_datasets(self):
        return list(self._datasets)

    def get_active_map(self):
        if self._active_map is None:
            raise RuntimeError("No active map")
        return self._active_map

    def get_dataset_info(self, dataset_id):
        return self._info_by_id.get(dataset_id, {})

    def list_dataframes(self):
        return []

    def active_dataframe_name(self):
        return ""

    def list_graphs(self):
        return {}


class TestWorkspaceContextAndIndicator:
    def test_format_workspaces_section_includes_rich_map_metadata(self, qapp):
        api = _FakeAPI(
            counts={"spectra_datasets": 0, "map_datasets": 1, "dataframes": 0},
            datasets=[
                {"dataset_id": "map:wafer4_process1", "workspace": "maps", "spectrum_count": 49, "point_count": 2048}
            ],
            active_map={"map_name": "wafer4_process1", "map_type": "Wafer_200mm"},
            info_by_id={
                "map:wafer4_process1": {
                    "x_range": [-96.7, 1079.4],
                    "spatial": {"x_range": [-89.0, 89.0], "y_range": [-89.0, 89.0]},
                    "fit_configured": True,
                    "fit_result_count": 49,
                }
            },
        )
        text = VMChat._format_workspaces_section(api)
        assert "Active map: wafer4_process1, map_type=Wafer_200mm" in text
        assert "X=[-96.7, 1079.4]" in text
        assert "coords X=[-89.0, 89.0] Y=[-89.0, 89.0]" in text
        assert "fit_configured=True" in text
        assert "fit_results=49" in text

    def test_system_prompt_explains_maps_usable_without_dataframes(self, qapp):
        api = _FakeAPI(
            counts={"spectra_datasets": 0, "map_datasets": 4, "dataframes": 0},
            datasets=[
                {"dataset_id": "map:wafer4_process1", "workspace": "maps", "spectrum_count": 49, "point_count": 2048}
            ],
            active_map={"map_name": "wafer4_process1", "map_type": "Wafer_200mm"},
        )
        vm = VMChat(application_api=api)
        try:
            vm.set_small_model_mode(False)
            prompt = vm._build_system_prompt()
            assert "run_batch_fit_workflow" in prompt
            assert "sent to Graphs in-memory" in prompt
            assert "NEVER**" in prompt
            assert "refuse a request" in prompt
        finally:
            vm.shutdown()

    def test_chat_panel_indicator_clears_when_maps_loaded_without_dataframes(self, qapp):
        api_with_maps = _FakeAPI(
            counts={"spectra_datasets": 0, "map_datasets": 4, "dataframes": 0},
            datasets=[],
        )
        panel = VChatPanel(application_api=api_with_maps)
        try:
            panel.set_dataframes({}, "")
            assert panel.lbl_no_data.text() == ""

            api_empty = _FakeAPI(
                counts={"spectra_datasets": 0, "map_datasets": 0, "dataframes": 0},
                datasets=[],
            )
            panel.set_application_api(api_empty)
            assert "No datasets loaded" in panel.lbl_no_data.text()

            panel.set_application_api(None)
            panel.set_dataframes({}, "")
            assert "No DataFrames available" in panel.lbl_no_data.text()

            panel.set_dataframes({"df1": pd.DataFrame({"x": [1]})}, "df1")
            assert panel.lbl_no_data.text() == ""
        finally:
            panel.vm.shutdown()
            panel.close()


class TestSchemaCompactionAndErrorPersistence:
    def test_mcp_hub_strips_redundant_titles_and_preserves_contract(self):
        from spectroview.ai_features.agent.ports import RecordingContext
        from spectroview.ai_features.mcp.hub import MCPHub

        def _has_title(obj):
            if isinstance(obj, dict):
                if "title" in obj:
                    return True
                return any(_has_title(v) for v in obj.values())
            if isinstance(obj, list):
                return any(_has_title(i) for i in obj)
            return False

        hub = MCPHub(RecordingContext())
        try:
            tools = hub.list_tools()
            assert len(tools) == 75
            for tool in tools:
                params = tool["function"]["parameters"]
                assert params.get("type") == "object"
                assert isinstance(params.get("properties"), dict)
                assert not _has_title(params), f"Redundant title left in {tool['function']['name']}"
        finally:
            hub.stop()

    def test_vm_chat_on_error_persists_error_message_in_history(self, qapp):
        vm = VMChat()
        try:
            errors = []
            vm.error_occurred.connect(errors.append)
            vm._on_error("Simulated HTTP 400 context overflow")
            assert errors == ["Simulated HTTP 400 context overflow"]
            assert any(
                m["role"] == "error" and "context overflow" in m["content"]
                for m in vm._conversation.messages
            )
            # Error records must never be sent back to LLM API
            assert all(m["role"] != "error" for m in vm._conversation.to_llm_messages(None))
        finally:
            vm.shutdown()

    def test_chat_panel_on_error_preserves_non_empty_active_card(self, qapp):
        panel = VChatPanel()
        try:
            card = panel._add_ai_card("Partial analysis progress text.")
            panel._active_card = card
            panel._on_error("Provider timeout")
            # Existing progress card is kept alive (not deleted) and detached
            assert panel._active_card is None
            assert card._raw_text == "Partial analysis progress text."
        finally:
            panel.vm.shutdown()
            panel.close()
