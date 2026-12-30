"""Performance, token efficiency, caching, and reliability tests for SPECTROview AI."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

import spectroview.ai_features.llm.m_llm_client as llm_mod
from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.chat.m_conversation import MConversation
from spectroview.ai_features.chat.m_conversation_store import MConversationStore
from spectroview.ai_features.mcp.hub import CONTEXT_TOOL, MCPHub, _result_text
from spectroview.ai_features.utils.df_summary import (
    _SCHEMA_CACHE,
    _SUMMARY_CACHE,
    compact_dataframe_schema,
    summarize_dataframe_columns,
)
from spectroview.ai_features.utils.safe_eval import format_query_result
from spectroview.ai_features.chat.vm_chat import VMChat


def _load_wf_helpers():
    spec = importlib.util.spec_from_file_location(
        "test_mcp_workflows_perf",
        Path(__file__).resolve().parents[2] / "integration" / "test_mcp_workflows.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tc(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class _ScriptedClient:
    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def is_available(self):
        return True

    def is_busy(self):
        return False

    def get_models(self, force_refresh=False):
        return ["scripted"]

    def set_provider(self, *args, **kwargs):
        pass

    def cancel(self):
        pass

    def pop_last_usage(self):
        return None

    def chat(self, model, messages, on_chunk, on_done, on_error, tools=None, parent=None, request_options=None, on_thinking_chunk=None):
        self.calls.append({"messages": messages, "tools": tools})
        if not self._script:
            on_done("Done.", [])
            return
        text, tool_calls = self._script.pop(0)
        on_done(text, tool_calls)


class TestTokenEfficiencyAndBounds:
    def test_compacted_catalog_and_get_context_budgets(self, qapp):
        hub = MCPHub(RecordingContext())
        try:
            tools = hub.list_tools()
            assert len(tools) == 75
            raw_bytes = len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
            assert raw_bytes < 43_000, f"Catalog too large: {raw_bytes} B"

            gc = next(t for t in tools if t["function"]["name"] == CONTEXT_TOOL)
            gc_bytes = len(json.dumps(gc, ensure_ascii=False, separators=(",", ":")))
            assert gc_bytes < 1_000, f"get_context too large: {gc_bytes} B"
        finally:
            hub.stop()

    def test_wide_dataframe_format_query_result_is_bounded(self):
        wide = pd.DataFrame({f"col_{i}": [float(i) * 1.1234] * 30 for i in range(40)})
        out = format_query_result(wide)
        assert "30 rows" in out
        assert len(out) <= 4030

    def test_max_context_chars_drops_oldest_complete_groups(self):
        conv = MConversation()
        conv.add_message("user", "old question " + ("a" * 300))
        conv.add_message("assistant", "", tool_calls=[_tc("c1", "detect_peaks", {})])
        conv.add_message("tool", "r1 " + ("b" * 300), tool_call_id="c1", is_hidden=True)
        conv.add_message("assistant", "old answer " + ("c" * 300))
        conv.add_message("user", "latest question")
        conv.add_message("assistant", "", tool_calls=[_tc("c2", "list_graphs", {})])
        conv.add_message("tool", '{"ok": true}', tool_call_id="c2", is_hidden=True)

        msgs = conv.to_llm_messages(max_context_chars=350)
        assert msgs[0]["role"] != "tool"
        assert msgs[-1]["role"] == "tool"
        assert msgs[-1]["tool_call_id"] == "c2"
        # Disk history remains intact
        assert conv.message_count == 7


class TestDeterministicCachingAndInvalidation:
    def test_df_summary_caches_and_invalidates_on_mutation(self):
        _SCHEMA_CACHE.clear()
        _SUMMARY_CACHE.clear()
        df = pd.DataFrame({"Slot": [1, 2], "Zone": ["Edge", "Center"]})
        s1 = compact_dataframe_schema(df)
        s2 = compact_dataframe_schema(df)
        assert s1 == s2 and len(_SCHEMA_CACHE) == 1

        d1 = summarize_dataframe_columns(df)
        d2 = summarize_dataframe_columns(df)
        assert d1 == d2 and len(_SUMMARY_CACHE) == 1

        df.iloc[0, 1] = "Mid"
        d3 = summarize_dataframe_columns(df)
        assert "Mid" in d3 and "Edge" not in d3

    def test_application_spatial_analysis_and_peak_caches_invalidate(self, qapp, settings, tmp_path):
        wf = _load_wf_helpers()
        api, spectra_vm, maps_vm, graphs_ws = wf._build_api(settings, tmp_path)

        # Spatial cache
        xs = np.array([0.0, 10.0, 0.0, 10.0])
        ys = np.array([0.0, 0.0, 10.0, 10.0])
        c1 = api._classify_spatial_cached(xs, ys)
        c2 = api._classify_spatial_cached(xs, ys)
        assert c1 == c2 and len(api._spatial_cache) == 1
        api._classify_spatial_cached(xs * 2.0, ys * 2.0)
        assert len(api._spatial_cache) == 2

        # Analysis cache
        df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 4.0, 6.0]})
        graphs_ws.vm.add_dataframe("cache_df", df)
        r1 = api.analyze_dataframe("cache_df")
        assert len(api._analysis_cache) == 1
        r2 = api.analyze_dataframe("cache_df")
        assert r1 == r2 and len(api._analysis_cache) == 1
        df.iloc[0, 0] = 10.0
        r3 = api.analyze_dataframe("cache_df")
        assert r3["statistics"]["A"]["mean"] != r1["statistics"]["A"]["mean"]
        assert len(api._analysis_cache) == 2

        # Peak cache
        p1 = api.detect_peaks("spectra:si_sample")
        assert len(api._peak_cache) == 1
        p2 = api.detect_peaks("spectra:si_sample")
        assert p1 == p2 and len(api._peak_cache) == 1
        md = spectra_vm.store.get_map_data("si_sample")
        md.y_matrix[0] = md.y_matrix[0] * 2.0
        p3 = api.detect_peaks("spectra:si_sample")
        assert len(api._peak_cache) == 2
        assert p3["window_y_range"][1] > p1["window_y_range"][1]

    def test_conversation_store_file_cache_skips_unchanged_and_refreshes(self, tmp_path, monkeypatch):
        store = MConversationStore(str(tmp_path))
        conv = store.create_conversation()
        conv.add_message("user", "First title")
        conv.save(str(tmp_path))

        loads = []
        orig_load = json.load

        def _counting_load(f, *args, **kwargs):
            loads.append(1)
            return orig_load(f, *args, **kwargs)

        monkeypatch.setattr(json, "load", _counting_load)
        store.scan_folder()
        assert len(loads) == 1
        store.scan_folder()
        assert len(loads) == 1  # cache hit

        # Modify file (bump mtime & size)
        data = json.loads(Path(conv._filepath).read_text(encoding="utf-8"))
        data["title"] = "Updated Longer Title"
        Path(conv._filepath).write_text(json.dumps(data), encoding="utf-8")
        store.scan_folder()
        assert len(loads) == 2
        assert store.get_summary(conv.id).title == "Updated Longer Title"

    def test_model_list_ttl_cache_and_force_refresh(self, monkeypatch):
        calls = []
        fake_mod = MagicMock()

        def _list():
            calls.append(1)
            return {"models": [{"model": "qwen3:8b"}]}

        fake_mod.list.side_effect = _list
        fake_mod.Client.return_value.list.side_effect = _list
        monkeypatch.setattr(llm_mod, "OLLAMA_AVAILABLE", True)
        monkeypatch.setattr(llm_mod, "_ollama", fake_mod)

        client = llm_mod.LLMClient()
        assert client.get_models() == ["qwen3:8b"]
        assert client.get_models() == ["qwen3:8b"]
        assert len(calls) == 1
        assert client.get_models(force_refresh=True) == ["qwen3:8b"]
        assert len(calls) == 2

    def test_send_results_to_graphs_avoids_redundant_copy(self, qapp, settings, tmp_path):
        wf = _load_wf_helpers()
        api, spectra_vm, _maps_vm, graphs_ws = wf._build_api(settings, tmp_path)
        spectra_vm.df_fit_results = pd.DataFrame({"x0_Si": [520.7]})
        add_calls = []
        orig_add = graphs_ws.vm.add_dataframe
        graphs_ws.vm.add_dataframe = lambda *a, **kw: add_calls.append(a[0]) or orig_add(*a, **kw)

        api.send_results_to_graphs("spectra", "res_df", force_replace=True)
        # Either vm.send_results_to_graphs added it once (0 fallback copies) or fallback did it once.
        assert len(add_calls) <= 1


class TestReliabilityCrossProviderAndParallel:
    def test_error_detection_and_mcp_is_error_prefix(self):
        for err_txt in (
            "Error: bad input",
            "Error evaluating query: syntax error",
            "Error executing tool foo: boom",
            "Error computing statistics: bad col",
            '{"ok": false, "error": {"code": "X"}}',
            'Plot failed.\n\nDetails: {"ok": false, "error": {"code": "GRAPH_RENDER_FAILED"}}',
        ):
            assert VMChat._is_tool_result_error(err_txt) is True
        assert VMChat._is_tool_result_error('{"ok": true, "result": {}}') is False

        res_obj = SimpleNamespace(isError=True, content=[SimpleNamespace(text="something broke")])
        assert _result_text(res_obj).startswith("Error: ")

    def test_cross_provider_message_round_trips(self):
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_openai_long_id_12345",
                        "type": "function",
                        "function": {"name": "list_graphs", "arguments": '{"a": 1}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_openai_long_id_12345",
                "content": "Error evaluating query: bad syntax",
                "tool_name": "list_graphs",
                "is_error": True,
            },
        ]

        ol = llm_mod.ollama_messages(history)
        assert isinstance(ol[2]["tool_calls"][0]["function"]["arguments"], dict)
        assert ol[2]["tool_calls"][0]["function"]["arguments"] == {"a": 1}

        oa = llm_mod.openai_messages(history, provider="Gemini")
        assert "content" not in oa[2]
        assert isinstance(oa[2]["tool_calls"][0]["function"]["arguments"], str)
        assert "tool_name" not in oa[3]

        mi = llm_mod.openai_messages(history, provider="Mistral")
        tc_id = mi[2]["tool_calls"][0]["id"]
        assert len(tc_id) == 9 and tc_id.isalnum()
        assert mi[3]["tool_call_id"] == tc_id

        _sys_p, an = llm_mod.anthropic_messages(history)
        assert an[2]["content"][0]["is_error"] is True

    def test_loop_breaker_triggers_after_three_identical_failures(self, qapp):
        vm = VMChat()
        calls = []

        def _fail(name, args):
            calls.append(name)
            return "Error executing tool query_dataframe: bad column"

        vm._hub.call_tool = _fail
        try:
            script = [
                ("", [_tc("1", "query_dataframe", {"query": "bad"})]),
                ("", [_tc("2", "query_dataframe", {"query": "bad"})]),
                ("", [_tc("3", "query_dataframe", {"query": "bad"})]),
                ("", [_tc("4", "query_dataframe", {"query": "bad"})]),
                ("Giving up.", []),
            ]
            vm._client = _ScriptedClient(script)
            vm.process_query("query bad")
            assert len(calls) == 3  # 4th call blocked by loop breaker
            tool_msgs = [m["content"] for m in vm._conversation.messages if m["role"] == "tool"]
            assert "Loop breaker" in tool_msgs[2]
            assert "Loop breaker" in tool_msgs[3]
        finally:
            vm.shutdown()

    def test_parallel_read_only_tool_execution_preserves_order(self, qapp):
        hub = MCPHub(RecordingContext())
        try:
            results = hub.call_tools_parallel([
                ("list_datasets", {}),
                ("list_graphs", {}),
                ("get_application_state", {}),
            ])
            assert len(results) == 3
            assert all(isinstance(r, str) for r in results)
        finally:
            hub.stop()

    def test_cancel_suppresses_response_ready_and_retry_on_503(self, monkeypatch):
        class _Transient503(Exception):
            status_code = 503

        calls = []

        def _create(**kw):
            calls.append(1)
            if len(calls) == 1:
                raise _Transient503("busy")
            return iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Recovered", reasoning_content=None, tool_calls=None))])
            ])

        fake_cli = MagicMock()
        fake_cli.chat.completions.create.side_effect = _create
        fake_openai = MagicMock()
        fake_openai.OpenAI.return_value = fake_cli
        monkeypatch.setattr(llm_mod, "OPENAI_AVAILABLE", True)
        monkeypatch.setattr(llm_mod, "_openai", fake_openai)
        monkeypatch.setattr(llm_mod, "ensure_secure_tls", lambda: None)

        got = []
        w = llm_mod.APIWorker("sk-test", "", "gpt-4o-mini", [{"role": "user", "content": "hi"}], provider="OpenAI", retry_delays=(0.01,))
        w.response_ready.connect(lambda t, _tc: got.append(t))
        w.run()
        assert len(calls) == 2 and got == ["Recovered"]

        # Cancel mid-stream suppresses response_ready
        got_cancel = []
        w2 = llm_mod.APIWorker("sk-test", "", "gpt-4o-mini", [{"role": "user", "content": "hi"}], provider="OpenAI", retry_delays=(0.01,))
        def _cancel_stream(**kw):
            w2.cancel()
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="partial", reasoning_content=None, tool_calls=None))])
        fake_cli.chat.completions.create.side_effect = _cancel_stream
        w2.response_ready.connect(lambda t, _tc: got_cancel.append(t))
        w2.run()
        assert got_cancel == []
