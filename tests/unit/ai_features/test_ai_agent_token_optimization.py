"""Unit tests for AI Agent & MCP token optimization, prompt caching, and telemetry."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
from mcp import ClientSession
from mcp.client._memory import InMemoryTransport

import spectroview.ai_features.llm.m_llm_client as llm_mod
from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.chat.m_conversation import MConversation, _compact_tool_content
from spectroview.ai_features.mcp.hub import _compact_schema, _minify_json_text
from spectroview.ai_features.mcp.server import create_mcp_server
from spectroview.ai_features.utils.safe_eval import evaluate_pandas_expression
from spectroview.ai_features.chat.v_chat_widgets import format_token_usage
from spectroview.ai_features.chat.vm_chat import VMChat


def _load_wf_helpers():
    spec = importlib.util.spec_from_file_location(
        "test_mcp_workflows_tokopt",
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


class _UsageScriptedClient:
    def __init__(self, script):
        self._script = list(script)
        self.calls = []
        self._pending_usage = None

    def is_available(self):
        return True

    def is_busy(self):
        return False

    def get_models(self):
        return ["scripted"]

    def set_provider(self, *args, **kwargs):
        pass

    def cancel(self):
        pass

    def pop_last_usage(self):
        u, self._pending_usage = self._pending_usage, None
        return u

    def chat(
        self, model, messages, on_chunk, on_done, on_error,
        tools=None, parent=None, request_options=None, on_thinking_chunk=None,
    ):
        self.calls.append({"messages": messages, "tools": tools})
        if not self._script:
            on_done("Done.", [])
            return
        text, tool_calls, usage = self._script.pop(0)
        self._pending_usage = usage
        if text:
            on_chunk(text)
        on_done(text, tool_calls)


# ---------------------------------------------------------------------------
# 1. Schema compaction & JSON minification
# ---------------------------------------------------------------------------

class TestSchemaCompactionAndMinification:
    def test_hub_catalog_compacted_under_60kb_and_raw_server_preserves_graph_patch(self, qapp):
        vm = VMChat()
        try:
            tools = vm.list_mcp_tools()
            assert len(tools) == 75
            raw_bytes = len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
            assert raw_bytes < 60_000, f"Expected compacted catalog < 60 KB, got {raw_bytes} B"

            by_name = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
            # Hub collapses GraphPatch $ref and drops duplicate `plots` on plot_graph
            assert "plots" not in by_name["plot_graph"]["properties"]
            assert "plots" in by_name["plot_graphs"]["properties"]
            assert "$defs" not in by_name["plot_graph"] or "GraphPatch" not in by_name["plot_graph"]["$defs"]
            assert by_name["plot_graph"]["properties"]["other_properties"]["type"] == "object"
        finally:
            vm.shutdown()

        # Raw MCP server schema retains full GraphPatch definition for discovery/tests.
        async def _raw_plot_schema():
            server = create_mcp_server(RecordingContext())
            async with InMemoryTransport(server) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    return {t.name: t.input_schema for t in (await s.list_tools()).tools}["plot_graph"]

        raw_schema = asyncio.run(_raw_plot_schema())
        assert "GraphPatch" in raw_schema.get("$defs", {})

    def test_compact_schema_keeps_plots_when_no_batch_tool(self):
        schema = {
            "type": "object",
            "properties": {
                "plots": {"type": "array"},
                "x": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "X"},
            },
            "$defs": {"Unused": {"type": "object"}},
        }
        out = _compact_schema(schema, tool_name="plot_graph", has_batch_plot_tool=False)
        assert "plots" in out["properties"]
        assert out["properties"]["x"] == {"type": "string"}
        assert "$defs" not in out

    def test_minify_json_text_preserves_colon_space_and_hybrid_envelope(self):
        pretty = json.dumps({"title_fontsize": 16, "nested": {"a": 1}}, indent=2)
        minified = _minify_json_text(pretty)
        assert '"title_fontsize": 16' in minified
        assert "\n" not in minified

        hybrid = f"Graph #1 created.\n\nDetails: {pretty}"
        hybrid_min = _minify_json_text(hybrid)
        assert hybrid_min.startswith("Graph #1 created.\n\nDetails: ")
        assert '"title_fontsize": 16' in hybrid_min
        assert hybrid_min.count("\n") == 2


# ---------------------------------------------------------------------------
# 2. Workspace-aware turn-stable tool selection
# ---------------------------------------------------------------------------

class TestTurnStableToolSelection:
    def test_df_only_scopes_tools_and_spectral_keywords_keep_full(self, qapp):
        vm = VMChat()
        try:
            vm.set_dataframes({"df1": pd.DataFrame({"X": [1, 2], "Y": [3, 4]})}, "df1")
            scoped = vm.select_tools_for_turn("Plot a scatter chart of X vs Y")
            assert len(scoped) < 40
            scoped_names = {t["function"]["name"] for t in scoped}
            assert {"plot_graph", "plot_graphs", "query_dataframe", "load_files"}.issubset(scoped_names)

            # Spectral keyword retains full 75-tool catalog
            full = vm.select_tools_for_turn("Fit Raman spectrum peaks with Lorentzian")
            assert len(full) == 75
            # list_mcp_tools() always exposes the full catalog
            assert len(vm.list_mcp_tools()) == 75
        finally:
            vm.shutdown()

    def test_mid_turn_load_files_upgrades_active_turn_tools(self, qapp):
        vm = VMChat()
        try:
            vm.set_dataframes({"df1": pd.DataFrame({"X": [1, 2], "Y": [3, 4]})}, "df1")
            script = [
                ("", [_tc("c1", "load_files", {"workspace": "spectra", "file_paths": []})], None),
                ("Loaded.", [], None),
            ]
            fake = _UsageScriptedClient(script)
            vm._client = fake
            # Stub hub.call_tool to succeed for load_files
            vm._hub.call_tool = lambda name, args: '{"ok": true, "result": {}}'
            vm.process_query("Please organize this table")
            assert len(fake.calls) == 2
            assert len(fake.calls[0]["tools"]) < 40
            assert len(fake.calls[1]["tools"]) == 75
        finally:
            vm.shutdown()


# ---------------------------------------------------------------------------
# 3. Prompt prefix-cache split & sizing
# ---------------------------------------------------------------------------

class TestPromptPrefixCacheStability:
    def test_static_prefix_is_byte_identical_across_state_mutations(self, qapp):
        vm = VMChat()
        try:
            vm.set_small_model_mode(False)
            s1, d1 = vm._build_system_prompt_parts()
            total1 = len(s1) + len(d1)
            assert len(s1) / total1 > 0.95

            vm.set_dataframes({"new_df": pd.DataFrame({"a": [1], "b": [2]})}, "new_df")
            vm.set_graphs({1: {"plot_style": "scatter", "x": "a", "y": ["b"], "df_name": "new_df"}})
            s2, d2 = vm._build_system_prompt_parts()
            assert s1 == s2
            assert d1 != d2
            assert "new_df" in d2
            assert "Graph ID 1" in d2

            vm.set_small_model_mode(True)
            small = vm._build_system_prompt()
            assert len(small) < total1 * 0.6
        finally:
            vm.shutdown()


# ---------------------------------------------------------------------------
# 4. Tool output compression, history compaction & read-only cache
# ---------------------------------------------------------------------------

class TestToolOutputCompressionAndLoopElimination:
    def test_live_api_compression_and_loop_helpers(self, qapp, settings, tmp_path):
        wf = _load_wf_helpers()
        api, spectra_vm, maps_vm, graphs_ws = wf._build_api(settings, tmp_path)
        try:
            # 1. get_spectrum rounds floats and includes y_summary
            spec = api.get_spectrum("spectra:si_sample", max_points=50)
            assert "y_summary" in spec
            assert set(spec["y_summary"]) == {"min", "max", "peak_x"}
            for v in spec["y"][:10]:
                assert v == round(v, 4)

            # 2. get_map_heatmap include_grid=False omits grid arrays & includes spatial_extrema
            maps_vm.load_work(str(Path(__file__).resolve().parents[3] / "examples" / "wafers_NEW.maps"))
            maps_vm.reinit_current_map_spectra(apply_all=True)

            # 3. apply_x_correction(apply_all=True) calibrates all maps and restores selection
            orig_map = maps_vm.current_map_name
            orig_sel = list(maps_vm.selected_fnames)
            cal = api.apply_x_correction("maps", measured_peak=519.7, apply_all=True)
            assert cal["apply_all"] is True
            assert len(cal["targets"]) == len(maps_vm.store.map_names)
            assert maps_vm.current_map_name == orig_map
            assert list(maps_vm.selected_fnames) == orig_sel

            # Fit one map to test heatmap summary & transform_dataframe
            api.run_batch_fit_workflow(
                workspace="maps",
                apply_all=False,
                collect=True,
                range_min=350.0,
                range_max=450.0,
                baseline={"mode": "Linear"},
                peaks=[
                    {"model": "Lorentzian", "x0": 385.0, "label": "E2g"},
                    {"model": "Lorentzian", "x0": 405.0, "label": "A1g"},
                ],
                send_to_graphs_as="fit_df",
            )
            hm = api.get_map_heatmap("R2", include_grid=False)
            assert "spatial_extrema" in hm
            assert "grid_z" not in hm
            assert hm.get("grid_omitted") is True

            # 4. transform_dataframe supports new_columns dict + np.where/str fallback
            tr_res = api.transform_dataframe(
                df_name="fit_df",
                new_columns={
                    "delta_w": "x0_A1g - x0_E2g",
                    "good_fit": "np.where(R2 >= 0.8, 'ok', 'low')",
                },
            )
            assert set(tr_res["added_columns"]) == {"delta_w", "good_fit"}
            df_after = api.get_dataframe("fit_df")
            assert "delta_w" in df_after.columns and "good_fit" in df_after.columns

            # 5. create_graph skips preview PNG by default
            gr = api.create_graph({"df_name": "fit_df", "plot_style": "histogram", "x": "R2"})
            assert gr["image_path"] is None

            # 6. describe_graph_capabilities returns compact customization properties
            caps = api.describe_graph_capabilities("scatter")
            assert all(
                isinstance(v, dict) and "anyOf" not in v and "title" not in v
                for v in caps["customization_properties"].values()
            )

            # 7. analyze_dataframe omits full matrix when >8 numeric columns
            ana = api.analyze_dataframe("fit_df")
            if len(ana["numeric_columns"]) > 8:
                assert "matrix" not in ana["correlations"]
                assert ana["correlations"]["matrix_omitted_columns"] == len(ana["numeric_columns"])
        finally:
            import matplotlib.pyplot as plt
            plt.close("all")

    def test_hybrid_tool_compaction_and_default_keep_recent_1(self):
        big_json = json.dumps({
            "ok": True,
            "result": {
                "spectrum_names": [f"s_{i}" for i in range(150)],
                "customization_properties": {f"p_{i}": {"type": "string"} for i in range(30)},
            },
        }, indent=2)
        hybrid = f"Summary line.\n\nDetails: {big_json}"
        compacted = _compact_tool_content(hybrid, max_chars=800)
        assert "omitted from older turn" in compacted
        assert len(compacted) <= 900

        conv = MConversation()
        conv.add_message("user", "go")
        conv.add_message("assistant", "", tool_calls=[_tc("1", "get_spectrum", {})])
        conv.add_message("tool", big_json, tool_call_id="1", is_hidden=True)
        conv.add_message("assistant", "", tool_calls=[_tc("2", "get_spectrum", {})])
        conv.add_message("tool", '{"ok": true}', tool_call_id="2", is_hidden=True)
        llm_msgs = conv.to_llm_messages()  # default keep_recent_tool_turns=1
        assert "omitted from older turn" in llm_msgs[2]["content"]
        assert llm_msgs[4]["content"] == '{"ok": true}'

    def test_safe_eval_allows_safe_builtins_and_blocks_dangerous_ones(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [10.1234, 20.5678, 30.0]})
        val, err = evaluate_pandas_expression(df, "round(sum(a) / len(a), 2)")
        assert err is None and val == 2.0
        val2, err2 = evaluate_pandas_expression(df, "int(max(b)) - int(min(b))")
        assert err2 is None and val2 == 20

        # Dangerous builtins must stay blocked
        _, err_imp = evaluate_pandas_expression(df, "__import__('os').listdir('.')")
        assert err_imp is not None
        _, err_open = evaluate_pandas_expression(df, "open('pyproject.toml').read()")
        assert err_open is not None

    def test_vm_chat_readonly_cache_dedups_and_invalidates_on_write(self, qapp):
        vm = VMChat()
        calls = []

        def _fake_call(name, args):
            calls.append(name)
            return json.dumps({"ok": True, "payload": "x" * 700})

        vm._hub.call_tool = _fake_call
        try:
            script = [
                ("", [
                    _tc("1", "detect_peaks", {"dataset_id": "spectra:a"}),
                    _tc("2", "detect_peaks", {"dataset_id": "spectra:a"}),  # cached hit
                ], None),
                ("", [
                    _tc("3", "crop_spectrum", {"workspace": "spectra", "xmin": 100, "xmax": 500}),
                    _tc("4", "detect_peaks", {"dataset_id": "spectra:a"}),  # invalidated!
                ], None),
                ("Done.", [], None),
            ]
            fake = _UsageScriptedClient(script)
            vm._client = fake
            vm.process_query("Inspect and crop")
            assert calls == ["detect_peaks", "crop_spectrum", "detect_peaks"]
            # Second detect_peaks in turn 1 was replaced by concise pointer
            tool_msgs = [m for m in vm._conversation.messages if m["role"] == "tool"]
            assert "Duplicate read-only call" in tool_msgs[1]["content"]
        finally:
            vm.shutdown()


# ---------------------------------------------------------------------------
# 5. Provider usage telemetry & Anthropic prompt caching
# ---------------------------------------------------------------------------

class TestProviderTelemetryAndCaching:
    def test_anthropic_caching_helpers_and_default_backward_compat(self):
        tools = [{"type": "function", "function": {"name": "ping", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
        plain = llm_mod.anthropic_tools(tools)
        assert set(plain[0]) == {"name", "description", "input_schema"}
        cached = llm_mod.anthropic_tools(tools, cache_control=True)
        assert cached[0]["cache_control"] == {"type": "ephemeral"}

        sys_text = ("A" * 2500) + "\n\n# Live SPECTROview Context\nDynamic tail"
        blocks = llm_mod.anthropic_system_blocks(sys_text, cache_control=True)
        assert isinstance(blocks, list) and len(blocks) == 2
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}
        assert "Live SPECTROview Context" in blocks[1]["text"]

    def test_ollama_worker_emits_usage(self, monkeypatch):
        chunks = [
            {"message": {"content": "Hi"}},
            {"message": {"content": "!"}, "prompt_eval_count": 120, "eval_count": 15},
        ]
        fake_mod = MagicMock()
        fake_mod.chat.return_value = iter(chunks)
        monkeypatch.setattr(llm_mod, "OLLAMA_AVAILABLE", True)
        monkeypatch.setattr(llm_mod, "_ollama", fake_mod)

        got = {}
        w = llm_mod.LLMWorker(model="qwen3:8b", messages=[{"role": "user", "content": "hi"}])
        w.usage_received.connect(lambda u: got.update(u))
        w.run()
        assert got == {
            "input_tokens": 120, "output_tokens": 15,
            "cached_tokens": 0, "reasoning_tokens": 0, "total_tokens": 135,
        }

    def test_api_worker_stream_options_fallback_and_reasoning_and_usage(self, monkeypatch):
        chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content="think...", tool_calls=None))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer", reasoning_content=None, tool_calls=None))]),
            SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(
                    prompt_tokens=1000,
                    completion_tokens=80,
                    total_tokens=1080,
                    prompt_cache_hit_tokens=600,
                    prompt_tokens_details=None,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
                ),
            ),
        ]
        call_kwargs = []

        def _create(**kwargs):
            call_kwargs.append(kwargs)
            if "stream_options" in kwargs:
                raise TypeError("unexpected keyword argument 'stream_options'")
            return iter(chunks)

        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = _create
        fake_openai = MagicMock()
        fake_openai.OpenAI.return_value = fake_client

        monkeypatch.setattr(llm_mod, "OPENAI_AVAILABLE", True)
        monkeypatch.setattr(llm_mod, "_openai", fake_openai)
        monkeypatch.setattr(llm_mod, "ensure_secure_tls", lambda: None)

        out = {"thinking": [], "usage": None, "text": ""}
        w = llm_mod.APIWorker("k", "http://custom", "m", [{"role": "user", "content": "q"}])
        w.thinking_chunk_received.connect(out["thinking"].append)
        w.usage_received.connect(lambda u: out.__setitem__("usage", u))
        w.response_ready.connect(lambda txt, _tc: out.__setitem__("text", txt))
        w.run()

        assert len(call_kwargs) == 2  # retried without stream_options
        assert out["thinking"] == ["think..."]
        assert out["text"] == "Answer"
        assert out["usage"] == {
            "input_tokens": 1000, "output_tokens": 80,
            "cached_tokens": 600, "reasoning_tokens": 30, "total_tokens": 1080,
        }

    def test_anthropic_worker_emits_normalized_usage_and_cache_control(self, monkeypatch):
        captured_kwargs = {}

        class _FakeStream:
            def __init__(self, kwargs):
                captured_kwargs.update(kwargs)
                self.text_stream = iter(["Ok"])

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get_final_message(self):
                return SimpleNamespace(
                    content=[],
                    usage=SimpleNamespace(
                        input_tokens=50,
                        output_tokens=20,
                        cache_read_input_tokens=400,
                        cache_creation_input_tokens=100,
                    ),
                )

        fake_client = MagicMock()
        fake_client.messages.stream.side_effect = lambda **kw: _FakeStream(kw)
        fake_anth = MagicMock()
        fake_anth.Anthropic.return_value = fake_client

        monkeypatch.setattr(llm_mod, "ANTHROPIC_AVAILABLE", True)
        monkeypatch.setattr(llm_mod, "_anthropic", fake_anth)
        monkeypatch.setattr(llm_mod, "ensure_secure_tls", lambda: None)

        got = {}
        w = llm_mod.AnthropicWorker(
            api_key="k",
            base_url="",
            model="claude-3-5-sonnet-20241022",
            messages=[
                {"role": "system", "content": ("S" * 2500) + "\n\n# Live SPECTROview Context\nX"},
                {"role": "user", "content": "hi"},
            ],
            tools=[{"type": "function", "function": {"name": "t", "description": "", "parameters": {"type": "object", "properties": {}}}}],
        )
        w.usage_received.connect(lambda u: got.update(u))
        w.run()

        assert captured_kwargs["tools"][0]["cache_control"] == {"type": "ephemeral"}
        assert isinstance(captured_kwargs["system"], list)
        assert got == {
            "input_tokens": 550, "output_tokens": 20,
            "cached_tokens": 400, "reasoning_tokens": 0, "total_tokens": 570,
        }

    def test_vm_chat_accumulates_turn_metrics_and_entries_usage(self, qapp):
        vm = VMChat()
        emitted = []
        vm.turn_usage_updated.connect(emitted.append)
        vm._hub.call_tool = lambda n, a: '{"ok": true}'
        try:
            script = [
                ("", [_tc("1", "list_graphs", {})], {"input_tokens": 1000, "output_tokens": 50, "cached_tokens": 200, "reasoning_tokens": 0, "total_tokens": 1050}),
                ("Done.", [], {"input_tokens": 1200, "output_tokens": 60, "cached_tokens": 800, "reasoning_tokens": 0, "total_tokens": 1260}),
            ]
            vm._client = _UsageScriptedClient(script)
            vm.process_query("Show graphs")
            m = vm.last_turn_metrics
            assert m["llm_requests"] == 2
            assert m["tool_calls"] == 1
            assert m["input_tokens"] == 2200
            assert m["output_tokens"] == 110
            assert m["cached_tokens"] == 1000
            assert m["total_tokens"] == 2310
            assert len(emitted) == 2

            entries = vm.conversation_entries()
            assistant_entry = next(e for e in entries if e["kind"] == "assistant")
            assert assistant_entry["usage"]["input_tokens"] == 2200
            assert "usage" not in vm._conversation.to_llm_messages()[1]
            badge = format_token_usage(assistant_entry["usage"])
            assert "2.2k" in badge and "110" in badge and "1.0k" in badge
        finally:
            vm.shutdown()
