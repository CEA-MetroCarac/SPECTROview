"""End-to-end integration tests for Integrated AI Chat <-> External MCP parity.

Verifies that SPECTROview's in-app AI Chat (``VMChat`` and ``VChatPanel``)
discovers and executes the exact same 72-tool / 10-resource / 3-prompt Desktop
MCP server catalog as external MCP clients, across all 7 supported providers
and all 3 execution modes (Auto, Full, Simplified), and runs all 6 end-to-end
natural-language scientific workflows against live ViewModels and real
``VGraph`` widgets via ``QtMainThreadDispatcher`` without deadlocking.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from mcp import ClientSession
from mcp.client._memory import InMemoryTransport
from PySide6.QtCore import QEvent

from spectroview import PLOT_STYLES
from spectroview.ai_features.llm.m_llm_client import (
    API_PROVIDERS,
    anthropic_messages,
    anthropic_tools,
)
from spectroview.ai_features.mcp.hub import CONTEXT_TOOL
from spectroview.ai_features.mcp.server import create_desktop_mcp_server
from spectroview.ai_features.chat.v_chat_panel import VChatPanel
from spectroview.ai_features.chat.vm_chat import VMChat
import importlib.util
from spectroview.model.m_settings import MSettings

_WF_SPEC = importlib.util.spec_from_file_location(
    "test_mcp_workflows_helpers",
    Path(__file__).with_name("test_mcp_workflows.py"),
)
_WF_MOD = importlib.util.module_from_spec(_WF_SPEC)
_WF_SPEC.loader.exec_module(_WF_MOD)
_build_api = _WF_MOD._build_api
_parse_envelope = _WF_MOD._parse_envelope
_run_async_pumping_qt = _WF_MOD._run_async_pumping_qt


def _tc(call_id: str, name: str, arguments: Dict[str, Any] | str) -> Dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


class _ScriptedLLMClient:
    """Synchronous stand-in for LLMClient capturing every request and driving turns."""

    def __init__(self, script: List[tuple[str, list]]) -> None:
        self._script = list(script)
        self.calls: List[Dict[str, Any]] = []
        self.cancelled = False

    def is_available(self) -> bool:
        return True

    def is_busy(self) -> bool:
        return False

    def get_models(self) -> List[str]:
        return ["scripted-model"]

    def set_provider(self, *args, **kwargs) -> None:
        pass

    def cancel(self) -> None:
        self.cancelled = True

    def chat(
        self,
        model,
        messages,
        on_chunk,
        on_done,
        on_error,
        tools=None,
        parent=None,
        request_options=None,
        on_thinking_chunk=None,
    ) -> None:
        self.calls.append({
            "model": model,
            "messages": messages,
            "tools": tools,
            "request_options": request_options,
        })
        if not self._script:
            on_done("Done.", [])
            return
        text, tool_calls = self._script.pop(0)
        if text:
            on_chunk(text)
        on_done(text, tool_calls)


def _drive(vm: VMChat, user_text: str, script: List[tuple[str, list]]):
    fake = _ScriptedLLMClient(script)
    vm._client = fake
    results = []
    errors = []
    tool_events = []
    vm.result_ready.connect(results.append)
    vm.error_occurred.connect(errors.append)
    vm.tool_execution_received.connect(lambda name, text: tool_events.append((name, text)))
    vm.process_query(user_text)
    return fake, results, errors, tool_events


def _parse_tool_text(text: str) -> Dict[str, Any]:
    if "\n\nDetails: " in text:
        _, _, details = text.partition("\n\nDetails: ")
        return json.loads(details)
    return json.loads(text)


@pytest.fixture
def live_chat_env(qapp, tmp_path):
    settings = MSettings()
    api, spectra_vm, maps_vm, graphs_ws = _build_api(settings, tmp_path)
    panel = VChatPanel(application_api=api)
    vm = panel.vm
    try:
        yield panel, vm, api, spectra_vm, maps_vm, graphs_ws, tmp_path
    finally:
        vm.shutdown()
        for gid, entry in list(graphs_ws.graph_widgets.items()):
            gw = entry[0]
            try:
                fig = getattr(gw, "figure", None)
                if fig is not None:
                    plt.close(fig)
            except Exception:
                pass
            try:
                gw.close()
                gw.deleteLater()
            except Exception:
                pass
        graphs_ws.graph_widgets.clear()
        plt.close("all")
        panel.close()
        panel.deleteLater()
        qapp.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()


def _external_catalog(api):
    async def runner():
        server = create_desktop_mcp_server(api)
        async with InMemoryTransport(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {t.name for t in (await session.list_tools()).tools}
                resources = {str(r.uri) for r in (await session.list_resources()).resources}
                prompts = {p.name for p in (await session.list_prompts()).prompts}
                return tools, resources, prompts

    return _run_async_pumping_qt(runner)


class TestParityProvidersAndModes:
    """100% parity between External MCP and Integrated AI Chat across providers & modes."""

    def test_exact_tool_resource_and_prompt_parity(self, live_chat_env):
        _, vm, api, *_ = live_chat_env
        ext_tools, ext_resources, ext_prompts = _external_catalog(api)

        chat_tools = vm.list_mcp_tools()
        chat_tool_names = {t["function"]["name"] for t in chat_tools}
        chat_resources = {r.uri for r in vm.list_mcp_resources()}
        chat_prompts = {p.name for p in vm.list_mcp_prompts()}

        assert len(ext_tools) == 74
        assert len(ext_resources) == 11
        assert len(ext_prompts) == 3

        assert chat_tool_names == ext_tools | {CONTEXT_TOOL}
        assert chat_resources == ext_resources
        assert chat_prompts == ext_prompts

        context_tool = next(t for t in chat_tools if t["function"]["name"] == CONTEXT_TOOL)
        assert set(context_tool["function"]["parameters"]["properties"]["uri"]["enum"]) == ext_resources

    def test_all_73_schemas_valid_across_all_providers(self, live_chat_env):
        _, vm, *_ = live_chat_env
        tools = vm.list_mcp_tools()
        assert len(tools) == 75

        name_re = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
        for schema in tools:
            assert schema["type"] == "function"
            fn = schema["function"]
            assert name_re.match(fn["name"])
            assert fn.get("description", "").strip()
            assert fn["parameters"].get("type") == "object"
            assert isinstance(fn["parameters"].get("properties"), dict)

        # Anthropic translation covers all 75 schemas
        ant = anthropic_tools(tools)
        assert len(ant) == 75
        for item in ant:
            assert name_re.match(item["name"])
            assert item["input_schema"]["type"] == "object"

        # Every configured provider in API_PROVIDERS + Ollama is supported
        expected_providers = {"Ollama", "OpenAI", "Gemini", "DeepSeek", "Mistral", "Anthropic", "Custom"}
        assert expected_providers.issubset(set(API_PROVIDERS.keys()) | {"Ollama"})

    def test_anthropic_multi_turn_tool_round_trip(self, live_chat_env):
        _, vm, *_ = live_chat_env
        _drive(
            vm,
            "Inspect the application state.",
            [
                ("", [_tc("call_1", "get_application_state", {})]),
                ("Inspected.", []),
            ],
        )
        system, translated = anthropic_messages(vm._conversation.to_llm_messages())
        assert isinstance(system, str)
        roles = [m["role"] for m in translated]
        assert roles == ["user", "assistant", "user", "assistant"]
        assert translated[1]["content"][0]["type"] == "tool_use"
        assert translated[2]["content"][0]["type"] == "tool_result"

    @pytest.mark.parametrize("mode", [None, False, True])
    def test_execution_modes_expose_full_catalog_and_workspaces(self, live_chat_env, mode):
        _, vm, *_ = live_chat_env
        vm.set_provider("Ollama")
        vm.set_model("qwen3:8b")
        vm.set_small_model_mode(mode)

        prompt = vm._build_system_prompt()
        assert "spectra:si_sample" in prompt
        assert "map:si_map" in prompt
        assert "{workspaces_section}" not in prompt

        opts = vm._build_request_options()
        assert opts["num_ctx"] >= 49152  # fits full 75-tool schema + prompt + history
        assert len(vm.list_mcp_tools()) == 75

    def test_vchat_panel_checks_anthropic_availability(self, live_chat_env, monkeypatch):
        panel, vm, *_ = live_chat_env
        import spectroview.ai_features.chat.v_chat_panel as mod

        monkeypatch.setattr(mod, "ANTHROPIC_AVAILABLE", False)
        monkeypatch.setattr(mod, "OPENAI_AVAILABLE", True)
        errors = []
        panel._on_error = errors.append
        idx = panel.cbb_provider.findData("Anthropic")
        assert idx >= 0
        panel.cbb_provider.setCurrentIndex(idx)
        panel.edit_input.setPlainText("Hello Claude")
        panel._on_send()
        assert errors and "anthropic" in errors[0].lower()


class TestIntegratedAIChatWorkflows:
    """Scenarios 1–6 executed end-to-end through integrated AI Chat -> live API."""

    def test_scenario_1_single_spectrum_fit_and_explain(self, live_chat_env):
        _, vm, *_ = live_chat_env
        _, results, errors, tool_events = _drive(
            vm,
            "Detect peaks on si_sample, configure a Lorentzian fit with arpls baseline, run it, and report the peak position and FWHM.",
            [
                ("", [_tc("s1_1", "detect_peaks", {"dataset_id": "spectra:si_sample"})]),
                ("", [_tc("s1_2", "configure_baseline", {"workspace": "spectra", "mode": "arpls", "coef": 5.0, "subtract": True})]),
                ("", [_tc("s1_3", "set_fit_configuration", {
                    "workspace": "spectra",
                    "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 20.0, "max_shift": 10.0}],
                })]),
                ("", [_tc("s1_4", "fit_spectrum", {"workspace": "spectra", "dataset_id": "spectra:si_sample", "wait": True})]),
                ("", [_tc("s1_5", "get_fit_results", {"workspace": "spectra", "collect": True})]),
                ("Fitted Si peak near 520.5 cm⁻¹ with FWHM ~4.0 cm⁻¹ and high R².", []),
            ],
        )
        assert not errors
        assert len(results) == 1
        assert results[0].action == "answer"
        fit_payload = _parse_tool_text(tool_events[4][1])
        assert fit_payload["ok"] is True
        row = fit_payload["result"]["rows"][0]
        x0_key = next(k for k in row if "x0" in k.lower())
        fwhm_key = next(k for k in row if "fwhm" in k.lower())
        assert abs(float(row[x0_key]) - 520.5) < 0.2
        assert abs(float(row[fwhm_key]) - 4.0) < 0.5
        assert float(row["R2"]) > 0.99

    def test_scenario_2_hyperspectral_map_batch_fit_and_spatial_distribution(self, live_chat_env):
        _, vm, api, *_ = live_chat_env
        _, results, errors, tool_events = _drive(
            vm,
            "Batch fit the si_map hyperspectral dataset, collect fit results to Graphs, and retrieve the spatial heatmap and profile.",
            [
                ("", [_tc("s2_1", "configure_baseline", {"workspace": "maps", "mode": "arpls", "coef": 5.0, "subtract": True, "apply_all": True})]),
                ("", [_tc("s2_2", "set_fit_configuration", {
                    "workspace": "maps",
                    "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 25.0, "max_shift": 10.0}],
                    "apply_all": True,
                })]),
                ("", [_tc("s2_3", "fit_spectrum", {"workspace": "maps", "scope": "active_map", "wait": True, "timeout": 30.0})]),
                ("", [_tc("s2_4", "get_fit_results", {
                    "workspace": "maps", "collect": True, "send_to_graphs_as": "map_fit",
                })]),
                ("", [_tc("s2_5", "get_map_heatmap", {"dataset_id": "map:si_map", "column": "x0_Peak1"})]),
                ("", [_tc("s2_6", "extract_map_profile", {
                    "column": "x0_Peak1", "start_xy": [0.0, 0.0], "end_xy": [2.0, 2.0], "n_samples": 5,
                })]),
                ("Map fitting complete across all 9 pixels; spatial heatmap and profile retrieved.", []),
            ],
        )
        assert not errors
        assert len(results) == 1
        fit_res = _parse_tool_text(tool_events[3][1])
        assert fit_res["ok"] is True
        assert fit_res["result"]["total_rows"] == 9
        assert "map_fit" in api.list_dataframes()

        heatmap = _parse_tool_text(tool_events[4][1])
        assert heatmap["ok"] is True

        profile = _parse_tool_text(tool_events[5][1])
        assert profile["ok"] is True

    def test_scenario_3_filter_and_statistically_analyze_fit_results(self, live_chat_env):
        _, vm, api, _, _, graphs_ws, _ = live_chat_env
        df = pd.DataFrame({
            "Slot": [1, 2, 3, 4, 5, 6],
            "Zone": ["Center", "Center", "Edge", "Edge", "Center", "Edge"],
            "x0_1": [520.1, 520.4, 519.8, 521.0, 520.2, 520.9],
            "fwhm_1": [3.5, 3.6, 4.1, 4.4, 3.4, 4.2],
            "r2": [0.99, 0.98, 0.97, 0.85, 0.995, 0.96],
        })
        graphs_ws.vm.add_dataframe("fit_stats", df)
        graphs_ws.vm.selected_df_name = "fit_stats"

        _, results, errors, tool_events = _drive(
            vm,
            "Filter fit_stats to high-R² rows, compute statistics, correlation analysis, and query the highest FWHM slot.",
            [
                ("", [_tc("s3_1", "transform_dataframe", {
                    "df_name": "fit_stats", "output_df_name": "fit_filtered", "filters": ["r2 >= 0.95"],
                })]),
                ("", [_tc("s3_2", "get_statistics", {"df_name": "fit_filtered", "columns": ["x0_1", "fwhm_1"]})]),
                ("", [_tc("s3_3", "analyze_dataframe", {"df_name": "fit_filtered", "columns": ["x0_1", "fwhm_1"]})]),
                ("", [_tc("s3_4", "query_dataframe", {"df_name": "fit_filtered", "query": "df.groupby('Zone')['fwhm_1'].mean().idxmax()"})]),
                ("Filtered to 5 rows; Edge zone shows the higher mean FWHM.", []),
            ],
        )
        assert not errors
        assert len(results) == 1
        assert "fit_filtered" in api.list_dataframes()
        assert len(api.get_dataframe("fit_filtered")) == 5
        assert "mean" in tool_events[1][1].lower()
        assert _parse_tool_text(tool_events[2][1])["ok"] is True
        assert "Edge" in tool_events[3][1]

    def test_scenario_4_all_nine_native_plot_styles_via_ai_chat(self, live_chat_env):
        _, vm, api, _, _, graphs_ws, _ = live_chat_env
        df = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            "Y": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            "Slot": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "Zone": ["Center", "Edge", "Center"] * 3,
            "x0_1": np.linspace(519.5, 521.5, 9),
            "fwhm_1": np.linspace(3.2, 4.8, 9),
        })
        graphs_ws.vm.add_dataframe("plot_df", df)
        graphs_ws.vm.selected_df_name = "plot_df"

        batch = [
            {"x": "Slot", "y": "x0_1", "plot_style": "point", "z": "Zone", "df_name": "plot_df"},
            {"x": "x0_1", "y": "fwhm_1", "plot_style": "scatter", "z": "Zone", "df_name": "plot_df"},
            {"x": "Zone", "y": "fwhm_1", "plot_style": "box", "df_name": "plot_df"},
            {"x": "Zone", "y": "fwhm_1", "plot_style": "bar", "df_name": "plot_df"},
            {"x": "X", "y": "x0_1", "plot_style": "line", "df_name": "plot_df"},
            {"x": "x0_1", "y": "fwhm_1", "plot_style": "trendline", "trendline_order": 1, "df_name": "plot_df"},
            {"x": "fwhm_1", "plot_style": "histogram", "hist_bins": 5, "df_name": "plot_df"},
            {"x": "X", "y": "Y", "z": "x0_1", "plot_style": "wafer", "df_name": "plot_df"},
            {"x": "X", "y": "Y", "z": "fwhm_1", "plot_style": "2Dmap", "df_name": "plot_df"},
            {"x": "X", "y": "x0_1", "plot_style": "line_scatter", "df_name": "plot_df"},
            {"x": "X", "y": "x0_1", "plot_style": "step", "df_name": "plot_df"},
            {"x": "Zone", "y": "fwhm_1", "plot_style": "errorbar", "df_name": "plot_df"},
            {"x": "Zone", "y": "fwhm_1", "plot_style": "violin", "df_name": "plot_df"},
            {"x": "fwhm_1", "plot_style": "kde", "df_name": "plot_df"},
            {"x": "fwhm_1", "plot_style": "ecdf", "df_name": "plot_df"},
            {"x": "Zone", "y": "fwhm_1", "plot_style": "strip", "df_name": "plot_df"},
            {"x": "x0_1", "y": "fwhm_1", "plot_style": "hist2d", "df_name": "plot_df"},
            {"x": "X", "y": ["x0_1", "fwhm_1"], "plot_style": "waterfall", "df_name": "plot_df"},
            {"x": "X", "y": "Y", "z": "x0_1", "plot_style": "contour", "df_name": "plot_df"},
            {"y": ["x0_1", "fwhm_1"], "plot_style": "corr_matrix", "df_name": "plot_df"},
        ]

        _, results, errors, _ = _drive(
            vm,
            "Create all 20 native plot styles from plot_df.",
            [
                ("", [_tc("s4_1", "plot_graphs", {"plots": batch})]),
                ("Created all 20 native graphs.", []),
            ],
        )
        assert not errors
        assert len(results) == 1
        assert results[0].already_applied is True
        # Because already_applied is True, VChatPanel will NOT re-create them a second time.
        graphs = api.list_graphs()
        assert len(graphs) == len(PLOT_STYLES)
        created_styles = {g.get("plot_style") for g in graphs.values()}
        assert created_styles == set(PLOT_STYLES)

    def test_scenario_5_customize_style_and_export_multipanel_figure(self, live_chat_env):
        panel, vm, api, _, _, graphs_ws, tmp_path = live_chat_env
        df = pd.DataFrame({
            "Slot": [1, 2, 3, 4],
            "x0_1": [520.0, 520.3, 520.7, 521.0],
            "fwhm_1": [3.5, 3.8, 4.1, 4.3],
        })
        graphs_ws.vm.add_dataframe("style_df", df)
        graphs_ws.vm.selected_df_name = "style_df"
        out_png = tmp_path / "single_graph.png"
        out_pdf = tmp_path / "multipanel.pdf"

        emitted_plots = []
        panel.plot_requested.connect(emitted_plots.append)

        _, results, errors, tool_events = _drive(
            vm,
            "Create scatter and line plots, restyle the scatter plot, export it to PNG, and compose a 1x2 PDF figure.",
            [
                ("", [_tc("s5_1", "plot_graphs", {"plots": [
                    {"x": "Slot", "y": "x0_1", "plot_style": "scatter", "df_name": "style_df"},
                    {"x": "Slot", "y": "fwhm_1", "plot_style": "line", "df_name": "style_df"},
                ]})]),
                ("", [_tc("s5_2", "list_graphs", {})]),
                ("", [_tc("s5_3", "update_graph", {
                    "graph_id": "1",
                    "color_palette": "viridis",
                    "plot_title": "Peak Center vs Slot",
                    "xlabel": "Slot (#)",
                    "ylabel": "x0 (cm⁻¹)",
                    "grid": True,
                    "other_properties": {"title_fontsize": 16, "legend_visible": False},
                })]),
                ("", [_tc("s5_4", "export_graph", {"graph_id": "1", "output_path": str(out_png), "dpi": 150})]),
                ("", [_tc("s5_5", "compose_multipanel_figure", {
                    "graph_ids": [1, 2],
                    "output_path": str(out_pdf),
                    "rows": 1,
                    "cols": 2,
                    "panel_labels": "abc",
                })]),
                ("Styled and exported both single PNG and multi-panel PDF.", []),
            ],
        )
        assert not errors
        assert len(results) == 1
        assert results[0].already_applied is True
        # No duplicate emission through plot_requested!
        assert emitted_plots == []
        g1 = api.list_graphs()[1]
        assert g1["color_palette"] == "viridis"
        assert g1["plot_title"] == "Peak Center vs Slot"
        assert g1["grid"] is True
        assert g1["title_fontsize"] == 16
        assert g1["legend_visible"] is False
        assert out_png.is_file() and out_png.stat().st_size > 0
        assert out_pdf.is_file() and out_pdf.stat().st_size > 0
        assert _parse_tool_text(tool_events[3][1])["ok"] is True
        assert _parse_tool_text(tool_events[4][1])["ok"] is True

    def test_scenario_6_chained_workflow_error_recovery_and_external_parity(self, live_chat_env):
        _, vm, api, _, _, _, tmp_path = live_chat_env
        example_file = (
            Path(__file__).resolve().parents[2]
            / "examples" / "spectroscopic_data" / "spectrum1_1ML.txt"
        )
        assert example_file.is_file()
        export_path = tmp_path / "chained_plot.png"

        # 8 tool-calling turns (> legacy MAX_AGENT_TURNS=5) with an intentional
        # bad tool call mid-chain that the model recovers from automatically.
        fake, results, errors, tool_events = _drive(
            vm,
            "Load spectrum1_1ML.txt, crop around 500-540, fit Lorentzian, analyze strain, plot, customize, and export.",
            [
                ("", [_tc("s6_1", "load_files", {"workspace": "spectra", "file_paths": [str(example_file)]})]),
                ("", [_tc("s6_2", "crop_spectrum", {"workspace": "spectra", "xmin": 500.0, "xmax": 540.0})]),
                ("", [_tc("s6_3", "set_fit_configuration", {
                    "workspace": "spectra",
                    "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 3.5, "min_fwhm": 0.5, "max_fwhm": 30.0, "max_shift": 10.0}],
                    "apply_all": True,
                })]),
                ("", [_tc("s6_4", "fit_spectrum", {"workspace": "spectra", "apply_all": True, "wait": True, "timeout": 30.0})]),
                ("", [_tc("s6_5", "get_fit_results", {
                    "workspace": "spectra", "collect": True, "send_to_graphs_as": "chain_fit",
                })]),
                # Intentional error mid-chain: unknown calculator name recovery
                ("", [_tc("s6_bad", "spectroscopy_calculator", {"calculator": "nonexistent_calc", "params": {}})]),
                ("", [_tc("s6_6", "plot_graph", {
                    "x": "x0_Peak1", "y": "fwhm_Peak1", "plot_style": "scatter", "df_name": "chain_fit",
                })]),
                ("", [_tc("s6_7", "export_graph", {
                    "graph_id": "1", "output_path": str(export_path), "dpi": 120,
                })]),
                ("Completed full 8-step workflow after recovering from invalid calculator input.", []),
            ],
        )
        assert not errors
        assert len(fake.calls) == 9  # 8 tool turns + 1 final answer turn
        assert len(results) == 1
        assert export_path.is_file() and export_path.stat().st_size > 0
        assert "chain_fit" in api.list_dataframes()

        # Verify the intentional mid-chain error returned cleanly (did not abort turn)
        bad_text = tool_events[5][1]
        assert "error" in bad_text.lower()

        # Compare fitted parameter parity with an External MCP ClientSession on the exact same dataset
        chat_rows = _parse_tool_text(tool_events[4][1])["result"]["rows"]
        chat_row = next(r for r in chat_rows if "spectrum1_1ML" in str(r.get("Filename", "")))
        x0_key = next(k for k in chat_row if "x0" in k.lower())
        fwhm_key = next(k for k in chat_row if "fwhm" in k.lower())

        async def _ext_check():
            server = create_desktop_mcp_server(api)
            async with InMemoryTransport(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool("get_fit_results", {
                        "workspace": "spectra", "collect": False,
                    })
                    return _parse_envelope(res)

        ext_env = _run_async_pumping_qt(_ext_check)
        ext_rows = ext_env["result"]["rows"]
        ext_row = next(r for r in ext_rows if "spectrum1_1ML" in str(r.get("Filename", "")))
        assert np.isclose(float(chat_row[x0_key]), float(ext_row[x0_key]), atol=1e-9)
        assert np.isclose(float(chat_row[fwhm_key]), float(ext_row[fwhm_key]), atol=1e-9)
        assert np.isclose(float(chat_row["R2"]), float(ext_row["R2"]), atol=1e-9)

    def test_effective_max_agent_turns_reads_settings_and_override(self, live_chat_env):
        from spectroview.model.m_settings import MSettings

        _, vm, _, _, _, _, _ = live_chat_env
        assert vm.effective_max_agent_turns == 200

        settings = MSettings()
        settings.set_ai_max_agent_turns(420)
        vm.sync_settings()
        assert vm.effective_max_agent_turns == 420

        vm.set_max_agent_turns(15)
        assert vm.effective_max_agent_turns == 15

        vm.set_max_agent_turns(None)
        assert vm.effective_max_agent_turns == 420

        standalone = VMChat()
        try:
            assert standalone.effective_max_agent_turns == 5
        finally:
            standalone.shutdown()
