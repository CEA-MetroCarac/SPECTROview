"""End-to-end consistency & natural-language AI Chat tests for Graph workspace.

Validates:
1. GUI vs External MCP vs Integrated AI Chat produce consistent MGraph configs.
2. Dynamic discovery tool ``describe_graph_capabilities`` (all / filtered / error).
3. Bulk harmonization via ``apply_graph_style(graph_id="all", ...)`` + undo.
4. All 6 natural-language AI Chat scenarios driven end-to-end through the real
   ``VMChat`` -> ``MCPHub`` -> ``SpectroviewApplicationAPI`` -> ``VWorkspaceGraphs``.
5. Explicit, actionable MCP errors for invalid styles, presets, and columns.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QEvent
import matplotlib.pyplot as plt
from mcp import ClientSession
from mcp.client._memory import InMemoryTransport

from spectroview.ai_features.mcp.server import create_desktop_mcp_server
from spectroview.ai_features.chat.v_chat_panel import VChatPanel
from spectroview.model.m_settings import MSettings


def _load_sibling_module(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_parity_mod = _load_sibling_module(
    "_graph_e2e_parity_helpers", "test_ai_chat_mcp_parity_and_workflows.py"
)
_wf_mod = _load_sibling_module("_graph_e2e_wf_helpers", "test_mcp_workflows.py")
_drive = _parity_mod._drive
_parse_tool_text = _parity_mod._parse_tool_text
_run_async_pumping_qt = _parity_mod._run_async_pumping_qt
_tc = _parity_mod._tc
_build_api = _wf_mod._build_api


@pytest.fixture
def graph_e2e_env(qapp, tmp_path):
    settings = MSettings()
    api, spectra_vm, maps_vm, graphs_ws = _build_api(settings, tmp_path)
    panel = VChatPanel(application_api=api)
    vm = panel.vm

    rng = np.random.default_rng(123)
    xs, ys = np.meshgrid(np.linspace(0, 10, 4), np.linspace(0, 10, 4))
    n = xs.size * 2
    df = pd.DataFrame({
        "X": np.tile(xs.ravel(), 2),
        "Y": np.tile(ys.ravel(), 2),
        "Wafer": np.repeat(["WaferA", "WaferB"], xs.size),
        "A1g_pos": 405.0 + rng.normal(0, 0.4, n),
        "E12g_pos": 384.0 + rng.normal(0, 0.3, n),
        "FWHM": 3.0 + np.abs(rng.normal(0.5, 0.2, n)),
    })
    graphs_ws.vm.add_dataframe("raman_df", df)
    graphs_ws.vm.selected_df_name = "raman_df"

    try:
        yield panel, vm, api, graphs_ws, df
    finally:
        vm.shutdown()
        for gid, entry in list(graphs_ws.graph_widgets.items()):
            gw = entry[0]
            try:
                if getattr(gw, "figure", None) is not None:
                    plt.close(gw.figure)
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


def _call_external_mcp(api, tool_name, arguments):
    async def runner():
        server = create_desktop_mcp_server(api)
        async with InMemoryTransport(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool(tool_name, arguments)
                return res.content[0].text

    return _run_async_pumping_qt(runner)


class TestMCPDiscoveryAndErrors:
    def test_describe_graph_capabilities_full_filtered_and_invalid(self, graph_e2e_env):
        _, _, api, _, _ = graph_e2e_env
        full = json.loads(_call_external_mcp(api, "describe_graph_capabilities", {}))
        assert full["ok"] is True
        assert len(full["result"]["plot_types"]) == 20
        assert len(full["result"]["style_presets"]) == 10
        assert "okabe_ito" in full["result"]["color_palettes"]["discrete"]

        one = json.loads(_call_external_mcp(api, "describe_graph_capabilities", {"plot_style": "contour"}))
        assert one["ok"] is True
        assert one["result"]["plot_types"][0]["name"] == "contour"
        assert "contour_levels" in one["result"]["customization_properties"]

        bad = json.loads(_call_external_mcp(api, "describe_graph_capabilities", {"plot_style": "nonexistent"}))
        assert bad["ok"] is False
        assert bad["error"]["code"] == "INVALID_PLOT_STYLE"

    def test_invalid_configs_return_actionable_errors(self, graph_e2e_env):
        _, _, api, _, _ = graph_e2e_env
        t_missing_z = _call_external_mcp(api, "plot_graph", {"plot_style": "contour", "x": "X", "y": "Y"})
        assert "requires 'z'" in t_missing_z

        t_bad_preset = _call_external_mcp(
            api, "plot_graph",
            {"plot_style": "histogram", "x": "FWHM", "style_preset": "nope"},
        )
        assert "style_preset" in t_bad_preset

        t_bad_col = _call_external_mcp(
            api, "plot_graph",
            {"plot_style": "scatter", "x": "NO_SUCH_COL", "y": "FWHM"},
        )
        assert "Unknown" in t_bad_col or "NO_SUCH_COL" in t_bad_col


class TestSixNaturalLanguageAIChatScenariosAndParity:
    def test_all_six_nl_prompts_and_bulk_style_undo(self, graph_e2e_env):
        _, vm, api, graphs_ws, _ = graph_e2e_env

        # 1. Box plot comparing FWHM distributions across wafers
        _, res1, err1, _ = _drive(
            vm,
            "Create a box plot comparing the FWHM distributions across all wafers.",
            [
                ("", [_tc("nl1", "plot_graph", {"plot_style": "box", "x": "Wafer", "y": "FWHM", "df_name": "raman_df"})]),
                ("Created box plot.", []),
            ],
        )
        assert not err1 and res1

        # 2. Scatter plot of A1g vs E12g colored by wafer
        _, res2, err2, _ = _drive(
            vm,
            "Generate a scatter plot of A1g peak position versus E12g peak position, with each wafer represented by a different color.",
            [
                ("", [_tc("nl2", "plot_graph", {"plot_style": "scatter", "x": "A1g_pos", "y": "E12g_pos", "z": "Wafer", "df_name": "raman_df"})]),
                ("Created scatter plot.", []),
            ],
        )
        assert not err2 and res2

        # 3. Histogram of fitted peak positions using publication style
        _, res3, err3, _ = _drive(
            vm,
            "Create a histogram of the fitted peak positions using a publication-quality style.",
            [
                ("", [_tc("nl3", "plot_graph", {"plot_style": "histogram", "x": "A1g_pos", "style_preset": "publication", "df_name": "raman_df"})]),
                ("Created histogram.", []),
            ],
        )
        assert not err3 and res3

        # 4. Heatmap (contour) of Raman peak position across hyperspectral map
        _, res4, err4, _ = _drive(
            vm,
            "Generate a heatmap of the Raman peak position across the hyperspectral map.",
            [
                ("", [_tc("nl4", "plot_graph", {"plot_style": "contour", "x": "X", "y": "Y", "z": "A1g_pos", "color_palette": "viridis", "df_name": "raman_df"})]),
                ("Created contour heatmap.", []),
            ],
        )
        assert not err4 and res4

        graphs = api.list_graphs()
        assert len(graphs) == 4
        by_style = {g["plot_style"]: (gid, g) for gid, g in graphs.items()}
        assert set(by_style) == {"box", "scatter", "histogram", "contour"}
        assert by_style["histogram"][1]["color_palette"] == "publication_nature"
        assert by_style["contour"][1]["color_palette"] == "viridis"

        # 5. Apply the same visual style to all graphs in this analysis
        _, res5, err5, events5 = _drive(
            vm,
            "Apply the same visual style to all graphs in this analysis.",
            [
                ("", [_tc("nl5", "apply_graph_style", {"graph_id": "all", "style_preset": "colorblind_safe"})]),
                ("Applied colorblind_safe style to all graphs.", []),
            ],
        )
        assert not err5 and res5
        payload5 = _parse_tool_text(events5[0][1])
        assert payload5["ok"] is True, payload5
        assert len(payload5["result"]["graph_ids"]) == 4
        for g in api.list_graphs().values():
            assert g["color_palette"] == "okabe_ito"

        # Verify undo restores previous palette on all graphs in one batch
        undo_res = json.loads(_call_external_mcp(api, "undo_graph_action", {}))
        assert undo_res["ok"] is True and undo_res["result"]["undone"] is True
        assert api.list_graphs()[by_style["histogram"][0]]["color_palette"] == "publication_nature"

        # 6. Modify the existing scatter graph to use a logarithmic Y-axis and larger markers
        scatter_gid = by_style["scatter"][0]
        _, res6, err6, _ = _drive(
            vm,
            "Modify the existing graph to use a logarithmic Y-axis and larger markers.",
            [
                ("", [_tc("nl6", "update_graph", {"graph_id": str(scatter_gid), "ylogscale": True, "scatter_size": 160})]),
                ("Updated graph.", []),
            ],
        )
        assert not err6 and res6
        updated_scatter = api.list_graphs()[scatter_gid]
        assert updated_scatter["ylogscale"] is True
        assert updated_scatter["scatter_size"] == 160

    def test_gui_external_mcp_and_chat_produce_consistent_configs(self, graph_e2e_env):
        _, vm, api, graphs_ws, _ = graph_e2e_env

        # 1. GUI direct creation
        graphs_ws.create_plot_from_config("raman_df", {
            "df_name": "raman_df",
            "plot_style": "violin",
            "x": "Wafer",
            "y": ["FWHM"],
            "color_palette": "okabe_ito",
            "grid": True,
        })
        gui_gid = max(api.list_graphs())

        # 2. External MCP creation
        ext_text = _call_external_mcp(api, "plot_graph", {
            "df_name": "raman_df",
            "plot_style": "violin",
            "x": "Wafer",
            "y": "FWHM",
            "color_palette": "okabe_ito",
            "grid": True,
        })
        ext_gid = _parse_tool_text(ext_text)["result"]["graph_id"]

        # 3. Integrated AI Chat creation
        _, _, errs, _ = _drive(
            vm,
            "Create a violin plot of FWHM by Wafer using okabe_ito with grid.",
            [
                ("", [_tc("p3", "plot_graph", {
                    "df_name": "raman_df",
                    "plot_style": "violin",
                    "x": "Wafer",
                    "y": "FWHM",
                    "color_palette": "okabe_ito",
                    "grid": True,
                })]),
                ("Done.", []),
            ],
        )
        assert not errs
        chat_gid = max(api.list_graphs())

        all_g = api.list_graphs()
        for key in ("plot_style", "x", "y", "color_palette", "grid", "figure_theme"):
            assert all_g[gui_gid][key] == all_g[ext_gid][key] == all_g[chat_gid][key]
