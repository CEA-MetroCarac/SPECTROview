"""Unit tests for automatic wafer_size detection across MCP plotting tools."""

from __future__ import annotations

import asyncio

import pandas as pd
from mcp import ClientSession
from mcp.client._memory import InMemoryTransport

from spectroview.ai_features.agent.commands import CreatePlot, UpdatePlot
from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.mcp.server import create_mcp_server


def _mixed_wafers_df() -> pd.DataFrame:
    return pd.DataFrame([
        # 100 mm wafer (Slot 1)
        {"Slot": 1, "Filename": "w100", "X": -45.0, "Y": 0.0, "Zone": "Edge", "Strain": 1.0},
        {"Slot": 1, "Filename": "w100", "X": 0.0, "Y": 45.0, "Zone": "Edge", "Strain": 1.1},
        {"Slot": 1, "Filename": "w100", "X": 0.0, "Y": 0.0, "Zone": "Center", "Strain": 1.2},
        # 200 mm wafer (Slot 2, like wafers_NEW.maps)
        {"Slot": 2, "Filename": "w200", "X": -89.0, "Y": 0.0, "Zone": "Edge", "Strain": 2.0},
        {"Slot": 2, "Filename": "w200", "X": 0.0, "Y": 89.0, "Zone": "Edge", "Strain": 2.1},
        {"Slot": 2, "Filename": "w200", "X": 29.7, "Y": 0.0, "Zone": "Center", "Strain": 2.2},
        # 300 mm wafer (Slot 3)
        {"Slot": 3, "Filename": "w300", "X": -145.0, "Y": 0.0, "Zone": "Edge", "Strain": 3.0},
        {"Slot": 3, "Filename": "w300", "X": 0.0, "Y": 145.0, "Zone": "Edge", "Strain": 3.1},
        {"Slot": 3, "Filename": "w300", "X": 0.0, "Y": 0.0, "Zone": "Center", "Strain": 3.2},
    ])


def _call_tool(ctx: RecordingContext, tool_name: str, arguments: dict) -> str:
    async def run():
        server = create_mcp_server(ctx)
        async with InMemoryTransport(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool(tool_name, arguments)
                return res.content[0].text

    return asyncio.run(run())


class TestPlotGraphWaferAutoDiameter:
    def test_auto_detects_100_200_300_mm(self):
        df = _mixed_wafers_df()
        for slot, expected in ((1, 100.0), (2, 200.0), (3, 300.0)):
            ctx = RecordingContext(dataframes={"wafers": df}, active_name="wafers")
            _call_tool(ctx, "plot_graph", {
                "plot_style": "wafer",
                "x": "X",
                "y": "Y",
                "z": "Strain",
                "filters": [f"Slot == {slot}"],
            })
            assert len(ctx.commands) == 1
            cmd = ctx.commands[0]
            assert isinstance(cmd, CreatePlot)
            assert cmd.config["wafer_size"] == expected

    def test_plot_graphs_batch_detects_each_wafer_independently(self):
        df = _mixed_wafers_df()
        ctx = RecordingContext(dataframes={"wafers": df}, active_name="wafers")
        _call_tool(ctx, "plot_graphs", {
            "plots": [
                {"plot_style": "wafer", "x": "X", "y": "Y", "z": "Strain", "filters": ["Slot == 1"]},
                {"plot_style": "wafer", "x": "X", "y": "Y", "z": "Strain", "filters": ["Slot == 2"]},
                {"plot_style": "wafer", "x": "X", "y": "Y", "z": "Strain", "filters": ["Slot == 3"]},
            ]
        })
        assert [cmd.config["wafer_size"] for cmd in ctx.commands] == [100.0, 200.0, 300.0]

    def test_explicit_wafer_size_never_overridden(self):
        df = _mixed_wafers_df()
        # Top-level wafer_size override
        ctx1 = RecordingContext(dataframes={"wafers": df}, active_name="wafers")
        _call_tool(ctx1, "plot_graph", {
            "plot_style": "wafer",
            "x": "X",
            "y": "Y",
            "z": "Strain",
            "filters": ["Slot == 2"],
            "wafer_size": 150.0,
        })
        assert ctx1.commands[0].config["wafer_size"] == 150.0

        # Nested other_properties.wafer_size override
        ctx2 = RecordingContext(dataframes={"wafers": df}, active_name="wafers")
        _call_tool(ctx2, "plot_graph", {
            "plot_style": "wafer",
            "x": "X",
            "y": "Y",
            "z": "Strain",
            "filters": ["Slot == 2"],
            "other_properties": {"wafer_size": 300.0},
        })
        assert ctx2.commands[0].config["wafer_size"] == 300.0

    def test_zone_filter_does_not_shrink_detected_diameter(self):
        df = _mixed_wafers_df()
        ctx = RecordingContext(dataframes={"wafers": df}, active_name="wafers")
        _call_tool(ctx, "plot_graph", {
            "plot_style": "wafer",
            "x": "X",
            "y": "Y",
            "z": "Strain",
            "filters": ["Filename == 'w200'", "Zone == 'Center'"],
        })
        assert ctx.commands[0].config["wafer_size"] == 200.0

    def test_update_graph_switching_to_wafer_auto_detects_and_restyle_preserves(self):
        df = _mixed_wafers_df()
        graphs = {
            1: {
                "graph_id": 1,
                "df_name": "wafers",
                "plot_style": "scatter",
                "x": "X",
                "y": ["Y"],
                "z": "Strain",
                "filters": [{"expression": "Slot == 2", "state": True}],
                "wafer_size": 300.0,
            },
            2: {
                "graph_id": 2,
                "df_name": "wafers",
                "plot_style": "wafer",
                "x": "X",
                "y": ["Y"],
                "z": "Strain",
                "filters": [{"expression": "Slot == 2", "state": True}],
                "wafer_size": 200.0,
            },
        }
        ctx = RecordingContext(dataframes={"wafers": df}, active_name="wafers", graphs=graphs)

        _call_tool(ctx, "update_graph", {"graph_id": "1", "plot_style": "wafer"})
        assert isinstance(ctx.commands[0], UpdatePlot)
        assert ctx.commands[0].properties["wafer_size"] == 200.0

        ctx.drain()
        _call_tool(ctx, "update_graph", {"graph_id": "2", "color_palette": "viridis"})
        assert "wafer_size" not in ctx.commands[0].properties
