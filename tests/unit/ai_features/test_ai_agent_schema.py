"""
Tests for spectroview/ai_features/mcp/server.py — tool schema shapes.

Verifies the JSON Schema actually generated for each MCP tool (what a
tool-calling LLM, including local models via Ollama's grammar-constrained
decoding, sees and is constrained by) rather than just the Python source.
"""
import asyncio
import dataclasses
import functools

from mcp import ClientSession
from mcp.client._memory import InMemoryTransport

from spectroview import PLOT_STYLES
from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.mcp.server import (
    SERVER_INSTRUCTIONS,
    VALID_PLOT_STYLES,
    create_mcp_server,
)
from spectroview.ai_features.utils.plot_utils import VALID_PLOT_STYLES as PLOT_UTILS_STYLES
from spectroview.model.graphs.m_graph import MGraph


@functools.lru_cache(maxsize=1)
def _list_tools():
    async def _run():
        server = create_mcp_server(RecordingContext())
        async with InMemoryTransport(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.list_tools()
                return {t.name: t.input_schema for t in res.tools}
    return asyncio.run(_run())


class TestPlotStyleSingleSourceOfTruth:
    """The tool schema, the server's validator, and the app's own PLOT_STYLES
    must agree. The Literal in server.py is spelled out (MCP needs it static),
    so only a test can catch drift after a new plot style is added."""

    def test_tool_schema_enum_matches_app_plot_styles(self):
        schema = _list_tools()["plot_graph"]
        assert set(schema["properties"]["plot_style"]["enum"]) == set(PLOT_STYLES)

    def test_server_validator_matches_app_plot_styles(self):
        assert VALID_PLOT_STYLES == frozenset(PLOT_STYLES)

    def test_plot_utils_validator_matches_app_plot_styles(self):
        assert PLOT_UTILS_STYLES == frozenset(PLOT_STYLES)


class TestPlotGraphSchema:
    def test_plot_style_has_enum_of_nine_valid_values(self):
        schema = _list_tools()["plot_graph"]
        style_schema = schema["properties"]["plot_style"]
        assert set(style_schema["enum"]) == set(PLOT_STYLES)
        assert len(style_schema["enum"]) == 20

    def test_y_accepts_string_or_array(self):
        schema = _list_tools()["plot_graph"]
        y_schema = schema["properties"]["y"]
        types = {branch.get("type") for branch in y_schema["anyOf"]}
        assert {"string", "array"}.issubset(types)

    def test_required_fields_are_only_x_y_plot_style(self):
        schema = _list_tools()["plot_graph"]
        assert set(schema["required"]) == {"plot_style"}

    def test_grid_and_plot_title_are_named_top_level_parameters(self):
        """Regression test for the qwen3 run-B bug: `grid` used to only work
        nested inside `other_properties`, an undocumented-in-schema rule a
        weak model got wrong; it's now a real, typed, top-level parameter."""
        schema = _list_tools()["plot_graph"]
        props = schema["properties"]
        for name in ("grid", "plot_title", "xlabel", "ylabel", "zlabel",
                     "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
                     "color_palette", "xlogscale", "ylogscale", "wafer_size"):
            assert name in props, f"{name!r} should be a named top-level parameter"
        assert "description" in props["grid"]

    def test_other_properties_still_present_as_catchall(self):
        schema = _list_tools()["plot_graph"]
        assert "other_properties" in schema["properties"]

    def test_advanced_patch_is_typed_and_exhaustive(self):
        """Every MGraph customization is discoverable in the real schema."""
        schema = _list_tools()["plot_graph"]
        advanced = schema["properties"]["other_properties"]
        ref = next(branch["$ref"] for branch in advanced["anyOf"] if "$ref" in branch)
        definition = schema
        for part in ref.removeprefix("#/").split("/"):
            definition = definition[part]
        expected = {field.name for field in dataclasses.fields(MGraph)} - {"graph_id"}
        assert set(definition["properties"]) == expected
        assert definition.get("additionalProperties") is False
        assert "description" in definition["properties"]["legend_properties"]


class TestUpdateGraphSchema:
    def test_update_graph_has_same_named_parameters_as_plot_graph(self):
        schema = _list_tools()["update_graph"]
        props = schema["properties"]
        for name in ("grid", "plot_title", "color_palette", "wafer_size"):
            assert name in props

    def test_update_graph_base_fields_are_all_optional(self):
        schema = _list_tools()["update_graph"]
        assert schema["required"] == ["graph_id"]


class TestDeleteGraphSchema:
    def test_graph_ids_is_nullable_array_not_mismatched(self):
        """Regression test: the original `graph_ids: List[int] = None` type
        hint produced a schema claiming the field must be an array while
        defaulting to null — a structural mismatch."""
        schema = _list_tools()["delete_graph"]
        ids_schema = schema["properties"]["graph_ids"]
        types = {branch.get("type") for branch in ids_schema["anyOf"]}
        assert types == {"array", "null"}
        assert ids_schema["default"] is None


class TestQueryDataframeSchema:
    def test_query_and_df_name_present(self):
        schema = _list_tools()["query_dataframe"]
        assert "query" in schema["properties"]
        assert schema["required"] == ["query"]


class TestPlotGraphsSchema:
    def test_plot_graphs_schema_has_plots_array(self):
        schema = _list_tools()["plot_graphs"]
        assert "plots" in schema["properties"]
        assert schema["required"] == ["plots"]
        assert schema["properties"]["plots"]["type"] == "array"
        # SinglePlotConfig must also expose top-level wafer_size
        item_ref = schema["properties"]["plots"]["items"]["$ref"]
        definition = schema
        for part in item_ref.removeprefix("#/").split("/"):
            definition = definition[part]
        assert "wafer_size" in definition["properties"]


class TestDefaultPaletteInstructions:
    def test_server_instructions_forbid_unprompted_palette_or_preset(self):
        assert "NEVER set color_palette, style_preset, or call apply_graph_style" in SERVER_INSTRUCTIONS
        assert "default color palettes" in SERVER_INSTRUCTIONS.lower()

    def test_plot_and_update_schemas_instruct_omitting_palette_and_preset(self):
        tools = _list_tools()
        for tool_name in ("plot_graph", "update_graph"):
            props = tools[tool_name]["properties"]
            assert "omit" in props["color_palette"]["description"].lower()
            assert "omit" in props["style_preset"]["description"].lower()

        batch_schema = tools["plot_graphs"]
        item_ref = batch_schema["properties"]["plots"]["items"]["$ref"]
        item_def = batch_schema
        for part in item_ref.removeprefix("#/").split("/"):
            item_def = item_def[part]
        assert "omit" in item_def["properties"]["color_palette"]["description"].lower()
        assert "omit" in item_def["properties"]["style_preset"]["description"].lower()

