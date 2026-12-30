"""Discovery, validation, resources, and errors for the full desktop profile."""

import asyncio
import functools
import json

from mcp import ClientSession
from mcp.client._memory import InMemoryTransport

from spectroview.ai_features.agent.ports import RecordingContext
from spectroview.ai_features.mcp.server import create_desktop_mcp_server, create_mcp_server
from spectroview.application.errors import ApplicationAPIError


class DesktopContext(RecordingContext):
    def get_application_state(self):
        return {"ready": True, "active_workspace": "spectra"}

    def get_active_workspace(self):
        return {"name": "spectra", "index": 0}

    def get_current_selection(self):
        return {"workspace": "spectra", "spectrum_names": ["sample"]}

    def list_datasets(self, workspace=None):
        return [{"dataset_id": "spectra:sample", "workspace": "spectra"}]

    def get_dataset_info(self, dataset_id):
        return {"dataset_id": dataset_id, "point_count": 3}

    def get_spectrum(self, dataset_id, spectrum=None, processed=True, max_points=1000):
        if dataset_id == "spectra:missing":
            raise ApplicationAPIError("DATASET_NOT_FOUND", "Dataset is not loaded.")
        return {"dataset_id": dataset_id, "x": [1, 2, 3], "y": [4, 5, 6]}

    def get_current_spectrum(self, processed=True, max_points=1000):
        return self.get_spectrum("spectra:sample", None, processed, max_points)

    def get_fit_configuration(self, dataset_id=""):
        return {"dataset_id": dataset_id or "spectra:sample", "configuration": {}}

    def get_active_graph(self):
        raise ApplicationAPIError("NO_ACTIVE_GRAPH", "No graph is active.")

    def list_graph_configurations(self):
        return []

    def get_active_map(self):
        raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")


async def _catalog(full=True):
    server = (create_desktop_mcp_server(DesktopContext()) if full
              else create_mcp_server(DesktopContext()))
    async with InMemoryTransport(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            resources = (await session.list_resources()).resources
            return tools, resources


@functools.lru_cache(maxsize=2)
def _cached_catalog(full: bool = True):
    return asyncio.run(_catalog(full=full))


def _call(tool_name, arguments):
    async def run():
        server = create_desktop_mcp_server(DesktopContext())
        async with InMemoryTransport(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(tool_name, arguments)
    return asyncio.run(run())


def _json_result(result):
    return json.loads(result.content[0].text)


class TestDiscoveryAndSchemas:
    def test_full_profile_exposes_high_value_capabilities(self):
        tools, resources = _cached_catalog()
        names = {tool.name for tool in tools}
        assert {
            "get_application_state", "list_datasets", "get_spectrum",
            "crop_spectrum", "fit_spectrum", "list_graphs", "export_results",
            "plot_graph", "plot_graphs", "update_graph",
        } <= names
        assert {str(resource.uri) for resource in resources} >= {
            "spectroview://application/state", "spectroview://workspace/current",
            "spectroview://datasets", "spectroview://graphs/current",
            "spectroview://fit/current",
        }

    def test_internal_chat_profile_stays_compact(self):
        tools, _ = _cached_catalog(full=False)
        assert {tool.name for tool in tools} == {
            "query_dataframe", "plot_graph", "plot_graphs", "get_statistics", "update_graph", "delete_graph"
        }

    def test_workspace_and_limits_are_typed(self):
        tools, _ = _cached_catalog()
        schemas = {tool.name: tool.input_schema for tool in tools}
        assert set(schemas["fit_spectrum"]["properties"]["workspace"]["enum"]) == {
            "spectra", "maps"
        }
        assert schemas["get_spectrum"]["properties"]["max_points"]["minimum"] == 2
        assert schemas["get_spectrum"]["properties"]["max_points"]["maximum"] == 10000
        assert schemas["export_results"]["properties"]["overwrite"]["default"] is False

    def test_permission_hints_distinguish_reads_mutations_and_filesystem_writes(self):
        tools, _ = _cached_catalog()
        catalog = {tool.name: tool for tool in tools}
        assert catalog["get_application_state"].annotations.read_only_hint is True
        assert catalog["crop_spectrum"].annotations.destructive_hint is True
        assert catalog["plot_graph"].annotations.read_only_hint is False
        assert catalog["export_results"].annotations.open_world_hint is True
        assert catalog["delete_graph"].annotations.destructive_hint is True


class TestCallsAndErrors:
    def test_valid_call_returns_predictable_envelope(self):
        payload = _json_result(_call("get_application_state", {}))
        assert payload == {
            "ok": True,
            "result": {"ready": True, "active_workspace": "spectra"},
        }

    def test_domain_error_uses_stable_code(self):
        payload = _json_result(_call(
            "get_spectrum", {"dataset_id": "spectra:missing"}
        ))
        assert payload["ok"] is False
        assert payload["error"]["code"] == "DATASET_NOT_FOUND"

    def test_no_active_graph_is_a_structured_error(self):
        payload = _json_result(_call("get_active_graph", {}))
        assert payload["error"]["code"] == "NO_ACTIVE_GRAPH"

    def test_invalid_schema_arguments_are_rejected_by_mcp(self):
        result = _call("get_spectrum", {
            "dataset_id": "spectra:sample", "max_points": 1
        })
        assert result.is_error is True

    def test_application_state_resource_is_readable(self):
        async def run():
            server = create_desktop_mcp_server(DesktopContext())
            async with InMemoryTransport(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.read_resource("spectroview://application/state")
                    return json.loads(result.contents[0].text)

        payload = asyncio.run(run())
        assert payload["ok"] is True
        assert payload["result"]["ready"] is True

    def test_extended_tools_resources_and_prompts_registered(self):
        async def run():
            server = create_desktop_mcp_server(DesktopContext())
            async with InMemoryTransport(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = {t.name for t in (await session.list_tools()).tools}
                    resources = {str(r.uri) for r in (await session.list_resources()).resources}
                    prompts = {p.name for p in (await session.list_prompts()).prompts}
                    return tools, resources, prompts

        tools, resources, prompts = asyncio.run(run())
        assert {
            "set_active_workspace", "load_files", "select_spectra", "select_map",
            "select_dataframe", "list_spectra", "set_spectra_active",
            "extract_map_spectra", "remove_dataset", "clear_workspace",
            "save_workspace", "export_spectral_data", "convert_renishaw_map",
            "configure_baseline", "apply_x_correction", "reset_preprocessing",
            "detect_peaks", "list_fitting_models", "set_fit_configuration",
            "delete_peaks", "list_fit_model_templates", "load_fit_model_template",
            "save_fit_model_template", "get_fit_status", "cancel_fit",
            "enrich_fit_results", "send_results_to_graphs",
            "analyze_dataframe", "transform_dataframe", "run_pca", "run_nmf",
            "compute_spectral_parameters", "get_map_heatmap", "extract_map_profile",
            "spectroscopy_calculator", "duplicate_graph", "undo_graph_action",
            "redo_graph_action", "export_graph", "compose_multipanel_figure",
            "list_graph_styles_and_recipes", "apply_graph_style",
            "save_graph_style_template", "save_plot_recipe", "apply_plot_recipe",
        } <= tools
        assert {
            "spectroview://capabilities",
            "spectroview://fit/results",
            "spectroview://styles_and_recipes",
        } <= resources
        assert {
            "spectrum_fitting_workflow",
            "hyperspectral_map_workflow",
            "publication_plotting_workflow",
        } <= prompts

    def test_plot_validation_rejects_missing_z_for_spatial_and_missing_y_for_line(self):
        import pandas as pd

        class _PlotCtx(DesktopContext):
            def list_dataframes(self):
                return ["df"]

            def active_dataframe_name(self):
                return "df"

            def get_dataframe(self, name=""):
                return pd.DataFrame({"X": [0, 1], "Y": [0, 1], "Z": [5, 6]})

        async def run():
            server = create_mcp_server(_PlotCtx(), include_application_tools=True)
            async with InMemoryTransport(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    r1 = await session.call_tool("plot_graph", {"x": "X", "y": "Y", "plot_style": "wafer"})
                    r2 = await session.call_tool("plot_graph", {"x": "X", "y": "", "plot_style": "line"})
                    return r1.content[0].text, r2.content[0].text

        t1, t2 = asyncio.run(run())
        assert "requires 'z'" in t1
        assert "requires 'y'" in t2
