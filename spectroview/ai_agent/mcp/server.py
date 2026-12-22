"""spectroview/ai_agent/mcp/server.py

Model Context Protocol (MCP) Server for SPECTROview.

Exposes the operations the AI Agent may perform on the user's data as MCP
tools. The server reads and writes the application only through an
:class:`~spectroview.ai_agent.agent.ports.AppContext`, so it knows nothing about
Qt or the ViewModel and can be unit-tested against a fake context.

Graph tools do not draw anything themselves: they submit a typed
:mod:`~spectroview.ai_agent.agent.commands` object. The chat context queues it
until the agent turn ends; the external desktop context executes it through the
Qt-safe running-application facade.
"""
import json
from typing import Annotated, Any, List, Literal, Optional, Union

from mcp.server.mcpserver import MCPServer as FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from spectroview.ai_agent.agent.commands import CreatePlot, DeletePlots, UpdatePlot
from spectroview.ai_agent.agent.ports import AppContext
from spectroview.ai_agent.utils.df_summary import summarize_dataframe_columns
from spectroview.ai_agent.utils.safe_eval import evaluate_pandas_expression, format_query_result
from spectroview.application.errors import ApplicationAPIError
from spectroview.model.graphs.graph_control import (
    GraphPatch,
    GraphValidationError,
    _normalize_filters,
    graph_patch_to_dict,
    normalize_graph_patch,
)

from spectroview.model.graphs.plot_registry import validate_plot_axes
from spectroview.model.graphs.style_presets import BUILTIN_STYLE_PRESETS, get_style_preset
from spectroview.model.spectra.heatmap import infer_wafer_diameter_from_dataframe

# Spelled out rather than derived from spectroview.PLOT_STYLES: MCP builds each
# tool's JSON Schema from these annotations, so the literal must be statically
# analysable. test_ai_agent_schema.py fails if the two ever drift apart.
PlotStyle = Literal[
    "point", "scatter", "box", "bar", "line",
    "trendline", "histogram", "wafer", "2Dmap",
    "line_scatter", "step", "errorbar", "violin", "kde", "ecdf", "strip", "hist2d",
    "waterfall", "contour", "corr_matrix",
]
VALID_PLOT_STYLES = frozenset(PlotStyle.__args__)

StylePresetName = Literal[
    "spectroview_light", "spectroview_dark", "publication", "minimal",
    "classic_scientific", "presentation", "high_contrast", "grayscale",
    "colorblind_safe", "dark_presentation",
]


class SinglePlotConfig(BaseModel):
    """Specification for a single plot within a batch / recipe."""
    x: Optional[str] = Field(default=None, description="Column name for X-axis (optional for 'corr_matrix'). For spatial plots ('wafer', '2Dmap', 'contour'), this MUST be the X-coordinate column.")
    y: Optional[Union[str, List[str]]] = Field(default=None, description="Column name(s) for Y-axis (string or list of strings). Optional for 'histogram', 'kde', 'ecdf', and 'corr_matrix'.")
    plot_style: PlotStyle = Field(description="Visual style (20 supported types; call describe_graph_capabilities for details).")
    z: Optional[str] = Field(default=None, description="Grouping / colour (hue) column. For 'wafer', '2Dmap', and 'contour', the metric value.")
    style_preset: Optional[StylePresetName] = Field(default=None, description="Optional built-in style preset. OMIT unless the user explicitly asks for a named preset/theme — setting it overrides SPECTROview's default color palette.")
    filters: Optional[List[str]] = Field(default=None, description="Optional list of pandas query strings to filter data (e.g. [\"Zone != 'Edge'\", \"Slot in [2, 6, 8, 10]\"]).")
    df_name: str = Field(default="", description="Optional target DataFrame name. If empty, uses the active one.")
    grid: Optional[bool] = Field(default=None, description="Show grid lines.")
    plot_title: Optional[str] = Field(default=None, description="Custom plot title.")
    xlabel: Optional[str] = Field(default=None, description="Custom X-axis label.")
    ylabel: Optional[str] = Field(default=None, description="Custom Y-axis label.")
    zlabel: Optional[str] = Field(default=None, description="Custom Z-axis/colorbar label.")
    xmin: Optional[float] = Field(default=None, description="X-axis lower limit.")
    xmax: Optional[float] = Field(default=None, description="X-axis upper limit.")
    ymin: Optional[float] = Field(default=None, description="Y-axis lower limit.")
    ymax: Optional[float] = Field(default=None, description="Y-axis upper limit.")
    zmin: Optional[float] = Field(default=None, description="Z-axis lower limit.")
    zmax: Optional[float] = Field(default=None, description="Z-axis upper limit.")
    color_palette: Optional[str] = Field(default=None, description="Optional color palette/colormap override. OMIT unless the user explicitly requests a specific color palette or color scheme — leave unset so SPECTROview uses its default color palette for every plot style.")
    xlogscale: Optional[bool] = Field(default=None, description="Log scale on X axis.")
    ylogscale: Optional[bool] = Field(default=None, description="Log scale on Y axis.")
    scatter_size: Optional[int] = Field(default=None, description="Marker size for scatter/point.")
    hist_bins: Optional[int] = Field(default=None, description="Number of histogram bins.")
    trendline_order: Optional[int] = Field(default=None, description="Polynomial order for trendline.")
    wafer_size: Optional[float] = Field(default=None, description="Wafer diameter in mm (100, 200, or 300) for 'wafer' plots. Omit to auto-detect from the spatial X/Y coordinates.")
    other_properties: Optional[GraphPatch] = Field(default=None, description="Typed advanced graph patch.")


def _make_annotations(*, read_only=False, destructive=False, idempotent=False, open_world=False) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=read_only,
        destructive_hint=destructive,
        idempotent_hint=idempotent,
        open_world_hint=open_world,
    )


READ_ONLY = _make_annotations(read_only=True, idempotent=True)
STATE_CHANGE = _make_annotations()
STATE_REPLACE = _make_annotations(destructive=True)
FILESYSTEM_WRITE = _make_annotations(destructive=True, open_world=True)


WorkspaceName = Literal["spectra", "maps", "graphs"]

SERVER_INSTRUCTIONS = (
    "SPECTROview is a scientific spectroscopy, mapping, and data visualization application.\n"
    "CRITICAL PLOTTING RULES (MUST FOLLOW STRICTLY):\n"
    "- NEVER add decorative elements (extra annotations, watermarks, legends, spines) that the user did not request.\n"
    "- NEVER add a plot_title unless the user explicitly requests one. Leave it unset; the application generates optimal titles automatically.\n"
    "- Do NOT add grid lines unless explicitly requested (grid default is false).\n"
    "- Leave optional fields (xlabel, ylabel, zlabel, xmin, xmax, ymin, ymax, zmin, zmax, color_palette, other_properties) "
    "unset unless the user explicitly requested them. Supply only fields the user asked for.\n"
    "- NEVER set color_palette, style_preset, or call apply_graph_style unless the user explicitly asks for a specific color palette, color scheme, or style preset. Omit them so SPECTROview always uses its default color palettes across spectra, wafer/2D maps, and all other plot styles.\n"
    "- On update_graph, pass ONLY the properties the user asked to change; omitted properties keep their current value.\n"
    "- For wafer/2D maps: X MUST be the spatial X coordinate, Y MUST be spatial Y coordinate, and Z MUST be the physical metric/property.\n"
    "- Match spatial plot_style to geometry: use '2Dmap' for regular rectangular grids (geometry=2Dmap), 'wafer' ONLY for circular wafer layouts (geometry=wafer); if ambiguous, inspect metadata or ask the user.\n"
    "- For wafer plots: omit wafer_size to automatically detect 100/200/300 mm from the spatial X/Y coordinates unless the user explicitly specifies a diameter.\n"
    "- Never invent column names. Always use the exact column names from the loaded DataFrame.\n"
    "- Keep conversational responses concise: summarize actions in a single factual sentence."
)


def create_mcp_server(
    context: AppContext,
    *,
    include_application_tools: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> FastMCP:
    """Create and configure the FastMCP server with SPECTROview tools.

    Parameters
    ----------
    context:
        The application the tools operate on. Anything satisfying
        :class:`AppContext` works, including
        :class:`~spectroview.ai_agent.agent.ports.RecordingContext` in tests.
    """
    try:
        mcp = FastMCP(
            "SPECTROview",
            instructions=SERVER_INSTRUCTIONS,
            host=host,
            port=port,
            streamable_http_path="/mcp",
        )
    except TypeError:
        try:
            mcp = FastMCP("SPECTROview", instructions=SERVER_INSTRUCTIONS)
        except TypeError:
            mcp = FastMCP("SPECTROview")

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _named_props(**values) -> dict:
        """Keep only the plot properties the model actually supplied.

        Omitted arguments arrive as None and must not reach the config, or
        they would overwrite the graph's existing values with nulls.
        """
        return {k: v for k, v in values.items() if v is not None}

    def _merge_properties(advanced: Optional[Any], **named: Any) -> dict:
        """Merge the schema-complete advanced patch with common arguments.

        Named arguments win when both forms contain a field.  This keeps the
        original public MCP API backward compatible while replacing its old
        unstructured catch-all dict with the MGraph-derived ``GraphPatch``.
        """
        merged = graph_patch_to_dict(advanced)
        merged.update(_named_props(**named))
        return merged

    def _validate_filters(filters: Optional[List[Any]], df: Optional[Any]) -> Optional[str]:
        """Dry-run each filter against *df*. Returns an error message, or None if all valid."""
        if not filters or df is None:
            return None
        active_exprs = []
        for f in filters:
            expression = f.get("expression", "") if isinstance(f, dict) else f
            if isinstance(f, dict) and not f.get("state", True):
                continue
            res, error = evaluate_pandas_expression(df, expression)
            if error is not None:
                return (
                    f"Error: filter {expression!r} is invalid ({error}). Common cause: string values must be "
                    f"quoted, e.g. \"Zone == 'Edge'\" not \"Zone == Edge\"."
                )
            if isinstance(expression, str) and expression.strip():
                active_exprs.append(expression.strip())

        if active_exprs and hasattr(df, "query"):
            # Check combined active filters using normalized expressions
            norm = _normalize_filters(active_exprs)
            combined = df
            for f in norm:
                expr = f["expression"] if isinstance(f, dict) else f
                try:
                    combined = combined.query(expr)
                except Exception:
                    break
            if combined is not None and len(combined) == 0:
                return (
                    "Error: the specified filters resulted in an empty dataset (0 matching rows). "
                    "This plot was NOT created; please verify your filter conditions (e.g. use 'Slot in [2, 6, 8, 10]' "
                    "for multi-value selection)."
                )
        return None

    def _invalid_style_message(plot_style: str) -> str:
        return (f"Error: {plot_style!r} is not a valid plot_style. Valid values: "
                f"{', '.join(sorted(VALID_PLOT_STYLES))}.")

    def _application_result(method_name: str, *args: Any, **kwargs: Any) -> dict:
        """Return one predictable structured result from the application API."""
        method = getattr(context, method_name, None)
        if method is None:
            return {
                "ok": False,
                "error": {
                    "code": "APPLICATION_NOT_READY",
                    "message": "This MCP session is not attached to the running desktop application.",
                },
            }
        try:
            return {"ok": True, "result": method(*args, **kwargs)}
        except ApplicationAPIError as exc:
            return {"ok": False, "error": exc.as_dict()}
        except Exception as exc:  # keep client-visible failures actionable
            return {
                "ok": False,
                "error": {"code": "INTERNAL_ERROR", "message": str(exc)},
            }

    def _submit_command(command: Any, queued_message: str) -> str:
        """Keep chat responses stable; give desktop clients an outcome envelope."""
        try:
            outcome = context.submit(command)
        except ApplicationAPIError as exc:
            if include_application_tools:
                err = exc.as_dict()
                # Tell the LLM not to retry render failures
                if err.get("code") == "GRAPH_RENDER_FAILED":
                    err["retry"] = False
                return json.dumps({"ok": False, "error": err})
            return f"Error: {exc.message}"
        except Exception as exc:
            if include_application_tools:
                return json.dumps({
                    "ok": False,
                    "error": {"code": "INTERNAL_ERROR", "message": str(exc)},
                })
            return f"Error: {exc}"
        if include_application_tools and outcome is not None:
            def _slim_graph_outcome(data: Any) -> Any:
                if not isinstance(data, dict):
                    return data
                slim: dict[str, Any] = {}
                for k, v in data.items():
                    if k == "display_markdown":
                        continue
                    if k == "configuration" and isinstance(v, dict):
                        keep = (
                            "df_name", "plot_style", "x", "y", "z", "y2", "y3", "x2",
                            "filters", "plot_title", "xlabel", "ylabel", "zlabel",
                            "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
                            "grid", "color_palette", "style_preset",
                            "xlogscale", "ylogscale", "hist_bins", "scatter_size",
                            "trendline_order",
                        )
                        slim[k] = {
                            ck: cv for ck, cv in v.items()
                            if ck in keep and cv not in (None, "", [], {})
                        }
                    else:
                        slim[k] = v
                return slim

            if isinstance(outcome, dict) and outcome.get("image_path"):
                gid = outcome.get("graph_id")
                img_path = outcome.get("image_path")
                from pathlib import Path
                url_path = Path(img_path).as_uri()
                title = (command.config.get("plot_title") if hasattr(command, "config") else None) or f"Graph #{gid}"
                citation = f"[Graph #{gid}](spectroview://graph/{gid})"
                msg = (
                    f"Graph #{gid} successfully created in SPECTROview (cite as {citation}).\n\n"
                    f"![{title}]({url_path})\n\n"
                    f"[Open in SPECTROview](plume-spectroview://graph/{gid})"
                )
                details = _slim_graph_outcome(outcome)
                details["citation"] = citation
                return f"{msg}\n\nDetails: " + json.dumps({"ok": True, "result": details}, default=str)
            elif isinstance(outcome, dict) and outcome.get("graph_id") is not None:
                gid = outcome.get("graph_id")
                citation = f"[Graph #{gid}](spectroview://graph/{gid})"
                msg = (
                    f"Graph #{gid} successfully created in SPECTROview (cite as {citation}).\n\n"
                    f"[Open in SPECTROview](plume-spectroview://graph/{gid})"
                )
                details = _slim_graph_outcome(outcome)
                details["citation"] = citation
                return f"{msg}\n\nDetails: " + json.dumps({"ok": True, "result": details}, default=str)
            return json.dumps({"ok": True, "result": _slim_graph_outcome(outcome)}, default=str)
        return queued_message

    # -------------------------------------------------------------------------
    # Resources
    # -------------------------------------------------------------------------
    #
    # Context too bulky to push into every system prompt, fetched on demand
    # instead. The prompt always carries the cheap half — DataFrame names and
    # their column names/dtypes — so the model can never invent a column; what
    # lives here is the detail it only occasionally needs. The client reaches
    # these through the hub's `get_context` tool, since no LLM API has a native
    # notion of an MCP resource.

    @mcp.resource("spectroview://dataframes/detail")
    def dataframes_detail() -> str:
        """Sample values and a row preview for every loaded DataFrame."""
        names = context.list_dataframes()
        if not names:
            return "No DataFrames are currently loaded."

        parts: List[str] = []
        for name in names:
            df = context.get_dataframe(name)
            if df is None:
                continue
            try:
                preview = df.head(3).to_string(max_cols=8)
            except Exception:                   # noqa: BLE001
                preview = "(preview unavailable)"
            parts.append(
                f"DATAFRAME: {name!r} ({len(df)} rows, {len(df.columns)} columns)\n"
                f"  Columns:\n{summarize_dataframe_columns(df)}\n"
                f"  Preview:\n{preview}"
            )
        return "\n\n".join(parts)

    @mcp.resource("spectroview://graphs/detail")
    def graphs_detail() -> str:
        """Full configuration of every currently open graph."""
        graphs = context.list_graphs()
        if not graphs:
            return "No graphs are currently open."
        return json.dumps(
            [{"id": gid, **info} for gid, info in sorted(graphs.items())],
            indent=2, default=str,
        )

    if include_application_tools:
        @mcp.resource("spectroview://application/state")
        def application_state_resource() -> str:
            """Current workspace, selection, dataset counts, and fitting state."""
            return json.dumps(_application_result("get_application_state"), indent=2)

        @mcp.resource("spectroview://workspace/current")
        def current_workspace_resource() -> str:
            """The active workspace and its current domain selection."""
            state = {
                "workspace": _application_result("get_active_workspace"),
                "selection": _application_result("get_current_selection"),
            }
            return json.dumps(state, indent=2)

        @mcp.resource("spectroview://datasets")
        def datasets_resource() -> str:
            """Compact catalog of datasets loaded in all workspaces."""
            return json.dumps(_application_result("list_datasets"), indent=2)

        @mcp.resource("spectroview://graphs/current")
        def current_graph_resource() -> str:
            """Full configuration of the active graph."""
            return json.dumps(_application_result("get_active_graph"), indent=2)

        @mcp.resource("spectroview://fit/current")
        def current_fit_resource() -> str:
            """Fit configuration for the active spectrum or map."""
            return json.dumps(_application_result("get_fit_configuration"), indent=2)

        # Application/workspace -------------------------------------------------

        @mcp.tool(annotations=READ_ONLY)
        def get_application_state() -> dict:
            """Inspect the running SPECTROview session.

            Returns the active workspace, current selection, loaded-object
            counts, and whether a Spectra or Maps fit is in progress. Read-only.
            """
            return _application_result("get_application_state")

        @mcp.tool(annotations=READ_ONLY)
        def get_active_workspace() -> dict:
            """Return the workspace currently visible in SPECTROview. Read-only."""
            return _application_result("get_active_workspace")

        @mcp.tool(annotations=READ_ONLY)
        def get_current_selection() -> dict:
            """Return the domain selection in the active workspace. Read-only."""
            return _application_result("get_current_selection")

        # Datasets/spectra ------------------------------------------------------

        @mcp.tool(annotations=READ_ONLY)
        def list_datasets(workspace: Optional[WorkspaceName] = None) -> dict:
            """List loaded spectra, maps, and DataFrames with stable dataset IDs.

            Args:
                workspace: Optional workspace filter. Omit to list everything.
            """
            return _application_result("list_datasets", workspace)

        @mcp.tool(annotations=READ_ONLY)
        def get_dataset_info(dataset_id: str) -> dict:
            """Describe one loaded dataset without returning its full arrays.

            Args:
                dataset_id: ID from list_datasets, such as ``spectra:sample``.
            """
            return _application_result("get_dataset_info", dataset_id)

        @mcp.tool(annotations=READ_ONLY)
        def get_spectrum(
            dataset_id: str,
            spectrum: Annotated[
                Optional[Union[int, str]],
                Field(description="Zero-based row index or exact spectrum name; defaults to row 0."),
            ] = None,
            processed: bool = True,
            max_points: Annotated[int, Field(ge=2, le=10000)] = 250,
            include_fit: bool = True,
        ) -> dict:
            """Return X/Y values for one spectrum, downsampled to a safe size.

            Args:
                dataset_id: A spectra or map dataset ID from list_datasets.
                spectrum: Row index or name within a map; omit for the first row.
                processed: True for current processed arrays, false for raw arrays.
                max_points: Maximum returned X/Y samples (2 to 10000).
                include_fit: When true and processed, include baseline, bestfit, peaks, residuals, and fit params.
            """
            if include_fit is False:
                return _application_result(
                    "get_spectrum", dataset_id, spectrum, processed, max_points, include_fit=False
                )
            return _application_result(
                "get_spectrum", dataset_id, spectrum, processed, max_points
            )

        @mcp.tool(annotations=READ_ONLY)
        def get_current_spectrum(
            processed: bool = True,
            max_points: Annotated[int, Field(ge=2, le=10000)] = 250,
        ) -> dict:
            """Return the selected spectrum in the active Spectra/Maps workspace."""
            return _application_result("get_current_spectrum", processed, max_points)

        # Processing ------------------------------------------------------------

        @mcp.tool(annotations=STATE_REPLACE)
        def crop_spectrum(
            workspace: Literal["spectra", "maps"],
            xmin: float,
            xmax: float,
            apply_all: bool = False,
        ) -> dict:
            """Crop selected spectral data using SPECTROview's existing processing path.

            This changes application state. In Spectra, apply_all targets every
            checked spectrum; in Maps it targets every loaded map. Otherwise it
            targets the current selection/current map.
            """
            return _application_result(
                "crop_spectrum", workspace, xmin, xmax, apply_all
            )

        @mcp.tool(annotations=STATE_CHANGE)
        def normalize_spectrum(
            workspace: Literal["spectra", "maps"],
            factor: Annotated[Optional[float], Field(description="Finite non-zero divisor (used when mode='factor').")] = 1.0,
            apply_all: bool = False,
            mode: Literal["factor", "max"] = "factor",
        ) -> dict:
            """Divide selected intensities by a factor or maximum intensity using existing processing logic.

            This changes application state. ``apply_all`` means all checked
            spectra; for Maps those spectra are within the current map.
            """
            if mode != "factor":
                return _application_result(
                    "normalize_spectrum", workspace, factor, apply_all, mode=mode
                )
            return _application_result(
                "normalize_spectrum", workspace, factor, apply_all
            )

        @mcp.tool(annotations=STATE_REPLACE)
        def subtract_baseline(
            workspace: Literal["spectra", "maps"], apply_all: bool = False
        ) -> dict:
            """Subtract an already-configured baseline from selected spectral data.

            This changes application state and fails if a target has no baseline
            configuration. It does not invent or replace baseline parameters.
            """
            return _application_result("subtract_baseline", workspace, apply_all)

        # Fitting ---------------------------------------------------------------

        @mcp.tool(annotations=READ_ONLY)
        def get_fit_configuration(dataset_id: str = "") -> dict:
            """Return the current fit model for a spectra/map dataset. Read-only.

            Omit dataset_id to use the active selected spectrum or map.
            """
            return _application_result("get_fit_configuration", dataset_id)

        @mcp.tool(annotations=STATE_REPLACE)
        def fit_spectrum(
            workspace: Literal["spectra", "maps"],
            apply_all: bool = False,
            scope: Literal["auto", "selected", "active_map", "all"] = "auto",
            dataset_id: str = "",
            wait: bool = False,
            timeout: Annotated[float, Field(ge=1.0, le=600.0)] = 120.0,
        ) -> dict:
            """Start the existing vectorized fit engine for configured targets.

            For Maps, default scope ``auto`` fits all active pixels in the active map.
            Set ``wait=true`` to block safely until completion, or poll ``get_fit_status``.
            """
            extra = {}
            if scope != "auto":
                extra["scope"] = scope
            if dataset_id:
                extra["dataset_id"] = dataset_id
            if wait:
                extra["wait"] = wait
                extra["timeout"] = timeout
            return _application_result("fit_spectrum", workspace, apply_all, **extra)

        @mcp.tool(annotations=STATE_CHANGE)
        def get_fit_results(
            workspace: Literal["spectra", "maps"],
            collect: bool = False,
            limit: Annotated[int, Field(ge=1, le=1000)] = 100,
            offset: Annotated[int, Field(ge=0)] = 0,
            only_converged: Optional[bool] = None,
            decimals: Optional[Annotated[int, Field(ge=0, le=12)]] = None,
            send_to_graphs_as: Optional[str] = None,
        ) -> dict:
            """Return collected fit results as structured rows with optional pagination and Graph handoff.

            Args:
                workspace: Spectra or Maps.
                collect: If true, rebuild the results table from current fit arrays.
                limit: Maximum returned rows; total_rows reports the full size.
                offset: Starting row offset for pagination.
                only_converged: Filter to converged (true) or failed (false) fits.
                decimals: Optional rounding decimals when collecting.
                send_to_graphs_as: Optional DataFrame name to register in Graphs workspace.
            """
            extra = {}
            if offset:
                extra["offset"] = offset
            if only_converged is not None:
                extra["only_converged"] = only_converged
            if decimals is not None:
                extra["decimals"] = decimals
            if send_to_graphs_as:
                extra["send_to_graphs_as"] = send_to_graphs_as
            return _application_result("get_fit_results", workspace, collect, limit, **extra)

        # Graph/map inspection --------------------------------------------------

        @mcp.tool(annotations=READ_ONLY)
        def list_graphs() -> dict:
            """List every graph with its complete, typed MGraph configuration."""
            return _application_result("list_graph_configurations")

        @mcp.tool(annotations=READ_ONLY)
        def get_active_graph() -> dict:
            """Return the complete configuration of the active graph. Read-only."""
            return _application_result("get_active_graph")

        @mcp.tool(annotations=READ_ONLY)
        def get_active_map() -> dict:
            """Return configuration and selection metadata for the active map."""
            return _application_result("get_active_map")

        # Explicit filesystem write --------------------------------------------

        @mcp.tool(annotations=FILESYSTEM_WRITE)
        def export_results(
            workspace: WorkspaceName,
            output_path: str,
            overwrite: bool = False,
            df_name: str = "",
        ) -> dict:
            """Export collected fit results (or a Graphs DataFrame) to CSV or Excel.

            This writes to the local filesystem. Existing files are rejected
            unless ``overwrite=true`` is explicitly supplied; parent folders are
            never created implicitly.
            """
            if df_name:
                return _application_result(
                    "export_results", workspace, output_path, overwrite, df_name=df_name
                )
            return _application_result(
                "export_results", workspace, output_path, overwrite
            )

        @mcp.tool(annotations=STATE_CHANGE)
        def load_dataframe(file_path: str) -> str:
            """Load an Excel (.xlsx, .xls) or CSV (.csv, .tsv) file into the SPECTROview workspace.

            Args:
                file_path: Absolute local path to the data file on disk.
            """
            from pathlib import Path
            path = Path(file_path).expanduser().resolve()
            if not path.is_file():
                return f"Error: File not found: {file_path}"
            loader = getattr(context, "load_dataframes", None)
            if callable(loader):
                try:
                    loaded = loader([str(path)])
                    names = ", ".join(loaded) if loaded else path.stem
                    return f"Successfully loaded dataframe(s) into SPECTROview: {names}"
                except Exception as exc:
                    return f"Error loading dataframe from {path.name}: {exc}"
            return "Error: DataFrame loading is not supported in this context."

        @mcp.tool(annotations=READ_ONLY)
        def show_graph(graph_id: Optional[int] = None) -> str:
            """Bring the SPECTROview application window to the front and display the specified graph.

            Args:
                graph_id: Optional ID of the graph to display and activate.
            """
            shower = getattr(context, "show_graph", None)
            if callable(shower):
                try:
                    shower(graph_id)
                    target = f"Graph #{graph_id}" if graph_id is not None else "Graphs workspace"
                    return f"SPECTROview window activated and focused on {target}."
                except Exception as exc:
                    return f"Error showing graph: {exc}"
            return "Error: Window activation is not supported in this context."

        from spectroview.ai_agent.mcp.desktop_tools import register_desktop_extensions

        register_desktop_extensions(mcp, context, _application_result)

    # -------------------------------------------------------------------------
    # Tools
    # -------------------------------------------------------------------------



    @mcp.tool(annotations=READ_ONLY)
    def query_dataframe(query: str, df_name: str = "") -> str:
        """Filter or query data from the dataframe and return a summary of the result.

        Args:
            query: A pandas expression string. Simple filters use bare column names
                (e.g., "age > 30 and city == 'NY'"). Aggregations/groupby expressions
                use `df` (e.g., "df.groupby('Slot')['x'].mean().idxmax()").
            df_name: The name of the dataframe to query. If empty, uses the active one.
        """
        df = context.get_dataframe(df_name)
        if df is None:
            return f"Error: DataFrame '{df_name or context.active_dataframe_name()}' not found."

        result, error = evaluate_pandas_expression(df, query)
        if error is not None:
            return f"Error evaluating query: {error}"
        return format_query_result(result)

    def _active_map_type() -> Optional[str]:
        getter = getattr(context, "get_active_map", None)
        if not callable(getter):
            return None
        try:
            info = getter()
        except Exception:
            return None
        if isinstance(info, dict):
            mtype = info.get("map_type")
            return str(mtype) if mtype else None
        return None

    def _prepare_single_plot(d: dict) -> tuple[Optional[dict], Optional[str]]:
        x = d.get("x")
        y = d.get("y")
        plot_style = d.get("plot_style")
        z = d.get("z")
        filters = d.get("filters")
        df_name = d.get("df_name", "")
        other_properties = d.get("other_properties")
        file_path = d.get("file_path")

        if file_path:
            from pathlib import Path
            fpath = Path(file_path).expanduser().resolve()
            if fpath.is_file():
                loader = getattr(context, "load_dataframes", None)
                if callable(loader):
                    try:
                        loaded = loader([str(fpath)])
                        if not df_name and loaded:
                            df_name = loaded[0]
                    except Exception:
                        pass

        target_df_name = df_name or context.active_dataframe_name()
        target_df = context.get_dataframe(target_df_name)
        if target_df is None:
            return None, f"Error: DataFrame {target_df_name!r} not found."

        if not plot_style or plot_style not in VALID_PLOT_STYLES:
            return None, _invalid_style_message(plot_style)

        filter_error = _validate_filters(filters, target_df)
        if filter_error is not None:
            return None, filter_error

        preset_name = d.get("style_preset")
        preset_fields: dict = {}
        if preset_name:
            if preset_name not in BUILTIN_STYLE_PRESETS:
                return None, f"Error: unknown style_preset {preset_name!r}. Valid: {', '.join(BUILTIN_STYLE_PRESETS)}."
            preset_fields = get_style_preset(preset_name)

        named_keys = (
            "grid", "plot_title", "xlabel", "ylabel", "zlabel",
            "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
            "color_palette", "xlogscale", "ylogscale",
            "scatter_size", "hist_bins", "trendline_order", "wafer_size",
        )
        named = {k: d[k] for k in named_keys if k in d and d[k] is not None}
        merged_adv = _merge_properties(other_properties, **named)
        config = {**preset_fields, **merged_adv}

        y_list = y if isinstance(y, list) else ([y] if y else [])
        axis_errors = validate_plot_axes(
            plot_style,
            list(target_df.columns),
            x=x,
            y=y_list,
            z=z,
            yerr_col=config.get("yerr_col"),
            xerr_col=config.get("xerr_col"),
        )
        if axis_errors:
            return None, "Error: " + " ".join(axis_errors)

        config.update({
            "x": x,
            "y": y_list,
            "plot_style": plot_style,
            "z": z,
            "filters": filters or [],
            "df_name": target_df_name,
        })

        if plot_style == "wafer" and "wafer_size" not in config:
            norm_filters = _normalize_filters(filters)
            detected = infer_wafer_diameter_from_dataframe(
                target_df,
                x,
                y_list[0] if y_list else None,
                filters=norm_filters,
                map_type=_active_map_type(),
            )
            if detected is not None:
                config["wafer_size"] = detected

        try:
            config = normalize_graph_patch(config, dataframe=target_df)
            return config, None
        except GraphValidationError as exc:
            return None, f"Error: invalid graph configuration ({exc})."

    @mcp.tool(annotations=STATE_CHANGE)
    def plot_graphs(
        plots: Annotated[List[SinglePlotConfig], Field(
            description=(
                "Create multiple graphs simultaneously in a single tool call (recipe / batch mode). "
                "Use this whenever creating 2 or more graphs. Each item in the list specifies "
                "one graph with its own style, axes, filters, hue, and options."
            )
        )],
        recipe_name: Annotated[Optional[str], Field(
            description="Optional recipe name if the user asked to save this batch as a named recipe."
        )] = None,
    ) -> str:
        """Create multiple graphs simultaneously in a single tool call (batch / recipe mode).

        Args:
            plots: List of plot specifications to create together.
            recipe_name: Optional name for this recipe.
        """
        if not plots:
            return "Error: No plots provided in the batch. Please supply at least one plot specification."

        validated_configs = []
        errors = []
        summaries = []

        for i, item in enumerate(plots, start=1):
            item_dict = item.model_dump(exclude_unset=True) if isinstance(item, BaseModel) else dict(item)
            cfg, err = _prepare_single_plot(item_dict)
            if err is not None:
                errors.append(f"Plot {i}: {err}")
            else:
                validated_configs.append(cfg)
                style = cfg.get("plot_style", "plot")
                x_col = cfg.get("x", "")
                y_col = cfg.get("y", [])
                y_str = ", ".join(y_col) if isinstance(y_col, list) else str(y_col)
                z_col = cfg.get("z", "")
                desc = f"{style.capitalize()} ({x_col} vs {y_str}" + (f", hue={z_col}" if z_col else "") + ")"
                summaries.append(desc)

        if errors and not validated_configs:
            return "Error: None of the plots could be created:\n" + "\n".join(f"- {e}" for e in errors)

        batch_results = []
        for cfg in validated_configs:
            out = _submit_command(
                CreatePlot(cfg),
                "Queued plot",
            )
            batch_results.append(out)

        if include_application_tools:
            markdown_blocks = []
            outcomes = []
            for out in batch_results:
                if "\n\nDetails: " in out:
                    md_part, _, details_part = out.partition("\n\nDetails: ")
                    markdown_blocks.append(md_part.strip())
                    try:
                        outcomes.append(json.loads(details_part))
                    except Exception:
                        pass
                else:
                    markdown_blocks.append(out.strip())

            saved_recipe = None
            if recipe_name and callable(getattr(context, "save_plot_recipe", None)):
                recipe_res = _application_result("save_plot_recipe", recipe_name, validated_configs)
                saved_recipe = recipe_res if recipe_res.get("ok") else {"error": recipe_res.get("error")}

            display_text = f"Successfully created {len(validated_configs)} plot(s) in SPECTROview as a batch:\n\n"
            display_text += "\n\n---\n\n".join(markdown_blocks)
            if errors:
                display_text += "\n\nWarning: The following plots had errors:\n" + "\n".join(f"- {e}" for e in errors)
            payload: dict = {"ok": True, "batch": outcomes}
            if saved_recipe is not None:
                payload["saved_recipe"] = saved_recipe
            return display_text + "\n\nDetails: " + json.dumps(payload, default=str)

        msg = f"Successfully validated and queued {len(validated_configs)} plot(s) for the Graphs workspace as a batch:\n"
        msg += "\n".join(f"- Plot {i}: {s}" for i, s in enumerate(summaries, start=1))
        if errors:
            msg += "\nWarning: The following plots had errors and were not created:\n"
            msg += "\n".join(f"- {e}" for e in errors)
        if recipe_name:
            msg += f"\nRecipe: '{recipe_name}'"
        return msg

    @mcp.tool(annotations=STATE_CHANGE)
    def plot_graph(
        plot_style: PlotStyle,
        x: Optional[str] = None,
        y: Optional[Union[str, List[str]]] = None,
        file_path: Annotated[Optional[str], Field(description=(
            "Optional local path to an Excel or CSV file. If specified and the dataset "
            "is not yet loaded in SPECTROview, it will be loaded automatically before plotting."
        ))] = None,
        z: Annotated[Optional[str], Field(description=(
            "Grouping / colour column. For 'wafer', '2Dmap', and 'contour' this MUST be the metric "
            "value to visualise. For every OTHER style it is the hue: the data is split "
            "into one coloured series per distinct value of z, while x and y stay "
            "unchanged. Use z — never x — when the user says 'group by', 'colour by', "
            "'split by', 'per', or 'for each' a categorical column."))] = None,
        style_preset: Annotated[Optional[StylePresetName], Field(description=(
            "Optional built-in style preset. OMIT unless the user explicitly asks for a named preset/theme "
            "(e.g. 'publication', 'minimal', 'colorblind_safe', 'grayscale') — setting it overrides SPECTROview's default color palette."
        ))] = None,
        filters: Optional[List[str]] = None,
        df_name: str = "",
        grid: Annotated[Optional[bool], Field(description="Show grid lines. Default false — omit unless the user explicitly asks for grid lines.")] = None,
        plot_title: Annotated[Optional[str], Field(description="Custom plot title. Omit unless the user explicitly provides one.")] = None,
        xlabel: Annotated[Optional[str], Field(description="Custom X-axis label. Omit unless explicitly provided.")] = None,
        ylabel: Annotated[Optional[str], Field(description="Custom Y-axis label. Omit unless explicitly provided.")] = None,
        zlabel: Annotated[Optional[str], Field(description="Custom Z-axis/colorbar label. Omit unless explicitly provided.")] = None,
        xmin: Annotated[Optional[float], Field(description="X-axis lower limit. Omit unless the user provides a numeric value.")] = None,
        xmax: Annotated[Optional[float], Field(description="X-axis upper limit. Omit unless the user provides a numeric value.")] = None,
        ymin: Annotated[Optional[float], Field(description="Y-axis lower limit. Omit unless the user provides a numeric value.")] = None,
        ymax: Annotated[Optional[float], Field(description="Y-axis upper limit. Omit unless the user provides a numeric value.")] = None,
        zmin: Annotated[Optional[float], Field(description="Z-axis lower limit. Omit unless the user provides a numeric value.")] = None,
        zmax: Annotated[Optional[float], Field(description="Z-axis upper limit. Omit unless the user provides a numeric value.")] = None,
        color_palette: Annotated[Optional[str], Field(description="Optional color palette/colormap override. OMIT unless the user explicitly requests a specific palette or color scheme — leave unset so SPECTROview uses its default color palette automatically across wafer/2D maps, spectra, and all other plot styles.")] = None,
        xlogscale: Annotated[Optional[bool], Field(description="Log scale on the X axis. Default false.")] = None,
        ylogscale: Annotated[Optional[bool], Field(description="Log scale on the Y axis. Default false.")] = None,
        scatter_size: Annotated[Optional[int], Field(description="Marker size for scatter/point plots.")] = None,
        hist_bins: Annotated[Optional[int], Field(description="Number of histogram bins.")] = None,
        trendline_order: Annotated[Optional[int], Field(description="Polynomial order for trendline plots.")] = None,
        wafer_size: Annotated[Optional[float], Field(description="Wafer diameter in mm (100, 200, or 300) for 'wafer' plots. Omit to auto-detect from the spatial X/Y coordinates.")] = None,
        other_properties: Annotated[Optional[GraphPatch], Field(description=(
            "Typed advanced graph patch. It exposes every mutable MGraph customization, including "
            "secondary axes, ticks/spines, font and figure settings, per-series legend_properties, "
            "error bars, histogram/wafer/trendline options, annotations, axis breaks, insets, and "
            "export geometry. Supply only requested fields; explicit null clears nullable fields. "
            "Prefer the common named parameters above when one exists."
        ))] = None,
        plots: Annotated[Optional[List[SinglePlotConfig]], Field(description=(
            "Batch mode / recipe: list of plot configurations to plot simultaneously in one call. "
            "When provided, plots in this list are created simultaneously as a batch."
        ))] = None,
    ) -> str:
        """Create a new graph from a loaded DataFrame. One tool call = one graph window.

        Args:
            x: Column name for X-axis. For 'wafer' and '2Dmap', this MUST be the X-coordinate column.
            y: Column name(s) for Y-axis (can be a string or a list of strings). For 'wafer' and '2Dmap', this MUST be the Y-coordinate column, NOT the metric value.
            plot_style: The visual style.
            z: Grouping / colour (hue) column — see the parameter description. "Group by Zone" means z='Zone', NOT x='Zone'.
            filters: Optional list of pandas query strings to filter data, combined with AND. String values MUST be quoted (e.g., ["Zone == 'Edge'", "Yield > 90"]). To filter multiple allowed values for one column, use 'in': e.g. ["Slot in [2, 6, 8, 10]"], NEVER pass multiple equality filters for the same column (such as ["Slot == 2", "Slot == 6"]) which evaluate as AND and yield an empty dataset.
            df_name: Optional target DataFrame name. If empty, uses the active one.
            plots: Optional list of plot configurations to create in a single batch call.
        """
        if plots:
            return plot_graphs(plots=plots)

        d = {
            "x": x, "y": y, "plot_style": plot_style, "file_path": file_path, "z": z,
            "style_preset": style_preset,
            "filters": filters, "df_name": df_name, "grid": grid, "plot_title": plot_title,
            "xlabel": xlabel, "ylabel": ylabel, "zlabel": zlabel, "xmin": xmin, "xmax": xmax,
            "ymin": ymin, "ymax": ymax, "zmin": zmin, "zmax": zmax, "color_palette": color_palette,
            "xlogscale": xlogscale, "ylogscale": ylogscale, "scatter_size": scatter_size,
            "hist_bins": hist_bins, "trendline_order": trendline_order, "wafer_size": wafer_size,
            "other_properties": other_properties,
        }
        config, err = _prepare_single_plot(d)
        if err is not None:
            return f"{err} This plot was NOT created; please retry."

        return _submit_command(
            CreatePlot(config),
            "Plot configuration successfully validated and queued for the Graphs workspace.",
        )

    @mcp.tool(annotations=READ_ONLY)
    def get_statistics(columns: List[str], df_name: str = "") -> str:
        """Compute descriptive statistics for specified columns.

        Args:
            columns: List of column names to compute statistics for.
            df_name: Optional target DataFrame name. If empty, uses the active one.
        """
        df = context.get_dataframe(df_name)
        if df is None:
            return f"Error: DataFrame '{df_name or context.active_dataframe_name()}' not found."

        valid_cols = [c for c in columns if c in df.columns]
        if not valid_cols:
            return "Error: None of the requested columns exist in the DataFrame."

        try:
            return f"Statistics:\n{df[valid_cols].describe().to_string()}"
        except Exception as e:
            return f"Error computing statistics: {e}"

    @mcp.tool(annotations=STATE_CHANGE)
    def update_graph(
        graph_id: str,
        x: Annotated[Optional[str], Field(description=(
            "New X-axis column. Omit to keep the graph's current X axis — only pass "
            "this when the user explicitly asks to change what is on the X axis."))] = None,
        y: Optional[Union[str, List[str]]] = None,
        plot_style: Optional[PlotStyle] = None,
        z: Annotated[Optional[str], Field(description=(
            "Grouping / colour (hue) column. Setting z splits the EXISTING plot into one "
            "coloured series per distinct value, leaving x and y as they are. 'Group the "
            "data by Zone' means z='Zone' and x untouched — it does NOT mean x='Zone'."))] = None,
        filters: Optional[List[str]] = None,
        grid: Annotated[Optional[bool], Field(description="Show grid lines.")] = None,
        plot_title: Annotated[Optional[str], Field(description="Custom plot title.")] = None,
        xlabel: Annotated[Optional[str], Field(description="Custom X-axis label.")] = None,
        ylabel: Annotated[Optional[str], Field(description="Custom Y-axis label.")] = None,
        zlabel: Annotated[Optional[str], Field(description="Custom Z-axis/colorbar label.")] = None,
        xmin: Annotated[Optional[float], Field(description="X-axis lower limit.")] = None,
        xmax: Annotated[Optional[float], Field(description="X-axis upper limit.")] = None,
        ymin: Annotated[Optional[float], Field(description="Y-axis lower limit.")] = None,
        ymax: Annotated[Optional[float], Field(description="Y-axis upper limit.")] = None,
        zmin: Annotated[Optional[float], Field(description="Z-axis lower limit.")] = None,
        zmax: Annotated[Optional[float], Field(description="Z-axis upper limit.")] = None,
        color_palette: Annotated[Optional[str], Field(description="Optional color palette/colormap override. OMIT unless the user explicitly asks to change the color palette or color scheme.")] = None,
        xlogscale: Annotated[Optional[bool], Field(description="Log scale on the X axis.")] = None,
        ylogscale: Annotated[Optional[bool], Field(description="Log scale on the Y axis.")] = None,
        scatter_size: Annotated[Optional[int], Field(description="Marker size for scatter/point plots.")] = None,
        hist_bins: Annotated[Optional[int], Field(description="Number of histogram bins.")] = None,
        trendline_order: Annotated[Optional[int], Field(description="Polynomial order for trendline plots.")] = None,
        wafer_size: Annotated[Optional[float], Field(description="Wafer diameter in mm (100, 200, or 300) for 'wafer' plots. Omit to keep the current value (or auto-detect when switching to plot_style='wafer').")] = None,
        style_preset: Annotated[Optional[StylePresetName], Field(description="Optional built-in style preset. OMIT unless the user explicitly asks to apply a named style preset or color scheme.")] = None,
        other_properties: Annotated[Optional[GraphPatch], Field(description=(
            "Typed partial graph patch exposing every mutable Graph workspace property. Use it for "
            "advanced or multi-property changes; omitted fields are preserved and explicit null clears "
            "nullable values. Prefer common named parameters when available."
        ))] = None,
    ) -> str:
        """Update an existing graph by ID.

        Pass ONLY the properties the user asked to change. Every argument you omit
        keeps its current value; every argument you pass overwrites it. Re-sending an
        axis the user never mentioned is the most common way this tool goes wrong.

        Args:
            graph_id: The ID of the graph to update (e.g., '1', '2') or 'all' to update all open graphs.
            x: New X-axis column — omit unless the user asked to change the X axis.
            y: Optional new column name(s) for Y-axis (string or list of strings).
            plot_style: Optional new style of the plot.
            z: Grouping / colour (hue) column — see the parameter description. "Group by Zone" means z='Zone' with x left alone.
            filters: Optional new list of pandas query strings to filter data. To keep existing filters while adding new ones, you MUST include the existing filters in this list. String values MUST be quoted (e.g., ["Zone == 'Edge'"]).
        """
        if plot_style is not None and plot_style not in VALID_PLOT_STYLES:
            return _invalid_style_message(plot_style) + " This update was NOT applied; please retry."

        merged_adv = _merge_properties(
            other_properties,
            grid=grid, plot_title=plot_title, xlabel=xlabel, ylabel=ylabel, zlabel=zlabel,
            xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax,
            color_palette=color_palette, xlogscale=xlogscale, ylogscale=ylogscale,
            scatter_size=scatter_size, hist_bins=hist_bins, trendline_order=trendline_order,
            wafer_size=wafer_size,
        )
        preset_fields = get_style_preset(style_preset) if style_preset else {}
        update_props = {**preset_fields, **merged_adv}
        if x is not None:
            update_props["x"] = x
        if y is not None:
            update_props["y"] = y if isinstance(y, list) else [y]
        if plot_style is not None:
            update_props["plot_style"] = plot_style
        if z is not None:
            update_props["z"] = z
        if filters is not None:
            update_props["filters"] = filters

        if not update_props:
            return "Error: no graph properties were supplied; nothing was queued."

        graph_key = str(graph_id).strip().lower()
        graphs = context.list_graphs()
        if graph_key == "all":
            targets = sorted(graphs.items())
            if not targets:
                return "Error: no graphs are currently open; nothing was queued."
        else:
            try:
                graph_number = int(graph_id)
            except (TypeError, ValueError):
                return "Error: graph_id must be a numeric graph ID or 'all'; nothing was queued."
            if graph_number not in graphs:
                return f"Error: graph {graph_number} is not open; nothing was queued."
            targets = [(graph_number, graphs[graph_number])]

        normalized_by_target = []
        active_mtype = _active_map_type() if update_props.get("plot_style") == "wafer" and "wafer_size" not in update_props else None
        for target_id, current in targets:
            df_key = update_props.get("df_name", current.get("df_name", current.get("df", "")))
            target_df = context.get_dataframe(df_key)
            filter_error = _validate_filters(update_props.get("filters"), target_df)
            if filter_error is not None:
                return f"{filter_error} This update was NOT applied; please fix the filter and retry."
            target_patch = dict(update_props)
            if (
                target_patch.get("plot_style") == "wafer"
                and "wafer_size" not in target_patch
                and current.get("plot_style", current.get("style")) != "wafer"
                and target_df is not None
            ):
                eff_x = target_patch.get("x") if "x" in target_patch else current.get("x")
                eff_y = target_patch.get("y") if "y" in target_patch else current.get("y")
                eff_y0 = eff_y[0] if isinstance(eff_y, list) and eff_y else eff_y
                raw_filters = target_patch.get("filters") if "filters" in target_patch else current.get("filters")
                try:
                    eff_filters = _normalize_filters(raw_filters)
                except GraphValidationError:
                    eff_filters = None
                detected = infer_wafer_diameter_from_dataframe(
                    target_df,
                    eff_x,
                    eff_y0,
                    filters=eff_filters,
                    map_type=active_mtype,
                )
                if detected is not None:
                    target_patch["wafer_size"] = detected
            try:
                normalized_by_target.append(normalize_graph_patch(
                    target_patch,
                    current=current,
                    dataframe=target_df,
                ))
            except GraphValidationError as exc:
                return (
                    f"Error: update is invalid for graph {target_id} ({exc}). "
                    "No graphs were updated; please correct the properties and retry."
                )

        # If updating 'all' yielded distinct auto-detected wafer sizes per
        # target, submit one UpdatePlot per target; otherwise keep one patch.
        distinct_wafer_sizes = {p.get("wafer_size") for p in normalized_by_target}
        if graph_key == "all" and len(targets) > 1 and len(distinct_wafer_sizes) > 1:
            results = [
                _submit_command(
                    UpdatePlot(graph_id=str(tid), properties=patch),
                    f"Update for graph {tid} successfully validated and queued for the Graphs workspace.",
                )
                for (tid, _), patch in zip(targets, normalized_by_target)
            ]
            return results[-1] if include_application_tools else (
                f"Update for {len(targets)} graphs successfully validated and queued for the Graphs workspace."
            )

        # One queued patch is sufficient when every target normalized to the
        # same values (the usual case).  Context-specific legend resets are
        # deterministic and have the same shape across targets.
        update_props = normalized_by_target[0]

        return _submit_command(
            UpdatePlot(graph_id=graph_id, properties=update_props),
            f"Update for graph {graph_id} successfully validated and queued for the Graphs workspace.",
        )

    @mcp.tool(annotations=STATE_REPLACE)
    def delete_graph(delete_all: bool = False, graph_ids: Optional[List[int]] = None) -> str:
        """Delete/close specific graphs or all graphs.

        Args:
            delete_all: If true, closes all graphs except any IDs listed in graph_ids.
            graph_ids: IDs to close, or IDs to preserve when delete_all is true.
        """
        return _submit_command(
            DeletePlots(delete_all=delete_all, graph_ids=graph_ids or []),
            "Delete command sent to UI successfully.",
        )

    return mcp


def create_desktop_mcp_server(
    context: AppContext, *, host: str = "127.0.0.1", port: int = 8765
) -> FastMCP:
    """Create the full desktop MCP server shared by external clients and AI Chat.

    Both trusted local external MCP clients and the integrated AI Chat
    (configured in ``spectroview/ai_agent/config/servers.yaml``) connect to
    this same server factory backed by ``SpectroviewApplicationAPI``. The
    compact 6-tool profile (``create_mcp_server(..., include_application_tools=False)``)
    remains available for standalone DataFrame unit tests.
    """
    return create_mcp_server(
        context,
        include_application_tools=True,
        host=host,
        port=port,
    )
