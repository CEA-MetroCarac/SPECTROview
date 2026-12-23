"""Desktop-only MCP tools, resources, and workflow prompts for SPECTROview.

Kept in a dedicated module so ``spectroview/ai_agent/mcp/server.py`` remains
readable and the compact internal AI Chat MCP profile (``include_application_tools=False``)
stays strictly unchanged.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Union

from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field


def _ann(*, read_only=False, destructive=False, idempotent=False, open_world=False) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=read_only,
        destructive_hint=destructive,
        idempotent_hint=idempotent,
        open_world_hint=open_world,
    )


READ_ONLY = _ann(read_only=True, idempotent=True)
STATE_CHANGE = _ann()
STATE_REPLACE = _ann(destructive=True)
FILESYSTEM_WRITE = _ann(destructive=True, open_world=True)

WorkspaceName = Literal["spectra", "maps", "graphs"]
SpectralWorkspace = Literal["spectra", "maps"]
BaselineMode = Literal[
    "arpls", "airpls", "asls", "modpoly", "sonneveld_vesser", "Linear", "Polynomial"
]
PeakModelName = Literal[
    "Lorentzian",
    "Gaussian",
    "PseudoVoigt",
    "GaussianAsym",
    "LorentzianAsym",
    "Fano",
    "DecaySingleExp",
    "DecayBiExp",
]
ExportFormat = Literal["png", "tiff", "svg", "pdf", "eps"]
LabelStyle = Literal["a, b, c, ...", "A, B, C, ...", "i, ii, iii, ...", "1, 2, 3, ..."]


class SpatialRegionSpec(BaseModel):
    """Optional bounding box, wafer zone, or quadrant filter for map spectra."""

    model_config = ConfigDict(extra="forbid")

    xmin: Optional[float] = Field(default=None, description="Minimum X coordinate.")
    xmax: Optional[float] = Field(default=None, description="Maximum X coordinate.")
    ymin: Optional[float] = Field(default=None, description="Minimum Y coordinate.")
    ymax: Optional[float] = Field(default=None, description="Maximum Y coordinate.")
    zone: Optional[Literal["center", "mid", "edge"]] = Field(
        default=None, description="Radial wafer zone filter: center, mid, or edge."
    )
    quadrant: Optional[Literal["Q1", "Q2", "Q3", "Q4"]] = Field(
        default=None, description="Cartesian quadrant filter: Q1, Q2, Q3, or Q4."
    )


class ParamHintSpec(BaseModel):
    """Initial guess, bounds, vary flag, or constraint expression for one peak parameter."""

    model_config = ConfigDict(extra="forbid")

    value: Optional[float] = Field(default=None, description="Initial parameter value.")
    min: Optional[float] = Field(default=None, description="Lower bound.")
    max: Optional[float] = Field(default=None, description="Upper bound.")
    vary: Optional[bool] = Field(default=None, description="False to fix the parameter.")
    expr: Optional[str] = Field(default=None, description="Optional algebraic constraint expression.")


class PeakSpec(BaseModel):
    """Specification for one peak/decay component in a VBF fit model."""

    model_config = ConfigDict(extra="forbid")

    model: PeakModelName = Field(default="Lorentzian", description="Line shape or decay model.")
    x0: float = Field(description="Initial peak center (or nominal position for decay models).")
    amplitude: Optional[float] = Field(default=None, description="Initial peak amplitude.")
    fwhm: Optional[float] = Field(default=None, description="Initial FWHM.")
    min_fwhm: float = Field(default=0.5, description="Minimum allowed FWHM.")
    max_fwhm: float = Field(default=100.0, description="Maximum allowed FWHM.")
    max_shift: float = Field(default=50.0, description="Maximum allowed shift from x0.")
    label: Optional[str] = Field(default=None, description="Optional display label for this peak.")
    params: Optional[Dict[str, ParamHintSpec]] = Field(
        default=None, description="Per-parameter overrides (value, min, max, vary, expr)."
    )


class BaselineSpec(BaseModel):
    """Baseline specification embedded inside a fit model."""

    model_config = ConfigDict(extra="forbid")

    mode: BaselineMode = Field(description="Baseline algorithm.")
    coef: float = Field(default=5.0, description="Smoothing exponent (10**coef) or iteration count.")
    order_max: int = Field(default=3, description="Polynomial order.")
    sigma: float = Field(default=3.0, description="Gaussian smoothing sigma for anchor points.")
    points: Optional[List[List[float]]] = Field(
        default=None, description="Anchor points [[x1, ...], [y1, ...]] for Linear/Polynomial."
    )
    attached: bool = Field(default=True, description="Snap manual points onto the smoothed curve.")
    is_subtracted: bool = Field(
        default=True,
        description="Subtract baseline before fitting (default true; set false only to preview without subtracting).",
    )


class FitParamsSpec(BaseModel):
    """Optimizer control options for the Vectorized Batch Fit engine."""

    model_config = ConfigDict(extra="forbid")

    fit_method: Optional[str] = Field(default=None, description="Optimizer method (default leastsq).")
    max_nfev: Optional[int] = Field(default=None, ge=10, le=100000, description="Max function evaluations.")
    ftol: Optional[float] = Field(default=None, gt=0, description="Relative cost tolerance.")
    xtol: Optional[float] = Field(default=None, gt=0, description="Relative step tolerance.")
    default_fwhm: Optional[float] = Field(default=None, gt=0, description="Default initial FWHM for peaks.")


def register_desktop_extensions(
    mcp: Any,
    context: Any,
    application_result: Callable[..., dict],
) -> None:
    """Register extended desktop tools, resources, and workflow prompts on *mcp*."""

    # ------------------------------------------------------------------
    # Additional resources
    # ------------------------------------------------------------------

    @mcp.resource("spectroview://capabilities")
    def capabilities_resource() -> str:
        """Complete inventory of plot styles, style presets, palettes, fitting models, baseline modes, and export presets."""
        from spectroview import PLOT_STYLES
        from spectroview.model.graphs.plot_registry import plot_capabilities_catalog
        from spectroview.model.graphs.style_presets import ALL_PALETTES, DISCRETE_PALETTES, list_style_presets
        from spectroview.model.spectra.spectral_parameters import SPECTRAL_PARAMETERS

        fitting = application_result("list_fitting_models")
        styles = application_result("list_graph_styles_and_recipes")
        return json.dumps(
            {
                "plot_styles": list(PLOT_STYLES),
                "plot_capabilities": plot_capabilities_catalog(),
                "style_presets": list_style_presets(),
                "color_palettes": {
                    "all": list(ALL_PALETTES),
                    "discrete": list(DISCRETE_PALETTES.keys()),
                },
                "spectral_parameters": list(SPECTRAL_PARAMETERS),
                "fitting": fitting.get("result") if fitting.get("ok") else fitting,
                "styles_and_recipes": styles.get("result") if styles.get("ok") else styles,
            },
            indent=2,
            default=str,
        )

    @mcp.resource("spectroview://fit/results")
    def fit_results_resource() -> str:
        """Summary preview of collected fit results in Spectra and Maps workspaces."""
        return json.dumps(
            {
                "spectra": application_result("get_fit_results", "spectra", False, 5),
                "maps": application_result("get_fit_results", "maps", False, 5),
            },
            indent=2,
            default=str,
        )

    @mcp.resource("spectroview://styles_and_recipes")
    def styles_and_recipes_resource() -> str:
        """Available graph style templates, plot recipes, and publication export presets."""
        return json.dumps(application_result("list_graph_styles_and_recipes"), indent=2, default=str)

    @mcp.resource("spectroview://skills")
    def skills_catalog_resource() -> str:
        """Catalog of enabled built-in and user-defined SPECTROview domain skills."""
        from spectroview.ai_agent.m_skill_registry import SkillRegistry

        registry = getattr(context, "skill_registry", None) or SkillRegistry.from_settings()
        registry.sync_from_settings()
        skills = [s.to_summary_dict() for s in registry.list_skills()]
        return json.dumps(
            {"ok": True, "result": {"count": len(skills), "skills": skills}},
            indent=2,
            ensure_ascii=False,
        )

    # ------------------------------------------------------------------
    # Workflow prompts
    # ------------------------------------------------------------------

    @mcp.prompt()
    def spectrum_fitting_workflow(file_path: str = "", peak_hint_x0: str = "") -> str:
        """Step-by-step workflow for loading, preprocessing, fitting, and reporting a single spectrum."""
        return (
            "Execute a complete single-spectrum fitting workflow in SPECTROview using MCP tools:\n"
            f"1. Load data with load_files(workspace='spectra', file_paths=[{file_path!r}]) or inspect list_datasets().\n"
            "2. Inspect the spectrum using get_spectrum(dataset_id, max_points=1000) and detect_peaks(dataset_id).\n"
            "3. Optionally crop_spectrum / configure_baseline(workspace='spectra', mode='arpls', subtract=True).\n"
            f"4. Call set_fit_configuration(workspace='spectra', peaks=[...]) (hint x0={peak_hint_x0!r}).\n"
            "5. Run fit_spectrum(workspace='spectra', wait=True).\n"
            "6. Retrieve results with get_fit_results(workspace='spectra', collect=True) and inspect residuals via get_spectrum(dataset_id, include_fit=True).\n"
            "7. Report fitted peak centers, FWHM, intensities, areas, and R²."
        )

    @mcp.prompt()
    def hyperspectral_map_workflow(file_path: str = "", map_type: str = "2Dmap") -> str:
        """Step-by-step workflow for loading, batch fitting, analyzing, and plotting a hyperspectral map."""
        return (
            "Execute a complete hyperspectral map workflow in SPECTROview using MCP tools:\n"
            f"1. Load map with load_files(workspace='maps', file_paths=[{file_path!r}]) and select_map(..., map_type={map_type!r}).\n"
            "2. Inspect spatial bounds via get_dataset_info and optionally configure_baseline(workspace='maps', mode='arpls', subtract=True, apply_all=True).\n"
            "3. Configure fit model with set_fit_configuration(workspace='maps', peaks=[...]) or load_fit_model_template.\n"
            "4. Run vectorized batch fit with fit_spectrum(workspace='maps', scope='active_map', wait=True).\n"
            "5. Collect and push results to Graphs via get_fit_results(workspace='maps', collect=True, send_to_graphs_as='map_fit').\n"
            "6. Analyze spatial stats with get_map_heatmap, analyze_dataframe, and optionally run_pca/run_nmf.\n"
            f"7. Plot spatial maps using plot_graph(..., plot_style={map_type!r}, x='X', y='Y', z='<metric>') and export publication figures."
        )

    @mcp.prompt()
    def publication_plotting_workflow(df_name: str = "", output_dir: str = "") -> str:
        """Guide for producing multi-panel publication-quality graphs using SPECTROview's native Graph workspace."""
        return (
            "Create publication-quality figures in SPECTROview's native Graph workspace:\n"
            f"1. Inspect loaded DataFrame {df_name!r} via list_datasets('graphs') and analyze_dataframe.\n"
            "2. Check available styles and journal presets with list_graph_styles_and_recipes(). Keep SPECTROview's default color palettes unless the user explicitly requests a specific palette or style preset.\n"
            "3. Create complementary panels with plot_graphs([...]) (e.g., wafer/2Dmap, box, scatter/trendline, histogram), omitting color_palette and style_preset unless requested.\n"
            "4. Refine typography, limits, colors, and legends via update_graph(..., other_properties=...).\n"
            f"5. Export individual figures with export_graph(..., output_path='{output_dir}/...', fmt='pdf', journal_preset='Nature - single column (89 mm)') "
            "or compose panels with compose_multipanel_figure(graph_ids=[...], output_path=..., shared_labels=True, show_panel_labels=True)."
        )

    # ------------------------------------------------------------------
    # Workspace, dataset, selection & persistence tools
    # ------------------------------------------------------------------

    @mcp.tool(annotations=STATE_CHANGE)
    def set_active_workspace(workspace: WorkspaceName) -> dict:
        """Switch the active SPECTROview workspace tab (spectra, maps, or graphs)."""
        return application_result("set_active_workspace", workspace)

    @mcp.tool(annotations=STATE_CHANGE)
    def load_files(workspace: WorkspaceName, file_paths: List[str]) -> dict:
        """Load spectral files, map files, DataFrames, or native workspace archives (.spectra, .maps, .graphs)."""
        return application_result("load_files", workspace, file_paths)

    @mcp.tool(annotations=STATE_CHANGE)
    def select_spectra(
        workspace: SpectralWorkspace,
        spectrum_names: Optional[List[str]] = None,
        indices: Optional[List[int]] = None,
        select_all: bool = False,
        region: Optional[SpatialRegionSpec] = None,
    ) -> dict:
        """Select spectra by name, index, all, or spatial ROI region (for Maps)."""
        reg_dict = region.model_dump(exclude_none=True) if region is not None else None
        return application_result("select_spectra", workspace, spectrum_names, indices, select_all, reg_dict)

    @mcp.tool(annotations=STATE_CHANGE)
    def select_map(
        map_name: str,
        map_type: Optional[str] = None,
        comparison_maps: Optional[List[str]] = None,
    ) -> dict:
        """Select active map, set map_type ('2Dmap', 'Line Profile', 'Wafer_100mm', 'Wafer_200mm', 'Wafer_300mm', 'wafer', or 'auto'), and comparison maps."""
        return application_result("select_map", map_name, map_type, comparison_maps)

    @mcp.tool(annotations=STATE_CHANGE)
    def select_dataframe(df_name: str) -> dict:
        """Select the active DataFrame in the Graphs workspace."""
        return application_result("select_dataframe", df_name)

    @mcp.tool(annotations=READ_ONLY)
    def list_spectra(
        dataset_id: str,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=2000)] = 100,
        active_only: bool = False,
        region: Optional[SpatialRegionSpec] = None,
    ) -> dict:
        """Paginated listing of spectra within a dataset with coordinates, active state, and fit convergence."""
        reg_dict = region.model_dump(exclude_none=True) if region is not None else None
        return application_result("list_spectra", dataset_id, offset, limit, active_only, reg_dict)

    @mcp.tool(annotations=STATE_CHANGE)
    def set_spectra_active(
        workspace: SpectralWorkspace,
        active: bool,
        spectrum_names: Optional[List[str]] = None,
        all_spectra: bool = False,
        region: Optional[SpatialRegionSpec] = None,
    ) -> dict:
        """Include or exclude spectra from batch processing and fitting."""
        reg_dict = region.model_dump(exclude_none=True) if region is not None else None
        return application_result("set_spectra_active", workspace, active, spectrum_names, all_spectra, reg_dict)

    @mcp.tool(annotations=STATE_CHANGE)
    def extract_map_spectra(
        spectrum_names: Optional[List[str]] = None,
        region: Optional[SpatialRegionSpec] = None,
    ) -> dict:
        """Extract selected or ROI-filtered spectra from the active map into the Spectra workspace."""
        reg_dict = region.model_dump(exclude_none=True) if region is not None else None
        return application_result("extract_map_spectra", spectrum_names, reg_dict)

    @mcp.tool(annotations=STATE_REPLACE)
    def remove_dataset(dataset_id: str) -> dict:
        """Remove a loaded spectra, map, or dataframe dataset by dataset_id."""
        return application_result("remove_dataset", dataset_id)

    @mcp.tool(annotations=STATE_REPLACE)
    def clear_workspace(workspace: WorkspaceName) -> dict:
        """Clear all datasets (and open graphs for Graphs) from the specified workspace."""
        return application_result("clear_workspace", workspace)

    @mcp.tool(annotations=FILESYSTEM_WRITE)
    def save_workspace(workspace: WorkspaceName, output_path: str, overwrite: bool = False) -> dict:
        """Save a workspace in native SPECTROview format (.spectra, .maps, or .graphs)."""
        return application_result("save_workspace", workspace, output_path, overwrite)

    @mcp.tool(annotations=FILESYSTEM_WRITE)
    def export_spectral_data(
        dataset_id: str,
        output_path: str,
        processed: bool = True,
        overwrite: bool = False,
    ) -> dict:
        """Export spectral X/Y arrays from a dataset to CSV, TXT, or TSV."""
        return application_result("export_spectral_data", dataset_id, output_path, processed, overwrite)

    @mcp.tool(annotations=FILESYSTEM_WRITE)
    def convert_renishaw_map(
        input_path: str, output_path: str, overwrite: bool = False
    ) -> dict:
        """Convert a Renishaw InVia long-format TXT map export into wide-matrix TXT format."""
        return application_result("convert_renishaw_map", input_path, output_path, overwrite)

    # ------------------------------------------------------------------
    # Preprocessing, fitting models, templates & fit monitoring tools
    # ------------------------------------------------------------------

    @mcp.tool(annotations=STATE_REPLACE)
    def configure_baseline(
        workspace: SpectralWorkspace,
        mode: BaselineMode,
        coef: float = 5.0,
        order_max: int = 3,
        sigma: float = 3.0,
        points: Optional[List[List[float]]] = None,
        attached: bool = True,
        subtract: bool = False,
        apply_all: bool = False,
    ) -> dict:
        """Configure (and optionally subtract) a baseline using SPECTROview's baseline engine.

        For mode='Linear', omitting points auto-anchors the baseline to the
        spectrum endpoints (attached=True) using robust edge medians.
        """
        return application_result(
            "configure_baseline", workspace, mode, coef, order_max, sigma, points, attached, subtract, apply_all
        )

    @mcp.tool(annotations=STATE_CHANGE)
    def apply_x_correction(
        workspace: SpectralWorkspace,
        measured_peak: Optional[float] = None,
        undo: bool = False,
        apply_all: bool = False,
    ) -> dict:
        """Shift the X axis to align a measured Si peak with 520.7 cm⁻¹ (or undo). Set apply_all=True to calibrate all loaded maps or spectra in one call."""
        return application_result("apply_x_correction", workspace, measured_peak, undo, apply_all)

    @mcp.tool(annotations=STATE_REPLACE)
    def reset_preprocessing(
        workspace: SpectralWorkspace,
        what: Literal["all", "baseline", "normalization", "x_correction"] = "all",
        apply_all: bool = False,
    ) -> dict:
        """Reset preprocessing (all, baseline, normalization, or x_correction)."""
        return application_result("reset_preprocessing", workspace, what, apply_all)

    @mcp.tool(annotations=READ_ONLY)
    def detect_peaks(
        dataset_id: str,
        spectrum: Optional[Union[int, str]] = None,
        prominence: Optional[float] = None,
        min_distance_points: Annotated[int, Field(ge=1)] = 5,
        max_peaks: Annotated[int, Field(ge=1, le=50)] = 10,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
    ) -> dict:
        """Noise-adaptive peak detection (x0, SNR, empirical FWHM, asymmetry, baseline, calibration_hint; scans map p95 if spectrum omitted).

        Optionally restrict to [xmin, xmax] for targeted inspection.
        """
        return application_result(
            "detect_peaks", dataset_id, spectrum, prominence, min_distance_points, max_peaks, xmin, xmax
        )

    @mcp.tool(annotations=READ_ONLY)
    def list_fitting_models() -> dict:
        """List all supported VBF peak/decay models, parameter names, baseline modes, and default optimizer settings."""
        return application_result("list_fitting_models")

    @mcp.tool(annotations=STATE_REPLACE)
    def set_fit_configuration(
        workspace: SpectralWorkspace,
        peaks: List[PeakSpec],
        range_min: Optional[float] = None,
        range_max: Optional[float] = None,
        baseline: Optional[BaselineSpec] = None,
        fit_params: Optional[FitParamsSpec] = None,
        apply_all: bool = False,
        reset_preprocessing: bool = False,
    ) -> dict:
        """Configure a complete VBF fit model (peaks, bounds, constraints, optional range/baseline/optimizer)."""
        peaks_payload = [p.model_dump(exclude_none=True) for p in peaks]
        bl_payload = baseline.model_dump(exclude_none=True) if baseline is not None else None
        fp_payload = fit_params.model_dump(exclude_none=True) if fit_params is not None else None
        return application_result(
            "set_fit_configuration",
            workspace,
            peaks_payload,
            range_min,
            range_max,
            bl_payload,
            fp_payload,
            apply_all,
            reset_preprocessing,
        )

    @mcp.tool(annotations=STATE_REPLACE)
    def run_batch_fit_workflow(
        workspace: SpectralWorkspace,
        peaks: List[PeakSpec],
        range_min: Optional[float] = None,
        range_max: Optional[float] = None,
        baseline: Optional[BaselineSpec] = None,
        fit_params: Optional[FitParamsSpec] = None,
        map_type: Optional[str] = None,
        apply_all: bool = True,
        reset_first: bool = True,
        collect: bool = True,
        send_to_graphs_as: Optional[str] = None,
        derived_columns: Optional[List[Dict[str, str]]] = None,
        timeout: Annotated[float, Field(ge=1.0, le=600.0)] = 120.0,
    ) -> dict:
        """Run end-to-end VBF batch fitting (map_type: '2Dmap'|'Line Profile'|'Wafer_*mm'|'wafer'|'auto', crop, baseline, fit, collect, derived_columns, Graphs transfer)."""
        peaks_payload = [p.model_dump(exclude_none=True) for p in peaks]
        bl_payload = baseline.model_dump(exclude_none=True) if baseline is not None else None
        fp_payload = fit_params.model_dump(exclude_none=True) if fit_params is not None else None
        return application_result(
            "run_batch_fit_workflow",
            workspace,
            peaks_payload,
            range_min,
            range_max,
            bl_payload,
            fp_payload,
            map_type,
            apply_all,
            reset_first,
            collect,
            send_to_graphs_as,
            derived_columns,
            timeout,
        )

    @mcp.tool(annotations=STATE_REPLACE)
    def delete_peaks(workspace: SpectralWorkspace, apply_all: bool = False) -> dict:
        """Delete configured peaks from selected (or all) spectra/maps."""
        return application_result("delete_peaks", workspace, apply_all)

    @mcp.tool(annotations=READ_ONLY)
    def list_fit_model_templates(folder: Optional[str] = None) -> dict:
        """List saved JSON fit model templates from the configured folder (or an explicit folder)."""
        return application_result("list_fit_model_templates", folder)

    @mcp.tool(annotations=STATE_REPLACE)
    def load_fit_model_template(
        workspace: SpectralWorkspace,
        path: str,
        apply_all: bool = False,
        run_fit: bool = False,
    ) -> dict:
        """Load a JSON fit model template onto target spectra/maps and optionally start fitting."""
        return application_result("load_fit_model_template", workspace, path, apply_all, run_fit)

    @mcp.tool(annotations=FILESYSTEM_WRITE)
    def save_fit_model_template(
        workspace: SpectralWorkspace, output_path: str, overwrite: bool = False
    ) -> dict:
        """Save the active dataset's fit model configuration as a reusable JSON template."""
        return application_result("save_fit_model_template", workspace, output_path, overwrite)

    @mcp.tool(annotations=READ_ONLY)
    def get_fit_status(workspace: SpectralWorkspace) -> dict:
        """Return fit progress, timings, convergence counts, and whether collected results exist."""
        return application_result("get_fit_status", workspace)

    @mcp.tool(annotations=STATE_REPLACE)
    def cancel_fit(workspace: SpectralWorkspace) -> dict:
        """Stop an in-progress fit cleanly using the ViewModel's stop_fit() path."""
        return application_result("cancel_fit", workspace)

    @mcp.tool(annotations=STATE_CHANGE)
    def enrich_fit_results(
        workspace: SpectralWorkspace,
        mode: Literal["expression", "filename_part"],
        column_name: str,
        expression: Optional[str] = None,
        part_index: Optional[int] = None,
    ) -> dict:
        """Add a derived column to collected fit results via algebraic expression or filename token split."""
        return application_result("enrich_fit_results", workspace, mode, column_name, expression, part_index)

    @mcp.tool(annotations=STATE_CHANGE)
    def send_results_to_graphs(
        workspace: SpectralWorkspace, df_name: str, force_replace: bool = False
    ) -> dict:
        """Send collected fit results to the Graphs workspace as a named DataFrame."""
        return application_result("send_results_to_graphs", workspace, df_name, force_replace)

    # ------------------------------------------------------------------
    # Data analysis, MVA, spectral parameters & spatial tools
    # ------------------------------------------------------------------

    @mcp.tool(annotations=READ_ONLY)
    def analyze_dataframe(
        df_name: str = "",
        columns: Optional[List[str]] = None,
        group_by: Optional[str] = None,
        include_correlations: bool = True,
        correlation_method: Literal["pearson", "spearman"] = "pearson",
        top_n_correlations: Annotated[int, Field(ge=1, le=100)] = 15,
    ) -> dict:
        """Compute descriptive stats, quantiles, optional group-by summaries, and correlation matrix/top pairs."""
        return application_result(
            "analyze_dataframe", df_name, columns, group_by, include_correlations, correlation_method, top_n_correlations
        )

    @mcp.tool(annotations=STATE_CHANGE)
    def transform_dataframe(
        df_name: str = "",
        filters: Optional[List[str]] = None,
        new_column_name: Optional[str] = None,
        new_column_expression: Optional[str] = None,
        output_df_name: Optional[str] = None,
        new_columns: Optional[Dict[str, str]] = None,
    ) -> dict:
        """Filter rows and/or compute one or more new columns (via new_columns dict or new_column_name/expression), saving in place or under a new name."""
        return application_result(
            "transform_dataframe",
            df_name,
            filters,
            new_column_name,
            new_column_expression,
            output_df_name,
            new_columns,
        )

    @mcp.tool(annotations=STATE_CHANGE)
    def run_pca(
        workspace: SpectralWorkspace,
        n_components: Annotated[int, Field(ge=1, le=50)] = 3,
        center: bool = True,
        dataset_id: str = "",
        send_to_graphs_as: Optional[str] = None,
    ) -> dict:
        """Run PCA on spectra/map data using SPECTROview's native MMVA engine."""
        return application_result("run_pca", workspace, n_components, center, dataset_id, send_to_graphs_as)

    @mcp.tool(annotations=STATE_CHANGE)
    def run_nmf(
        workspace: SpectralWorkspace,
        n_components: Annotated[int, Field(ge=1, le=50)] = 3,
        max_iter: Annotated[int, Field(ge=10, le=5000)] = 500,
        tol: float = 1e-4,
        seed: int = 42,
        dataset_id: str = "",
        send_to_graphs_as: Optional[str] = None,
    ) -> dict:
        """Run NMF on spectra/map data using SPECTROview's native MMVA engine."""
        return application_result("run_nmf", workspace, n_components, max_iter, tol, seed, dataset_id, send_to_graphs_as)

    @mcp.tool(annotations=STATE_CHANGE)
    def compute_spectral_parameters(
        dataset_id: str,
        x_range: List[float],
        parameter: str = "Integrated intensity",
        ratio_range: Optional[List[float]] = None,
        send_to_graphs_as: Optional[str] = None,
    ) -> dict:
        """Compute native band metrics (Integrated/Mean/Max intensity, peak pos/height/area, or ratio)."""
        return application_result(
            "compute_spectral_parameters", dataset_id, x_range, parameter, ratio_range, send_to_graphs_as
        )

    @mcp.tool(annotations=READ_ONLY)
    def get_map_heatmap(
        column: str,
        dataset_id: str = "",
        grid_size: Annotated[int, Field(ge=5, le=200)] = 40,
        method: Literal["linear", "nearest", "cubic"] = "linear",
        map_type: Optional[str] = None,
        include_grid: bool = False,
    ) -> dict:
        """Return spatial extrema (and wafer zone/quadrant stats for wafer maps) for a map fit column.

        Set include_grid=True only for raw 2D grid arrays. map_type supports '2Dmap', 'Line Profile', 'Wafer_*mm', 'wafer', or 'auto'.
        """
        return application_result("get_map_heatmap", column, dataset_id, grid_size, method, map_type, include_grid)

    @mcp.tool(annotations=STATE_CHANGE)
    def extract_map_profile(
        column: str,
        start_xy: List[float],
        end_xy: List[float],
        n_samples: Annotated[int, Field(ge=2, le=1000)] = 50,
        send_to_graphs_as: Optional[str] = None,
        dataset_id: str = "",
    ) -> dict:
        """Sample a line profile across a map heatmap grid (filtered by dataset_id if provided) and optionally send it to Graphs."""
        return application_result(
            "extract_map_profile", column, start_xy, end_xy, n_samples, send_to_graphs_as, dataset_id
        )

    @mcp.tool(annotations=READ_ONLY)
    def spectroscopy_calculator(
        calculator: Literal["spot_size", "penetration_depth", "absolute_units", "raman_shift"],
        params: Dict[str, Any],
    ) -> dict:
        """Run SPECTROview's optical/spectroscopy calculators (spot_size, penetration_depth, absolute_units, raman_shift)."""
        return application_result("spectroscopy_calculator", calculator, params)

    # ------------------------------------------------------------------
    # Graph workspace lifecycle, export, multi-panel, styles & recipes
    # ------------------------------------------------------------------

    @mcp.tool(annotations=STATE_CHANGE)
    def duplicate_graph(graph_id: int) -> dict:
        """Clone an existing open graph configuration into a new graph window."""
        return application_result("duplicate_graph", graph_id)

    @mcp.tool(annotations=STATE_CHANGE)
    def undo_graph_action() -> dict:
        """Undo the most recent Graphs workspace action."""
        return application_result("undo_graph_action")

    @mcp.tool(annotations=STATE_CHANGE)
    def redo_graph_action() -> dict:
        """Redo a previously undone Graphs workspace action."""
        return application_result("redo_graph_action")

    @mcp.tool(annotations=FILESYSTEM_WRITE)
    def export_graph(
        graph_id: int,
        output_path: str,
        fmt: Optional[ExportFormat] = None,
        dpi: Annotated[int, Field(ge=72, le=1200)] = 300,
        transparent: bool = False,
        theme: Optional[Literal["light", "dark"]] = None,
        width_mm: Optional[float] = None,
        height_mm: Optional[float] = None,
        journal_preset: Optional[str] = None,
        overwrite: bool = False,
    ) -> dict:
        """Export one native SPECTROview graph to PNG, TIFF, SVG, PDF, or EPS with optional theme/size/preset."""
        return application_result(
            "export_graph",
            graph_id,
            output_path,
            fmt,
            dpi,
            transparent,
            theme,
            width_mm,
            height_mm,
            journal_preset,
            overwrite,
        )

    @mcp.tool(annotations=FILESYSTEM_WRITE)
    def compose_multipanel_figure(
        graph_ids: List[int],
        output_path: str,
        rows: Optional[int] = None,
        cols: Optional[int] = None,
        width_mm: float = 180.0,
        height_mm: float = 150.0,
        dpi: Annotated[int, Field(ge=72, le=1200)] = 300,
        transparent: bool = False,
        theme: Optional[Literal["light", "dark"]] = None,
        shared_labels: bool = True,
        show_panel_labels: bool = True,
        label_style: LabelStyle = "a, b, c, ...",
        overwrite: bool = False,
    ) -> dict:
        """Compose multiple native graphs into one publication multi-panel figure and export it."""
        return application_result(
            "compose_multipanel_figure",
            graph_ids,
            output_path,
            rows,
            cols,
            width_mm,
            height_mm,
            dpi,
            transparent,
            theme,
            shared_labels,
            show_panel_labels,
            label_style,
            overwrite,
        )

    @mcp.tool(annotations=READ_ONLY)
    def describe_graph_capabilities(plot_style: Optional[str] = None) -> dict:
        """Discover all 20 supported plot types, 10 built-in style presets, color palettes, and customization options.

        Pass ``plot_style`` to inspect detailed axis requirements, option fields, and schema for one plot type.
        """
        return application_result("describe_graph_capabilities", plot_style)

    @mcp.tool(annotations=READ_ONLY)
    def list_graph_styles_and_recipes() -> dict:
        """List built-in style presets, saved style templates, color palettes, plot recipes, journal presets, and export formats."""
        return application_result("list_graph_styles_and_recipes")

    @mcp.tool(annotations=STATE_CHANGE)
    def apply_graph_style(
        graph_id: Union[int, str] = "active",
        style_template: Optional[str] = None,
        reset_default: bool = False,
        style_preset: Optional[str] = None,
        source_graph_id: Optional[int] = None,
    ) -> dict:
        """Apply a built-in style preset, saved template, source graph's style, or default reset to one graph, 'active', or 'all' open graphs.

        Only call this tool when the user explicitly asks to change visual styling, apply a preset/template, or harmonize styles across graphs; do not call it unprompted after plotting.
        """
        if style_preset is not None or source_graph_id is not None:
            return application_result(
                "apply_graph_style",
                graph_id,
                style_template,
                reset_default,
                style_preset=style_preset,
                source_graph_id=source_graph_id,
            )
        return application_result("apply_graph_style", graph_id, style_template, reset_default)

    @mcp.tool(annotations=STATE_CHANGE)
    def save_graph_style_template(graph_id: int, name: str) -> dict:
        """Save an open graph's visual styling as a reusable style template."""
        return application_result("save_graph_style_template", graph_id, name)

    @mcp.tool(annotations=STATE_CHANGE)
    def save_plot_recipe(
        name: str, configs: Optional[List[Dict[str, Any]]] = None
    ) -> dict:
        """Save current open graphs (or explicit configs) as a reusable plot recipe."""
        return application_result("save_plot_recipe", name, configs)

    @mcp.tool(annotations=STATE_CHANGE)
    def apply_plot_recipe(recipe_name_or_id: str, df_name: str = "") -> dict:
        """Apply a saved plot recipe against a loaded DataFrame in the Graphs workspace."""
        return application_result("apply_plot_recipe", recipe_name_or_id, df_name)

    @mcp.tool(annotations=READ_ONLY)
    def get_skill(
        skill_name: str,
        reference: Optional[str] = None,
        mode: Literal["mcp", "full"] = "mcp",
    ) -> dict:
        """Load a built-in or user-defined SPECTROview skill playbook or resource file on demand.

        Omit ``reference`` to read the skill's workflow instructions (``mode='mcp'`` omits
        offline CLI blocks for token efficiency; ``mode='full'`` returns the full SKILL.md).
        Pass ``reference`` (e.g. ``'material_modes_and_physics.md'`` or ``'data/peaks.csv'``)
        to load a guide or small reference file. For large CSV/JSON databases, prefer
        ``query_skill_resource`` instead of reading the full file.
        """
        from spectroview.ai_agent.m_skill_registry import SkillDisabledError, SkillRegistry

        registry = getattr(context, "skill_registry", None) or SkillRegistry.from_settings()
        registry.sync_from_settings()
        try:
            data = registry.load_skill_content(
                skill_name, reference=reference, mode=mode
            )
            return {"ok": True, "result": data}
        except SkillDisabledError as exc:
            return {
                "ok": False,
                "error": {"code": "SKILL_DISABLED", "message": str(exc)},
            }
        except KeyError as exc:
            return {
                "ok": False,
                "error": {"code": "SKILL_NOT_FOUND", "message": str(exc)},
            }
        except ValueError as exc:
            return {
                "ok": False,
                "error": {"code": "INVALID_SKILL_REQUEST", "message": str(exc)},
            }

    @mcp.tool(annotations=READ_ONLY)
    def query_skill_resource(
        skill_name: str,
        resource: str,
        query: Optional[str] = None,
        filters: Optional[Dict[str, str]] = None,
        numeric_column: Optional[str] = None,
        target_values: Optional[List[float]] = None,
        tolerance: Optional[float] = None,
        columns: Optional[List[str]] = None,
        limit: Annotated[int, Field(ge=1, le=100)] = 25,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> dict:
        """Query, filter, or peak-match a skill's CSV/TSV/JSON/YAML/MD/TXT reference resource.

        Use this instead of loading large reference databases into context. Pass
        ``target_values`` (measured peak positions) and optional ``tolerance`` to find
        matching reference peaks sorted by smallest delta.
        """
        from spectroview.ai_agent.m_skill_registry import SkillDisabledError, SkillRegistry

        registry = getattr(context, "skill_registry", None) or SkillRegistry.from_settings()
        registry.sync_from_settings()
        try:
            data = registry.query_skill_resource(
                skill_name,
                resource,
                query=query,
                filters=filters,
                numeric_column=numeric_column,
                target_values=target_values,
                tolerance=tolerance,
                columns=columns,
                limit=limit,
                offset=offset,
            )
            return {"ok": True, "result": data}
        except SkillDisabledError as exc:
            return {
                "ok": False,
                "error": {"code": "SKILL_DISABLED", "message": str(exc)},
            }
        except KeyError as exc:
            return {
                "ok": False,
                "error": {"code": "SKILL_RESOURCE_NOT_FOUND", "message": str(exc)},
            }
        except ValueError as exc:
            return {
                "ok": False,
                "error": {"code": "INVALID_SKILL_QUERY", "message": str(exc)},
            }
