# Local MCP Server

SPECTROview can expose the state and scientific workflows of the currently running
desktop application to trusted MCP clients on the same computer. The server is
**disabled by default**, binds only to `127.0.0.1`, and uses MCP Streamable HTTP
at `http://127.0.0.1:8765/mcp` unless another port is selected.

## Architecture

```mermaid
flowchart TD
    GUI["PySide6 GUI"] --> VM["Workspace ViewModels"]
    CHAT["Integrated AI Chat (VMChat + MCPHub)"] --> DESK["create_desktop_mcp_server (74 tools, 11 resources, 3 prompts)"]
    CHAT --> CTX["VMChatContext -> SpectroviewApplicationAPI"]
    CTX --> API["SpectroviewApplicationAPI"]
    HTTP["Local MCP Streamable HTTP"] --> TOOLS["Shared FastMCP tools (server.py)"]
    HTTP --> DESK
    TOOLS --> API
    DESK --> API
    API --> MIXINS["Mixins: datasets / fitting / analysis / graphs"]
    MIXINS --> DISPATCH["Qt main-thread dispatcher"]
    DISPATCH --> VM
    VM --> STORE["SpectraStore / MGraph / VBF engine / MMVA"]
    MIXINS --> COMPOSE["VGraph & compose_multipanel_figure_from_widgets"]
```

There are two related APIs:

- `spectroview.api` creates independent headless workspaces for Python scripts.
- `spectroview.application.SpectroviewApplicationAPI` controls the currently
  running desktop session. It is composed from four domain mixins
  (`service_datasets.py`, `service_fitting.py`, `service_analysis.py`,
  `service_graphs.py`) and is the single live boundary used by MCP.

The MCP layer contains no fitting, preprocessing, or rendering algorithm. It
reuses the existing ViewModel orchestration, `SpectraStore`, `graph_control`,
`MPlotRecipeStore`, `MStyleTemplateStore`, `MMVA`, `spectral_parameters`,
`m_quick_calculators`, and the Vectorized Batch Fit engine. Graph rendering and
multi-panel composition reuse `VGraph`, `export_with_theme_override`, and
`compose_multipanel_figure_from_widgets`.

### Why embedded Streamable HTTP

Three runtime designs were considered:

| Design | Result |
|---|---|
| Embedded server in the desktop process | Selected. It has direct access to the current state and needs only one Qt dispatch boundary. |
| Separate localhost service with custom IPC | Rejected. It adds another protocol, state synchronization, and lifecycle failure mode. |
| Separate stdio MCP process plus IPC bridge | Rejected for live desktop state. Stdio is useful when the client owns the server process, but the SPECTROview GUI is already the state owner. |

Streamable HTTP is used instead of the superseded SSE transport. Uvicorn runs
on a daemon thread; `LocalMCPRuntime.stop()` provides deterministic shutdown.
The FastMCP ASGI application retains the SDK's localhost Host/Origin checks.

## Enable and connect

1. Open **Settings → AI Settings → Local MCP Server**.
2. Check **Enable local MCP endpoint**.
3. Keep the default port or choose an unused port from 1024 to 65535.
4. Select **Save**. The endpoint starts immediately; no application restart is
   required.
5. Configure an MCP client with the displayed Streamable HTTP URL, normally:

   ```text
   http://127.0.0.1:8765/mcp
   ```

The SPECTROview desktop application must be running. Disabling the setting or
closing SPECTROview stops the endpoint.

## Security and permissions

- The bind address is hard-coded to IPv4 loopback and is not editable in the
  UI. SPECTROview does not listen on a LAN/public interface.
- There is no authentication in this loopback-only server. Do not proxy or
  port-forward the endpoint.
- Read and write tools are distinct and their descriptions identify mutations.
- MCP `read_only_hint`, `destructive_hint`, `idempotent_hint`, and `open_world_hint`
  annotations classify tools for clients that implement approval policies.
- Filesystem-writing tools (`export_results`, `export_spectral_data`,
  `export_graph`, `compose_multipanel_figure`, `save_workspace`,
  `save_fit_model_template`, `convert_renishaw_map`) require a caller-supplied
  path, never create parent directories implicitly, and refuse to overwrite an
  existing file unless `overwrite=true` is supplied.
- Dataset or graph deletion is never inferred from a read request.
- All AI/MCP file-access entry points validate paths and extensions via `spectroview/ai_features/utils/security.py` (blocking UNC/device paths, null bytes, sensitive OS or credential locations, and writes inside the installed `spectroview/` package). `WorkspaceIO.load_workspace` enforces archive safety limits (5,000 members max, 2 GB uncompressed cap, path-traversal rejection, and compression-ratio guard >200× above 10 MB), and `LocalMCPRuntime` caps Uvicorn connections (`timeout_keep_alive=15`, `limit_concurrency=32`).

## Tools

The external desktop MCP profile exposes **74 tools** across five domains.
Every desktop application tool returns a predictable JSON envelope:

```json
{"ok": true, "result": {}}
```

or a stable error code and message:

```json
{"ok": false, "error": {"code": "NO_ACTIVE_GRAPH", "message": "No graph is active."}}
```

### Application, workspace, and selection

| Tool | Purpose | Access |
|---|---|---|
| `get_application_state` | Active workspace, selection, working folder, counts, fit progress, MCP status | Read |
| `get_active_workspace` | Visible workspace tab | Read |
| `set_active_workspace` | Switch visible tab (`spectra`, `maps`, `graphs`) | Write |
| `get_current_selection` | Workspace-specific selection | Read |
| `show_graph` | Raise application window and focus a graph | Read |

### Datasets, spectra, maps, and persistence

| Tool | Purpose | Access |
|---|---|---|
| `list_datasets` | Spectra, maps, and DataFrames with stable IDs | Read |
| `get_dataset_info` | Shape, X range, preprocessing/fit state, spatial bounds & geometry (`2d_grid`/`wafer`/`line_scan`/`ambiguous`), inferred wafer diameter (wafer only), metadata | Read |
| `list_spectra` | Paginated listing of spectra with active state, coords, and fit convergence | Read |
| `get_spectrum` | Raw or processed X/Y plus optional baseline, bestfit, peaks, residuals, fit params | Read |
| `get_current_spectrum` | Selected Spectra/Maps spectrum | Read |
| `get_active_map` | Configuration and selection metadata for the active map | Read |
| `load_files` | Load spectral files, maps, DataFrames, or `.spectra`/`.maps`/`.graphs` archives | Write |
| `load_dataframe` | Load CSV/TSV/Excel directly into Graphs workspace | Write |
| `select_spectra` | Select spectra by name, index, all, or spatial ROI (`region`) | Write |
| `select_map` | Select active map, optional `map_type` (`'2Dmap'`, `'Line Profile'`, `'Wafer_100mm'`, `'Wafer_200mm'`, `'Wafer_300mm'`, `'wafer'`, or `'auto'`), and comparison maps | Write |
| `select_dataframe` | Select active DataFrame in Graphs workspace | Write |
| `set_spectra_active` | Include/exclude spectra from batch processing and fitting | Write |
| `extract_map_spectra` | Copy selected/ROI map spectra into the Spectra workspace | Write |
| `remove_dataset` | Remove a loaded dataset by `dataset_id` | Destructive write |
| `clear_workspace` | Clear all datasets (and graphs) in a workspace | Destructive write |
| `save_workspace` | Save native `.spectra`, `.maps`, or `.graphs` archive | Filesystem write |
| `export_spectral_data` | Export X/Y matrix to CSV, TXT, or TSV | Filesystem write |
| `export_results` | Export fit results (or Graphs DataFrame) to CSV/Excel | Filesystem write |
| `convert_renishaw_map` | Convert Renishaw InVia long-format TXT to wide-matrix TXT | Filesystem write |

### Preprocessing, fit models, and VBF fitting

| Tool | Purpose | Access |
|---|---|---|
| `crop_spectrum` | Crop spectral range using workspace logic | Destructive write |
| `normalize_spectrum` | Divide by explicit `factor` or `mode="max"` | Write |
| `configure_baseline` | Configure (and optionally subtract) any of the 7 baseline modes (`Linear` auto-anchors endpoints when `points` omitted) | Destructive write |
| `subtract_baseline` | Subtract an already-configured baseline | Destructive write |
| `apply_x_correction` | Align a measured Si peak to 520.7 cm⁻¹ (supports `apply_all=True` or undo) | Write |
| `reset_preprocessing` | Reset `all`, `baseline`, `intensity_correction` (alias: `normalization`), or `x_correction` | Destructive write |
| `detect_peaks` | Noise-adaptive peak detection (SNR, empirical FWHM, asymmetry, baseline, `calibration_hint`; scans map `p95` when `spectrum` omitted; lazy `scipy.signal`/`scipy.ndimage`) | Read |
| `list_fitting_models` | List all 8 VBF models, parameter names, 7 baseline modes, defaults | Read |
| `get_fit_configuration` | Read current fit model dictionary | Read |
| `set_fit_configuration` | Build validated VBF model (peaks, bounds, constraints, range, baseline, optimizer) | Destructive write |
| `run_batch_fit_workflow` | Orchestrate reset, config, batch VBF fit, result collection, derived columns, and Graphs transfer | Destructive write |
| `delete_peaks` | Delete configured peaks on selected/all targets | Destructive write |
| `list_fit_model_templates` | List saved JSON fit model templates | Read |
| `load_fit_model_template` | Load JSON fit model template (and optionally run fit) | Destructive write |
| `save_fit_model_template` | Save active fit model as JSON template | Filesystem write |
| `fit_spectrum` | Start VBF fit (`scope`: `auto`, `selected`, `active_map`, `all`; optional `wait=true`) | Destructive write |
| `get_fit_status` | Fit activity, progress %, message, timings, convergence counts | Read |
| `cancel_fit` | Stop an in-progress fit via `stop_fit()` | Destructive write |
| `get_fit_results` | Collect/paginate results, filter convergence, `r2_summary`, `fit_quality` (missing-peak residual & bound-pegging warnings), send to Graphs | Write |
| `enrich_fit_results` | Add derived column via expression or filename token split | Write |
| `send_results_to_graphs` | Push collected fit results into Graphs workspace | Write |

Supported VBF models: `Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`,
`LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`.

Supported baseline modes: `arpls`, `airpls`, `asls`, `modpoly`,
`sonneveld_vesser`, `Linear`, `Polynomial`.

### Data analysis, MVA, and calculators

| Tool | Purpose | Access |
|---|---|---|
| `query_dataframe` | Validated pandas query/aggregation expression | Read |
| `get_statistics` | Descriptive statistics for named columns | Read |
| `analyze_dataframe` | Stats, quantiles, optional `group_by`, Pearson/Spearman correlations | Read |
| `transform_dataframe` | Filter rows and/or compute one or more derived columns (`new_columns` dict or single expression) in-place or new DF | Write |
| `run_pca` | PCA via native `MMVA`, optional send to Graphs | Write |
| `run_nmf` | NMF via native `MMVA`, optional send to Graphs | Write |
| `compute_spectral_parameters` | All 8 native band parameters and intensity ratio | Write |
| `get_map_heatmap` | Spatial extrema and wafer zone/quadrant stats (omitted for `2Dmap`; optional `include_grid=True` for raw 2D grid, filtered per `dataset_id`) | Read |
| `extract_map_profile` | Line profile across heatmap grid (optional `dataset_id`; lazy `RegularGridInterpolator`) | Write |
| `spectroscopy_calculator` | `spot_size`, `penetration_depth`, `absolute_units`, `raman_shift` | Read |

### Native Graph workspace and export

All **20 native plot styles** are supported and validated against `MGraph` via `plot_registry.py`:
`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`,
`2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`,
`hist2d`, `waterfall`, `contour`, `corr_matrix`. Every mutable `MGraph`
customization field is exposed through the typed `GraphPatch` parameter
(`other_properties`), and **10 built-in style presets** can be selected via
`style_preset` or applied across all open graphs via `apply_graph_style(graph_id="all", ...)`.

| Tool | Purpose | Access |
|---|---|---|
| `describe_graph_capabilities` | Discover all 20 plot types, axis requirements, 10 style presets, palettes, and customization schema | Read |
| `list_graphs` | Complete typed `MGraph` configurations | Read |
| `get_active_graph` | Active graph configuration | Read |
| `plot_graph` | Validate and create a native graph (`x`/`y` optional for unary/matrix styles; optional `style_preset`; `wafer_size` auto-detected when omitted) | Write |
| `plot_graphs` | Create a batch of graphs (per-plot `wafer_size` auto-detection); optionally persist `recipe_name` | Write |
| `update_graph` | Typed partial update covering every mutable `MGraph` field plus optional `style_preset` and `wafer_size` | Write |
| `duplicate_graph` | Clone an existing open graph | Write |
| `delete_graph` | Close specified/all graphs | Destructive write |
| `undo_graph_action` | Undo last Graphs workspace action | Write |
| `redo_graph_action` | Redo last undone Graphs workspace action | Write |
| `list_graph_styles_and_recipes` | Built-in presets, saved style templates, palettes, plot recipes, journal presets, export formats | Read |
| `apply_graph_style` | Apply preset, template, source graph style, or default reset to one graph, `'active'`, or `'all'` | Write |
| `save_graph_style_template` | Save open graph styling as reusable template | Write |
| `save_plot_recipe` | Save open graphs (or explicit configs) as plot recipe | Write |
| `apply_plot_recipe` | Apply saved plot recipe to a DataFrame | Write |
| `export_graph` | Export PNG/TIFF/SVG/PDF/EPS with DPI (72–1200), transparency, theme override, size, journal preset | Filesystem write |
| `compose_multipanel_figure` | Compose open/saved graphs into a grid with shared/panel labels and export | Filesystem write |
| `get_skill` | Load a modular SPECTROview domain skill (`mode="mcp"|"full"`) or one of its `references/*.md` guides on demand | Read |
| `query_skill_resource` | Query, filter, or peak-match a skill's CSV/TSV/JSON/YAML/MD/TXT reference resource | Read |

## Resources and prompts

### Resources

| URI | Contents |
|---|---|
| `spectroview://application/state` | Application/workspace summary and fit progress |
| `spectroview://workspace/current` | Current workspace and selection |
| `spectroview://datasets` | Compact loaded-dataset catalog |
| `spectroview://dataframes/detail` | DataFrame columns, samples, preview |
| `spectroview://graphs/detail` | All graph configurations |
| `spectroview://graphs/current` | Active graph configuration or typed error |
| `spectroview://fit/current` | Active fit configuration or typed error |
| `spectroview://fit/results` | Preview of collected Spectra and Maps fit results |
| `spectroview://capabilities` | Plot styles, spectral parameters, fit models, baselines, presets |
| `spectroview://styles_and_recipes` | Style templates, plot recipes, journal presets, export formats |
| `spectroview://skills` | Catalog of modular SPECTROview domain skills and on-demand reference guides |

### Prompts

| Prompt | Workflow |
|---|---|
| `spectrum_fitting_workflow` | Single-spectrum load → detect → baseline → fit → inspect residuals |
| `hyperspectral_map_workflow` | Map load → baseline → batch fit → analyze → PCA → spatial plots → export |
| `publication_plotting_workflow` | DataFrame inspection → multi-panel plotting → styling → journal export |

## Example workflow

```json
// 1. Configure and run a single-spectrum fit
{"tool": "configure_baseline", "arguments": {"workspace": "spectra", "mode": "arpls", "coef": 5.0, "subtract": true}}
{"tool": "set_fit_configuration", "arguments": {
  "workspace": "spectra",
  "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 20.0}]
}}
{"tool": "fit_spectrum", "arguments": {"workspace": "spectra", "wait": true, "timeout": 30.0}}
{"tool": "get_fit_results", "arguments": {"workspace": "spectra", "collect": true, "send_to_graphs_as": "si_fit"}}

// 2. Plot in native Graph workspace and export for publication
{"tool": "plot_graph", "arguments": {
  "df_name": "map_fit", "x": "X", "y": "Y", "z": "Peak1_x0", "plot_style": "2Dmap", "color_palette": "viridis"
}}
{"tool": "export_graph", "arguments": {
  "graph_id": 1, "output_path": "/tmp/si_map.pdf", "fmt": "pdf", "journal_preset": "Nature - single column (89 mm)"
}}
```

## Thread safety

The HTTP/ASGI thread never reads or mutates Qt-owned state directly.
`QtMainThreadDispatcher` emits a queued signal carrying a callable and waits on
the server thread for its result. Calls already on the `QApplication` thread
execute directly. Stalled dispatches fail with `MAIN_THREAD_TIMEOUT`.

Fitting runs on SPECTROview's existing `VBFthread`. Clients may call
`fit_spectrum(..., wait=true)` or poll `get_fit_status` (and cancel via
`cancel_fit`). On Maps, the default `scope="auto"` fits all active pixels in
the active map rather than only a single selected pixel.

## Existing AI Chat compatibility

Both external MCP clients (`LocalMCPRuntime`) and the integrated AI Chat
(`VMChat` + `VChatPanel`) share the exact same `create_desktop_mcp_server`
factory (`spectroview/ai_features/config/servers.yaml`). When `Main` creates
`VChatPanel`, it attaches `self.application_api`, so `VMChatContext` delegates
all 74 tools, 11 resources (via `get_context`), and 3 workflow prompts directly
to `SpectroviewApplicationAPI`. `MCPHub._submit()` pumps
`QCoreApplication.processEvents()` when called from the Qt main thread so
in-process tool calls never deadlock `QtMainThreadDispatcher`, and
`MAX_APP_AGENT_TURNS = 200` (configurable from `50` to `1000` via
`MSettings.get_ai_max_agent_turns()`) supports full multi-step workflows. The compact
six-tool `create_mcp_server(..., include_application_tools=False)` factory
remains available for isolated DataFrame-only unit tests.

## Adding a capability

1. Reuse or add a domain operation in a Model/ViewModel or `spectroview.api`.
2. Add a domain-shaped method to the appropriate mixin in
   `spectroview/application/service_*.py` (keeping heavy imports lazy).
3. Register a typed tool/resource/prompt in `spectroview/ai_features/mcp/desktop_tools.py`
   (or `server.py` for shared tools) with explicit `ToolAnnotations`.
4. Add unit tests and end-to-end MCP workflow tests.
5. Mirror new modules in `main.spec`'s `hidden_imports` and update all five
   language versions of this page.

## Troubleshooting

- **Connection refused:** enable the server in Settings, keep SPECTROview
  running, and connect to the displayed URL.
- **HTTP 421:** connect with `127.0.0.1` or `localhost`.
- **`APPLICATION_NOT_READY`:** the app is starting/stopping or the compact
  internal-chat profile was used.
- **`MAIN_THREAD_TIMEOUT`:** a modal dialog or long GUI task blocked the event
  loop. Close the dialog and retry.
- **`OVERWRITE_REQUIRED`:** pass `overwrite=true` explicitly when replacing an
  existing output file.

## Remaining limitations

- No general smoothing tool is exposed because no single workspace operation
  currently defines a stable smoothing contract.
- Cosmic-ray interactive erasing and manual baseline-point dragging remain
  GUI-only interactions (manual anchor points can still be passed to
  `configure_baseline` for `Linear`/`Polynomial`).
- No authentication, remote network binding, TLS, MCP sampling, or elicitation.
- No streaming MCP progress notifications during VBF fitting; clients use
  `fit_spectrum(wait=true)` or poll `get_fit_status`.
- Maps Viewer colormap/rendering settings and direct viewer-canvas screenshot
  export are not exposed; spatial plots are exported through the native Graph
  workspace (`wafer`/`2Dmap`).
