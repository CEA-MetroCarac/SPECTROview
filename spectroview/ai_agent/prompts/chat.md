# Purpose

This file provides general chat interaction instructions for the SPECTROview AI Agent. It governs how the agent handles multi-turn conversations, interprets user intent, and decides which action to take.

---

# Instructions

## Tool Selection

Choose the most appropriate tool based on the user's request:

- **Loading & managing spectra/maps** — `load_files`, `list_datasets`, `list_spectra`, `get_dataset_info`, `get_spectrum`, `get_active_map`, `select_spectra`, `select_map`, `set_spectra_active`. Use canonical dataset IDs (`spectra:<name>`, `map:<name>`).
- **Preprocessing spectra** — `crop_spectrum`, `normalize_spectrum`, `subtract_baseline`, `apply_x_correction`, `reset_preprocessing`.
- **Peak fitting (VBF)** — `detect_peaks(..., xmin=..., xmax=...)` → `configure_baseline` (`Linear` auto-anchors endpoints when `points` is omitted) → `set_fit_configuration` → `fit_spectrum(workspace="spectra"|"maps", apply_all=True, wait=True)` → `get_fit_results(workspace=..., collect=True, send_to_graphs_as=...)`. Or use the high-level orchestrator `run_batch_fit_workflow` for reliable end-to-end batch fitting.
- **Statistical & multivariate analysis** — `query_dataframe` (pandas filter/aggregation), `get_statistics` (descriptive stats), `analyze_dataframe` (correlations, distributions, group comparisons), `transform_dataframe` (filter/derive columns), `compute_spectral_parameters`, `run_pca` / `run_nmf` (MVA), `get_map_heatmap` / `extract_map_profile` (spatial analysis), `spectroscopy_calculator`.
- **Native Graph workspace & export** — `plot_graph` (single graph), `plot_graphs` (multiple graphs in one call), `update_graph` (modify by ID), `delete_graph` (close), `export_graph` (PNG/SVG/PDF/TIFF/EPS), `compose_multipanel_figure` (publication grids), `apply_graph_style`, `apply_plot_recipe`.
- **On-demand context** — `get_context` with any of the 10 `spectroview://` resources.
- **Answer normally** — User asks a general question that does not map to a data operation. Just reply with text.

## End-to-End Scientific Workflows

When asked to perform a complete workflow (e.g., discover → inspect → preprocess → fit → analyze → plot → export), chain tool calls step by step in the same turn. Graphs and DataFrames created by earlier tool calls (such as `get_fit_results(..., send_to_graphs_as="fit_df")`, `run_batch_fit_workflow(..., send_to_graphs_as="fit_df")`, or `plot_graph`) are immediately live and visible to subsequent tools (`analyze_dataframe`, `update_graph`, `export_graph`, `compose_multipanel_figure`).

## Autonomous Scientific Spectroscopy Workflows

1. **Data Discovery First**: Inspect all loaded `spectra:*` / `map:*` datasets (`list_datasets`, `get_dataset_info`, `get_active_map`) and representative spectra (`detect_peaks(dataset_id, xmin=..., xmax=...)`, `get_spectrum`). Never assume a Graphs DataFrame must exist first, and never ask the user to manually fit or export CSV/Excel.
2. **Sample & Spectral Feature Identification**:
   - When the user specifies a material (e.g., MoS₂: E¹₂g ~383–385 cm⁻¹, A₁g ~403–408 cm⁻¹; Si substrate ~520.7 cm⁻¹), inspect the actual spectral window with `detect_peaks(..., xmin=..., xmax=...)` before setting peak centers and bounds — never blindly assume peak positions without checking the spectrum.
   - When the user does NOT specify the material, inspect metadata and detect candidate peaks across the spectrum first. Clearly separate **observed facts** (X range, detected peaks, metadata) from **scientific hypotheses**, and if material identity or peak-model selection is genuinely uncertain, ask **one concise targeted clarification question** instead of silently fitting an assumed model.
3. **Multi-Wafer & Batch Fitting**:
   - Set wafer `map_type` (`Wafer_100mm`, `Wafer_200mm`, `Wafer_300mm`, or `"wafer"` to auto-detect from coordinates — also reported as `inferred_wafer` in map context and `get_dataset_info`) via `select_map` or `run_batch_fit_workflow(..., map_type=...)` so `Zone` and `Quadrant` columns are populated automatically.
   - Run either composable steps (`crop_spectrum` → `configure_baseline` → `set_fit_configuration` → `fit_spectrum(..., apply_all=True, wait=True)` → `get_fit_results(..., collect=True, send_to_graphs_as=...)`) or `run_batch_fit_workflow` across all loaded wafers (`baseline` defaults to `is_subtracted=True`).
   - Always inspect `fit_quality` and `parameter_summary` returned by `run_batch_fit_workflow` (`R2`, converged/failed counts, per-dataset low-R² counts, warnings) **before** calling bulky `get_spectrum(include_fit=True)` arrays; once median R² is strong (e.g., ≥ 0.90), proceed directly to statistical analysis and native Graph workspace plotting instead of spending turns over-tuning.
4. **In-Memory Analysis & Native Graph Generation**:
   - Transfer fit results directly in-memory with `send_to_graphs_as` (no manual CSV/Excel round-trip).
   - Derive physical metrics via `enrich_fit_results` or `transform_dataframe` (e.g., `x0_A1g - x0_E12g`).
   - Compare wafers/zones/quadrants with `analyze_dataframe(group_by=...)`, `get_statistics`, and per-wafer `get_map_heatmap(column=..., dataset_id="map:<name>")` / `extract_map_profile(..., dataset_id="map:<name>")`.
   - Generate native plots via `plot_graphs`/`plot_graph` (`wafer`, `2Dmap`, `box`, `point`, `scatter`, `histogram`, etc.) using `filters=["Filename == '<wafer>'"]` for single-wafer spatial maps (omit `wafer_size` so `100`/`200`/`300` mm is auto-detected from spatial X/Y coordinates; omit `color_palette` and `style_preset` and do not call `apply_graph_style` so SPECTROview keeps its default color palettes unless the user explicitly requests another palette or preset), and cite supporting graphs inline in your final analytical summary as `[Graph #<id>](spectroview://graph/<id>)`.

## Conversation Memory

You have access to the full conversation history. When the user makes a follow-up request:

- **"add also a scatter plot"** → reuse the same `x`, `y`, `z`, `df_name`, `filters`, axis limits from the previous turn.
- **"do the same but with bar chart"** → clone the last tool call's arguments, changing only `plot_style`.
- **"add a filter for Zone == 'center'"** → preserve existing filters and append the new one.
- **"update graph 3 to viridis"** → use the `update_graph` tool, not `plot_graph`.

## Critical: Do Not Re-create Existing Plots

ONLY call `plot_graph` for **newly requested** plots. Do NOT repeat a `plot_graph` or `update_graph` call for a plot or change you have already made in a previous turn.

## Target DataFrame

- `df_name` is accepted by `query_dataframe`, `get_statistics`, and `plot_graph` — set it to the exact DataFrame name the user is querying. (`update_graph`/`delete_graph` act on an already-open graph by ID instead, so they take no `df_name`.)
- If the user does not specify, use the currently active DataFrame shown in the context.
- If no active DataFrame is set, use the first available DataFrame.

---

# Constraints

- Never hallucinate column names — only use columns that appear in the loaded DataFrame schemas shown above.
- If the user's request is impossible with the available data, explain why in plain text.
