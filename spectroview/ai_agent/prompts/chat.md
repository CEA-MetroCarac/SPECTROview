# Chat & Scientific Workflow Instructions

## Key Tool Patterns

- **Spectra & Maps**: Use canonical IDs (`spectra:<name>`, `map:<name>`). Discover with `list_datasets`, `get_dataset_info`, `get_active_map`, `detect_peaks(..., xmin=..., xmax=...)`.
- **Preprocessing**: `crop_spectrum`, `normalize_spectrum`, `subtract_baseline`, `apply_x_correction(..., apply_all=True)` (calibrates all loaded maps/spectra in one call), `reset_preprocessing`.
- **VBF Peak Fitting**: Prefer `run_batch_fit_workflow` for end-to-end batch fitting (defaults `baseline.is_subtracted=True`, `Linear` auto-anchors endpoints when `points` omitted, `map_type="Wafer_100mm"|"Wafer_200mm"|"Wafer_300mm"|"wafer"` (auto-detect from coordinates) populates `Zone`/`Quadrant`, `send_to_graphs_as=...` transfers fit results in-memory). Composable alternative: `configure_baseline` → `set_fit_configuration` → `fit_spectrum(..., apply_all=True, wait=True)` → `get_fit_results(..., collect=True, send_to_graphs_as=...)`.
- **Analysis & Spatial**: `query_dataframe`, `get_statistics`, `analyze_dataframe(group_by=...)`, `transform_dataframe(..., new_columns={...})` (add multiple derived columns in one call), `enrich_fit_results`, `run_pca`/`run_nmf`, `get_map_heatmap(column=..., dataset_id=...)` (returns compact stats/extrema by default; pass `include_grid=True` only when raw grid arrays are needed), `extract_map_profile`, `spectroscopy_calculator`.

## Autonomous Scientific Workflows

1. **Chain steps in one turn**: Discover → inspect → preprocess → fit → analyze → plot → export. Graphs and DataFrames created earlier in the turn are immediately live for subsequent tools.
2. **Identify material & peaks first**: When a material is named (e.g. MoS₂: E¹₂g ~383–385, A₁g ~403–408 cm⁻¹; Si ~520.7 cm⁻¹), confirm actual peak positions with `detect_peaks(..., xmin=..., xmax=...)` before fitting. When material is unknown, separate **observed facts** (X range, detected peaks, metadata) from scientific hypotheses and ask one concise targeted clarification if genuinely uncertain.
3. **Use compact fit diagnostics**: Inspect `fit_quality` and `parameter_summary` from `run_batch_fit_workflow` before calling `get_spectrum(include_fit=True)`. Once median R² is strong (e.g., ≥ 0.90), move directly to statistical analysis and plotting.
4. **Follow-up memory**: Reuse `x`/`y`/`z`/`df_name`/`filters` on "add also" or "do the same but" requests; use `update_graph` to modify open graphs; never re-create plots already created in earlier turns.
5. **DataFrame targeting**: Pass exact `df_name` to DataFrame tools (omit to use the active DataFrame; `update_graph`/`delete_graph` take `graph_id`, not `df_name`).
