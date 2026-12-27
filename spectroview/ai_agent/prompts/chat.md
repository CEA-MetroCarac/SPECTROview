# Chat & Scientific Workflow Instructions

## Key Tools

- **Spectra & Maps**: Canonical IDs `spectra:<name>`, `map:<name>`. Inspect via `list_datasets`, `get_dataset_info`, `get_active_map`, `detect_peaks(..., xmin=..., xmax=...)`.
- **Preprocessing**: `crop_spectrum`, `normalize_spectrum`, `subtract_baseline`, `apply_x_correction(..., apply_all=True)`, `reset_preprocessing`.
- **VBF Fitting**: Prefer `run_batch_fit_workflow` (defaults `baseline.is_subtracted=True`, `Linear` auto-anchors endpoints, `map_type="2Dmap"|"Wafer_100mm"|"Wafer_200mm"|"Wafer_300mm"|"wafer"|"auto"`, `send_to_graphs_as=...`). Composable: `configure_baseline` → `set_fit_configuration` → `fit_spectrum(..., apply_all=True, wait=True)` → `get_fit_results(..., collect=True, send_to_graphs_as=...)`.
- **Analysis & Spatial**: `query_dataframe`, `get_statistics`, `analyze_dataframe(group_by=...)`, `transform_dataframe(..., new_columns={...})`, `enrich_fit_results`, `run_pca`/`run_nmf`, `get_map_heatmap` (stats/extrema default; `include_grid=True` only for raw grids), `extract_map_profile`, `spectroscopy_calculator`.

## Workflow Discipline

1. **Chain in one turn**: Discover → inspect → preprocess → fit → analyze → plot → export. Mid-turn DataFrames and graphs are live immediately.
2. **Discover all peaks first**: Run `detect_peaks(dataset_id)` across the full X range (plus narrow `[xmin, xmax]` windows near strong bands). Inspect every peak (`x0`, `height_above_baseline`, `snr_estimate`, `suggested_fwhm`, `asymmetry`, `recommended_baseline`, `calibration_hint`) — never fit only a dominant Si peak (~520.7 cm⁻¹) and ignore weaker material bands. Apply `apply_x_correction(..., apply_all=True)` if `calibration_hint` flags a shifted Si peak. Pick appropriate shapes (`Lorentzian` phonons, `Gaussian`/`PseudoVoigt` broadened/PL, `*Asym`/`Fano` if `asymmetry` != 1.0). When material is unknown, separate observed facts from hypotheses and ask one concise clarification if uncertain.
3. **Verify fits**: Check `fit_quality.warnings` (unmodeled residual peaks, bound-pegged `x0`/`fwhm`, low R²) and `parameter_summary`; refine before plotting if warned.
4. **Spatial geometry**: Follow `spatial.geometry`: `2d_grid`/`2Dmap` → `plot_style="2Dmap"` (never `"wafer"`); `wafer` → `plot_style="wafer"`; `line_scan` → `"line"`/`"scatter"`; `ambiguous` → inspect metadata or ask user.
5. **Follow-ups & targeting**: Reuse `x`/`y`/`z`/`df_name`/`filters` on follow-ups; use `update_graph` on open graphs; pass exact `df_name` to DataFrame tools (`update_graph`/`delete_graph` take `graph_id`).
