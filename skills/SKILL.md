---
name: spectroview-spectroscopy
category: spectroscopy
description: >-
  Inspect, preprocess, peak-fit, batch-fit, spatially map, and run PCA/NMF on
  Raman, photoluminescence (PL), time-resolved PL (TRPL), and hyperspectral
  datasets using SPECTROview's live Desktop MCP tools (74 tools, 11 resources)
  or headless CLI scripts under scripts/ (.wdf, .spc, .l6s, .l6m, .ngs, .ngc,
  .dat, .txt, .csv, .spectra, .maps, .xlsx). Use when inspecting spectra or
  maps, subtracting baselines, calibrating X axes, detecting/fitting peaks,
  running Vectorized Batch Fit (VBF), mapping 2D/wafer/Line Profile data,
  running PCA/NMF, or using optical/unit calculators.
triggers:
  - spectra
  - spectrum
  - spectral
  - map
  - maps
  - wafer
  - line profile
  - hyperspectral
  - baseline
  - arpls
  - airpls
  - asls
  - modpoly
  - crop
  - normalize
  - calibrate
  - x correction
  - detect peaks
  - peak fit
  - fit
  - vbf
  - batch fit
  - lorentzian
  - gaussian
  - pseudovoigt
  - fano
  - trpl
  - decay
  - pca
  - nmf
  - mva
  - heatmap
  - band ratio
  - spot size
  - penetration depth
  - wdf
  - spc
  - l6m
  - l6s
  - ngs
  - ngc
workspaces:
  - spectra
  - maps
---

# SPECTROview Spectroscopic Processing & Fitting

**SPECTROview is the authoritative numerical engine; the LLM is the reasoning, orchestration, and validation layer.** Never re-implement binary parsers (`.wdf`/`.spc`/`.l6m`/`.l6s`/`.ngs`/`.ngc`), Whittaker baselines, Levenberg-Marquardt fitting, or PCA/NMF in ad-hoc Python.

## Mode 1 — Live Desktop Session via MCP (Primary)

When connected to SPECTROview's unified Desktop MCP catalog (73 tools, 11 resources via `get_context`), execute directly in-memory across `Spectra`, `Maps`, and `Graphs`:

1. **Discover & inspect first**: `list_datasets`, `get_dataset_info(dataset_id)` (returns `spatial.geometry`: `2d_grid` / `wafer` / `line_scan` / `ambiguous`), `get_active_map`, `get_spectrum(dataset_id, max_points=250)` (extrema-preserving downsampling + `prominent_peaks_x`), and full-range `detect_peaks(dataset_id, xmin=..., xmax=...)` (noise-adaptive 2nd-diff noise, pit clamping, empirical FWHM/asymmetry, `recommended_baseline`, `map_p95` scan, Si `calibration_hint`).
2. **Preprocess cleanly**: `crop_spectrum`, `normalize_spectrum(mode="max"|"factor")`, `configure_baseline(mode=..., subtract=True)` (`Linear` auto-anchors endpoints when `points` omitted), `apply_x_correction(measured_peak=..., apply_all=True)` (calibrates all loaded maps/spectra in one call), `reset_preprocessing`.
3. **Fit & validate with VBF**: Prefer `run_batch_fit_workflow(workspace, peaks=[...], range_min=..., range_max=..., baseline={...}, map_type="auto"|"2Dmap"|"Line Profile"|"Wafer_*mm", derived_columns=[...], send_to_graphs_as=...)` (defaults `baseline.is_subtracted=True`). Composable path: `configure_baseline` → `set_fit_configuration` → `fit_spectrum(wait=True)` → `get_fit_results(collect=True, send_to_graphs_as=...)`.
4. **Analyze & map**: `compute_spectral_parameters`, `get_map_heatmap(column, dataset_id=..., include_grid=False)` (compact extrema + wafer zone/quadrant stats only for wafer maps), `extract_map_profile`, `run_pca`/`run_nmf`, `transform_dataframe(new_columns={...})`, `spectroscopy_calculator`.

## Critical Rules

- **Preserve raw data**: Never overwrite original experimental files. Write `.spectra`/`.maps`/`.csv`/`.xlsx`/`.png` only when requested or to explicit output paths (`overwrite=True` required in MCP).
- **Multi-peak & calibration discipline**: Always run full-range `detect_peaks` first; never fit only a dominant Si peak (~520.7 cm⁻¹) while ignoring material peaks. If `calibration_hint` flags a shifted Si substrate peak, calibrate with `apply_x_correction(..., apply_all=True)` before fitting.
- **Spatial geometry accuracy**: Respect classified `spatial.geometry` — `2d_grid` → `2Dmap` (no wafer zone stats); `line_scan` → `Line Profile`; `wafer` → `Wafer_100mm`/`200mm`/`300mm`; `ambiguous` → inspect metadata or ask the user.
- **Validate every fit**: Inspect `fit_quality.warnings` / `validation` (`convergence_rate`, `r_squared`, `bound_warnings` for bound-pegged `x0`/`fwhm`, and `residual_warnings` for unmodeled positive residual peaks). Refine bounds or missing components before drawing physical conclusions.
- **Evidence grounding**: Cite only verbatim numbers from tool outputs; separate quantitative observations, model limitations, and physical hypotheses. Load `spectroview-raman-pl-interpretation` (or [spectroscopy_interpretation.md](./references/spectroscopy_interpretation.md)) for domain assignments.

## Mode 2 — Headless CLI Scripts (Offline / Batch Files)

Resolve `<SKILL_DIR>` relative to this `SKILL.md` file. Every script emits strict JSON (`{"ok": true, ...}` or `{"ok": false, "error": {"type": ..., "message": ...}}`), including argument errors, and auto-prepends an enclosing repo checkout to `sys.path`.

| Task | Script | Key New Flags |
|---|---|---|
| Inspect file/workspace, SNR, spikes, `p95` peaks, geometry, `calibration_hint` | `scripts/inspect_data.py` | `--max-peaks`, `--plot-out` |
| Crop, baseline (`Linear` auto-anchors), normalize, Si X-shift (`x0`+`x`), save | `scripts/preprocess_spectra.py` | `--map-type auto`, `--calibrate-si-measured` |
| Noise-adaptive peak detection (`mean` + `map_p95`) & JSON fit template | `scripts/detect_peaks.py` | `--pixel-idx`, `--save-template` |
| Single, batch, or map VBF fit + bound & residual warnings + derived columns | `scripts/fit_spectra.py` | `--map-type auto`, `--derived-columns`, `--calibrate-si-measured` |
| Band/ratio maps, fit heatmaps, pixel/ROI/zone extraction, line profiles | `scripts/analyze_map.py` | `--map-type auto`, auto `--wafer-size`, `Line Profile` plot |
| PCA / NMF endmembers + L2 reconstruction-error anomaly detection | `scripts/run_mva.py` | `n_clipped_negatives` reported for NMF |
| Spot size, penetration depth, absolute (`nm`/`eV`/`cm-1`) & Raman conversions | `scripts/spectroscopy_calc.py` | `spot-size`, `penetration-depth`, `convert-abs`, `convert-rel` |

## Reference Library

- **[api_and_models.md](./references/api_and_models.md)**: Formats, 8 VBF models & equations, 7 baseline modes, optimizer options, `spectroview.api`, and Desktop MCP catalog (73 tools, 11 resources).
- **[spectroscopy_interpretation.md](./references/spectroscopy_interpretation.md)**: Evidence-grounding rules and high-level Raman/PL/TRPL/MVA caveats.
- **[workflows_and_examples.md](./references/workflows_and_examples.md)**: End-to-end CLI recipes for single Raman, batch comparison, 2D Si map, PL `.l6m` + PCA, wafer zones, Line Profile, and TRPL.
