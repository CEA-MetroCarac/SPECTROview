---
name: spectroview-spectroscopy
description: >-
  Inspect, preprocess, peak-fit, batch-fit, spatially map, and interpret Raman,
  photoluminescence (PL), time-resolved PL (TRPL), and hyperspectral datasets
  using the installed SPECTROview engine (.wdf, .spc, .l6s, .l6m, .ngs, .ngc,
  .dat, .txt, .csv, .spectra, .maps, .xlsx). Use this skill whenever the user
  asks to inspect spectra or maps, subtract baselines, detect or fit peaks,
  run vectorized batch fitting (VBF), extract map heatmaps/profiles/zones,
  run PCA or NMF on spectral data, convert spectroscopic units, or interact
  with an active SPECTROview desktop session.
---

# SPECTROview Spectroscopic Data Inspection and Processing

## Core Principle

**SPECTROview is the authoritative numerical engine; Gemini is the reasoning, orchestration, and scientific interpretation layer.**

- Always delegate file parsing, preprocessing, baseline estimation, peak fitting (VBF), hyperspectral gridding, PCA/NMF, and unit conversions to the skill scripts under `scripts/` (which call `spectroview.api`) or to SPECTROview's Desktop MCP tools when a live GUI session is open.
- **Never** re-implement Renishaw/HORIBA/Galactic binary parsers, `pybaselines` wrappers, Levenberg-Marquardt peak fitting, or PCA/NMF in ad-hoc Python scripts.
- **Resolve script paths relative to this `SKILL.md` file's parent directory** (referred to below as `<SKILL_DIR>`), so commands work regardless of the current working directory.

---

## Dual-Mode Tool Routing

### Mode 1 — Headless Deterministic Processing (Default for files, batches & maps)

Run `<SKILL_DIR>/scripts/<tool>.py` with Python. Every script prints strict JSON (`{"ok": true, ...}` or `{"ok": false, "error": ...}`).

| User Request | Script | Reference |
|---|---|---|
| Inspect file structure, metadata, SNR, spikes, prominent peaks | `scripts/inspect_data.py` | [api_and_models.md](./references/api_and_models.md) |
| Crop range, subtract baseline, normalize, shift/calibrate X, save `.spectra`/`.maps` | `scripts/preprocess_spectra.py` | [api_and_models.md](./references/api_and_models.md) |
| Detect peaks and build a GUI-compatible `.json` fit template | `scripts/detect_peaks.py` | [api_and_models.md](./references/api_and_models.md) |
| Single-spectrum or VBF batch/map peak or TRPL decay fitting + validation | `scripts/fit_spectra.py` | [workflows_and_examples.md](./references/workflows_and_examples.md) |
| Band intensity/ratio maps, fit heatmaps, pixel/ROI extraction, line profiles, wafer zones | `scripts/analyze_map.py` | [workflows_and_examples.md](./references/workflows_and_examples.md) |
| PCA, NMF endmember extraction, and L2 reconstruction-error anomaly detection | `scripts/run_mva.py` | [workflows_and_examples.md](./references/workflows_and_examples.md) |
| Laser spot size, penetration depth, absolute (`nm`/`eV`/`cm-1`) & Raman shift conversions | `scripts/spectroscopy_calc.py` | [api_and_models.md](./references/api_and_models.md) |

### Mode 2 — Live Desktop Session Control (Only when user targets an open SPECTROview GUI)

When SPECTROview is running with its local MCP endpoint enabled (`http://127.0.0.1:8765/mcp`) and the user asks about *currently open* data or graphs:

1. Read state first: `get_application_state`, `get_active_workspace`, `list_datasets`, `get_current_selection`.
2. Inspect spectra or tables read-only: `get_dataset_info`, `get_spectrum`, `get_current_spectrum`, `query_dataframe`, `get_statistics`.
3. Operate through existing GUI state: `crop_spectrum`, `normalize_spectrum`, `subtract_baseline`, `fit_spectrum` (poll `get_application_state`, then `get_fit_results`), `plot_graph`, `plot_graphs`, `update_graph`, `delete_graph`, `show_graph`, `export_results`.
4. Note: `fit_spectrum` via Desktop MCP runs an already-attached fit model; to design/apply a new fit model headlessly and open it in the GUI later, use `scripts/detect_peaks.py` + `scripts/fit_spectra.py --save-workspace ...`.

---

## Mandatory Operating Procedure

Follow this five-step workflow for every spectroscopic task:

### 1. Always Inspect First
- Run `inspect_data.py <input>` before recommending or applying any preprocessing or fit model.
- Check: `n_spectra`, `n_points_current`, `x_axis` range and `unit_hint` (`cm-1`, `eV`, `nm`, `ns`), `quality.median_noise`, `quality.estimated_snr`, `cosmic_ray_spike_suspect_spectra`, `prominent_peaks`, and `metadata` (`Laser Wavelength (nm)`, `Grating`, `Objective Used`, `Exposure Time (s)`, `Laser Power (%)`).

### 2. Preserve Raw Experimental Data
- **Never** overwrite or modify original input files (`.wdf`, `.spc`, `.l6s`, `.l6m`, `.ngs`, `.ngc`, `.dat`, `.txt`, `.csv`).
- All preprocessing and fitting operate in memory on working arrays (`x`, `Y`), preserving raw (`x0`, `Y0`).
- Only write output artifacts (`.spectra`, `.maps`, `.json`, `.csv`, `.xlsx`, `.png`) to explicit user-specified or scratch/workspace paths.

### 3. Select Parameters & Models Transparently
- **Ambiguity rule**: If peak count, target ROI, lineshape (`Lorentzian` vs `Gaussian` vs `PseudoVoigt` vs `Fano`), or wafer size (`300`/`200`/`100` mm) is genuinely ambiguous and multiple distinct interpretations exist, ask the user briefly or run `detect_peaks.py` first to propose a concrete model for confirmation.
- **Physical defaults**:
  - Raman phonon modes (crystalline solids, 2D materials): `Lorentzian` or `PseudoVoigt`; asymmetric heavily doped/metallic modes: `Fano`; broad fluorescence background: `arpls` (`--baseline-coef 5.0`) or `Polynomial`.
  - Photoluminescence (PL) excitonic/defect bands: `Gaussian` or `PseudoVoigt`; asymmetric tailing: `GaussianAsym`.
  - TRPL decays: `DecaySingleExp` or `DecayBiExp`.
  - Cosmic-ray / outlier robustness in batch fits: `--loss soft_l1 --f-scale 1.0`.
- **Critical SPECTROview `fit_model` rules**:
  - `fit_spectra.py` embeds `--range-min`, `--range-max`, and `--baseline-mode` into `fit_model` so `ws.set_fit_model()` applies them cleanly together.
  - Always label peaks (`--labels E2g,A1g` etc.) so fit result tables contain `x0_<label>`, `fwhm_<label>`, `ampli_<label>`, `area_<label>`, and `R2`.

### 4. Validate Every Result Before Reporting
- Inspect the JSON `validation` block from `fit_spectra.py`:
  - Check `convergence_rate` (flag if `< 0.95` or `< 1.0` for single spectra).
  - Check `r_squared.median`, `r_squared.p5`, and `n_below_min_r2`.
  - **Check `bound_warnings`**: if any parameter is pinned to `min` or `max` bounds, report it explicitly and widen bounds or adjust the model before drawing physical conclusions.
- When generating plots (`--plot-out`), inspect the residual panel / map visualization before summarizing.

### 5. Ground Scientific Interpretation in Observed Data
Read [spectroscopy_interpretation.md](./references/spectroscopy_interpretation.md) before writing physical interpretations. In every scientific answer:
- **Never fabricate numbers, peak positions, R² values, or metadata** not present in tool outputs.
- Explicitly separate:
  1. **Quantitative Observations** (exact fitted `x0`, `fwhm`, `ampli`, `area`, `R2`, shifts $\Delta\omega$, intensity/area ratios, spatial quantiles, PCA variance ratios, acquisition metadata).
  2. **Processing & Model Limitations** (crop window, baseline algorithm, lineshape assumption, non-converged or bound-pinned pixels).
  3. **Physical Hypotheses** (clearly framed as hypotheses consistent with the observations, e.g., biaxial tensile strain vs n-type doping, layer thickness, disorder/crystallinity, exciton vs trion emission, non-radiative quenching).

---

## Error Handling

- If any script returns `{"ok": false, "error": {"type": ..., "message": ...}}`, read the message directly:
  - `LoadError` / unsupported format or empty dataset: verify path and format with `inspect_data.py` (for raw Renishaw long-format TXT `#X #Y #Wave #Intensity`, convert first via `spectroview.api.io.convert_renishaw_map`).
  - `FitModelError` / `ValueError` (e.g., unknown model name, crop excludes all points, manual baseline missing `--baseline-points`): fix the parameter and retry once; if still failing, explain the exact gap to the user.
  - Missing fit results when calling `analyze_map.py --action fit_map`: run `fit_spectra.py --save-workspace ...` first, or use `analyze_map.py --action band_map` for fit-free spectral mapping.

---

## Reference Library

- **[api_and_models.md](./references/api_and_models.md)**: Supported file formats, `spectroview.api` surface, all 8 VBF models & equations, baseline configurations, optimizer options, Desktop MCP tools.
- **[spectroscopy_interpretation.md](./references/spectroscopy_interpretation.md)**: Domain interpretation rules for Raman, PL, TRPL, hyperspectral maps, and PCA/NMF; strict evidence-grounding rules.
- **[workflows_and_examples.md](./references/workflows_and_examples.md)**: End-to-end command recipes for single Raman spectra, batch comparison, 2D Si map fitting, PL `.l6m` mapping + PCA, wafer zone analysis, and TRPL decay fitting.
