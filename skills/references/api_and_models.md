# SPECTROview API, Models, and Engine Reference

## 1. Supported File Formats

### Spectral & Hyperspectral Data (`spectroview.api.io`)

| Format | Extensions | Loader | Notes |
|---|---|---|---|
| Plain text | `.txt` | `load_spectra` / `load_map` | 2-col `(x, y)` = discrete spectrum; wide matrix `(Y, X, ...)` or `(X, Y, ...)` = 2D map. Raw Renishaw long TXT (`#X #Y #Wave #Intensity`) requires `io.convert_renishaw_map(in_path, out_path)` first. |
| CSV | `.csv` | `load_spectra` / `load_map` / `load_dataset` | Supports spectral CSVs, wafer CSVs (`Dynamic Sitebased Spectral...`), and tabular spreadsheets. |
| Renishaw WiRE | `.wdf` | `load_spectra` / `load_map` | Extracts binary spectra/maps + instrument metadata (`Laser Wavelength (nm)`, `Grating`, `Objective Used`, `Exposure Time (s)`, `Accumulations`, etc.). |
| HORIBA LabSpec 6 | `.l6s`, `.l6m` | `load_spectra` / `load_map` | `.l6s` = single/discrete spectra; `.l6m` = hyperspectral 2D map + full metadata (`X-axis Unit`, `X Step Size (µm)`, `Y Step Size (µm)`, etc.). |
| HORIBA LabSpec 5 | `.ngs`, `.ngc` | `load_spectra` / `load_map` | `.ngs` = spectrum/map; `.ngc` = compressed map. |
| Galactic GRAMS | `.spc` | `load_spectra` / `load_map` | Single (`fnsub == 1`) or multifile map (`fnsub > 1`) + metadata. |
| TRPL | `.dat` | `load_spectra` | Time-resolved photoluminescence decay curves (`Bin Resolution (ns)` metadata). |
| SPECTROview Workspaces | `.spectra`, `.maps`, `.graphs` | `SpectraWorkspace.load` / `MapsWorkspace.load` | Format v2 ZIP (`.spectra`/`.maps`: `metadata.json` + `.npz` + `.parquet`, persists per-map `Map Type`); format v4 ZIP (`.graphs`). |
| Tabular Data | `.xlsx`, `.xls`, `.csv` | `io.load_dataset` | Dict of `{sheet_or_table_name: DataFrame}` for Graphs workspace / plotting. |

---

## 2. Vectorized Batch Fit (VBF) Models (`BATCHED_MODELS`)

All 8 models in `spectroview/fit_engine/models.py` have analytical Jacobians and run simultaneously across all $N$ spectra as `(N, M)` tensors:

| Model Name | Parameters (`param_hints`) | Mathematical Definition | Typical Use |
|---|---|---|---|
| `Gaussian` | `ampli`, `fwhm`, `x0` | $\text{ampli}\cdot\exp\!\left(-4\ln 2 \left(\frac{x-x_0}{\text{fwhm}}\right)^2\right)$ | PL bands, inhomogeneous/instrument-broadened peaks |
| `Lorentzian` | `ampli`, `fwhm`, `x0` | $\frac{\text{ampli}}{1 + 4\left(\frac{x-x_0}{\text{fwhm}}\right)^2}$ | Homogeneous crystalline Raman phonon modes |
| `PseudoVoigt` | `ampli`, `fwhm`, `x0`, `alpha` | $\alpha G(x) + (1-\alpha)L(x)$, $\alpha \in [0, 1]$ | Mixed Lorentzian/Gaussian peaks ($\alpha$ = Gaussian fraction) |
| `GaussianAsym` | `ampli`, `fwhm_l`, `fwhm_r`, `x0` | Piecewise Gaussian with `fwhm_l` ($x<x_0$) and `fwhm_r` ($x\ge x_0$) | Asymmetric PL bands, band-tail emission |
| `LorentzianAsym` | `ampli`, `fwhm_l`, `fwhm_r`, `x0` | Piecewise Lorentzian with `fwhm_l` ($x<x_0$) and `fwhm_r` ($x\ge x_0$) | Asymmetric Raman peaks (strain gradients, phonon confinement) |
| `Fano` | `ampli`, `fwhm`, `x0`, `q` | $\text{ampli}\cdot\frac{(q+\varepsilon)^2}{1+\varepsilon^2}$, $\varepsilon=\frac{2(x-x_0)}{\text{fwhm}}$ | Electron-phonon Fano interference (heavily doped Si, metallic SWCNTs) |
| `DecaySingleExp` | `A`, `tau`, `B` | $A\cdot\exp(-x/\tau) + B$ | Single-lifetime TRPL decay |
| `DecayBiExp` | `A1`, `tau1`, `A2`, `tau2`, `B` | $A_1\exp(-x/\tau_1) + A_2\exp(-x/\tau_2) + B$ | Two-component TRPL (fast trapping $\tau_1$ + radiative $\tau_2$) |

### Parameter Hints & Output Columns

Each parameter in `build_fit_model(peaks)` accepts `value`, `min`, `max`, `vary`, and `expr` (algebraic constraint referencing `m01_x0`, `m02_fwhm`, etc. with `np`, `pi`, `sqrt`, `exp`, `log`, `sin`, `cos`).

Always populate `peak_labels` so `SpectraStore.build_fit_results_df()` emits:

- `Filename`, (`X`, `Y` for maps; plus `Zone` and `Quadrant` only when `is_wafer_map_type(map_type)` is `True`)
- `x0_<label>`, `fwhm_<label>`, `ampli_<label>`, `area_<label>`, plus shape parameters (`alpha_`, `q_`, `fwhm_l_`, `fwhm_r_`, `A_`, `tau_`, `B_`)
- `R2`: per-spectrum coefficient of determination

Wafer quadrant convention in `SpectraStore.build_fit_results_df()`: `Q1` (`x<0, y<0`), `Q2` (`x<0, y>0`), `Q3` (`x>0, y>0`), `Q4` (`x>0, y<0`); points on `x==0` or `y==0` remain `NaN`. Zones: `Center` (`r <= 0.35 R`), `Mid-Radius`, `Edge` (`r >= 0.8 R`).

---

## 3. Baseline Modes & Spatial Map Types

### Baseline Modes (`spectroview/fit_engine/baseline.py`)

| Mode | Type | Key Parameters |
|---|---|---|
| `arpls` | Automatic (Whittaker) | `coef`: $\log_{10}(\lambda)$, default `5.0` ($\lambda = 10^5$). Best default for curved fluorescence backgrounds. |
| `airpls` | Automatic (Whittaker) | `coef`: $\log_{10}(\lambda)$, adaptive iterative PLS. |
| `asls` | Automatic (Whittaker) | `coef`: $\log_{10}(\lambda)$, classic asymmetric least squares. |
| `modpoly` | Automatic (Polynomial) | `order_max`: polynomial degree (default `3`). |
| `sonneveld_vesser` | Automatic (Classification) | `coef`: iteration count (default `100`). |
| `Linear` | Manual (Vectorized) | `points`: `[[x1, ...], [y1, ...]]`, `attached`, `sigma`. **Omitting `points` auto-anchors endpoints using robust edge medians.** |
| `Polynomial` | Manual (Vectorized) | Requires `points` (`>=2` anchors) plus `order_max` (default `3`). |

### Canonical Map Types (`spectroview/model/spectra/heatmap.py`)

- `2Dmap`: regular rectangular raster grid (no interpolation, no wafer zone stats).
- `Line Profile`: dedicated 1D collinear scan mode (snapped hover readout, range selection).
- `Wafer_100mm`, `Wafer_200mm`, `Wafer_300mm` (aliases: `wafer`, `auto`; CLI also accepts legacy `wafer_100`/`200`/`300`).
- `classify_spatial_map(x, y, metadata)` returns `geometry` in `{"wafer", "2d_grid", "line_scan", "ambiguous"}` plus `inferred_wafer_diameter` and `suggested_plot_style`.

### Optimizer `fit_params`

- `loss`: `"linear"`, `"soft_l1"` (robust to cosmic rays/outliers), `"huber"`
- `f_scale`: inlier/outlier scale margin (default `1.0`)
- `max_ite`: max iterations (default `200`); `xtol`, `ftol` (default `1e-4`)
- `fit_negative`: `bool` (default `False` — negative intensities weighted `0.0`)
- `coef_noise`: `float` (default `0` — points below `coef_noise * MAD_noise` weighted `0.0`)

---

## 4. `spectroview.api` Modules

- `spectroview.api.io`: `load_spectra`, `load_map`, `load_dataset`, `load_spectra_to_matrix`, `convert_renishaw_map`, `export_results`
- `spectroview.api.preprocessing`: `subtract_baseline`, `crop_spectra`, `normalize_spectra`
- `spectroview.api.fitting`: `build_fit_model`, `fit_batch`, `apply_fit_model`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template`
- `spectroview.api.workspace`: `SpectraWorkspace`, `MapsWorkspace`
- `spectroview.api.analysis`: `pca`, `nmf`, `reconstruction_error`
- `spectroview.api.calculators`: `calc_spot_size`, `calc_penetration_depth`, `convert_absolute_units`, `convert_relative_units`
- `spectroview.api.graphs`: all **20 plot helpers** (`plot_scatter`, `plot_point`, `plot_box`, `plot_trendline`, `plot_line`, `plot_bar`, `plot_histogram`, `plot_2dmap`, `plot_wafer`, `plot_line_scatter`, `plot_step`, `plot_errorbar`, `plot_violin`, `plot_kde`, `plot_ecdf`, `plot_strip`, `plot_hist2d`, `plot_waterfall`, `plot_contour`, `plot_corr_matrix`), `list_plot_types`, `list_style_presets`, `apply_style_preset`, and plot-recipe CRUD.

---

## 5. Desktop MCP Catalog (73 Tools · 11 Resources · 3 Prompts)

Available both in the integrated AI Chat (`VMChat` + `MCPHub`) and at `http://127.0.0.1:8765/mcp` when enabled in Settings:

- **Session & Selection**: `get_application_state`, `get_active_workspace`, `set_active_workspace`, `get_current_selection`, `list_datasets`, `get_dataset_info`, `list_spectra`, `get_spectrum`, `get_current_spectrum`, `get_active_map`, `load_files`, `load_dataframe`, `select_spectra`, `select_map`, `select_dataframe`, `set_spectra_active`, `extract_map_spectra`, `remove_dataset`, `clear_workspace`, `save_workspace`, `export_spectral_data`, `export_results`, `convert_renishaw_map`, `show_graph`.
- **Preprocessing & VBF Fitting**: `crop_spectrum`, `normalize_spectrum`, `configure_baseline`, `subtract_baseline`, `apply_x_correction` (`apply_all=True`), `reset_preprocessing`, `detect_peaks` (`xmin`/`xmax`, `p95`, `calibration_hint`), `list_fitting_models`, `get_fit_configuration`, `set_fit_configuration`, `run_batch_fit_workflow`, `delete_peaks`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template`, `fit_spectrum` (`wait=True`), `get_fit_status`, `cancel_fit`, `get_fit_results` (`fit_quality`, `send_to_graphs_as`), `enrich_fit_results`, `send_results_to_graphs`.
- **Analysis, MVA & Calculators**: `query_dataframe`, `get_statistics`, `analyze_dataframe`, `transform_dataframe` (`new_columns`), `run_pca`, `run_nmf`, `compute_spectral_parameters`, `get_map_heatmap` (`include_grid=False` default), `extract_map_profile`, `spectroscopy_calculator`.
- **Graphs Workspace (20 Styles, 10 Presets)**: `describe_graph_capabilities`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `duplicate_graph`, `delete_graph`, `undo_graph_action`, `redo_graph_action`, `list_graph_styles_and_recipes`, `apply_graph_style`, `save_graph_style_template`, `save_plot_recipe`, `apply_plot_recipe`, `export_graph`, `compose_multipanel_figure`.
- **Domain Skills**: `get_skill(skill_name, reference=None, mode="mcp"|"full")` plus resource `spectroview://skills`.
- **Other Resources (10)**: `spectroview://application/state`, `workspace/current`, `datasets`, `dataframes/detail`, `graphs/detail`, `graphs/current`, `fit/current`, `fit/results`, `capabilities`, `styles_and_recipes`.
- **Workflow Prompts (3)**: `spectrum_fitting_workflow`, `hyperspectral_map_workflow`, `publication_plotting_workflow`.
