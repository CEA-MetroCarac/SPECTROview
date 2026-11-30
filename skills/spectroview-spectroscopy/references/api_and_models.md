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
| SPECTROview Workspaces | `.spectra`, `.maps` | `SpectraWorkspace.load` / `MapsWorkspace.load` | Format v2 ZIP (`metadata.json` + `.npz` arrays + `.parquet` results). Fully interchangeable with the SPECTROview GUI. |
| Tabular Data | `.xlsx`, `.xls`, `.csv` | `io.load_dataset` | Dict of `{sheet_or_table_name: DataFrame}` for Graphs workspace / plotting. |

---

## 2. Vectorized Batch Fit (VBF) Models (`BATCHED_MODELS`)

All 8 models in `spectroview/fit_engine/models.py` have analytical Jacobians and run simultaneously across all $N$ spectra as `(N, M)` tensors:

| Model Name | Parameters (`param_hints`) | Mathematical Definition | Typical Use |
|---|---|---|---|
| `Gaussian` | `ampli`, `fwhm`, `x0` | $\text{ampli}\cdot\exp\!\left(-4\ln 2 \left(\frac{x-x_0}{\text{fwhm}}\right)^2\right)$ | PL bands, inhomogeneous/instrument-broadened peaks |
| `Lorentzian` | `ampli`, `fwhm`, `x0` | $\frac{\text{ampli}}{1 + 4\left(\frac{x-x_0}{\text{fwhm}}\right)^2}$ | Homogeneous crystalline Raman phonon modes |
| `PseudoVoigt` | `ampli`, `fwhm`, `x0`, `alpha` | $\alpha G(x) + (1-\alpha)L(x)$, $\alpha \in [0, 1]$ | Mixed Lorentzian/Gaussian peaks (note: $\alpha$ is Gaussian fraction!) |
| `GaussianAsym` | `ampli`, `fwhm_l`, `fwhm_r`, `x0` | Piecewise Gaussian with `fwhm_l` ($x<x_0$) and `fwhm_r` ($x\ge x_0$) | Asymmetric PL bands, band-tail emission |
| `LorentzianAsym` | `ampli`, `fwhm_l`, `fwhm_r`, `x0` | Piecewise Lorentzian with `fwhm_l` ($x<x_0$) and `fwhm_r` ($x\ge x_0$) | Asymmetric Raman peaks (strain gradients, phonon confinement) |
| `Fano` | `ampli`, `fwhm`, `x0`, `q` | $\text{ampli}\cdot\frac{(q+\varepsilon)^2}{1+\varepsilon^2}$, $\varepsilon=\frac{2(x-x_0)}{\text{fwhm}}$ | Electron-phonon Fano interference (heavily doped Si, metallic SWCNTs, graphene) |
| `DecaySingleExp` | `A`, `tau`, `B` | $A\cdot\exp(-x/\tau) + B$ | Single-lifetime TRPL decay |
| `DecayBiExp` | `A1`, `tau1`, `A2`, `tau2`, `B` | $A_1\exp(-x/\tau_1) + A_2\exp(-x/\tau_2) + B$ | Two-component TRPL (fast trapping $\tau_1$ + radiative $\tau_2$) |

### Parameter Hints Schema

Each parameter in `build_fit_model(peaks)` accepts:
- `value` (`float`): initial guess
- `min` (`float`): lower bound (default `-inf`)
- `max` (`float`): upper bound (default `+inf`)
- `vary` (`bool`): `True` to optimize, `False` to hold fixed
- `expr` (`str` or `None`): analytical constraint expression referencing other parameters by prefixed index (`m01_x0`, `m02_fwhm`, etc.) with `np`, `pi`, `sqrt`, `exp`, `log`, `sin`, `cos` (evaluated with analytical dual-number Jacobians!).

### Peak Labels & Output DataFrame Columns

Always populate `fit_model["peak_labels"]` with one label per peak (e.g. `["E2g", "A1g"]`). `SpectraStore.build_fit_results_df()` then emits clean columns:
- `Filename`, (`X`, `Y` for maps; plus `Zone`, `Quadrant` when `map_type` is `wafer_300`/`wafer_200`/`wafer_100`)
- `x0_<label>`, `fwhm_<label>`, `ampli_<label>`, `area_<label>`, plus any shape-specific parameters (`alpha_<label>`, `q_<label>`, `fwhm_l_<label>`, `fwhm_r_<label>`, or `A_...`, `tau_...`, `B_...`)
- `R2`: per-spectrum coefficient of determination

---

## 3. Baseline & Optimizer Configuration

### Baseline Modes (`spectroview/fit_engine/baseline.py`)

| Mode | Type | Key Parameters |
|---|---|---|
| `arpls` | Automatic (Whittaker) | `coef`: $\log_{10}(\lambda)$, default `5.0` ($\lambda = 10^5$). Recommended default for fluorescence/Raman backgrounds. |
| `airpls` | Automatic (Whittaker) | `coef`: $\log_{10}(\lambda)$, adaptive iterative PLS for varying noise levels. |
| `asls` | Automatic (Whittaker) | `coef`: $\log_{10}(\lambda)$, classic asymmetric least squares. |
| `modpoly` | Automatic (Polynomial) | `order_max`: polynomial degree (e.g. `3`). |
| `sonneveld_vesser` | Automatic (Classification) | `coef`: number of iterations (default `100`). |
| `Linear` | Manual (Vectorized) | `points`: `[[x1, x2, ...], [y1, y2, ...]]`, `attached`: `bool`, `sigma`: Gaussian smoothing width if attached. |
| `Polynomial` | Manual (Vectorized) | Same as `Linear` plus `order_max` (default `3`). |

> **Important**: `SpectraWorkspace.set_fit_model()` resets `md.x`/`md.Y` back to raw `md.x0`/`md.Y0` before applying `fit_model["range_min"]`, `fit_model["range_max"]`, and `fit_model["baseline"]` (when `"is_subtracted": True`). The skill's `fit_spectra.py` handles this automatically.

### Optimizer `fit_params` (`VBFengine` + `compute_fit_weights`)

- `loss`: `"linear"` (standard least squares), `"soft_l1"` (recommended when cosmic-ray spikes or outliers exist), `"huber"`
- `f_scale`: inlier/outlier scale margin (default `1.0`)
- `max_ite`: maximum Levenberg-Marquardt iterations (default `200`)
- `xtol`, `ftol`: convergence tolerances (default `1e-4`)
- `fit_negative`: `bool` (default `False` — negative intensities get weight `0.0`)
- `coef_noise`: `float` (default `0` — if `> 0`, points where 5-point moving average `< coef_noise * MAD_noise` get weight `0.0`)

---

## 4. `spectroview.api` Modules Summary

- `spectroview.api.io`: `load_spectra`, `load_map`, `load_dataset`, `load_spectra_to_matrix`, `convert_renishaw_map`, `export_results`
- `spectroview.api.preprocessing`: `subtract_baseline`, `crop_spectra`, `normalize_spectra`
- `spectroview.api.fitting`: `build_fit_model`, `fit_batch`, `apply_fit_model`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template`
- `spectroview.api.workspace`: `SpectraWorkspace`, `MapsWorkspace`
- `spectroview.api.analysis`: `pca`, `nmf`, `reconstruction_error`
- `spectroview.api.calculators`: `calc_spot_size`, `calc_penetration_depth`, `convert_absolute_units`, `convert_relative_units`
- `spectroview.api.graphs`: `plot_scatter`, `plot_point`, `plot_box`, `plot_trendline`, `plot_line`, `plot_bar`, `plot_histogram`, `plot_2dmap`, `plot_wafer`, plus plot-recipe CRUD

---

## 5. Live Desktop MCP Tools (Opt-In `http://127.0.0.1:8765/mcp`)

Available when the SPECTROview GUI is running with Desktop MCP enabled:
- **Session & Selection**: `get_application_state`, `get_active_workspace`, `get_current_selection`, `list_datasets`, `get_dataset_info`, `get_spectrum`, `get_current_spectrum`, `get_active_map`
- **Processing & Fitting**: `crop_spectrum`, `normalize_spectrum`, `subtract_baseline`, `get_fit_configuration`, `fit_spectrum`, `get_fit_results`, `export_results`
- **Graphs Workspace**: `query_dataframe`, `get_statistics`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `delete_graph`, `load_dataframe`, `show_graph`
