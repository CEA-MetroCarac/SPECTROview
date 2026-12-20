# Purpose

This file contains factual information about SPECTROview's capabilities. It is referenced when the AI Agent needs to answer questions about what the application can and cannot do.

---

# Supported File Formats

## Spectral Data

| Format | Extension | Description |
|--------|-----------|-------------|
| Text file | `.txt` | Two-column (x, y) plain text, various delimiters |
| CSV | `.csv` | Comma-separated values |
| Renishaw WDF | `.wdf` | Renishaw WiRE spectrometer format (single spectra and maps) |
| HORIBA LabSpec 6 | `.l6s`, `.l6m` | HORIBA LabSpec 6 native binary format (`.l6s` spectra and `.l6m` 2D maps) |
| HORIBA LabSpec 5 | `.ngs`, `.ngc` | HORIBA LabSpec 5 native binary format (`.ngs` spectra and `.ngc` compressed 2D maps) |
| Galactic SPC | `.spc` | Galactic/Thermo Scientific GRAMS format |
| TRPL Data | `.txt`, `.dat` | Time-resolved photoluminescence data |

## Data Tables (Graphs Workspace)

| Format | Extension | Description |
|--------|-----------|-------------|
| Excel | `.xlsx`, `.xls` | Multi-sheet workbooks (each sheet → one DataFrame) |
| CSV | `.csv` | Single DataFrame |

## Project Files

| Format | Extension | Description |
|--------|-----------|-------------|
| SPECTROview project | `.specview` | Full workspace state including fits, graphs, settings |

---

# Workspaces

| Workspace | Tab | Description |
|-----------|-----|-------------|
| **File Loading** | First tab | Import and preview spectral data files |
| **Spectra** | Spectra tab | Interactive peak fitting, baseline correction, spectrum processing |
| **Graphs** | Graphs tab | DataFrame-based plotting with 20 plot styles, 10 style presets, and AI integration |
| **Maps** | Maps tab | 2D hyperspectral map visualisation and spatial analysis |
| **Spectra Store** | Store tab | Batch management of multiple spectra collections |
| **MVA** | MVA tab | Multivariate analysis (PCA, NMF) on spectral datasets |

---

# Plot Capabilities (Graphs Workspace)

## Supported Plot Styles

| Style | String | Use case |
|-------|--------|----------|
| Point | `point` | Statistical point plot with error bars (95% CI) |
| Scatter | `scatter` | Individual data points, optional color grouping |
| Box | `box` | Box-and-whisker distribution by category (notch, outliers) |
| Bar | `bar` | Grouped, stacked, vertical, or horizontal bar chart with optional error bars |
| Line | `line` | Connected line plot (supports multi-Y series and hue) |
| Trendline | `trendline` | Polynomial regression fit (CI band, equation box, anchor) |
| Histogram | `histogram` | Distribution histogram (KDE, step, density, stacked, cumulative) |
| Wafer | `wafer` | Semiconductor wafer spatial map |
| 2D Map | `2Dmap` | General 2D heatmap (X column, Y row, Z value) |
| Line + Scatter | `line_scatter` | Combined line and marker overlay |
| Step | `step` | Piecewise-constant step plot (`pre`/`mid`/`post`, optional fill) |
| Error Bar | `errorbar` | Explicit `yerr_col`/`xerr_col` or statistical uncertainty bars |
| Violin | `violin` | Kernel-smoothed distribution violins across categories |
| Density (KDE) | `kde` | Smooth univariate kernel density estimate |
| ECDF | `ecdf` | Empirical cumulative distribution function |
| Strip | `strip` | Individual points per category with deterministic jitter |
| 2D Histogram | `hist2d` | High-density 2D rectangular or hexbin density plot |
| Waterfall | `waterfall` | Vertically offset spectral curves (multi-Y or hue) |
| Contour | `contour` | Filled or line contour map (regular grid or scattered triangulation) |
| Correlation Matrix | `corr_matrix` | Annotated Pearson/Spearman/Kendall correlation heatmap |

## Color Palettes

Continuous colormaps: `jet`, `viridis`, `plasma`, `inferno`, `magma`, `cividis`, `turbo`, `cool`, `hot`, `YlGnBu`, `YlOrRd`, `seismic`, `bwr`, `coolwarm`, `RdBu_r`, `PiYG`, `Spectral`.
Discrete palettes: `default`, `okabe_ito`, `tol_bright`, `tol_muted`, `tab10`, `Set2`, `Dark2`, `high_contrast`, `grayscale`, `publication_nature`.

## Built-in Style Presets

`spectroview_light`, `spectroview_dark`, `publication`, `minimal`, `classic_scientific`, `presentation`, `high_contrast`, `grayscale`, `colorblind_safe`, `dark_presentation`.

## Plot Properties (Configurable)

- Axis labels and limits (X, Y, Z)
- Log scale (X and Y axes independently)
- Color palette; colormap normalization for wafer/2D map (`colormap_norm`:
  linear/log/centered, `colormap_center` for the centered mode)
- Legend visibility and placement
- Scatter point size
- Trendline polynomial order
- Histogram bin count and KDE overlay
- Plot dimensions (width, height in pixels) and DPI
- Rotation of X-axis tick labels
- Filters (pandas `.query()` expressions)
- Annotations: vline, hline, text, arrow, vspan/hspan (shaded region), box
  (rectangle), callout (text + arrow to a point) — draggable, editable via
  the Annotations tab of the Customize Graph dialog
- Broken axis (`axis_breaks`): skip an uninteresting range on X *or* Y (not
  both at once) via a real two-panel layout — works for every plot style
- Inset (zoom) axes: one optional inset per graph showing the same series
  at its own X/Y limits (`inset_enabled`, `inset_bounds`,
  `inset_xmin`/`xmax`/`ymin`/`ymax`, `inset_show_zoom_indicator`)
- Not exposed as named `plot_graph`/`update_graph` tool parameters (see AI
  Agent Tools below) — set via each tool's `other_properties` dict using
  the MGraph field names above

---

# Peak Models

Available in the Spectra workspace and VBF engine:

- **Gaussian** — symmetric bell curve
- **Lorentzian** — symmetric Lorentzian (Cauchy) peak
- **PseudoVoigt** — linear combination of Gaussian and Lorentzian (α mixing parameter)
- **GaussianAsym** — asymmetric Gaussian with separate left/right FWHM
- **LorentzianAsym** — asymmetric Lorentzian with separate left/right FWHM
- **Fano** — Fano resonance profile (interference asymmetry parameter q)
- **DecaySingleExp** — single exponential decay A·exp(−t/τ) + B
- **DecayBiExp** — bi-exponential decay A₁·exp(−t/τ₁) + A₂·exp(−t/τ₂) + B

---

# Export Capabilities

- **Graph export**: PNG, TIFF, SVG, PDF, EPS with DPI, transparent
  background, physical size (mm/in, journal presets), and an export-time
  theme override, via each graph's own Export dialog
- **Batch graph export**: "Export All" exports every open graph to a
  folder in one pass
- **Multi-panel figure composer**: "Compose Figure" combines several open
  graphs into one exported figure (a grid of subplots), with optional
  shared axis labels (hide interior tick/axis labels) and panel labels
  (a/b/c, A/B/C, i/ii/iii, or numeric)
- **Table export**: Copy to clipboard as TSV from the AI chat DataFrame preview
- **Project export**: Save full workspace as `.specview` file
- **Batch fit results**: Export VBF results as CSV or Excel

---

# AI Agent Tools

The integrated AI Agent shares the **complete Desktop MCP server catalog** (72 tools, 10 resources via `get_context`, and 3 workflow prompts) backed by `SpectroviewApplicationAPI`, giving identical capabilities to external MCP clients:

| Domain | Representative Tools |
|--------|---------------------|
| **Application & Datasets** | `get_application_state`, `load_files`, `list_datasets`, `list_spectra`, `get_dataset_info`, `get_active_map`, `select_spectra`, `select_map`, `save_workspace`, `send_results_to_graphs` |
| **Spectral Preprocessing** | `crop_spectrum`, `normalize_spectrum`, `subtract_baseline`, `apply_x_correction`, `reset_preprocessing` |
| **Baseline & VBF Fitting** | `list_fitting_models`, `detect_peaks`, `delete_peaks`, `configure_baseline`, `set_fit_configuration`, `run_batch_fit_workflow`, `fit_spectrum`, `get_fit_status`, `get_fit_results`, `enrich_fit_results`, `save_fit_model_template`, `load_fit_model_template` |
| **Analysis, MVA & Calculators** | `query_dataframe`, `get_statistics`, `analyze_dataframe`, `transform_dataframe`, `compute_spectral_parameters`, `run_pca`, `run_nmf`, `get_map_heatmap`, `extract_map_profile`, `spectroscopy_calculator` |
| **Graphs, Styling & Export** | `describe_graph_capabilities`, `load_dataframe`, `select_dataframe`, `plot_graph`, `plot_graphs`, `update_graph`, `delete_graph`, `duplicate_graph`, `list_graphs`, `export_graph`, `compose_multipanel_figure`, `apply_graph_style`, `apply_plot_recipe` |
| **Resources** | `get_context(uri=...)` exposing all 10 `spectroview://` resources |

For a general question that doesn't require a data operation, reply with plain text instead of calling a tool.
