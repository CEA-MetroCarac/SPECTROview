---
hide:
  - navigation
  - toc
---

# Data Visualization

<div class="viz-hero" markdown>

Explore the complete visual showcase of **SPECTROview** — from single and overlaid 1D spectra to hyperspectral 2D maps and all **20 publication-ready plot styles** available in the **Graphs** workspace.

<div class="viz-stats">
  <span class="viz-stat">3 Workspaces</span>
  <span class="viz-stat">20 Graph Plot Styles</span>
  <span class="viz-stat">10 Style Presets</span>
  <span class="viz-stat">Click figures to zoom</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-maps-workspaces">Spectra &amp; Maps Workspaces</a>
  <a class="viz-jump-pill" href="#graph-workspace">Graph Workspace (20 Styles)</a>
  <a class="viz-jump-pill" href="#built-in-style-presets-themes">Style Presets &amp; Themes</a>
</div>

</div>

---

## Spectra & Maps Workspaces

The **Spectra** and **Maps** workspaces combine interactive 1D curve inspection, multi-spectra overlays, real-time spectral range bracketing, 2D intensity heatmaps, and spatial mapping for large hyperspectral acquisitions.

### Single & Overlaid Spectra

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Single Spectrum with RGB Range Brackets](user_manual_images/Spectra_Maps/rgb_spectra_bracketing.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Single Spectrum &amp; Range Brackets</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Single Raman spectrum with interactive Red, Blue, and Green draggable spectral range selectors driving real-time Live Maps integration.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9653;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_single_fit.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Single Fitted Spectrum &amp; Baseline</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Deconvolved single spectrum showing the raw curve, subtracted baseline, individual peak components, cumulative best-fit line, and residual trace.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Multiple Overlaid Spectra](user_manual_images/Spectra_Maps/spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Multiple Overlaid Spectra</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Simultaneous overlay of multiple selected map spectra with vertical offset sliders, automatic legend labels, and dark theme rendering.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Spectral Series Overlay with Gradient Palette](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer_0.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Spectral Series Overlay</div>
<span class="viz-badge">Series</span>
</div>
<p class="viz-card__desc">Ordered polarization-rotation spectrum series rendered with a continuous gradient palette to track intensity evolution across measurement steps.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Raw vs Normalized Spectra Comparison](user_manual_images/Spectra_Maps/ex_normalization.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Raw vs. Normalized Spectra</div>
<span class="viz-badge">Normalization</span>
</div>
<p class="viz-card__desc">Non-destructive side-by-side comparison of raw intensity curves (left) and peak-normalized spectra (right) to inspect subtle peak shifts.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D Intensity Heatmap for Spectral Series](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D Intensity Heatmap Mode</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Continuous 2D intensity map built directly from a spectral series in SpectraViewer, with Y-axis token parsing and smooth interpolation.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![RGB Live Spectra Variation Curves](user_manual_images/Spectra_Maps/rgb_live_spectra.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">RGB Live Spectra Variation</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Three synchronized 1D variation graphs tracking integrated intensity across the selected spectra series for Red, Blue, and Green intervals.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9633;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_3d_view.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Interactive 3D Spectral View</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Interactive 3D ribbon view displaying spectral axis (X), series index or parsed parameter (Y), and intensity (Z) with free orbit navigation.</p>
</div>
</div>

</div>

### 2D Spectral Maps

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Maps Workspace Overview with Spectra and 2D Heatmap](paper/fig2.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Maps Workspace Overview</div>
<span class="viz-badge">Maps Workspace</span>
</div>
<p class="viz-card__desc">Complete hyperspectral workflow linking an overlaid MoS<sub>2</sub> Raman spectra view, VBF model builder, and interactive 2D amplitude map.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D Spatial Heatmap from MapViewer](user_manual_images/Spectra_Maps/heatmap.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D Spatial Heatmap</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">High-resolution 2D spatial heatmap displaying integrated spectral intensity or any fitted peak parameter across a raster scan grid.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Masked 2D Parameter Map](user_manual_images/Spectra_Maps/masked_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Masked 2D Parameter Map</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Numerical threshold masking isolates the target MoS<sub>2</sub> flake by filtering out background substrate pixels from the fitted area map.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Multi-Channel RGB Live Maps](user_manual_images/Spectra_Maps/rgb_live_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Multi-Channel RGB Live Maps</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Side-by-side Red, Blue, and Green spatial heatmaps updating instantaneously as range brackets are dragged across the Raman spectrum.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9472;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/maps_1d_profile.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">1D Line-Scan / Profile Map</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">Automatic collinear detection switches Live Maps into overlaid 1D spatial profiles along X, Y, or Distance with optional curve normalization.</p>
</div>
</div>

</div>

---

## Graph Workspace

The **Graphs** workspace provides **20 supported plot styles** powered by a single unified rendering backend shared between the desktop GUI, Python Public API (`spectroview.api.graphs`), and MCP tools. Every style below matches the authoritative registry in `spectroview/model/graphs/plot_registry.py`.

<div class="viz-grid" markdown>

<div class="viz-card viz-card--featured" markdown>
<div class="viz-card__media" markdown>

![Graphs Workspace Multi-Plot Showcase](paper/fig6.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Graphs Workspace Multi-Plot Showcase</div>
<span class="viz-badge">MDI Workspace</span>
</div>
<p class="viz-card__desc">Multiple interactive MDI plot windows — including box, wafer, histogram, point, and scatter visualizations — with live filtering, unified styling, and publication export.</p>
</div>
</div>

</div>

### Standard & XY Plots

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9679;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_point.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Statistical point plot showing mean/center markers with optional CI95, SD, or SEM error bars, hue dodging, and line joining.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8943;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Scatter</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Individual (X, Y) observations supporting categorical Z hue grouping, multi-Y series, per-series markers, and twin axes.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9585;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Line</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Connected line plot with multi-Y support, Z hue grouping, configurable line styles, and optional statistical error bands or bars.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9702;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Line + Scatter</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Combined connected lines and discrete data-point markers ideal for calibration curves, ordered series, and comparative overlays.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9605;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_bar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Bar</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Grouped, stacked, vertical, or horizontal bar chart supporting adjustable bar width, alpha, and optional statistical error bars.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9496;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_step.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Step</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Piecewise-constant step plot with configurable alignment (<code>pre</code>, <code>mid</code>, <code>post</code>) and optional area fill for binned spectra or thresholds.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9532;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_errorbar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Error Bar</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Data series rendered with explicit numeric <code>yerr</code>/<code>xerr</code> uncertainty columns or aggregated SD, SEM, and CI95 error bars.</p>
</div>
</div>

</div>

### Statistical & Distribution Plots

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_box.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Box</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Box-and-whisker five-number summary grouped by X category and optional Z hue, with notch and outlier flier visibility toggles.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9671;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_violin.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Violin</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Kernel-smoothed distribution violins across X categories with optional Z hue grouping and embedded inner quartile box markers.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9607;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_histogram.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Histogram</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Univariate distribution histogram of X with customizable bins, hue grouping, optional KDE curve overlay, step outline, density, stacking, and CDF modes.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8767;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_kde.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Density (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Smooth univariate kernel density estimate of X supporting hue grouping, adjustable bandwidth multiplier, and shaded area fill.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8721;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_ecdf.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Exact, bin-free empirical cumulative distribution function of X with optional complementary survival view (1 &minus; F(x)) and hue grouping.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8942;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_strip.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Categorical observation strip plot with deterministic horizontal jitter and optional Z hue dodging to expose raw sample dispersion.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9638;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_hist2d.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D Histogram</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">High-density 2D rectangular histogram or hexbin density plot designed for large bivariate (X, Y) datasets without overplotting.</p>
</div>
</div>

</div>

### Spectroscopy & Multivariate Plots

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8599;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_trendline.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Trendline</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Scatter plot overlaid with polynomial regression fit (orders 1&ndash;10), optional anchor constraints, analytical 95% CI band, and live equation box.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8779;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_waterfall.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Waterfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Vertically offset spectral curves from wide multi-Y columns or long Z-grouped tables, with automatic or custom spacing and optional fill.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9641;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_corr_matrix.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Correlation Matrix</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Annotated correlation heatmap (Pearson, Spearman, or Kendall) across selected Y columns or all numeric columns in a dataset.</p>
</div>
</div>

</div>

### Spatial & Mapping Plots

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9673;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_wafer.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Circular semiconductor wafer spatial heatmap with configurable diameter (mm), linear/log/centered color scales, and summary statistics overlay.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_2dmap.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D Map</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Regular 2D heatmap pivoted over unique (X, Y) coordinates colored by Z, with optional bilinear smoothing and diverging colormaps.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9678;</span>
<span class="viz-placeholder__label">Screenshot pending</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_contour.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Filled or line contour map supporting both regular grids and irregular scattered (X, Y, Z) points with optional level labels.</p>
</div>
</div>

</div>

---

## Built-in Style Presets & Themes

Every **Graphs** plot can be restyled in one click using the **10 built-in style presets** defined in `spectroview/model/graphs/style_presets.py`, keeping visual formatting cleanly separated from your data bindings and annotations.

| Preset | Theme | Color Palette | Description |
|---|---|---|---|
| `spectroview_light` | Light | `default` | Default clean SPECTROview light analysis style. |
| `spectroview_dark` | Dark | `tol_bright` | SPECTROview dark theme with subtle dotted grid and Tol Bright palette. |
| `publication` | Light | `publication_nature` | Journal-ready light style with inward ticks, minor ticks, and Nature-inspired colors. |
| `minimal` | Light | `tol_muted` | Minimalist despined style with subtle grid, frameless legend, and Tol Muted palette. |
| `classic_scientific` | Light | `Dark2` | Traditional serif textbook/APS style with boxed inward ticks and Dark2 palette. |
| `presentation` | Light | `tol_bright` | High-legibility slide style with large fonts, thick lines, and bright colors. |
| `high_contrast` | Light | `high_contrast` | Accessibility-focused bold style with thick spines and high-contrast colors. |
| `grayscale` | Light | `grayscale` | Print-ready monochrome style with serif fonts and luminance-separated grays. |
| `colorblind_safe` | Light | `okabe_ito` | Colorblind-friendly Okabe-Ito palette with clean despined grid. |
| `dark_presentation` | Dark | `okabe_ito` | High-legibility dark-background slide style with Okabe-Ito colors. |

For step-by-step workflows and programmatic scripting, see:

- [Workspace: Spectra & Maps](user_manual/spectra_maps.md) — interactive viewers, normalization, heatmap mode, 3D view, and Live Maps.
- [Workspace: Graphs](user_manual/graphs.md) — plot customization dialog, style templates, data filtering, and statistical formulas.
- [API Reference: Data Visualization (Graphs)](api/graphs.md) — generate all 20 plot styles programmatically with `spectroview.api.graphs`.
