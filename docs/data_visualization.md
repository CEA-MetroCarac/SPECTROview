---
hide:
  - navigation
  - toc
---

# Data Visualization { #data-visualization }

<div class="viz-hero" markdown>

Explore the complete visual showcase of **SPECTROview** — powered by a dedicated collection of reproducible synthetic scientific datasets and **40 native figures** exported directly from the application's **Spectra Viewer**, **Map Viewer**, and **Graph Workspace** rendering engines.

<div class="viz-stats">
  <span class="viz-stat">3 Workspaces</span>
  <span class="viz-stat">40 Native Figures</span>
  <span class="viz-stat">20 Graph Plot Styles</span>
  <span class="viz-stat">10 Style Presets</span>
  <span class="viz-stat">15 Dedicated Datasets</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-viewer">Spectra Viewer (8)</a>
  <a class="viz-jump-pill" href="#map-viewer">Map Viewer (8)</a>
  <a class="viz-jump-pill" href="#graph-workspace">Graph Workspace (20 Styles)</a>
  <a class="viz-jump-pill" href="#advanced-customization-style-presets">Customization &amp; Presets</a>
  <a class="viz-jump-pill" href="#dedicated-datasets-coverage-matrix">Datasets &amp; Coverage Matrix</a>
</div>

</div>

---

## Spectra Viewer { #spectra-viewer }

The **Spectra Viewer** (`VSpectraViewer`) handles interactive 1D inspection, multi-spectra overlays, view-only normalization, logarithmic scaling, baseline/VBF deconvolution overlays, filename-token series colorbars, 2D intensity heatmaps, 3D spectral ribbons, and real-time RGB range curves (`VLiveMaps`). Every figure below was rendered natively by **SPECTROview** from dedicated documentation datasets under `docs/assets/datasets/spectra/`.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Strained MoS2/Si Raman Spectrum with RGB Range Brackets](assets/visualization/spectra_single_raman_brackets.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Single Spectrum &amp; RGB Range Brackets</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Strained MoS<sub>2</sub>/Si heterostructure Raman spectrum (E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA(M), and Si modes) with draggable Red, Blue, and Green spectral integration windows driving Live Maps.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [silicon_mos2_single_raman.txt](assets/datasets/spectra/silicon_mos2_single_raman.txt)</div>
<div class="viz-card__meta-item">**Config:** Light Mode · R [374–394], B [396–416], G [510–532] cm<sup>−1</sup></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Defective CVD Graphene Raman with arPLS Baseline, VBF Fit and Residual](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Baseline, VBF Fit &amp; Residual</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Defective CVD graphene spectrum overlaid with strong broadband fluorescence, arPLS baseline, four overlapping deconvolved peaks (D, G, D', 2D), fit residual trace, and detected noise floor (R<sup>2</sup> = 0.9971).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [graphene_defect_raman_with_bg.txt](assets/datasets/spectra/graphene_defect_raman_with_bg.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>raw</code>, <code>bestfit</code>, <code>bestfit_colorful</code>, <code>show_peak_label</code>, <code>residual</code>, <code>noise_level</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Perovskite TRPL Bi-Exponential Decay on Log Scale in Dot Style](assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Log Scale &amp; Dot Style (TRPL)</div>
<span class="viz-badge">DecayBiExp</span>
</div>
<p class="viz-card__desc">Lead-halide perovskite time-resolved photoluminescence spanning four orders of magnitude, rendered in discrete dot style on a logarithmic Y-axis with a native VBF <code>DecayBiExp</code> fit (R<sup>2</sup> = 0.9999).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [perovskite_trpl_decay.txt](assets/datasets/spectra/perovskite_trpl_decay.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>xaxis='Time (ns)'</code> · <code>yscale='Log'</code> · <code>plotstyle='dot'</code> · <code>grid=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![InGaN/GaN QW PL Temperature Series with Y-Shift and Colorbar Token](assets/visualization/spectra_overlay_waterfall_shift.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Spectrum Overlay &amp; Y-Shift</div>
<span class="viz-badge">Token Colorbar</span>
</div>
<p class="viz-card__desc">Nine temperature-dependent InGaN/GaN quantum-well PL spectra (80–320 K) stacked via the vertical Y-shift slider, showcasing Varshni redshift, thermal broadening, and automatic filename-token colorbar mapping.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [InGaN_PL_080K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>DEFAULT_COLORS</code> · <code>slider_y_shift=22</code> · <code>legend_colorbar=True</code> (token <code>080K</code>)</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Side-by-Side Raw vs Peak-Normalized InGaN PL Spectra](assets/visualization/spectra_normalization_comparison.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Raw vs. Normalized Comparison</div>
<span class="viz-badge">Normalization</span>
</div>
<p class="viz-card__desc">Non-destructive view-only comparison of the raw PL series (left) against peak-normalized curves (right), exposing the subtle red-shift and quenching of the localized-exciton shoulder without mutating stored arrays.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [InGaN_PL_080K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>DEFAULT_COLORS</code> · <code>btn_norm=False</code> vs. <code>btn_norm=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![SpectraViewer 2D Heatmap Mode for InGaN PL Temperature Series](assets/visualization/spectra_heatmap_mode.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Intensity Heatmap Mode</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Continuous 2D intensity image synthesized directly from the 9-spectrum PL series inside SpectraViewer using interpolated Y-axis mapping parsed automatically from filename temperature tokens.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [InGaN_PL_080K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>heatmap=True</code> · <code>heatmap_interp=300</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![SpectraViewer 3D Spectral Ribbon of InGaN PL Temperature Series](assets/visualization/spectra_3d_view.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Interactive 3D Spectral View</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Vectorized 3D ribbon view plotting wavelength (X), parsed temperature (Y), and PL intensity (Z) with interactive orbit rotation powered by <code>FastLine3DCollection</code>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [InGaN_PL_080K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>view_3d=True</code> · <code>elev=24°</code> · <code>azim=−58°</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Live Maps RGB 1D Variation Curves for InGaN PL Series](assets/visualization/spectra_live_rgb_variation.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">RGB Live Series Variation</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Three synchronized 1D variation panels tracking integrated intensity of the free exciton (Red), localized exciton shoulder (Blue), and their live R/B intensity ratio (Green) across the temperature series.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [InGaN_PL_080K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config:** R [435–452], B [456–478] nm · G = R/B ratio</div>
</div>
</div>
</div>

</div>

---

## Map Viewer { #map-viewer }

The **Map Viewer** (`VMapViewer`) and **Live Maps** (`VLiveMaps`) visualize regular 2D hyperspectral grids, scattered circular semiconductor wafers, collinear 1D line-scan profiles, bilinear smoothing, threshold masking, VBF-fitted peak parameters, summary statistics boxes, and interactive 2-point cross-section overlays.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 Flake 2D Integrated Intensity Map](assets/visualization/map_2d_intensity.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Spatial Intensity Map</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Peak Raman intensity over the MoS<sub>2</sub> optical-phonon window across the real experimental 40 × 38 scan (15.6 × 14.8 µm, 0.4 µm step), with built-in outlier rejection suppressing a cosmic-ray spike and revealing the triangular CVD flake cleanly.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>2Dmap</code> · <code>Intensity</code> · X [375–415] cm<sup>−1</sup> · <code>jet</code> · outlier filter</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 Fitted A1g Peak Position Map](assets/visualization/map_2d_peak_position.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Fitted Peak Position Map</div>
<span class="viz-badge">VBF Map</span>
</div>
<p class="viz-card__desc">Spatial map of the VBF-fitted A<sub>1g</sub> peak center across the experimental CVD MoS<sub>2</sub> flake (~403.6–404.5 cm<sup>−1</sup>), resolving subtle edge stiffening along the left perimeter with bare substrate pixels masked out.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>x0_A1g</code> · mask <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Smoothed Experimental MoS2 A1g FWHM Map](assets/visualization/map_2d_fwhm_smoothed.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Smoothed FWHM Map</div>
<span class="viz-badge">Smoothing</span>
</div>
<p class="viz-card__desc">Bilinear-interpolated A<sub>1g</sub> linewidth map (~3.8–5.2 cm<sup>−1</sup>) revealing local crystallinity variations across the experimental monolayer flake with substrate pixels masked out.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>fwhm_A1g</code> · <code>Smoothing=True</code> · mask <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Masked MoS2 A1g Amplitude Map](assets/visualization/map_2d_masked_area.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Threshold-Masked Amplitude Map</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Numerical threshold masking (<code>ampli_A1g &gt; 80</code>) sets bare substrate pixels to transparent NaN so color contrast concentrates solely across the experimental MoS<sub>2</sub> flake (80–480 counts).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config:** <code>ampli_A1g</code> · mask <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Interactive 2-Point Selection and Cross-Section Height Profile Overlay](assets/visualization/map_2d_selection_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Pixel Selection &amp; Profile Overlay</div>
<span class="viz-badge">Cross-Section</span>
</div>
<p class="viz-card__desc">Selecting any two pixels on a 2D map renders red highlight boxes, a dotted transect segment, and a live cross-section amplitude profile directly above the path crossing the experimental MoS<sub>2</sub> flake.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config:** points <code>(1760.2, 68.9)</code> &amp; <code>(1772.2, 68.9)</code> · mask <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![200 mm Si Wafer Map (49 pts) with VBF Peak Position and Summary Stats](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">200 mm Wafer Map &amp; Stats Box</div>
<span class="viz-badge">Wafer_200mm</span>
</div>
<p class="viz-card__desc">Scattered 49-site polar semiconductor wafer map (1 + 8 + 16 + 24 layout matching <code>wafers_NEW.maps</code>) interpolated onto a circular 200 mm outline with measurement-site markers, default <code>jet</code> colormap, radial stress gradient, thermal slip hotspot, and summary statistics overlay.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [si_wafer_200mm_strain_map.csv](assets/datasets/maps/si_wafer_200mm_strain_map.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>Wafer_200mm</code> · <code>x0_Si</code> · <code>show_stats=True</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Multi-Channel 2D RGB Live Maps of MoS2 Flake and Si Substrate](assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Channel RGB Live Maps</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Three synchronized spatial heatmaps updating simultaneously as spectral brackets are dragged across E<sub>2g</sub><sup>1</sup> (Red), A<sub>1g</sub> (Blue), and their live E<sub>2g</sub><sup>1</sup> / A<sub>1g</sub> intensity ratio (Green) on the real MoS<sub>2</sub> map.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config:** R [378–392], B [398–412] cm<sup>−1</sup> · G = R/B ratio</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![1D Collinear Heterojunction Line-Scan Profile in Live Maps](assets/visualization/maps_1d_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">1D Line-Scan / Profile Map</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">Automatic collinear detection switches Live Maps into 1D spatial profiles crossing a Si / Si<sub>0.7</sub>Ge<sub>0.3</sub> / strained-Si heterojunction, plotting Si–Si, Si–Ge, and the live R/B ratio.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [heterojunction_linescan_profile.csv](assets/datasets/maps/heterojunction_linescan_profile.csv)</div>
<div class="viz-card__meta-item">**Config:** R [510–530], B [395–418] cm<sup>−1</sup> · G = R/B ratio</div>
</div>
</div>
</div>

</div>

---

## Graph Workspace { #graph-workspace }

The **Graph Workspace** (`VGraph`) provides **20 registered plot styles** defined authoritatively in `spectroview/model/graphs/plot_registry.py` and shared identically between the desktop GUI, Python API (`spectroview.api.graphs`), and MCP tools.

### Standard & XY Plots { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Point Plot: Si Peak Area by Wafer Zone and Recipe](assets/visualization/graph_point.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Statistical point summary displaying group means with 95% confidence-interval error bars, hue dodging, and optional connecting lines across radial wafer zones.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>error_bar_type='ci95'</code> · <code>join=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Scatter Plot: Si Raman Position vs. FWHM](assets/visualization/graph_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Scatter</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Individual (X, Y) observations colored by categorical Z hue (radial zone), exposing the inverse correlation between Raman peak position and linewidth broadening.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>scatter_size=42</code> · <code>alpha=0.82</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Line Plot: Si Peak Position Across Wafer Slots](assets/visualization/graph_line.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Connected mean trend curves across six wafer slots grouped by process recipe (As-Grown vs. Rapid Anneal) with automatic 95% confidence-interval error bars.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>error_bar_type='ci95'</code> · <code>DEFAULT_COLORS</code> · <code>line_width=2.0</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Line + Scatter Plot: Si Linewidth Across Wafer Slots by Zone](assets/visualization/graph_line_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line + Scatter</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Combined connected lines and discrete point markers emphasizing slot-to-slot linewidth evolution across Center, Mid, and Edge wafer zones.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>DEFAULT_COLORS</code> · <code>line_width=1.8</code> · <code>scatter_size=55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Bar Plot: Mean Si Amplitude by Quadrant and Zone](assets/visualization/graph_bar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Bar</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Grouped categorical bar chart showing mean Si Raman amplitude by wafer quadrant and radial zone with optional ±1σ standard-deviation error bars.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>show_bar_plot_error_bar=True</code> · <code>sd</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Step Plot: Binned XRD (0002) Diffraction Profile](assets/visualization/graph_step.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Step</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Piecewise-constant step curves comparing binned as-deposited and annealed GaN/AlN/Sapphire XRD (0002) Bragg reflections with translucent area fill beneath each trace.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [xrd_binned_diffraction.csv](assets/datasets/graphs/xrd_binned_diffraction.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>step_where='mid'</code> · <code>step_fill=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Error Bar Plot: Raman Stress Calibration with Explicit X and Y Uncertainties](assets/visualization/graph_errorbar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Error Bar</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Calibration series displaying explicit numeric <code>xerr</code> and <code>yerr</code> uncertainty columns simultaneously across Si (100), Si (111), and SiGe 20% substrates.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [calibration_raman_stress_errors.csv](assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>xerr_col</code> &amp; <code>yerr_col</code> · <code>connect=True</code></div>
</div>
</div>
</div>

</div>

### Statistical & Distribution Plots { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Box Plot: Si FWHM Distribution by Quadrant and Zone](assets/visualization/graph_box.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Box</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Notched five-number summary comparing Si FWHM dispersion across quadrants and radial zones, with outlier flier markers enabled to flag localized broadening.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>box_notch=False</code> · <code>box_show_fliers=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Violin Plot: Biaxial Stress Distribution by Zone and Recipe](assets/visualization/graph_violin.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Violin</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Kernel-smoothed probability density violins revealing bimodal and skewed biaxial stress profiles per wafer zone and thermal recipe with embedded quartile bars.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>violin_show_box=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Histogram with KDE: Si Peak Position by Recipe](assets/visualization/graph_histogram.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Histogram</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Univariate frequency distribution split by recipe with translucent overlapping bins and smooth KDE curve overlays; also supports step, density, stacked, and CDF modes.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>hist_bins=24</code> · <code>hist_kde=True</code> · <code>alpha=0.55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![KDE Plot: Kernel Density Estimate of Wafer Stress by Zone](assets/visualization/graph_kde.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Density (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Smooth filled kernel density estimate separating tensile and compressive wafer stress regimes across Center, Mid, and Edge zones with tunable bandwidth scaling.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>kde_fill=True</code> · <code>kde_bw_adjust=0.9</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![ECDF Plot: Empirical Cumulative Distribution of Si Peak Position](assets/visualization/graph_ecdf.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Exact, bin-free empirical cumulative distribution comparing As-Grown and Rapid Anneal wafers for immediate percentile and process-shift inspection.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>line_width=2.1</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Strip Plot: Individual Si Amplitude Observations by Zone and Quadrant](assets/visualization/graph_strip.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Categorical strip plot with deterministic horizontal jitter and hue dodging, exposing every raw amplitude measurement behind summary statistics.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>strip_jitter=0.22</code> · <code>DEFAULT_COLORS</code> · <code>alpha=0.78</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D Histogram (Hexbin): Si Position vs. FWHM Density](assets/visualization/graph_hist2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Histogram</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Hexagonal bivariate density binning (also supports rectangular mode) designed to summarize dense (X, Y) scatter clouds cleanly without overplotting.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>hist2d_mode='hexbin'</code> · <code>bins=16</code> · <code>jet</code></div>
</div>
</div>
</div>

</div>

### Spectroscopy & Multivariate Plots { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Trendline Plot: Linear Raman Stress Calibration with 95% CI and Equations](assets/visualization/graph_trendline.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Trendline</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Polynomial regression overlay (orders 1–10) with per-material 95% confidence bands, optional anchor constraints, and an automatically populated regression equation box with R<sup>2</sup> values.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [calibration_raman_stress_errors.csv](assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>order=1</code> · <code>show_ci=True</code> · <code>show_eq_box=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Waterfall Plot: MoS2 Layer-Dependent Raman Series](assets/visualization/graph_waterfall.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Waterfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Vertically offset multi-Y spectral curves from monolayer to bulk MoS<sub>2</sub> with translucent area fill, illustrating the opposite softening of E<sub>2g</sub><sup>1</sup> and stiffening of A<sub>1g</sub>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [mos2_raman_waterfall_series.csv](assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>waterfall_fill=True</code> · <code>DEFAULT_COLORS</code> · auto offset</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Correlation Matrix: Pearson Correlation of Si Fit Parameters](assets/visualization/graph_corr_matrix.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Correlation Matrix</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Annotated Pearson correlation heatmap (also supports Spearman and Kendall) quantifying coupling across fitted Si peak position, FWHM, amplitude, area, stress, and temperature.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>corr_method='pearson'</code> · <code>corr_annotate=True</code> · <code>x_rot=30</code></div>
</div>
</div>
</div>

</div>

### Spatial & Mapping Plots { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Wafer Map: 200 mm Biaxial Stress Map](assets/visualization/graph_wafer.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Circular 200 mm semiconductor wafer heatmap interpolated over 49 polar metrology sites (matching <code>wafers_NEW.maps</code>) with site markers, default <code>jet</code> colormap, and bottom summary statistics (Mean, 3σ, Min, Max).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>Slot_1</code> · <code>wafer_size=200</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D Map: MoS2 Mode Splitting from VBF-Fitted Grid](assets/visualization/graph_2dmap.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Map</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Regular 2D heatmap pivoted over unique (X, Y) coordinates displaying the real VBF-fitted Raman mode splitting (Δω = A<sub>1g</sub> − E<sub>2g</sub><sup>1</sup> ≈ 19.0–19.7 cm<sup>−1</sup>) exported from <code>2_MoS2_map.txt</code> with bilinear smoothing.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [mos2_fitted_2d_grid.csv](assets/datasets/graphs/mos2_fitted_2d_grid.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>heatmap_smoothing=True</code> · <code>zmin=18.9</code> · <code>zmax=19.8</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Contour Map: 200 mm Wafer Biaxial Stress Iso-Lines](assets/visualization/graph_contour.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Filled iso-stress contour map generated directly from irregular scattered (X, Y, Z) wafer measurements with 12 labeled contour levels delineating the radial gradient and thermal hotspot.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>contour_levels=12</code> · <code>filled=True</code> · <code>labels=True</code></div>
</div>
</div>
</div>

</div>

---

## Advanced Customization & Style Presets { #advanced-customization-style-presets }

Every `MGraph` plot supports secondary/tertiary axes (`y2`, `y3`, `x2`), linear/log/symlog scales, titles and subtitles, spine/tick/grid control, interactive annotations (`vline`, `hline`, `vspan`, `hspan`, `box`, `arrow`, `text`, `callout`), zoom insets, broken X/Y axes, one-click style presets, and multi-panel figure composition (`compose_multipanel_figure_from_widgets`).

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Dual Y-Axis PL Intensity (Log Scale) and Varshni Bandgap](assets/visualization/graph_custom_twin_log.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Twin Axes, Log Scale &amp; Subtitle</div>
<span class="viz-badge">y2 + ylogscale</span>
</div>
<p class="viz-card__desc">Simultaneous display of three-decade thermal PL quenching (left logarithmic Y-axis) and Varshni bandgap narrowing (right <code>y2</code> axis), styled with a subtitle, dotted grid, and inward minor ticks.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [pl_temperature_dual_axis.csv](assets/datasets/graphs/pl_temperature_dual_axis.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>ylogscale=True</code> · <code>y2='Bandgap_eV'</code> · <code>tick_direction='in'</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 1L vs Bulk with Span, Line, Callout Annotations and Zoom Inset](assets/visualization/graph_custom_annotations_inset.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Annotations &amp; Zoom Inset</div>
<span class="viz-badge">Inset + Callout</span>
</div>
<p class="viz-card__desc">Combines translucent vertical span shading (<code>vspan</code>), reference dashed line (<code>vline</code>), labeled arrow callout (<code>callout</code>), and a linked magnified inset box zooming onto the E<sub>2g</sub><sup>1</sup> doublet.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [mos2_raman_waterfall_series.csv](assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>inset_enabled=True</code> · <code>inset_xmin=377</code> · <code>inset_xmax=391</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Wide Si and Graphene Raman Spectrum with Broken X-Axis](assets/visualization/graph_custom_broken_axis.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Broken X-Axis</div>
<span class="viz-badge">axis_breaks</span>
</div>
<p class="viz-card__desc">Splits a wide Raman acquisition across the flat silent window (600–1250 cm<sup>−1</sup>) with diagonal break markers so both the sharp Si peak (~520 cm<sup>−1</sup>) and graphene D/G bands fill the canvas.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [graphene_si_wide_raman.csv](assets/datasets/graphs/graphene_si_wide_raman.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>axis_breaks={'x': {'start': 600, 'end': 1250}}</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2x2 Multi-Panel Figure Comparing Four Built-in Style Presets](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Panel Composer &amp; Style Presets</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Four identically bound stress-calibration graphs styled with built-in presets (<code>publication</code>, <code>minimal</code>, <code>classic_scientific</code>, <code>grayscale</code>) and assembled natively with shared outer axis labels and panel letters.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Dataset:** [calibration_raman_stress_errors.csv](assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Config:** <code>compose_multipanel_figure_from_widgets(rows=2, cols=2)</code></div>
</div>
</div>
</div>

</div>

### Built-in Style Presets Reference { #built-in-style-presets-themes }

All **10 built-in style presets** are defined in `spectroview/model/graphs/style_presets.py` and keep visual formatting completely decoupled from data bindings and annotations:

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

---

## Dedicated Datasets & Feature Coverage Matrix { #dedicated-datasets-coverage-matrix }

All datasets below live under `docs/assets/datasets/` (completely separate from `examples/`), total under 1 MB, and are deterministically reproducible via:

```bash
QT_QPA_PLATFORM=offscreen python3 scripts/generate_doc_visualization_assets.py
```

Exact analytical peak positions, linewidths, baselines, physical relations, and noise levels are recorded in [ground_truth_parameters.json](assets/datasets/ground_truth_parameters.json).

### Dataset Collection { #dataset-collection }

| Dataset | Workspace | Scientific Scenario | Format &amp; Size |
|---|---|---|---|
| [silicon_mos2_single_raman.txt](assets/datasets/spectra/silicon_mos2_single_raman.txt) | Spectra | Strained MoS<sub>2</sub>/Si Raman spectrum (E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA, Si) | 2-col TSV · 500 pts |
| [graphene_defect_raman_with_bg.txt](assets/datasets/spectra/graphene_defect_raman_with_bg.txt) | Spectra | Defective CVD graphene Raman + strong fluorescence | 2-col TSV · 750 pts |
| [InGaN_PL_080K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt) | Spectra | 9-spectrum InGaN/GaN QW PL series (80–320 K token filenames) | 9 × 2-col TSV · 320 pts |
| [perovskite_trpl_decay.txt](assets/datasets/spectra/perovskite_trpl_decay.txt) | Spectra | Perovskite bi-exponential TRPL decay (4-decade dynamic range) | 2-col TSV · 320 pts |
| [gaas_si_fano_asymmetric.txt](assets/datasets/spectra/gaas_si_fano_asymmetric.txt) | Spectra | Heavily p-doped Si asymmetric Fano Raman resonance | 2-col TSV · 350 pts |
| [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt) | Maps | Real experimental 40 × 38 CVD monolayer MoS<sub>2</sub> Raman map (`examples/`) | Tab map · 1,520 × 575 |
| [mos2_flake_hyperspectral_map.csv](assets/datasets/maps/mos2_flake_hyperspectral_map.csv) | Maps | Synthetic 24 × 24 MoS<sub>2</sub> flake with monolayer, bilayer &amp; grain boundary | Semicolon map · 576 × 130 |
| [si_wafer_200mm_strain_map.csv](assets/datasets/maps/si_wafer_200mm_strain_map.csv) | Maps | 200 mm Si wafer (49-site polar layout matching `wafers_NEW.maps`) | Semicolon map · 49 × 75 |
| [heterojunction_linescan_profile.csv](assets/datasets/maps/heterojunction_linescan_profile.csv) | Maps | 1D collinear Si / Si<sub>0.7</sub>Ge<sub>0.3</sub> / strained-Si line-scan | Semicolon map · 45 × 110 |
| [wafer_metrology_multi_lot.csv](assets/datasets/graphs/wafer_metrology_multi_lot.csv) | Graphs | Multi-lot wafer metrology (6 slots × 49 sites, 3 zones, 4 quadrants, 2 recipes) | CSV table · 294 × 14 |
| [calibration_raman_stress_errors.csv](assets/datasets/graphs/calibration_raman_stress_errors.csv) | Graphs | Raman stress calibration with explicit X &amp; Y error columns | CSV table · 36 × 5 |
| [xrd_binned_diffraction.csv](assets/datasets/graphs/xrd_binned_diffraction.csv) | Graphs | Binned GaN/AlN/Sapphire XRD (0002) as-dep vs. annealed | CSV table · 180 × 3 |
| [mos2_raman_waterfall_series.csv](assets/datasets/graphs/mos2_raman_waterfall_series.csv) | Graphs | MoS<sub>2</sub> layer-dependent Raman series (1L to Bulk) | CSV table · 260 × 6 |
| [mos2_fitted_2d_grid.csv](assets/datasets/graphs/mos2_fitted_2d_grid.csv) | Graphs | Real VBF-fitted MoS<sub>2</sub> mode-splitting grid exported from `2_MoS2_map.txt` | CSV table · 1,520 × 8 |
| [pl_temperature_dual_axis.csv](assets/datasets/graphs/pl_temperature_dual_axis.csv) | Graphs | PL intensity (3 decades) &amp; Varshni bandgap vs. temperature | CSV table · 16 × 5 |
| [graphene_si_wide_raman.csv](assets/datasets/graphs/graphene_si_wide_raman.csv) | Graphs | Wide Raman range with silent zone (600–1250 cm<sup>−1</sup>) | CSV table · 420 × 3 |
| [ground_truth_parameters.json](assets/datasets/ground_truth_parameters.json) | Metadata | Seed, analytical peak parameters, physical models &amp; noise specs | JSON · 8.3 KB |

### Feature Coverage Matrix { #feature-coverage-matrix }

| Workspace | Visualization Feature | Dataset | Showcase Figure |
|---|---|---|---|
| Spectra Viewer | Single spectrum &amp; RGB range brackets | `silicon_mos2_single_raman.txt` | `spectra_single_raman_brackets.png` |
| Spectra Viewer | Raw, arPLS baseline, VBF peaks, labels, residual &amp; noise | `graphene_defect_raman_with_bg.txt` | `spectra_raw_baseline_fit_residual.png` |
| Spectra Viewer | Logarithmic Y-scale, dot style &amp; `DecayBiExp` fit | `perovskite_trpl_decay.txt` | `spectra_trpl_log_dot_fit.png` |
| Spectra Viewer | Multi-spectrum overlay, Y-shift &amp; token colorbar | `gan_pl_temperature_series/` | `spectra_overlay_waterfall_shift.png` |
| Spectra Viewer | Non-destructive peak normalization | `gan_pl_temperature_series/` | `spectra_normalization_comparison.png` |
| Spectra Viewer | 2D spectral intensity heatmap mode | `gan_pl_temperature_series/` | `spectra_heatmap_mode.png` |
| Spectra Viewer | Interactive 3D spectral ribbon view | `gan_pl_temperature_series/` | `spectra_3d_view.png` |
| Spectra Viewer | Live Maps 1D RGB series &amp; R/B ratio | `gan_pl_temperature_series/` | `spectra_live_rgb_variation.png` |
| Map Viewer | 2D spatial peak intensity heatmap (with outlier filter) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_intensity.png` |
| Map Viewer | VBF-fitted peak position map | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_peak_position.png` |
| Map Viewer | Bilinear-smoothed FWHM map | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_fwhm_smoothed.png` |
| Map Viewer | Threshold mask filtering (substrate removal) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_masked_area.png` |
| Map Viewer | Interactive 2-point selection &amp; profile overlay | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_selection_profile.png` |
| Map Viewer | 200 mm circular wafer map (49 pts) + stats box | `si_wafer_200mm_strain_map.csv` | `map_wafer_200mm_stats.png` |
| Map Viewer | Multi-channel 2D RGB Live Maps | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_live_rgb_2d.png` |
| Map Viewer | Automatic 1D collinear line-scan profile | `heterojunction_linescan_profile.csv` | `maps_1d_profile.png` |
| Graph Workspace | All 20 registered `PLOT_STYLES` | `graphs/*.csv` | `graph_<style>.png` (20 figures) |
| Graph Workspace | Twin axes (`y2`), log scale, subtitle &amp; ticks | `pl_temperature_dual_axis.csv` | `graph_custom_twin_log.png` |
| Graph Workspace | Annotations (`vspan`, `vline`, `callout`) &amp; zoom inset | `mos2_raman_waterfall_series.csv` | `graph_custom_annotations_inset.png` |
| Graph Workspace | Broken X-axis skipping silent regions | `graphene_si_wide_raman.csv` | `graph_custom_broken_axis.png` |
| Graph Workspace | Multi-panel composer &amp; built-in style presets | `calibration_raman_stress_errors.csv` | `graph_style_presets_multipanel.png` |

!!! note "Audit note on area plots"
    SPECTROview does not register a standalone `area` plot type in `PLOT_STYLES`; shaded area fills are built directly into `step` (`step_fill=True`), `kde` (`kde_fill=True`), `waterfall` (`waterfall_fill=True`), and `trendline` (`trendline_show_ci=True`).

For step-by-step workflows and programmatic scripting, see:

- [Workspace: Spectra & Maps](user_manual/spectra_maps.md) — interactive viewers, normalization, heatmap mode, 3D view, and Live Maps.
- [Workspace: Graphs](user_manual/graphs.md) — plot customization dialog, style templates, data filtering, and statistical formulas.
- [API Reference: Data Visualization (Graphs)](api/graphs.md) — generate all 20 plot styles programmatically with `spectroview.api.graphs`.
