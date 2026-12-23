---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<div class="sv-trust-bar" data-sv-reveal markdown>
<div class="sv-trust-bar__badges" markdown>
[SoftwareX 2026 · DOI](https://doi.org/10.1016/j.softx.2026.102862){ .sv-pill-link .sv-pill-link--accent }
[PyPI · spectroview](https://pypi.org/project/spectroview/){ .sv-pill-link }
[GPL-3.0](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE){ .sv-pill-link }
[Win · macOS · Linux](user_manual/installation.md){ .sv-pill-link }
[5 Languages](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
</div>
<div class="sv-trust-bar__metrics">
<span><strong>3</strong> Workspaces</span>
<span><strong>8</strong> Fit Models</span>
<span><strong>20</strong> Plot Styles</span>
<span><strong>74</strong> MCP Tools</span>
</div>
</div>

<section class="sv-section" id="sec-engine" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Spectra &amp; Maps Workspaces</span>

## Core Scientific Engine { #core-scientific-engine }

<p class="sv-subtitle">Process discrete 1D spectra, in-situ series, hyperspectral 2D maps, and wafer maps on a vectorized, non-destructive architecture built for throughput and reproducibility.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="vectorized-batch-fit-vbf-engine" class="sv-card__title">Vectorized Batch Fit (VBF Engine)</h3>
<span class="sv-card__badge">8 Models</span>
</div>
<p class="sv-card__desc">Batched Levenberg-Marquardt matrix optimizer with analytical Jacobians fits large series and wafer maps simultaneously with live residuals and reusable JSON templates.</p>
<div class="sv-switch" role="tablist" aria-label="VBF fitting examples">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-vbf-graphene" id="sv-tab-vbf-graphene" data-sv-tab-target="sv-vbf-graphene">Graphene VBF Fit</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-vbf-trpl" id="sv-tab-vbf-trpl" tabindex="-1" data-sv-tab-target="sv-vbf-trpl">TRPL Decay Fit</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-vbf-graphene" aria-labelledby="sv-tab-vbf-graphene" data-title="Baseline, VBF Fit &amp; Residual" data-badge="VBF Fit" data-desc="CVD graphene Raman spectrum with baseline subtraction, multi-peak VBF deconvolution (D, G, D', 2D), residual curve, and noise band." markdown>

![Baseline, VBF Fit & Residual](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-vbf-trpl" aria-labelledby="sv-tab-vbf-trpl" data-title="TRPL Bi-Exponential Decay Fit" data-badge="TRPL" data-desc="Log-scale time-resolved photoluminescence decay fitted with a bi-exponential model and residual diagnostic." hidden markdown>

![TRPL Bi-Exponential Decay Fit](assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Spectra &amp; Maps Manual →](user_manual/spectra_maps.md)
[VBF Architecture →](developer/vbf_engine.md)
[Try Live ↑](#sv-workbench){ data-sv-wb-jump="spectra" }
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 70ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="native-vendor-formats-series" class="sv-card__title">Native Vendor Formats &amp; Series</h3>
<span class="sv-card__badge">Non-Destructive</span>
</div>
<p class="sv-card__desc">Direct binary import with automatic instrument metadata extraction, non-destructive preprocessing, 2D series heatmaps, and 3D spectral ribbons.</p>
<div class="sv-chip-row">
<span class="sv-chip">.wdf</span>
<span class="sv-chip">.ngs/.ngc</span>
<span class="sv-chip">.l6s/.l6m</span>
<span class="sv-chip">.spc</span>
<span class="sv-chip">.dat</span>
<span class="sv-chip">.txt/.csv</span>
<span class="sv-chip">.xlsx</span>
</div>
<div class="sv-switch" role="tablist" aria-label="Spectral series views">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-series-heat" id="sv-tab-series-heat" data-sv-tab-target="sv-series-heat">2D Heatmap</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-series-3d" id="sv-tab-series-3d" tabindex="-1" data-sv-tab-target="sv-series-3d">3D Spectral Ribbon</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-series-heat" aria-labelledby="sv-tab-series-heat" data-title="2D Series Heatmap Mode" data-badge="SpectraViewer" data-desc="Temperature-dependent InGaN PL series displayed as a continuous 2D intensity heatmap for rapid trend inspection." markdown>

![2D Series Heatmap Mode](assets/visualization/spectra_heatmap_mode.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-series-3d" aria-labelledby="sv-tab-series-3d" data-title="3D Spectral Ribbon View" data-badge="3D View" data-desc="Interactive 3D ribbon view of temperature-dependent InGaN photoluminescence spectra." hidden markdown>

![3D Spectral Ribbon View](assets/visualization/spectra_3d_view.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Supported Data Formats →](user_manual/supported_data.md)
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="hyperspectral-wafer-rgb-live-maps" class="sv-card__title">Hyperspectral, Wafer &amp; RGB Live Maps</h3>
<span class="sv-card__badge">Real-Time</span>
</div>
<p class="sv-card__desc">Explore spatial peak shifts across 2D flakes and 200 mm wafers with threshold masking, interpolated contours, inline statistics, and draggable RGB integration windows.</p>
<div class="sv-switch" role="tablist" aria-label="Spatial mapping modes">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-map-rgb" id="sv-tab-map-rgb" data-sv-tab-target="sv-map-rgb">RGB Live Maps</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-wafer" id="sv-tab-map-wafer" tabindex="-1" data-sv-tab-target="sv-map-wafer">200 mm Wafer</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-mask" id="sv-tab-map-mask" tabindex="-1" data-sv-tab-target="sv-map-mask">Masked 2D Map</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-map-rgb" aria-labelledby="sv-tab-map-rgb" data-title="Multi-Channel RGB Live Maps" data-badge="Live Maps" data-desc="Real-time Red, Blue, and Green channel maps and spectral intensity ratios computed directly from draggable integration windows." markdown>

![Multi-Channel RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-wafer" aria-labelledby="sv-tab-map-wafer" data-title="200 mm Wafer Map &amp; Statistics" data-badge="Wafer Map" data-desc="Spatial peak position mapping across a 200 mm Si wafer with interpolated contours, measurement markers, and inline summary statistics." hidden markdown>

![200 mm Wafer Map & Statistics](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-mask" aria-labelledby="sv-tab-map-mask" data-title="Threshold-Masked 2D Map" data-badge="2D Map" data-desc="Filtered hyperspectral 2D map isolating valid active regions using interactive threshold masking." hidden markdown>

![Threshold-Masked 2D Map](assets/visualization/map_2d_masked_area.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Maps Python API →](api/2dmap.md)
[Try Live ↑](#sv-workbench){ data-sv-wb-jump="maps" }
</div>
</article>

<article class="sv-card" data-sv-reveal style="--sv-reveal-delay: 170ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="multivariate-analysis-pca-nmf" class="sv-card__title">Multivariate Analysis (PCA &amp; NMF)</h3>
<span class="sv-card__badge">MVA</span>
</div>
<p class="sv-card__desc">Built-in SVD-based PCA and NMF endmember unmixing inside both Spectra and Maps workspaces—with scree plots, loadings, spatial score heatmaps, and residuals.</p>
<div class="sv-chip-row">
<span class="sv-chip">SVD PCA</span>
<span class="sv-chip">NMF Unmixing</span>
<span class="sv-chip">Score Heatmaps</span>
<span class="sv-chip">Residuals</span>
</div>
</div>
<div class="sv-card__stage sv-card__stage--dark" markdown>
<div class="sv-stage-panel sv-zoomable" data-title="MVA Summary Dashboard (PCA)" data-badge="PCA &amp; NMF" data-desc="SVD-based Principal Component Analysis on a MoS2 hyperspectral map: scree plot, spectral loadings, spatial PC1 heatmap, and score scatter." markdown>

![MVA Summary Dashboard](assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[MVA User Manual →](user_manual/mva.md)
[MVA Internals →](developer/mva.md)
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-graphs" markdown>
<div class="sv-split" data-sv-tabs markdown>

<div class="sv-split__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Graphs Workspace</span>

## Publication-Ready Graphs { #publication-ready-graphs }

<p class="sv-subtitle">A dedicated MDI plotting workspace designed for scientific manuscripts and lab reports—switch journal presets live, compose multi-panel figures, and export crisp vector or high-DPI raster output.</p>

<ul class="sv-feature-list">
<li><strong>20 native plot styles</strong> — scatter, box, violin, waterfall, contour, wafer, 2D map, correlation matrix, KDE, ECDF, and more</li>
<li><strong>10 editorial style presets</strong> — Nature, Minimal, Classic Serif, and Grayscale Print-Ready with live preview</li>
<li><strong>Precision axes &amp; layouts</strong> — twin/broken axes, zoom insets, annotations, and undo/redo history</li>
<li><strong>Reproducible export</strong> — PNG, TIFF, SVG, PDF, and EPS up to 1200 DPI directly from in-memory fit results</li>
</ul>

<div class="sv-split__actions" markdown>
[Explore All 40 Native Figures](data_visualization.md){ .sv-btn .sv-btn--surface-primary }
[Graphs Guide →](user_manual/graphs.md){ .sv-btn .sv-btn--surface-secondary }
[Try Live ↑](#sv-workbench){ .sv-btn .sv-btn--surface-secondary data-sv-wb-jump="graphs" }
</div>
</div>

<div class="sv-spotlight-frame" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-spotlight-frame__bar">
<div class="sv-switch" role="tablist" aria-label="Publication graph examples">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-g-presets" id="sv-tab-g-presets" data-sv-tab-target="sv-g-presets">Multi-Panel</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-twin" id="sv-tab-g-twin" tabindex="-1" data-sv-tab-target="sv-g-twin">Twin &amp; Log</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-inset" id="sv-tab-g-inset" tabindex="-1" data-sv-tab-target="sv-g-inset">Annotations &amp; Inset</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-corr" id="sv-tab-g-corr" tabindex="-1" data-sv-tab-target="sv-g-corr">Correlation</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-waterfall" id="sv-tab-g-waterfall" tabindex="-1" data-sv-tab-target="sv-g-waterfall">Waterfall</button>
</div>
</div>
<div class="sv-spotlight-frame__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-g-presets" aria-labelledby="sv-tab-g-presets" data-title="Multi-Panel Composer &amp; Style Presets" data-badge="Multi-Panel" data-desc="Publication-ready multi-panel layout comparing Nature, Minimal, Classic Serif, and Grayscale Print-Ready style presets." markdown>

![Multi-Panel Composer & Style Presets](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-twin" aria-labelledby="sv-tab-g-twin" data-title="Twin Axes &amp; Logarithmic Scale" data-badge="Twin Axes" data-desc="Dual Y-axis scientific plot combining linear and logarithmic scales in a single publication frame." hidden markdown>

![Twin Axes & Logarithmic Scale](assets/visualization/graph_custom_twin_log.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-inset" aria-labelledby="sv-tab-g-inset" data-title="Annotations &amp; Zoom Inset" data-badge="Inset" data-desc="Fine-grained callout annotations paired with an interactive magnified zoom inset region." hidden markdown>

![Annotations & Zoom Inset](assets/visualization/graph_custom_annotations_inset.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-corr" aria-labelledby="sv-tab-g-corr" data-title="Correlation Matrix" data-badge="corr_matrix" data-desc="Annotated multivariate correlation matrix computed directly from fitted spectral descriptors." hidden markdown>

![Correlation Matrix](assets/visualization/graph_corr_matrix.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-waterfall" aria-labelledby="sv-tab-g-waterfall" data-title="Waterfall Plot" data-badge="waterfall" data-desc="Clean offset waterfall visualization comparing stacked spectral profiles across process conditions." hidden markdown>

![Waterfall Plot](assets/visualization/graph_waterfall.png){ loading=lazy decoding=async }

</div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-split sv-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-reveal markdown>
<div class="sv-trace__header">
<span class="sv-trace__endpoint">
<span class="sv-trace__pulse" aria-hidden="true"></span>
<span>MCP Server · 127.0.0.1:8765/mcp</span>
</span>
<button type="button" class="sv-trace__pause" aria-label="Pause trace animation" aria-pressed="false" data-label-pause="Pause trace animation" data-label-play="Play trace animation">
<svg class="sv-icon-pause" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-icon-play" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
</div>
<div class="sv-trace__body" markdown>
<div class="sv-trace__prompt">
<span class="sv-trace__prompt-label">Prompt</span>
“Fit MoS₂ E¹₂g &amp; A₁g across the 200 mm wafer and plot a Zone box plot.”
</div>
<div class="sv-trace__steps">
<div class="sv-trace__step is-active">
<span class="sv-trace__tag sv-trace__tag--inspect">Inspect</span>
<div class="sv-trace__cmd"><code>detect_peaks(range=[360, 430])</code><span>p95 map scan · 2 modes located</span></div>
<span class="sv-trace__ms">42 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--fit">Fit</span>
<div class="sv-trace__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 spectra converged · VBF Engine</span></div>
<span class="sv-trace__ms">312 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--map">Map</span>
<div class="sv-trace__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>200 mm wafer statistics computed</span></div>
<span class="sv-trace__ms">88 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--plot">Plot</span>
<div class="sv-trace__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Published in-memory to Graphs MDI</span></div>
<span class="sv-trace__ms">64 ms</span>
</div>
</div>
<div class="sv-trace__result" markdown>
<div class="sv-trace__thumb sv-zoomable" data-title="200 mm Wafer Map &amp; Statistics" data-badge="MCP Result" data-desc="Generated directly by SPECTROview's native engine via MCP tool execution." markdown>

![200 mm Wafer Map Result](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-trace__result-text">
<strong>✓ ok: true · mean R² = 0.996</strong>
<span>Zero CSV round-trips. Executed natively inside SPECTROview’s live engine and pushed directly to Graphs.</span>
</div>
</div>
</div>
</div>

<div class="sv-split__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">AI-Assisted Spectroscopy</span>

## AI-Assisted Spectroscopy { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Operate Spectra, Maps, and Graphs in plain language using the optional built-in AI Chat or connect external AI harnesses over the local Model Context Protocol (MCP) server.</p>

<ul class="sv-feature-list">
<li><strong>Built-in AI Chat</strong> — local private <strong>Ollama</strong> models or cloud LLMs (OpenAI, Anthropic, Gemini, DeepSeek, Mistral, Custom)</li>
<li><strong>Unified MCP catalog</strong> — <strong>74 typed tools</strong>, 11 read-only resources, and 3 workflow prompts on loopback HTTP</li>
<li><strong>Personalized AI Skills</strong> — inject lab fitting protocols and query local CSV/JSON reference databases on demand</li>
<li><strong>External harnesses</strong> — connect Claude Code, Claude Desktop, Cursor, VS Code, or Antigravity in one command</li>
</ul>

<div class="sv-split__actions" markdown>
[AI Chat](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[MCP Tools](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[AI Skills](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-quickstart" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Get Started in Seconds</span>

## Quick Start { #quick-start }

<p class="sv-subtitle">Run SPECTROview as a standalone cross-platform desktop app with zero Python setup, or install the scriptable package directly from PyPI.</p>
</div>

<div class="sv-quickstart" markdown>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-qs-card__title">Desktop App (Recommended)</h3>
<p class="sv-qs-card__desc">Prebuilt native installers from GitHub Releases — no Python environment required.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (auto-updates) or <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 or newer)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) or <code>.AppImage</code></span></li>
</ul>

<div class="sv-qs-card__footer" markdown>
[Download Releases](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Installation Guide →](user_manual/installation.md)
</div>
</div>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 70ms;" markdown>
<h3 id="python-package-api" class="sv-qs-card__title">Python Package &amp; API</h3>
<p class="sv-qs-card__desc">Requires <strong>Python &ge; 3.12</strong>. Install from PyPI to launch the desktop app or automate spectral pipelines.</p>

<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Copied">Copy</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-qs-card__footer" markdown>
[API Reference →](api/index.md)
[Developer Guide →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Explore the Docs</span>

## Documentation { #documentation }

<p class="sv-subtitle">Jump straight into step-by-step guides, native visual galleries, architecture internals, and the public Python API.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Installation</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Desktop installers for Windows, macOS, and Linux, plus PyPI setup.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>User Manual</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">End-to-end guides from loading data to fitting and publication plots.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Data Visualization</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 native figures across 20 plot styles, 10 presets, and 15 datasets.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Multivariate Analysis</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">SVD-based PCA and NMF endmember unmixing with spatial score maps.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>AI Features</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">AI Chat, 74 local MCP tools, and reusable scientific AI Skills.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Developer Guide</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">MVVM architecture, SpectraStore internals, and VBF optimizer design.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>API Reference</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Programmatic modules for spectra, 2D maps, graphs, and calculators.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>Changelog</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Latest releases, new features, performance gains, and fixes.</span>
</a>

</div>
</section>

<section class="sv-section sv-section--last" id="sec-citation" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Open Science</span>

## Citation &amp; Acknowledgements { #citation }
</div>

<div class="sv-closing" data-sv-reveal markdown>
<div class="sv-closing__col" markdown>
<h3 id="cite-spectroview" class="sv-closing__title">Cite SPECTROview</h3>
<blockquote class="sv-cite-quote">
Le, Van Hoan. “SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.” <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a>
</blockquote>
<details class="sv-bibtex" markdown>
<summary>BibTeX</summary>
<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="" data-sv-copied="Copied">Copy</button>

```bibtex
@article{le2026spectroview,
    title     = {SPECTROview: An Open-Source Application for Interactive
                 Spectroscopic Data Processing, Fitting, and Visualization},
    author    = {Le, Van Hoan},
    journal   = {SoftwareX},
    volume    = {35},
    pages     = {102862},
    year      = {2026},
    month     = sep,
    publisher = {Elsevier},
    doi       = {10.1016/j.softx.2026.102862}
}
```

</div>
</details>
</div>

<div class="sv-closing__col" markdown>
<h3 id="acknowledgements" class="sv-closing__title">Acknowledgements</h3>
<p class="sv-closing__text">This work was carried out at the CEA — Platform for Nanocharacterisation (PFNC) and supported by the “Recherche Technologique de Base” program of the French National Research Agency (ANR).</p>
<div class="sv-closing__links" markdown>
[GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
[PyPI](https://pypi.org/project/spectroview/){ .sv-pill-link }
[Releases](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-pill-link }
[GPL-3.0](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE){ .sv-pill-link }
</div>
</div>
</div>

</section>

</div>
