---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<section class="sv-section" id="sec-workspaces" markdown>

<div class="sv-section-header sv-section-header--center" data-sv-reveal markdown>
<span class="sv-eyebrow">Core Platform</span>

## Three Native Workspaces. One Unified Engine. { #workspaces-overview }

<p class="sv-subtitle">Move seamlessly from raw instrument binaries to quantitative spectral deconvolution, spatially resolved wafer metrology, multivariate unmixing, and publication figures.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-spectra" class="sv-card__title">Spectra</h3>
<span class="sv-card__badge">Non-Destructive</span>
</div>
<p class="sv-card__desc">Import vendor binaries natively with automatic metadata extraction, subtract baselines without mutating raw arrays, and inspect series as 2D heatmaps or 3D ribbons.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Spectra examples">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-sp-fit" id="sv-tab-sp-fit" data-sv-tab-target="sv-sp-fit">Raman Fit</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-sp-series" id="sv-tab-sp-series" tabindex="-1" data-sv-tab-target="sv-sp-series">2D &amp; 3D Series</button>
</div>
<div class="sv-card__meta-links" markdown>
[Manual →](user_manual/spectra_maps.md)
[Formats →](user_manual/supported_data.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Pause format animation" aria-pressed="false" data-label-pause="Pause format animation" data-label-play="Resume format animation">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-format-track">
<span class="sv-format-chip sv-format-chip--accent">.wdf</span>
<span class="sv-format-chip">.ngs / .ngc</span>
<span class="sv-format-chip">.l6s / .l6m</span>
<span class="sv-format-chip">.spc</span>
<span class="sv-format-chip">.dat</span>
<span class="sv-format-chip">.txt / .csv</span>
<span class="sv-format-chip">.xlsx</span>
<span class="sv-format-chip sv-format-chip--accent">.spectra</span>
<span class="sv-format-chip sv-format-chip--accent">.wdf</span>
<span class="sv-format-chip">.ngs / .ngc</span>
<span class="sv-format-chip">.l6s / .l6m</span>
<span class="sv-format-chip">.spc</span>
<span class="sv-format-chip">.dat</span>
<span class="sv-format-chip">.txt / .csv</span>
<span class="sv-format-chip">.xlsx</span>
<span class="sv-format-chip sv-format-chip--accent">.spectra</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-sp-fit" aria-labelledby="sv-tab-sp-fit" data-title="Defective CVD Graphene — Baseline &amp; VBF Fit" data-badge="Spectra" data-desc="Fluorescence baseline subtraction, multi-peak Lorentzian deconvolution (D, G, D', 2D), and residual diagnostics on real graphene Raman data." markdown>

![Defective CVD Graphene Raman Fit](assets/home/showcase_spectra_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-sp-series" aria-labelledby="sv-tab-sp-series" data-title="Temperature-Dependent InGaN PL Series" data-badge="Series" data-desc="Side-by-side 2D intensity heatmap and 3D spectral ribbon rendered from the 80–320 K InGaN photoluminescence series." hidden markdown>

![InGaN PL 2D Heatmap and 3D Ribbon](assets/home/showcase_heatmap_3d_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-maps" class="sv-card__title">Maps</h3>
<span class="sv-card__badge">Real-Time</span>
</div>
<p class="sv-card__desc">Explore spatial peak shifts across 2D flakes and 200 mm wafers with cubic contours, threshold masking, statistics, and interactive multi-channel RGB integration windows.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Maps examples">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-mp-wafer" id="sv-tab-mp-wafer" data-sv-tab-target="sv-mp-wafer">Wafer &amp; Flake</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-mp-rgb" id="sv-tab-mp-rgb" tabindex="-1" data-sv-tab-target="sv-mp-rgb">RGB Live Maps</button>
</div>
<div class="sv-card__meta-links" markdown>
[Maps API →](api/2dmap.md)
[Architecture →](developer/maps.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-mp-wafer" aria-labelledby="sv-tab-mp-wafer" data-title="200 mm Wafer &amp; Masked MoS₂ Map" data-badge="Maps" data-desc="Interpolated 200 mm Si wafer strain contour paired with a threshold-masked MoS₂ flake A₁g position heatmap." markdown>

![200 mm Si Wafer and Masked MoS2 Flake Map](assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-mp-rgb" aria-labelledby="sv-tab-mp-rgb" data-title="Multi-Channel RGB Live Maps" data-badge="RGB Live" data-desc="Real-time Red (E¹₂g), Blue (A₁g), and Green (Si) spatial maps extracted directly from spectral integration brackets." hidden markdown>

![Multi-Channel RGB Live Maps on MoS2](assets/home/showcase_rgb_live_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-graphs" class="sv-card__title">Graphs</h3>
<span class="sv-card__badge">20 Styles · 10 Presets</span>
</div>
<p class="sv-card__desc">Compose manuscript-ready multi-panel figures inside a dedicated MDI plotting workspace—customize axes, twin scales, insets, and presets with instant live preview.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Graphs examples">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-gr-panel" id="sv-tab-gr-panel" data-sv-tab-target="sv-gr-panel">Multi-Panel</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-gr-ui" id="sv-tab-gr-ui" tabindex="-1" data-sv-tab-target="sv-gr-ui">Customize UI</button>
</div>
<div class="sv-card__meta-links" markdown>
[40 Figures →](data_visualization.md)
[Guide →](user_manual/graphs.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-gr-panel" aria-labelledby="sv-tab-gr-panel" data-title="Multi-Panel Publication Composer" data-badge="Graphs MDI" data-desc="Four publication panels built from SPECTROview sample datasets: Raman waterfall, wafer zone violins, stress calibration error bars, and correlation matrix." markdown>

![Graphs Multi-Panel Publication Composer](assets/home/showcase_graphs_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-gr-ui" aria-labelledby="sv-tab-gr-ui" data-title="Customize Graph Dialog (Modern Dark)" data-badge="Authentic UI" data-desc="Actual SPECTROview Customize Graph dialog showing live axes limits, scales, broken axis ranges, and multi-section styling." hidden markdown>

![Authentic SPECTROview Customize Graph Dialog](assets/home/showcase_customize_graph.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-pausable style="--sv-reveal-delay: 180ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="scientific-data-processing" class="sv-card__title">Scientific Data Processing</h3>
<span class="sv-card__badge">PCA &amp; NMF</span>
</div>
<p class="sv-card__desc">Uncover hidden spectral phases with built-in SVD-based PCA and NMF endmember unmixing across both Spectra and Maps workspaces—with scree plots, loadings, scores, and residuals.</p>
<div class="sv-card__controls" markdown>
<div class="sv-card__meta-links" markdown>
[MVA Manual →](user_manual/mva.md)
[MVA Internals →](developer/mva.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Pause pipeline animation" aria-pressed="false" data-label-pause="Pause pipeline animation" data-label-play="Resume pipeline animation">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-pipeline">
<span class="sv-pipe-step" style="--step-delay: 0s;">Tensor</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 2s;">Baseline</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 4s;">PCA / NMF</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 6s;">Export</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable" data-title="MVA Summary Dashboard — SVD PCA (MoS₂ Map)" data-badge="MVA" data-desc="Principal Component Analysis on the MoS₂ hyperspectral map: scree plot, spectral loadings, spatial PC1 heatmap, and PC1 vs PC2 score scatter." markdown>

![MVA Summary Dashboard SVD PCA](assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-fitting" markdown>
<div class="sv-spotlight-split" markdown>

<div class="sv-spotlight__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Spectral Fitting</span>

## Vectorized Batch Fit Engine { #spectral-fitting }

<p class="sv-subtitle">Deconvolve entire time series and hyperspectral wafer maps simultaneously as dense tensors using a batched Levenberg-Marquardt optimizer with analytical Jacobians—no per-spectrum Python loops.</p>

<div class="sv-metrics-row">
<div class="sv-metric"><strong>0.74 s</strong><span>1,520 map spectra</span></div>
<div class="sv-metric"><strong>8</strong><span>Analytical models</span></div>
<div class="sv-metric"><strong>0.999</strong><span>Mean R² fit quality</span></div>
</div>

<ul class="sv-feature-list">
<li><strong>Peak &amp; decay models</strong> — Lorentzian, Gaussian, Pseudo-Voigt, asymmetric Gaussian &amp; Lorentzian, Fano, and single/bi-exponential TRPL</li>
<li><strong>Reusable templates</strong> — lock parameters, link expressions, enforce bounds, and save/apply JSON fit recipes</li>
<li><strong>Non-destructive pipeline</strong> — live residual bands, noise estimation, and instant undo back to raw spectra</li>
</ul>

<div class="sv-actions-inline" markdown>
[VBF Architecture →](developer/vbf_engine.md){ .sv-btn .sv-btn--surface-primary }
[Spectra API →](api/spectra.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

<div class="sv-spotlight-panel" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 80ms;" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Pause convergence animation" aria-pressed="false" data-label-pause="Pause convergence animation" data-label-play="Resume convergence animation">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-spotlight-panel__bar">
<div class="sv-switch" role="tablist" aria-label="Spectral fitting views">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-fit-mos2" id="sv-tab-fit-mos2" data-sv-tab-target="sv-fit-mos2">Stacked MoS₂ / Si</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-trpl" id="sv-tab-fit-trpl" tabindex="-1" data-sv-tab-target="sv-fit-trpl">TRPL Decay</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-ui" id="sv-tab-fit-ui" tabindex="-1" data-sv-tab-target="sv-fit-ui">Fit Model Builder UI</button>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-fit-mos2" aria-labelledby="sv-tab-fit-mos2" data-title="Stacked MoS₂ / Si VBF Fit" data-badge="VBF Engine" data-desc="Simultaneous multi-peak Lorentzian deconvolution across three MoS₂/Si pixels with mean R² = 0.999." markdown>

![Stacked MoS2 and Si VBF Fit](assets/home/hero_spectra.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-trpl" aria-labelledby="sv-tab-fit-trpl" data-title="Perovskite TRPL Bi-Exponential Decay" data-badge="TRPL" data-desc="Log-scale photon-counting decay fitted with fast (τ₁) and slow (τ₂) lifetime components plus weighted z-residual band." hidden markdown>

![Perovskite TRPL Bi-Exponential Fit](assets/home/showcase_trpl_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-ui" aria-labelledby="sv-tab-fit-ui" data-title="Authentic Fit Model Builder (Modern Dark)" data-badge="Authentic UI" data-desc="Actual SPECTROview Fit Model Builder panel with X-axis Si calibration, baseline controls, peak table, limits, expressions, and JSON recipe loader." hidden markdown>

![Authentic SPECTROview Fit Model Builder UI](assets/home/showcase_fit_builder.png){ loading=lazy decoding=async }

</div>
<div class="sv-telemetry" aria-hidden="true">
<div class="sv-telemetry__row">
<span>VBF Tensor Batch · (1520, 480)</span>
<strong>1,520 / 1,520 · 0.74 s · R² = 0.999</strong>
</div>
<div class="sv-telemetry__track"><div class="sv-telemetry__fill"></div></div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-spotlight-split sv-spotlight-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-tabs data-sv-reveal markdown>
<button type="button" class="sv-demo-toggle" aria-label="Pause trace animation" aria-pressed="false" data-label-pause="Pause trace animation" data-label-play="Resume trace animation">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-trace__chrome">
<div class="sv-switch" role="tablist" aria-label="AI workflow views">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-ai-trace-pane" id="sv-tab-ai-trace" data-sv-tab-target="sv-ai-trace-pane">MCP Trace</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-ai-chat-pane" id="sv-tab-ai-chat" tabindex="-1" data-sv-tab-target="sv-ai-chat-pane">AI Chat &amp; Skills</button>
</div>
<span class="sv-trace__endpoint"><span class="sv-status-dot" aria-hidden="true"></span>127.0.0.1:8765/mcp</span>
</div>

<div class="sv-trace__panel is-active" role="tabpanel" id="sv-ai-trace-pane" aria-labelledby="sv-tab-ai-trace">
<div class="sv-gantt" aria-hidden="true">
<div class="sv-gantt__lane">
<span class="sv-gantt__label">Input</span>
<div class="sv-gantt__rail"><span class="sv-gantt__span sv-gantt__span--input" style="left: 0%; width: 10%;" data-step="0"></span></div>
</div>
<div class="sv-gantt__lane">
<span class="sv-gantt__label">Model</span>
<div class="sv-gantt__rail">
<span class="sv-gantt__span sv-gantt__span--model" style="left: 10%; width: 9%;" data-step="0"></span>
<span class="sv-gantt__span sv-gantt__span--model" style="left: 28%; width: 7%;" data-step="1"></span>
<span class="sv-gantt__span sv-gantt__span--model" style="left: 65%; width: 7%;" data-step="2"></span>
<span class="sv-gantt__span sv-gantt__span--model" style="left: 84%; width: 5%;" data-step="3"></span>
</div>
</div>
<div class="sv-gantt__lane">
<span class="sv-gantt__label">Tools</span>
<div class="sv-gantt__rail">
<span class="sv-gantt__span sv-gantt__span--tool-1 is-active" style="left: 19%; width: 9%;" data-step="0"></span>
<span class="sv-gantt__span sv-gantt__span--tool-2" style="left: 35%; width: 30%;" data-step="1"></span>
<span class="sv-gantt__span sv-gantt__span--tool-3" style="left: 72%; width: 12%;" data-step="2"></span>
<span class="sv-gantt__span sv-gantt__span--tool-4" style="left: 89%; width: 11%;" data-step="3"></span>
</div>
</div>
</div>

<div class="sv-ledger">
<button type="button" class="sv-ledger__row is-active" data-result='{"ok": true, "peaks_found": 2, "modes": ["E1_2g (383.5 cm⁻¹)", "A1g (405.5 cm⁻¹)"]}' data-timing="detect_peaks · 42 ms total (scan: 34 ms, classify: 8 ms)">
<span class="sv-ledger__tag sv-ledger__tag--inspect">Inspect</span>
<span class="sv-ledger__cmd"><code>detect_peaks(range=[360, 430])</code><span>p95 map scan · 2 Raman modes located</span></span>
<span class="sv-ledger__ms">42 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "converged": "49/49", "mean_r2": 0.9962, "engine": "VBF-LM"}' data-timing="run_batch_fit_workflow · 312 ms total (tensorize: 18 ms, solve: 281 ms)">
<span class="sv-ledger__tag sv-ledger__tag--fit">Fit</span>
<span class="sv-ledger__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 wafer spectra converged</span></span>
<span class="sv-ledger__ms">312 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "param": "Si_Position_cm1", "mean": 519.83, "sigma": 0.23, "zones": 3}' data-timing="get_map_heatmap · 88 ms total (interp: 64 ms, stats: 24 ms)">
<span class="sv-ledger__tag sv-ledger__tag--map">Map</span>
<span class="sv-ledger__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>200 mm wafer statistics computed</span></span>
<span class="sv-ledger__ms">88 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "graph_id": 7, "style": "wafer", "preset": "Nature", "in_memory": true}' data-timing="plot_graph · 64 ms total (render: 52 ms, publish: 12 ms)">
<span class="sv-ledger__tag sv-ledger__tag--plot">Plot</span>
<span class="sv-ledger__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Published in-memory to Graphs MDI</span></span>
<span class="sv-ledger__ms">64 ms</span>
</button>
</div>

<div class="sv-inspector">
<div class="sv-inspector__tabs">
<button type="button" class="sv-inspector__tab is-active" data-insp="result">Result</button>
<button type="button" class="sv-inspector__tab" data-insp="timing">Timing</button>
</div>
<pre class="sv-inspector__body">{"ok": true, "peaks_found": 2, "modes": ["E1_2g (383.5 cm⁻¹)", "A1g (405.5 cm⁻¹)"]}</pre>
</div>
</div>

<div class="sv-trace__panel" role="tabpanel" id="sv-ai-chat-pane" aria-labelledby="sv-tab-ai-chat" hidden markdown>
<div class="sv-chat-preview" markdown>
<div class="sv-chat-bubble sv-chat-bubble--user">
Fit the 200 mm Si wafer strain map with our lab protocol and highlight the central shift.
</div>
<div class="sv-chat-bubble sv-chat-bubble--assistant">
<span class="sv-skill-pill">✓ Skill · si-wafer-metrology.md</span>
<div>Converged <strong>49/49</strong> spectra using VBF Lorentzian fitting (<strong>mean R² = 0.996</strong>). Mean Si shift is <strong>519.83 ± 0.23 cm⁻¹</strong>; figure published directly to Graphs.</div>
</div>
<div class="sv-chat-media sv-zoomable" data-title="200 mm Si Wafer &amp; MoS₂ Flake Output" data-badge="AI Result" data-desc="Direct in-memory spatial result generated via SPECTROview's native engine." markdown>

![200 mm Si Wafer and MoS2 Map Output](assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
</div>
</div>
</div>

<div class="sv-spotlight__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">AI Features</span>

## AI-Assisted Spectroscopy { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Operate Spectra, Maps, and Graphs in plain language with the optional embedded AI Chat, or connect external coding and research agents to the live desktop engine over local MCP.</p>

<ul class="sv-feature-list">
<li><strong>AI Chat</strong> — keep data private with local <strong>Ollama</strong> models or connect OpenAI, Anthropic, Gemini, DeepSeek, or Mistral</li>
<li><strong>74 MCP Tools</strong> — typed desktop actions, 11 read-only resources, and 3 workflow prompts on loopback HTTP</li>
<li><strong>AI Skills</strong> — attach lab-specific fitting protocols and local CSV/JSON reference databases on demand</li>
<li><strong>Zero CSV round-trips</strong> — agents operate directly on live in-memory arrays and publish straight to Graphs MDI</li>
</ul>

<div class="sv-actions-inline" markdown>
[AI Chat](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[MCP Tools](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[AI Skills](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-dev" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Developer Experience</span>

## Start in Seconds { #quick-start }

<p class="sv-subtitle">Install the native cross-platform desktop app with zero Python configuration, or script headless spectroscopy pipelines directly from PyPI.</p>
</div>

<div class="sv-dev-grid" markdown>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-dev-card__title">Desktop App (Recommended)</h3>
<p class="sv-dev-card__desc">Signed, prebuilt installers from GitHub Releases — ready to run on lab workstations and laptops.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (auto-updates) or <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 or newer)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) or <code>.AppImage</code></span></li>
</ul>

<div class="sv-dev-card__footer" markdown>
[Download Releases](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Installation Guide →](user_manual/installation.md)
</div>
</div>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<h3 id="python-package-api" class="sv-dev-card__title">Python Package &amp; API</h3>
<p class="sv-dev-card__desc">Requires <strong>Python &ge; 3.12</strong>. Launch the desktop app or automate spectral fitting and plotting in Python.</p>

<div class="sv-cmd-box sv-cmd-box--prompt" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Copied">Copy</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-dev-card__footer" markdown>
[API Reference →](api/index.md)
[Developer Guide →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section sv-section--tight" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Explore the Docs</span>

## Documentation { #documentation }

<p class="sv-subtitle">Step-by-step guides, 40 native gallery figures, MVVM architecture internals, and the complete Python API.</p>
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

<section class="sv-eco" id="sec-ecosystem" data-sv-reveal markdown>
<div class="sv-eco__grid" aria-hidden="true"></div>
<canvas class="sv-eco__canvas" aria-hidden="true"></canvas>
<div class="sv-eco__orbs" aria-hidden="true"><span></span><span></span><span></span></div>

<div class="sv-eco__content" markdown>
<span class="sv-eyebrow">Open Science · GPL-3.0</span>

## Open-Source Spectroscopy { #citation }

<p class="sv-eco__text">Developed at CEA — Platform for Nanocharacterisation (PFNC) and supported by the French National Research Agency (ANR) “Recherche Technologique de Base” program. Published in <em>SoftwareX</em> 35 (2026).</p>

<div class="sv-eco__cta-grid" markdown>
[View on GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-btn .sv-btn--primary }
[User Manual](user_manual/index.md){ .sv-btn .sv-btn--secondary }
[40 Native Figures](data_visualization.md){ .sv-btn .sv-btn--secondary }
[SoftwareX 2026 DOI](https://doi.org/10.1016/j.softx.2026.102862){ .sv-btn .sv-btn--secondary }
</div>

<details class="sv-bibtex" markdown>
<summary>Cite SPECTROview (BibTeX)</summary>
<div class="sv-bibtex-wrap" markdown>
<p class="sv-cite-line">Le, Van Hoan. “SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.” <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a></p>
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
</div>
</details>
</div>
</section>

</div>
