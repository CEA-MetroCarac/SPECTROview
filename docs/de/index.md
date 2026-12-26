---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<section class="sv-section" id="sec-workspaces" markdown>

<div class="sv-section-header sv-section-header--center" data-sv-reveal markdown>
<span class="sv-eyebrow">Kernplattform</span>

## Drei native Arbeitsbereiche. Eine einheitliche Engine. { #workspaces-overview }

<p class="sv-subtitle">Wechseln Sie nahtlos von rohen Gerätedateien zu quantitativer Spektren-Entfaltung, räumlich aufgelöster Wafer-Metrologie, multivariater Entmischung und publikationsreifen Grafiken.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-spectra" class="sv-card__title">Spectra</h3>
<span class="sv-card__badge">Nicht-destruktiv</span>
</div>
<p class="sv-card__desc">Importieren Sie Hersteller-Binärdateien nativ samt Metadaten, subtrahieren Sie Basislinien ohne Rohdatenänderung und inspizieren Sie Serien als 2D-Heatmap oder 3D-Ribbon.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Spectra-Beispiele">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-sp-fit" id="sv-tab-sp-fit" data-sv-tab-target="sv-sp-fit">Raman-Fit</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-sp-series" id="sv-tab-sp-series" tabindex="-1" data-sv-tab-target="sv-sp-series">2D &amp; 3D-Serien</button>
</div>
<div class="sv-card__meta-links" markdown>
[Handbuch →](user_manual/spectra_maps.md)
[Formate →](user_manual/supported_data.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Format-Animation pausieren" aria-pressed="false" data-label-pause="Format-Animation pausieren" data-label-play="Format-Animation fortsetzen">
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
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-sp-fit" aria-labelledby="sv-tab-sp-fit" data-title="Defektes CVD-Graphen — Basislinie &amp; VBF-Fit" data-badge="Spectra" data-desc="Fluoreszenz-Basislinienabzug, Lorentz-Entfaltung (D, G, D', 2D) und Residuendiagnose." markdown>

![CVD-Graphen Raman-Fit](../assets/home/showcase_spectra_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-sp-series" aria-labelledby="sv-tab-sp-series" data-title="Temperaturabhängige InGaN-PL-Serie" data-badge="Serien" data-desc="2D-Intensitäts-Heatmap und 3D-Spektralribbon aus der 80–320-K-InGaN-Photolumineszenzserie." hidden markdown>

![InGaN PL 2D-Heatmap und 3D-Ribbon](../assets/home/showcase_heatmap_3d_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-maps" class="sv-card__title">Maps</h3>
<span class="sv-card__badge">Echtzeit</span>
</div>
<p class="sv-card__desc">Untersuchen Sie räumliche Peak-Verschiebungen auf 2D-Flocken und 200-mm-Wafern mit Konturen, Schwellwertmaskierung, Statistiken und interaktiven RGB-Integrationsfenstern.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Maps-Beispiele">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-mp-wafer" id="sv-tab-mp-wafer" data-sv-tab-target="sv-mp-wafer">Wafer &amp; Flocke</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-mp-rgb" id="sv-tab-mp-rgb" tabindex="-1" data-sv-tab-target="sv-mp-rgb">RGB Live Maps</button>
</div>
<div class="sv-card__meta-links" markdown>
[Maps-API →](api/2dmap.md)
[Architektur →](developer/maps.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-mp-wafer" aria-labelledby="sv-tab-mp-wafer" data-title="200-mm-Wafer &amp; maskierte MoS₂-Karte" data-badge="Maps" data-desc="Interpolierte 200-mm-Si-Wafer-Kontur zusammen mit einer maskierten MoS₂-A₁g-Positionskarte." markdown>

![200-mm-Si-Wafer und maskierte MoS2-Karte](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-mp-rgb" aria-labelledby="sv-tab-mp-rgb" data-title="Mehrkanalige RGB Live Maps" data-badge="RGB Live" data-desc="Rote (E¹₂g), blaue (A₁g) und grüne (Si) Echtzeit-Karten aus spektralen Integrationsbereichen." hidden markdown>

![Mehrkanalige RGB Live Maps für MoS2](../assets/home/showcase_rgb_live_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-graphs" class="sv-card__title">Graphs</h3>
<span class="sv-card__badge">20 Stile · 10 Presets</span>
</div>
<p class="sv-card__desc">Erstellen Sie publikationsreife Multi-Panel-Abbildungen in einem eigenen MDI-Arbeitsbereich — Doppelachsen, Insets, Skalen und Journal-Presets mit Live-Vorschau.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Graphs-Beispiele">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-gr-panel" id="sv-tab-gr-panel" data-sv-tab-target="sv-gr-panel">Multi-Panel</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-gr-ui" id="sv-tab-gr-ui" tabindex="-1" data-sv-tab-target="sv-gr-ui">Echter Dialog</button>
</div>
<div class="sv-card__meta-links" markdown>
[40 Grafiken →](data_visualization.md)
[Anleitung →](user_manual/graphs.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-gr-panel" aria-labelledby="sv-tab-gr-panel" data-title="Multi-Panel-Publikationscomposer" data-badge="Graphs MDI" data-desc="Vier Panels aus SPECTROview-Beispieldaten: Raman-Wasserfall, Wafer-Zonen-Violinen, Spannungskalibrierung und Korrelationsmatrix." markdown>

![Graphs Multi-Panel-Publikationscomposer](../assets/home/showcase_graphs_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-gr-ui" aria-labelledby="sv-tab-gr-ui" data-title="Customize Graph Dialog (Dunkelmodus)" data-badge="Echte UI" data-desc="Originaler Customize-Graph-Dialog von SPECTROview mit Achsenlimits, Skalen und unterbrochenen Achsen." hidden markdown>

![Authentischer Customize Graph Dialog](../assets/home/showcase_customize_graph.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-pausable style="--sv-reveal-delay: 180ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="scientific-data-processing" class="sv-card__title">Wissenschaftliche Datenverarbeitung</h3>
<span class="sv-card__badge">PCA &amp; NMF</span>
</div>
<p class="sv-card__desc">Entdecken Sie verborgene spektrale Phasen mit integrierter SVD-PCA und NMF-Entmischung in Spectra und Maps — samt Scree-Plot, Loadings, Scores und Residuen.</p>
<div class="sv-card__controls" markdown>
<div class="sv-card__meta-links" markdown>
[MVA-Handbuch →](user_manual/mva.md)
[MVA-Interna →](developer/mva.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Pipeline-Animation pausieren" aria-pressed="false" data-label-pause="Pipeline-Animation pausieren" data-label-play="Pipeline-Animation fortsetzen">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-pipeline">
<span class="sv-pipe-step" style="--step-delay: 0s;">Tensor</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 2s;">Basislinie</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 4s;">PCA / NMF</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 6s;">Export</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable" data-title="MVA-Dashboard — SVD-PCA (MoS₂-Karte)" data-badge="MVA" data-desc="Hauptkomponentenanalyse der MoS₂-Hyperspektralkarte mit Scree-Plot, Loadings, PC1-Karte und Score-Plot." markdown>

![MVA-Dashboard SVD-PCA](../assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-fitting" markdown>
<div class="sv-spotlight-split" markdown>

<div class="sv-spotlight__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Spektrales Fitting</span>

## Vektorisierte Batch-Fit-Engine { #spectral-fitting }

<p class="sv-subtitle">Entfalten Sie ganze Zeitreihen und hyperspektrale Wafer-Karten gleichzeitig als dichte Tensoren mittels Levenberg-Marquardt-Batch-Optimierer und analytischen Jacobi-Matrizen.</p>

<div class="sv-metrics-row">
<div class="sv-metric"><strong>0,74 s</strong><span>1.520 Kartenspektren</span></div>
<div class="sv-metric"><strong>8</strong><span>Analytische Modelle</span></div>
<div class="sv-metric"><strong>0,999</strong><span>Mittl. R²-Güte</span></div>
</div>

<ul class="sv-feature-list">
<li><strong>Peak- &amp; Zerfallsmodelle</strong> — Lorentz, Gauß, Pseudo-Voigt, asymmetrische Gauß &amp; Lorentz, Fano sowie mono-/bi-exponentielles TRPL</li>
<li><strong>Wiederverwendbare Rezepte</strong> — Parameter fixieren, Ausdrücke verknüpfen, Grenzen setzen und als JSON speichern</li>
<li><strong>Nicht-destruktive Pipeline</strong> — Live-Residuenbänder, Rauschschätzung und sofortiges Zurücksetzen</li>
</ul>

<div class="sv-actions-inline" markdown>
[VBF-Architektur →](developer/vbf_engine.md){ .sv-btn .sv-btn--surface-primary }
[Spectra-API →](api/spectra.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

<div class="sv-spotlight-panel" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 80ms;" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Konvergenz-Animation pausieren" aria-pressed="false" data-label-pause="Konvergenz-Animation pausieren" data-label-play="Konvergenz-Animation fortsetzen">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-spotlight-panel__bar">
<div class="sv-switch" role="tablist" aria-label="Fitting-Ansichten">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-fit-mos2" id="sv-tab-fit-mos2" data-sv-tab-target="sv-fit-mos2">MoS₂ / Si gestapelt</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-trpl" id="sv-tab-fit-trpl" tabindex="-1" data-sv-tab-target="sv-fit-trpl">TRPL-Zerfall</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-ui" id="sv-tab-fit-ui" tabindex="-1" data-sv-tab-target="sv-fit-ui">Fit-Builder UI</button>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-fit-mos2" aria-labelledby="sv-tab-fit-mos2" data-title="Gestapelter MoS₂ / Si VBF-Fit" data-badge="VBF Engine" data-desc="Simultane Lorentz-Multi-Peak-Entfaltung über drei MoS₂/Si-Pixel mit mittlerem R² = 0,999." markdown>

![Gestapelter MoS2 und Si VBF-Fit](../assets/home/hero_spectra.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-trpl" aria-labelledby="sv-tab-fit-trpl" data-title="Perowskit-TRPL bi-exponentieller Zerfall" data-badge="TRPL" data-desc="Logarithmische Abklingkurve mit schneller (τ₁) und langsamer (τ₂) Lebensdauerkomponente sowie Residuen." hidden markdown>

![Perowskit TRPL bi-exponentieller Fit](../assets/home/showcase_trpl_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-ui" aria-labelledby="sv-tab-fit-ui" data-title="Echter Fit Model Builder (Dunkelmodus)" data-badge="Echte UI" data-desc="Originales Fit-Model-Builder-Panel mit Si-Kalibrierung, Basislinie, Peak-Tabelle und JSON-Rezepten." hidden markdown>

![Authentischer Fit Model Builder von SPECTROview](../assets/home/showcase_fit_builder.png){ loading=lazy decoding=async }

</div>
<div class="sv-telemetry" aria-hidden="true">
<div class="sv-telemetry__row">
<span>VBF-Tensor-Batch · (1520, 480)</span>
<strong>1.520 / 1.520 · 0,74 s · R² = 0,999</strong>
</div>
<div class="sv-telemetry__track"><div class="sv-telemetry__fill"></div></div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-spotlight-split sv-spotlight-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-tabs data-sv-reveal markdown>
<button type="button" class="sv-demo-toggle" aria-label="Trace-Animation pausieren" aria-pressed="false" data-label-pause="Trace-Animation pausieren" data-label-play="Trace-Animation fortsetzen">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-trace__chrome">
<div class="sv-switch" role="tablist" aria-label="KI-Workflow-Ansichten">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-ai-trace-pane" id="sv-tab-ai-trace" data-sv-tab-target="sv-ai-trace-pane">MCP-Trace</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-ai-chat-pane" id="sv-tab-ai-chat" tabindex="-1" data-sv-tab-target="sv-ai-chat-pane">KI-Chat &amp; Skills</button>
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
<span class="sv-ledger__cmd"><code>detect_peaks(range=[360, 430])</code><span>p95-Kartenscan · 2 Raman-Moden erkannt</span></span>
<span class="sv-ledger__ms">42 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "converged": "49/49", "mean_r2": 0.9962, "engine": "VBF-LM"}' data-timing="run_batch_fit_workflow · 312 ms total (tensorize: 18 ms, solve: 281 ms)">
<span class="sv-ledger__tag sv-ledger__tag--fit">Fit</span>
<span class="sv-ledger__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 Wafer-Spektren konvergiert</span></span>
<span class="sv-ledger__ms">312 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "param": "Si_Position_cm1", "mean": 519.83, "sigma": 0.23, "zones": 3}' data-timing="get_map_heatmap · 88 ms total (interp: 64 ms, stats: 24 ms)">
<span class="sv-ledger__tag sv-ledger__tag--map">Map</span>
<span class="sv-ledger__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>200-mm-Wafer-Statistik berechnet</span></span>
<span class="sv-ledger__ms">88 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "graph_id": 7, "style": "wafer", "preset": "Nature", "in_memory": true}' data-timing="plot_graph · 64 ms total (render: 52 ms, publish: 12 ms)">
<span class="sv-ledger__tag sv-ledger__tag--plot">Plot</span>
<span class="sv-ledger__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Direkt in Graphs MDI veröffentlicht</span></span>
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
Fitte die 200-mm-Si-Wafer-Spannungskarte nach unserem Laborprotokoll und hebe die zentrale Verschiebung hervor.
</div>
<div class="sv-chat-bubble sv-chat-bubble--assistant">
<span class="sv-skill-pill">✓ Skill · si-wafer-metrology.md</span>
<div><strong>49/49</strong> Spektren per Lorentz-VBF konvergiert (<strong>mittl. R² = 0,996</strong>). Mittlere Si-Position: <strong>519,83 ± 0,23 cm⁻¹</strong>; Grafik in Graphs veröffentlicht.</div>
</div>
<div class="sv-chat-media sv-zoomable" data-title="Ergebnis 200-mm-Si-Wafer &amp; MoS₂-Karte" data-badge="KI-Ergebnis" data-desc="Räumliches Ergebnis direkt aus der nativen SPECTROview-Engine." markdown>

![200-mm-Si-Wafer und MoS2-Ergebnis](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
</div>
</div>
</div>

<div class="sv-spotlight__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">KI-Funktionen</span>

## KI-gestützte Spektroskopie { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Steuern Sie Spectra, Maps und Graphs in natürlicher Sprache über den integrierten KI-Chat oder verbinden Sie externe Agenten über den lokalen MCP-Server.</p>

<ul class="sv-feature-list">
<li><strong>KI-Chat</strong> — lokal &amp; privat mit <strong>Ollama</strong> oder Cloud-Modellen (OpenAI, Anthropic, Gemini, DeepSeek, Mistral)</li>
<li><strong>74 MCP-Tools</strong> — typisierte Desktop-Aktionen, 11 Ressourcen und 3 Workflow-Prompts auf lokalem HTTP</li>
<li><strong>KI-Skills</strong> — binden Sie Laborprotokolle und lokale CSV/JSON-Referenzdatenbanken bedarfsgerecht ein</li>
<li><strong>Keine CSV-Umwege</strong> — Agenten arbeiten direkt auf Live-Arrays im Speicher und publizieren in Graphs MDI</li>
</ul>

<div class="sv-actions-inline" markdown>
[KI-Chat](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[MCP-Tools](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[KI-Skills](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-dev" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Entwicklererlebnis</span>

## In Sekunden startklar { #quick-start }

<p class="sv-subtitle">Installieren Sie die native Desktop-App ohne Python-Einrichtung oder automatisieren Sie Pipelines direkt über PyPI.</p>
</div>

<div class="sv-dev-grid" markdown>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-dev-card__title">Desktop-App (Empfohlen)</h3>
<p class="sv-dev-card__desc">Fertige plattformübergreifende Installer aus GitHub Releases — keine Python-Umgebung nötig.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (Auto-Updates) oder <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 oder neuer)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) oder <code>.AppImage</code></span></li>
</ul>

<div class="sv-dev-card__footer" markdown>
[Releases laden](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Installationsanleitung →](user_manual/installation.md)
</div>
</div>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<h3 id="python-package-api" class="sv-dev-card__title">Python-Paket &amp; API</h3>
<p class="sv-dev-card__desc">Erfordert <strong>Python &ge; 3.12</strong>. Starten Sie die App oder automatisieren Sie Fitting und Plotting in Python.</p>

<div class="sv-cmd-box sv-cmd-box--prompt" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Kopiert">Kopieren</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-dev-card__footer" markdown>
[API-Referenz →](api/index.md)
[Entwicklerhandbuch →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section sv-section--tight" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Dokumentation durchsuchen</span>

## Dokumentation { #documentation }

<p class="sv-subtitle">Schritt-für-Schritt-Anleitungen, 40 native Galerie-Abbildungen, MVVM-Architektur und vollständige Python-API.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Installation</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Installer für Windows, macOS und Linux sowie PyPI-Setup.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>Benutzerhandbuch</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Anleitungen vom Datenimport bis zu Publikationsgrafiken.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Datenvisualisierung</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 native Abbildungen aus 20 Stilen, 10 Presets und 15 Datensätzen.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Multivariate Analyse</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">SVD-PCA und NMF-Entmischung mit räumlichen Score-Karten.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>KI-Funktionen</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">KI-Chat, 74 lokale MCP-Tools und wiederverwendbare Skills.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Entwicklerhandbuch</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">MVVM-Architektur, SpectraStore und VBF-Optimierer.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>API-Referenz</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Module für Spektren, 2D-Karten, Diagramme und Rechner.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>Änderungsprotokoll</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Aktuelle Releases, Funktionen, Performance und Fixes.</span>
</a>

</div>
</section>

<section class="sv-eco" id="sec-ecosystem" data-sv-reveal markdown>
<div class="sv-eco__grid" aria-hidden="true"></div>
<canvas class="sv-eco__canvas" aria-hidden="true"></canvas>
<div class="sv-eco__orbs" aria-hidden="true"><span></span><span></span><span></span></div>

<div class="sv-eco__content" markdown>
<span class="sv-eyebrow">Offene Wissenschaft · GPL-3.0</span>

## Open-Source-Spektroskopie { #citation }

<p class="sv-eco__text">Entwickelt am CEA — Platform for Nanocharacterisation (PFNC), unterstützt durch das Programm „Recherche Technologique de Base“ der ANR. Veröffentlicht in <em>SoftwareX</em> 35 (2026).</p>

<div class="sv-eco__cta-grid" markdown>
[Auf GitHub ansehen](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-btn .sv-btn--primary }
[Benutzerhandbuch](user_manual/index.md){ .sv-btn .sv-btn--secondary }
[40 native Grafiken](data_visualization.md){ .sv-btn .sv-btn--secondary }
[SoftwareX 2026 DOI](https://doi.org/10.1016/j.softx.2026.102862){ .sv-btn .sv-btn--secondary }
</div>

<details class="sv-bibtex" markdown>
<summary>SPECTROview zitieren (BibTeX)</summary>
<div class="sv-bibtex-wrap" markdown>
<p class="sv-cite-line">Le, Van Hoan. „SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.“ <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a></p>
<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="" data-sv-copied="Kopiert">Kopieren</button>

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
