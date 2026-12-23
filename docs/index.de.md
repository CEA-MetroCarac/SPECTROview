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
[5 Sprachen](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
</div>
<div class="sv-trust-bar__metrics">
<span><strong>3</strong> Arbeitsbereiche</span>
<span><strong>8</strong> Fit-Modelle</span>
<span><strong>20</strong> Plot-Stile</span>
<span><strong>74</strong> MCP-Tools</span>
</div>
</div>

<section class="sv-section" id="sec-engine" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Arbeitsbereiche Spektren &amp; Karten</span>

## Zentrale Analyse-Engine { #core-scientific-engine }

<p class="sv-subtitle">Verarbeiten Sie diskrete 1D-Spektren, In-situ-Messreihen, hyperspektrale 2D-Karten und Wafer-Karten auf einer vektorisierten, nicht-destruktiven Architektur für hohen Durchsatz und Reproduzierbarkeit.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="vectorized-batch-fit-vbf-engine" class="sv-card__title">Vektorisierte Batch-Fit-Engine (VBF Engine)</h3>
<span class="sv-card__badge">8 Modelle</span>
</div>
<p class="sv-card__desc">Batch-basierter Levenberg-Marquardt-Matrixoptimierer mit analytischen Jacobi-Matrizen passt große Serien und Wafer-Karten gleichzeitig an — samt Live-Residuen und wiederverwendbaren JSON-Vorlagen.</p>
<div class="sv-switch" role="tablist" aria-label="VBF-Fit-Beispiele">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-vbf-graphene" id="sv-tab-vbf-graphene" data-sv-tab-target="sv-vbf-graphene">Graphen VBF-Fit</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-vbf-trpl" id="sv-tab-vbf-trpl" tabindex="-1" data-sv-tab-target="sv-vbf-trpl">TRPL-Abklingen</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-vbf-graphene" aria-labelledby="sv-tab-vbf-graphene" data-title="Basislinie, VBF-Fit &amp; Residuum" data-badge="VBF Fit" data-desc="Raman-Spektrum von CVD-Graphen mit Basislinienabzug, mehrgipfliger VBF-Entfaltung (D, G, D', 2D), Residuum und Rauschband." markdown>

![Basislinie, VBF-Fit und Residuum](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-vbf-trpl" aria-labelledby="sv-tab-vbf-trpl" data-title="Bi-exponentieller TRPL-Fit" data-badge="TRPL" data-desc="Logarithmisch skalierte zeitaufgelöste Photolumineszenz mit bi-exponentieller Anpassung und Residuendiagnose." hidden markdown>

![Bi-exponentieller TRPL-Fit](assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Handbuch Spektren &amp; Karten →](user_manual/spectra_maps.md)
[VBF-Architektur →](developer/vbf_engine.md)
[Live testen ↑](#sv-workbench){ data-sv-wb-jump="spectra" }
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 70ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="native-vendor-formats-series" class="sv-card__title">Native Herstellerformate &amp; Serien</h3>
<span class="sv-card__badge">Nicht-destruktiv</span>
</div>
<p class="sv-card__desc">Direkter Binärimport mit automatischem Auslesen von Gerätemetadaten, nicht-destruktiver Vorverarbeitung, 2D-Serien-Heatmaps und 3D-Spektrenbändern.</p>
<div class="sv-chip-row">
<span class="sv-chip">.wdf</span>
<span class="sv-chip">.ngs/.ngc</span>
<span class="sv-chip">.l6s/.l6m</span>
<span class="sv-chip">.spc</span>
<span class="sv-chip">.dat</span>
<span class="sv-chip">.txt/.csv</span>
<span class="sv-chip">.xlsx</span>
</div>
<div class="sv-switch" role="tablist" aria-label="Ansichten für Spektrenserien">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-series-heat" id="sv-tab-series-heat" data-sv-tab-target="sv-series-heat">2D-Heatmap</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-series-3d" id="sv-tab-series-3d" tabindex="-1" data-sv-tab-target="sv-series-3d">3D-Spektrenband</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-series-heat" aria-labelledby="sv-tab-series-heat" data-title="2D-Serien-Heatmap-Modus" data-badge="SpectraViewer" data-desc="Temperaturabhängige InGaN-PL-Messreihe als kontinuierliche 2D-Intensitäts-Heatmap zur schnellen Trendanalyse." markdown>

![2D-Serien-Heatmap-Modus](assets/visualization/spectra_heatmap_mode.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-series-3d" aria-labelledby="sv-tab-series-3d" data-title="3D-Spektrenband-Ansicht" data-badge="3D-Ansicht" data-desc="Interaktive 3D-Bandansicht temperaturabhängiger InGaN-Photolumineszenzspektren." hidden markdown>

![3D-Spektrenband-Ansicht](assets/visualization/spectra_3d_view.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Unterstützte Datenformate →](user_manual/supported_data.md)
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="hyperspectral-wafer-rgb-live-maps" class="sv-card__title">Hyperspektral-, Wafer- &amp; RGB Live Maps</h3>
<span class="sv-card__badge">Echtzeit</span>
</div>
<p class="sv-card__desc">Untersuchen Sie räumliche Peak-Verschiebungen auf 2D-Flocken und 200-mm-Wafern mit Schwellenwert-Maskierung, interpolierten Konturen, Kennzahlen und ziehbaren RGB-Integrationsfenstern.</p>
<div class="sv-switch" role="tablist" aria-label="Räumliche Kartierungsmodi">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-map-rgb" id="sv-tab-map-rgb" data-sv-tab-target="sv-map-rgb">RGB Live Maps</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-wafer" id="sv-tab-map-wafer" tabindex="-1" data-sv-tab-target="sv-map-wafer">200-mm-Wafer</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-mask" id="sv-tab-map-mask" tabindex="-1" data-sv-tab-target="sv-map-mask">Maskierte 2D-Karte</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-map-rgb" aria-labelledby="sv-tab-map-rgb" data-title="Mehrkanalige RGB Live Maps" data-badge="Live Maps" data-desc="Echtzeit-Karten der Rot-, Blau- und Grünkanäle sowie spektraler Intensitätsverhältnisse direkt aus ziehbaren Integrationsfenstern." markdown>

![Mehrkanalige RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-wafer" aria-labelledby="sv-tab-map-wafer" data-title="200-mm-Wafer-Karte &amp; Statistik" data-badge="Wafer Map" data-desc="Räumliche Peak-Position auf einem 200-mm-Si-Wafer mit interpolierten Konturen, Messmarkern und integrierter Statistik." hidden markdown>

![200-mm-Wafer-Karte und Statistik](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-mask" aria-labelledby="sv-tab-map-mask" data-title="Schwellenwert-maskierte 2D-Karte" data-badge="2D Map" data-desc="Gefilterte hyperspektrale 2D-Karte zur Isolierung gültiger aktiver Bereiche mittels interaktiver Maskierung." hidden markdown>

![Maskierte 2D-Karte](assets/visualization/map_2d_masked_area.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Karten Python-API →](api/2dmap.md)
[Live testen ↑](#sv-workbench){ data-sv-wb-jump="maps" }
</div>
</article>

<article class="sv-card" data-sv-reveal style="--sv-reveal-delay: 170ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="multivariate-analysis-pca-nmf" class="sv-card__title">Multivariate Analyse (PCA &amp; NMF)</h3>
<span class="sv-card__badge">MVA</span>
</div>
<p class="sv-card__desc">Integrierte SVD-basierte <strong>PCA</strong> und <strong>NMF</strong>-Endmember-Entmischung in beiden Arbeitsbereichen <strong>Spektren</strong> und <strong>Karten</strong> — mit Scree-Plot, Loadings, räumlichen Score-Heatmaps und Residuen.</p>
<div class="sv-chip-row">
<span class="sv-chip">SVD PCA</span>
<span class="sv-chip">NMF Unmixing</span>
<span class="sv-chip">Score-Heatmaps</span>
<span class="sv-chip">Residuen</span>
</div>
</div>
<div class="sv-card__stage sv-card__stage--dark" markdown>
<div class="sv-stage-panel sv-zoomable" data-title="MVA-Übersichts-Dashboard (PCA)" data-badge="PCA &amp; NMF" data-desc="SVD-basierte Hauptkomponentenanalyse einer MoS2-Hyperspektralkarte: Scree-Plot, Loadings, räumliche PC1-Heatmap und Score-Plot." markdown>

![MVA-Übersichts-Dashboard](assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[MVA-Benutzerhandbuch →](user_manual/mva.md)
[MVA-Interna →](developer/mva.md)
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-graphs" markdown>
<div class="sv-split" data-sv-tabs markdown>

<div class="sv-split__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Arbeitsbereich Diagramme</span>

## Publikationsreife Diagramme { #publication-ready-graphs }

<p class="sv-subtitle">Ein dedizierter MDI-Arbeitsbereich für wissenschaftliche Manuskripte und Laborberichte — wechseln Sie Journal-Vorlagen live, kombinieren Sie Multi-Panel-Abbildungen und exportieren Sie gestochen scharfe Vektor- oder Rastergrafiken.</p>

<ul class="sv-feature-list">
<li><strong>20 native Plot-Stile</strong> — Scatter, Box, Violin, Waterfall, Contour, Wafer, 2D-Karte, Korrelationsmatrix, KDE, ECDF und mehr</li>
<li><strong>10 redaktionelle Stilvorlagen</strong> — Nature, Minimal, Classic Serif und Grayscale Print-Ready mit Live-Vorschau</li>
<li><strong>Präzise Achsen &amp; Layouts</strong> — Zwillings-/gebrochene Achsen, Zoom-Einschübe, Annotationen und Undo/Redo-Verlauf</li>
<li><strong>Reproduzierbarer Export</strong> — PNG, TIFF, SVG, PDF und EPS bis 1200 DPI direkt aus gespeicherten Fit-Ergebnissen</li>
</ul>

<div class="sv-split__actions" markdown>
[Alle 40 nativen Abbildungen entdecken](data_visualization.md){ .sv-btn .sv-btn--surface-primary }
[Diagramm-Handbuch →](user_manual/graphs.md){ .sv-btn .sv-btn--surface-secondary }
[Live testen ↑](#sv-workbench){ .sv-btn .sv-btn--surface-secondary data-sv-wb-jump="graphs" }
</div>
</div>

<div class="sv-spotlight-frame" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-spotlight-frame__bar">
<div class="sv-switch" role="tablist" aria-label="Beispiele für Publikationsgrafiken">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-g-presets" id="sv-tab-g-presets" data-sv-tab-target="sv-g-presets">Multi-Panel</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-twin" id="sv-tab-g-twin" tabindex="-1" data-sv-tab-target="sv-g-twin">Zwillingsachse</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-inset" id="sv-tab-g-inset" tabindex="-1" data-sv-tab-target="sv-g-inset">Annotation &amp; Inset</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-corr" id="sv-tab-g-corr" tabindex="-1" data-sv-tab-target="sv-g-corr">Korrelation</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-waterfall" id="sv-tab-g-waterfall" tabindex="-1" data-sv-tab-target="sv-g-waterfall">Wasserfall</button>
</div>
</div>
<div class="sv-spotlight-frame__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-g-presets" aria-labelledby="sv-tab-g-presets" data-title="Multi-Panel-Composer &amp; Stilvorlagen" data-badge="Multi-Panel" data-desc="Publikationsreifes Multi-Panel-Layout im Vergleich der Stilvorlagen Nature, Minimal, Classic Serif und Grayscale Print-Ready." markdown>

![Multi-Panel-Composer und Stilvorlagen](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-twin" aria-labelledby="sv-tab-g-twin" data-title="Zwillingsachsen &amp; logarithmische Skala" data-badge="Twin Axes" data-desc="Wissenschaftlicher Plot mit doppelter Y-Achse und Kombination aus linearer und logarithmischer Skala." hidden markdown>

![Zwillingsachsen und logarithmische Skala](assets/visualization/graph_custom_twin_log.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-inset" aria-labelledby="sv-tab-g-inset" data-title="Annotationen &amp; Zoom-Einschub" data-badge="Inset" data-desc="Präzise Beschriftungen kombiniert mit einem vergrößerten interaktiven Zoom-Einschub." hidden markdown>

![Annotationen und Zoom-Einschub](assets/visualization/graph_custom_annotations_inset.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-corr" aria-labelledby="sv-tab-g-corr" data-title="Korrelationsmatrix" data-badge="corr_matrix" data-desc="Annotierte multivariate Korrelationsmatrix direkt aus gefitteten Spektralparametern." hidden markdown>

![Korrelationsmatrix](assets/visualization/graph_corr_matrix.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-waterfall" aria-labelledby="sv-tab-g-waterfall" data-title="Wasserfall-Diagramm" data-badge="waterfall" data-desc="Übersichtliche versetzte Wasserfall-Darstellung zum Vergleich gestapelter Spektralprofile." hidden markdown>

![Wasserfall-Diagramm](assets/visualization/graph_waterfall.png){ loading=lazy decoding=async }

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
<span>MCP-Server · 127.0.0.1:8765/mcp</span>
</span>
<button type="button" class="sv-trace__pause" aria-label="Animation pausieren" aria-pressed="false" data-label-pause="Animation pausieren" data-label-play="Animation fortsetzen">
<svg class="sv-icon-pause" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-icon-play" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
</div>
<div class="sv-trace__body" markdown>
<div class="sv-trace__prompt">
<span class="sv-trace__prompt-label">Anweisung</span>
„Passe MoS₂ E¹₂g &amp; A₁g auf dem 200-mm-Wafer an und erstelle einen Zonen-Boxplot.“
</div>
<div class="sv-trace__steps">
<div class="sv-trace__step is-active">
<span class="sv-trace__tag sv-trace__tag--inspect">Inspect</span>
<div class="sv-trace__cmd"><code>detect_peaks(range=[360, 430])</code><span>p95-Kartenscan · 2 Moden erkannt</span></div>
<span class="sv-trace__ms">42 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--fit">Fit</span>
<div class="sv-trace__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 Spektren konvergiert · VBF Engine</span></div>
<span class="sv-trace__ms">312 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--map">Map</span>
<div class="sv-trace__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>Statistik für 200-mm-Wafer berechnet</span></div>
<span class="sv-trace__ms">88 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--plot">Plot</span>
<div class="sv-trace__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Direkt im Speicher nach Graphs MDI gesendet</span></div>
<span class="sv-trace__ms">64 ms</span>
</div>
</div>
<div class="sv-trace__result" markdown>
<div class="sv-trace__thumb sv-zoomable" data-title="200-mm-Wafer-Karte &amp; Statistik" data-badge="MCP-Ergebnis" data-desc="Direkt durch SPECTROviews native Engine per MCP-Tool erzeugt." markdown>

![Ergebnis 200-mm-Wafer-Karte](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-trace__result-text">
<strong>✓ ok: true · mittl. R² = 0,996</strong>
<span>Keine CSV-Umwege. Nativ in SPECTROview ausgeführt und direkt an Diagramme (Graphs) übergeben.</span>
</div>
</div>
</div>
</div>

<div class="sv-split__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">KI-gestützte Spektroskopie</span>

## KI-gestützte Spektroskopie { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Steuern Sie Spektren, Karten und Diagramme in natürlicher Sprache über den optionalen integrierten KI-Chat oder binden Sie externe KI-Clients über den lokalen Model-Context-Protocol-(MCP)-Server an.</p>

<ul class="sv-feature-list">
<li><strong>Integrierter KI-Chat</strong> — lokale, private <strong>Ollama</strong>-Modelle oder Cloud-LLMs (OpenAI, Anthropic, Gemini, DeepSeek, Mistral, Custom)</li>
<li><strong>Einheitlicher MCP-Katalog</strong> — <strong>74 typisierte Tools</strong>, 11 schreibgeschützte Ressourcen und 3 Workflow-Prompts über lokales HTTP</li>
<li><strong>Personalisierte KI-Fähigkeiten</strong> — eigene Labor-Fit-Protokolle und gezielte Abfragen lokaler CSV/JSON-Referenzdatenbanken</li>
<li><strong>Externe KI-Harnesses</strong> — verbinden Sie Claude Code, Claude Desktop, Cursor, VS Code oder Antigravity mit einem Befehl</li>
</ul>

<div class="sv-split__actions" markdown>
[KI-Chat](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[MCP-Tools](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[KI-Fähigkeiten](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-quickstart" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">In Sekunden startklar</span>

## Schnellstart { #quick-start }

<p class="sv-subtitle">Nutzen Sie SPECTROview als eigenständige Desktop-App ohne Python-Installation oder installieren Sie das skriptfähige Paket direkt über PyPI.</p>
</div>

<div class="sv-quickstart" markdown>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-qs-card__title">Desktop-App (Empfohlen)</h3>
<p class="sv-qs-card__desc">Fertige native Installationspakete über GitHub Releases — keine Python-Umgebung erforderlich.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (Auto-Updates) oder <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 oder neuer)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) oder <code>.AppImage</code></span></li>
</ul>

<div class="sv-qs-card__footer" markdown>
[Releases herunterladen](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Installationsanleitung →](user_manual/installation.md)
</div>
</div>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 70ms;" markdown>
<h3 id="python-package-api" class="sv-qs-card__title">Python-Paket &amp; API</h3>
<p class="sv-qs-card__desc">Erfordert <strong>Python &ge; 3.12</strong>. Über PyPI installieren, um die App zu starten oder Pipelines zu automatisieren.</p>

<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Kopiert">Kopieren</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-qs-card__footer" markdown>
[API-Referenz →](api/index.md)
[Entwicklerhandbuch →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Dokumentation erkunden</span>

## Dokumentation { #documentation }

<p class="sv-subtitle">Wechseln Sie direkt zu Schritt-für-Schritt-Anleitungen, nativen Abbildungen, Architekturdetails und der öffentlichen Python-API.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Installation</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Desktop-Installer für Windows, macOS und Linux sowie PyPI-Setup.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>Benutzerhandbuch</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Anleitungen vom Laden der Daten bis zu Fit und Publikationsplots.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Datenvisualisierung</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 native Abbildungen, 20 Plot-Stile, 10 Presets und 15 Datensätze.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Multivariate Analyse</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">SVD-basierte PCA- und NMF-Entmischung samt räumlichen Score-Karten.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>KI-Funktionen</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">KI-Chat, 74 lokale MCP-Tools und wiederverwendbare KI-Fähigkeiten.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Entwicklerhandbuch</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">MVVM-Architektur, SpectraStore-Interna und VBF-Optimierer.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>API-Referenz</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Programmierschnittstellen für Spektren, 2D-Karten, Diagramme und Rechner.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>Änderungsprotokoll</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Aktuelle Releases, neue Funktionen, Optimierungen und Fehlerbehebungen.</span>
</a>

</div>
</section>

<section class="sv-section sv-section--last" id="sec-citation" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Offene Wissenschaft</span>

## Zitation &amp; Danksagung { #citation }
</div>

<div class="sv-closing" data-sv-reveal markdown>
<div class="sv-closing__col" markdown>
<h3 id="cite-spectroview" class="sv-closing__title">SPECTROview zitieren</h3>
<blockquote class="sv-cite-quote">
Le, Van Hoan. „SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.“ <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a>
</blockquote>
<details class="sv-bibtex" markdown>
<summary>BibTeX</summary>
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
</details>
</div>

<div class="sv-closing__col" markdown>
<h3 id="acknowledgements" class="sv-closing__title">Danksagung</h3>
<p class="sv-closing__text">Diese Arbeit wurde am CEA — Platform for Nanocharacterisation (PFNC) durchgeführt und durch das Programm „Recherche Technologique de Base“ der französischen Nationalen Forschungsagentur (ANR) gefördert.</p>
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
