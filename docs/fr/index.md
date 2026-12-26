---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<section class="sv-section" id="sec-workspaces" markdown>

<div class="sv-section-header sv-section-header--center" data-sv-reveal markdown>
<span class="sv-eyebrow">Plateforme centrale</span>

## Trois espaces natifs. Un moteur unifié. { #workspaces-overview }

<p class="sv-subtitle">Passez sans friction des fichiers binaires bruts à la déconvolution spectrale quantitative, à la métrologie wafer résolue spatialement, à la décomposition multivariée et aux figures de publication.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-spectra" class="sv-card__title">Spectra</h3>
<span class="sv-card__badge">Non destructif</span>
</div>
<p class="sv-card__desc">Importez nativement les formats constructeurs avec extraction automatique des métadonnées, soustrayez les lignes de base sans altérer les données brutes et explorez vos séries en 2D ou 3D.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Exemples Spectra">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-sp-fit" id="sv-tab-sp-fit" data-sv-tab-target="sv-sp-fit">Ajustement Raman</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-sp-series" id="sv-tab-sp-series" tabindex="-1" data-sv-tab-target="sv-sp-series">Séries 2D &amp; 3D</button>
</div>
<div class="sv-card__meta-links" markdown>
[Manuel →](user_manual/spectra_maps.md)
[Formats →](user_manual/supported_data.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Mettre en pause l'animation" aria-pressed="false" data-label-pause="Mettre en pause l'animation" data-label-play="Reprendre l'animation">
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
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-sp-fit" aria-labelledby="sv-tab-sp-fit" data-title="Graphène CVD défectueux — Ligne de base &amp; ajustement VBF" data-badge="Spectra" data-desc="Soustraction de ligne de base de fluorescence, déconvolution lorentzienne multi-pics (D, G, D', 2D) et résidus." markdown>

![Ajustement Raman graphène CVD défectueux](../assets/home/showcase_spectra_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-sp-series" aria-labelledby="sv-tab-sp-series" data-title="Série PL InGaN en fonction de la température" data-badge="Séries" data-desc="Carte thermique 2D et ruban spectral 3D côte à côte issus de la série de photoluminescence InGaN 80–320 K." hidden markdown>

![Carte thermique 2D et ruban 3D PL InGaN](../assets/home/showcase_heatmap_3d_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-maps" class="sv-card__title">Maps</h3>
<span class="sv-card__badge">Temps réel</span>
</div>
<p class="sv-card__desc">Analysez les décalages spectraux sur flocons 2D et wafers 200 mm avec contours cubiques, masquage par seuil, statistiques et fenêtres d'intégration RVB en temps réel.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Exemples Maps">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-mp-wafer" id="sv-tab-mp-wafer" data-sv-tab-target="sv-mp-wafer">Wafer &amp; flocon</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-mp-rgb" id="sv-tab-mp-rgb" tabindex="-1" data-sv-tab-target="sv-mp-rgb">RGB Live Maps</button>
</div>
<div class="sv-card__meta-links" markdown>
[API Maps →](api/2dmap.md)
[Architecture →](developer/maps.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-mp-wafer" aria-labelledby="sv-tab-mp-wafer" data-title="Wafer 200 mm &amp; carte MoS₂ masquée" data-badge="Maps" data-desc="Contour interpolé de contrainte sur wafer Si 200 mm associé à une carte thermique de la position A₁g d'un flocon MoS₂." markdown>

![Wafer Si 200 mm et carte flocon MoS2 masquée](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-mp-rgb" aria-labelledby="sv-tab-mp-rgb" data-title="RGB Live Maps multicanaux" data-badge="RGB Live" data-desc="Cartes spatiales rouge (E¹₂g), bleue (A₁g) et verte (Si) extraites en direct des fenêtres d'intégration." hidden markdown>

![RGB Live Maps multicanaux sur MoS2](../assets/home/showcase_rgb_live_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-graphs" class="sv-card__title">Graphs</h3>
<span class="sv-card__badge">20 styles · 10 préréglages</span>
</div>
<p class="sv-card__desc">Composez des figures multi-panneaux prêtes pour la publication dans un espace MDI dédié — axes doubles, encarts, échelles et préréglages éditoriaux avec aperçu en direct.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Exemples Graphs">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-gr-panel" id="sv-tab-gr-panel" data-sv-tab-target="sv-gr-panel">Multi-panneaux</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-gr-ui" id="sv-tab-gr-ui" tabindex="-1" data-sv-tab-target="sv-gr-ui">Dialogue réel</button>
</div>
<div class="sv-card__meta-links" markdown>
[40 figures →](data_visualization.md)
[Guide →](user_manual/graphs.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-gr-panel" aria-labelledby="sv-tab-gr-panel" data-title="Compositeur multi-panneaux de publication" data-badge="Graphs MDI" data-desc="Quatre panneaux créés à partir des jeux de données SPECTROview : cascade Raman, violons wafer, étalonnage contrainte et matrice de corrélation." markdown>

![Compositeur multi-panneaux Graphs](../assets/home/showcase_graphs_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-gr-ui" aria-labelledby="sv-tab-gr-ui" data-title="Dialogue Customize Graph (Mode sombre)" data-badge="Interface réelle" data-desc="Véritable fenêtre Customize Graph de SPECTROview affichant les limites d'axes, échelles et ruptures d'axes." hidden markdown>

![Dialogue authentique Customize Graph de SPECTROview](../assets/home/showcase_customize_graph.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-pausable style="--sv-reveal-delay: 180ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="scientific-data-processing" class="sv-card__title">Traitement scientifique des données</h3>
<span class="sv-card__badge">PCA &amp; NMF</span>
</div>
<p class="sv-card__desc">Révélez les phases spectrales cachées grâce à la PCA par SVD et à la démélange NMF intégrées dans Spectra et Maps — scree plot, composantes, scores spatiaux et résidus.</p>
<div class="sv-card__controls" markdown>
<div class="sv-card__meta-links" markdown>
[Manuel MVA →](user_manual/mva.md)
[Internes MVA →](developer/mva.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Mettre en pause le pipeline" aria-pressed="false" data-label-pause="Mettre en pause le pipeline" data-label-play="Reprendre le pipeline">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-pipeline">
<span class="sv-pipe-step" style="--step-delay: 0s;">Tenseur</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 2s;">Ligne de base</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 4s;">PCA / NMF</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 6s;">Export</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable" data-title="Tableau de bord MVA — PCA SVD (carte MoS₂)" data-badge="MVA" data-desc="Analyse en composantes principales sur la carte hyperspectrale MoS₂ : scree plot, chargements spectraux, carte PC1 et projection PC1 vs PC2." markdown>

![Tableau de bord MVA PCA SVD](../assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-fitting" markdown>
<div class="sv-spotlight-split" markdown>

<div class="sv-spotlight__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Ajustement spectral</span>

## Moteur Vectorized Batch Fit { #spectral-fitting }

<p class="sv-subtitle">Déconvoluez simultanément des séries temporelles et des cartes wafers complètes sous forme de tenseurs denses grâce à un optimiseur Levenberg-Marquardt par lots avec jacobiens analytiques.</p>

<div class="sv-metrics-row">
<div class="sv-metric"><strong>0,74 s</strong><span>1 520 spectres</span></div>
<div class="sv-metric"><strong>8</strong><span>Modèles analytiques</span></div>
<div class="sv-metric"><strong>0,999</strong><span>R² moyen</span></div>
</div>

<ul class="sv-feature-list">
<li><strong>Modèles de pics et déclins</strong> — Lorentzienne, Gaussienne, Pseudo-Voigt, Gaussienne &amp; Lorentzienne asymétriques, Fano et TRPL mono/bi-exponentiel</li>
<li><strong>Recettes réutilisables</strong> — figez des paramètres, liez des expressions, imposez des bornes et sauvegardez en JSON</li>
<li><strong>Pipeline non destructif</strong> — résidus en direct, estimation du bruit et retour instantané aux spectres bruts</li>
</ul>

<div class="sv-actions-inline" markdown>
[Architecture VBF →](developer/vbf_engine.md){ .sv-btn .sv-btn--surface-primary }
[API Spectra →](api/spectra.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

<div class="sv-spotlight-panel" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 80ms;" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Mettre en pause la convergence" aria-pressed="false" data-label-pause="Mettre en pause la convergence" data-label-play="Reprendre la convergence">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-spotlight-panel__bar">
<div class="sv-switch" role="tablist" aria-label="Vues d'ajustement spectral">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-fit-mos2" id="sv-tab-fit-mos2" data-sv-tab-target="sv-fit-mos2">MoS₂ / Si empilés</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-trpl" id="sv-tab-fit-trpl" tabindex="-1" data-sv-tab-target="sv-fit-trpl">Déclin TRPL</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-ui" id="sv-tab-fit-ui" tabindex="-1" data-sv-tab-target="sv-fit-ui">Constructeur UI</button>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-fit-mos2" aria-labelledby="sv-tab-fit-mos2" data-title="Ajustement VBF empilé MoS₂ / Si" data-badge="VBF Engine" data-desc="Déconvolution lorentzienne multi-pics simultanée sur trois pixels MoS₂/Si avec R² moyen = 0,999." markdown>

![Ajustement VBF empilé MoS2 et Si](../assets/home/hero_spectra.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-trpl" aria-labelledby="sv-tab-fit-trpl" data-title="Déclin TRPL bi-exponentiel pérovskite" data-badge="TRPL" data-desc="Déclin de photoluminescence résolu en temps en échelle log avec durées de vie rapide (τ₁), lente (τ₂) et résidus pondérés." hidden markdown>

![Ajustement TRPL bi-exponentiel pérovskite](../assets/home/showcase_trpl_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-ui" aria-labelledby="sv-tab-fit-ui" data-title="Fit Model Builder réel (Mode sombre)" data-badge="Interface réelle" data-desc="Véritable panneau Fit Model Builder de SPECTROview avec calibration Si, ligne de base, tableau des pics et recettes JSON." hidden markdown>

![Interface authentique Fit Model Builder de SPECTROview](../assets/home/showcase_fit_builder.png){ loading=lazy decoding=async }

</div>
<div class="sv-telemetry" aria-hidden="true">
<div class="sv-telemetry__row">
<span>Lot tensoriel VBF · (1520, 480)</span>
<strong>1 520 / 1 520 · 0,74 s · R² = 0,999</strong>
</div>
<div class="sv-telemetry__track"><div class="sv-telemetry__fill"></div></div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-spotlight-split sv-spotlight-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-tabs data-sv-reveal markdown>
<button type="button" class="sv-demo-toggle" aria-label="Mettre en pause la trace" aria-pressed="false" data-label-pause="Mettre en pause la trace" data-label-play="Reprendre la trace">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-trace__chrome">
<div class="sv-switch" role="tablist" aria-label="Vues des workflows IA">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-ai-trace-pane" id="sv-tab-ai-trace" data-sv-tab-target="sv-ai-trace-pane">Trace MCP</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-ai-chat-pane" id="sv-tab-ai-chat" tabindex="-1" data-sv-tab-target="sv-ai-chat-pane">Chat IA &amp; Skills</button>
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
<span class="sv-ledger__cmd"><code>detect_peaks(range=[360, 430])</code><span>Balayage p95 · 2 modes Raman localisés</span></span>
<span class="sv-ledger__ms">42 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "converged": "49/49", "mean_r2": 0.9962, "engine": "VBF-LM"}' data-timing="run_batch_fit_workflow · 312 ms total (tensorize: 18 ms, solve: 281 ms)">
<span class="sv-ledger__tag sv-ledger__tag--fit">Fit</span>
<span class="sv-ledger__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 spectres wafer convergés</span></span>
<span class="sv-ledger__ms">312 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "param": "Si_Position_cm1", "mean": 519.83, "sigma": 0.23, "zones": 3}' data-timing="get_map_heatmap · 88 ms total (interp: 64 ms, stats: 24 ms)">
<span class="sv-ledger__tag sv-ledger__tag--map">Map</span>
<span class="sv-ledger__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>Statistiques wafer 200 mm calculées</span></span>
<span class="sv-ledger__ms">88 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "graph_id": 7, "style": "wafer", "preset": "Nature", "in_memory": true}' data-timing="plot_graph · 64 ms total (render: 52 ms, publish: 12 ms)">
<span class="sv-ledger__tag sv-ledger__tag--plot">Plot</span>
<span class="sv-ledger__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Publié en mémoire dans Graphs MDI</span></span>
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
Ajuste la carte de contrainte du wafer Si 200 mm avec notre protocole et mets en évidence le décalage central.
</div>
<div class="sv-chat-bubble sv-chat-bubble--assistant">
<span class="sv-skill-pill">✓ Skill · si-wafer-metrology.md</span>
<div>Convergence de <strong>49/49</strong> spectres par VBF lorentzienne (<strong>R² moy. = 0,996</strong>). Position Si moyenne : <strong>519,83 ± 0,23 cm⁻¹</strong> ; figure publiée dans Graphs.</div>
</div>
<div class="sv-chat-media sv-zoomable" data-title="Résultat wafer Si 200 mm &amp; flocon MoS₂" data-badge="Résultat IA" data-desc="Carte spatiale générée en mémoire directement par le moteur natif de SPECTROview." markdown>

![Résultat carte wafer Si 200 mm et MoS2](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
</div>
</div>
</div>

<div class="sv-spotlight__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">Fonctionnalités IA</span>

## Spectroscopie assistée par IA { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Pilotez Spectra, Maps et Graphs en langage naturel via le Chat IA intégré optionnel, ou connectez des agents externes au moteur local via le serveur MCP.</p>

<ul class="sv-feature-list">
<li><strong>Chat IA</strong> — modèles privés locaux <strong>Ollama</strong> ou fournisseurs cloud (OpenAI, Anthropic, Gemini, DeepSeek, Mistral)</li>
<li><strong>74 outils MCP</strong> — actions typées, 11 ressources en lecture seule et 3 prompts de workflow sur HTTP local</li>
<li><strong>AI Skills</strong> — injectez vos protocoles de laboratoire et bases de référence CSV/JSON locales à la demande</li>
<li><strong>Zéro export CSV</strong> — les agents agissent directement en mémoire et publient dans Graphs MDI</li>
</ul>

<div class="sv-actions-inline" markdown>
[Chat IA](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[Outils MCP](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[Compétences IA](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-dev" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Expérience développeur</span>

## Démarrez en quelques secondes { #quick-start }

<p class="sv-subtitle">Installez l’application de bureau native multiplateforme sans configurer Python, ou automatisez vos pipelines depuis PyPI.</p>
</div>

<div class="sv-dev-grid" markdown>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-dev-card__title">Application bureau (Recommandé)</h3>
<p class="sv-dev-card__desc">Installeurs natifs prêts à l’emploi depuis GitHub Releases — aucune installation Python requise.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (auto-màj) ou <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 ou ultérieur)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) ou <code>.AppImage</code></span></li>
</ul>

<div class="sv-dev-card__footer" markdown>
[Télécharger](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Guide d’installation →](user_manual/installation.md)
</div>
</div>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<h3 id="python-package-api" class="sv-dev-card__title">Package Python &amp; API</h3>
<p class="sv-dev-card__desc">Requiert <strong>Python &ge; 3.12</strong>. Lancez l’application ou automatisez l’ajustement et le tracé spectral en Python.</p>

<div class="sv-cmd-box sv-cmd-box--prompt" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Copié">Copier</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-dev-card__footer" markdown>
[Référence API →](api/index.md)
[Guide développeur →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section sv-section--tight" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Explorer la documentation</span>

## Documentation { #documentation }

<p class="sv-subtitle">Guides pas à pas, 40 figures natives, architecture MVVM et référence complète de l’API Python.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Installation</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Installeurs Windows, macOS et Linux, ainsi que l’installation PyPI.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>Manuel utilisateur</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Guides complets du chargement des données aux figures de publication.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Visualisation de données</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 figures natives sur 20 styles, 10 préréglages et 15 jeux de données.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Analyse multivariée</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">PCA par SVD et démélange NMF avec cartes spatiales de scores.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>Fonctionnalités IA</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Chat IA, 74 outils MCP locaux et compétences scientifiques réutilisables.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Guide développeur</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Architecture MVVM, SpectraStore et optimiseur vectorisé VBF.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>Référence API</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Modules Python pour spectres, cartes 2D, graphiques et calculateurs.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>Historique</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Dernières versions, nouveautés, gains de performance et correctifs.</span>
</a>

</div>
</section>

<section class="sv-eco" id="sec-ecosystem" data-sv-reveal markdown>
<div class="sv-eco__grid" aria-hidden="true"></div>
<canvas class="sv-eco__canvas" aria-hidden="true"></canvas>
<div class="sv-eco__orbs" aria-hidden="true"><span></span><span></span><span></span></div>

<div class="sv-eco__content" markdown>
<span class="sv-eyebrow">Science ouverte · GPL-3.0</span>

## Spectroscopie open source { #citation }

<p class="sv-eco__text">Développé au CEA — Plateforme de Nanocaractérisation (PFNC) et soutenu par le programme « Recherche Technologique de Base » de l’ANR. Publié dans <em>SoftwareX</em> 35 (2026).</p>

<div class="sv-eco__cta-grid" markdown>
[Voir sur GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-btn .sv-btn--primary }
[Manuel utilisateur](user_manual/index.md){ .sv-btn .sv-btn--secondary }
[40 figures natives](data_visualization.md){ .sv-btn .sv-btn--secondary }
[DOI SoftwareX 2026](https://doi.org/10.1016/j.softx.2026.102862){ .sv-btn .sv-btn--secondary }
</div>

<details class="sv-bibtex" markdown>
<summary>Citer SPECTROview (BibTeX)</summary>
<div class="sv-bibtex-wrap" markdown>
<p class="sv-cite-line">Le, Van Hoan. « SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization. » <em>SoftwareX</em> 35 (septembre 2026) : 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a></p>
<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="" data-sv-copied="Copié">Copier</button>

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
