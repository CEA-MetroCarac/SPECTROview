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
[5 langues](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
</div>
<div class="sv-trust-bar__metrics">
<span><strong>3</strong> espaces</span>
<span><strong>8</strong> modèles de fit</span>
<span><strong>20</strong> styles</span>
<span><strong>74</strong> outils MCP</span>
</div>
</div>

<section class="sv-section" id="sec-engine" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Espaces Spectra &amp; Maps</span>

## Moteur scientifique central { #core-scientific-engine }

<p class="sv-subtitle">Traitez des spectres 1D discrets, des séries in situ, des cartes hyperspectrales 2D et des cartographies de <i>wafers</i> sur une architecture vectorisée et non destructive conçue pour la performance et la reproductibilité.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="vectorized-batch-fit-vbf-engine" class="sv-card__title">Ajustement vectorisé par lots (VBF Engine)</h3>
<span class="sv-card__badge">8 modèles</span>
</div>
<p class="sv-card__desc">Optimiseur matriciel Levenberg-Marquardt par lots avec jacobiens analytiques pour ajuster simultanément de grandes séries et des cartes <i>wafers</i>, avec résidus en direct et modèles JSON réutilisables.</p>
<div class="sv-switch" role="tablist" aria-label="Exemples d’ajustement VBF">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-vbf-graphene" id="sv-tab-vbf-graphene" data-sv-tab-target="sv-vbf-graphene">Ajustement graphène</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-vbf-trpl" id="sv-tab-vbf-trpl" tabindex="-1" data-sv-tab-target="sv-vbf-trpl">Décroissance TRPL</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-vbf-graphene" aria-labelledby="sv-tab-vbf-graphene" data-title="Ligne de base, ajustement VBF &amp; résidu" data-badge="VBF Fit" data-desc="Spectre Raman de graphène CVD avec soustraction de ligne de base, déconvolution multi-pics VBF (D, G, D', 2D), courbe de résidu et bande de bruit." markdown>

![Ligne de base, ajustement VBF et résidu](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-vbf-trpl" aria-labelledby="sv-tab-vbf-trpl" data-title="Ajustement de décroissance TRPL bi-exponentielle" data-badge="TRPL" data-desc="Décroissance de photoluminescence résolue en temps en échelle logarithmique ajustée avec un modèle bi-exponentiel et ses résidus." hidden markdown>

![Ajustement TRPL bi-exponentiel](assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Manuel Spectra &amp; Maps →](user_manual/spectra_maps.md)
[Architecture VBF →](developer/vbf_engine.md)
[Tester en direct ↑](#sv-workbench){ data-sv-wb-jump="spectra" }
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 70ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="native-vendor-formats-series" class="sv-card__title">Formats propriétaires natifs &amp; séries</h3>
<span class="sv-card__badge">Non destructif</span>
</div>
<p class="sv-card__desc">Import binaire direct avec extraction automatique des métadonnées instrument, prétraitement non destructif, cartes thermiques 2D de séries et rubans spectraux 3D.</p>
<div class="sv-chip-row">
<span class="sv-chip">.wdf</span>
<span class="sv-chip">.ngs/.ngc</span>
<span class="sv-chip">.l6s/.l6m</span>
<span class="sv-chip">.spc</span>
<span class="sv-chip">.dat</span>
<span class="sv-chip">.txt/.csv</span>
<span class="sv-chip">.xlsx</span>
</div>
<div class="sv-switch" role="tablist" aria-label="Vues des séries spectrales">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-series-heat" id="sv-tab-series-heat" data-sv-tab-target="sv-series-heat">Carte thermique 2D</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-series-3d" id="sv-tab-series-3d" tabindex="-1" data-sv-tab-target="sv-series-3d">Ruban spectral 3D</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-series-heat" aria-labelledby="sv-tab-series-heat" data-title="Mode carte thermique 2D de série" data-badge="SpectraViewer" data-desc="Série de photoluminescence InGaN en fonction de la température affichée en carte thermique continue 2D." markdown>

![Mode carte thermique 2D](assets/visualization/spectra_heatmap_mode.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-series-3d" aria-labelledby="sv-tab-series-3d" data-title="Vue ruban spectral 3D" data-badge="Vue 3D" data-desc="Visualisation interactive en ruban 3D d’une série de spectres de photoluminescence InGaN." hidden markdown>

![Vue ruban spectral 3D](assets/visualization/spectra_3d_view.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Formats de données pris en charge →](user_manual/supported_data.md)
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="hyperspectral-wafer-rgb-live-maps" class="sv-card__title">Cartes hyperspectrales, wafers &amp; RGB Live Maps</h3>
<span class="sv-card__badge">Temps réel</span>
</div>
<p class="sv-card__desc">Explorez les décalages spatiaux de pics sur des flocons 2D et des <i>wafers</i> de 200 mm avec masquage par seuil, contours interpolés, statistiques intégrées et fenêtres RGB déplaçables.</p>
<div class="sv-switch" role="tablist" aria-label="Modes de cartographie spatiale">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-map-rgb" id="sv-tab-map-rgb" data-sv-tab-target="sv-map-rgb">RGB Live Maps</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-wafer" id="sv-tab-map-wafer" tabindex="-1" data-sv-tab-target="sv-map-wafer">Wafer 200 mm</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-mask" id="sv-tab-map-mask" tabindex="-1" data-sv-tab-target="sv-map-mask">Carte 2D masquée</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-map-rgb" aria-labelledby="sv-tab-map-rgb" data-title="RGB Live Maps multicanaux" data-badge="Live Maps" data-desc="Cartes temps réel des canaux Rouge, Bleu et Vert et rapports d’intensité calculés depuis des fenêtres d’intégration déplaçables." markdown>

![RGB Live Maps multicanaux](assets/visualization/map_live_rgb_2d.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-wafer" aria-labelledby="sv-tab-map-wafer" data-title="Carte wafer 200 mm &amp; statistiques" data-badge="Wafer Map" data-desc="Cartographie spatiale de position de pic sur un wafer Si 200 mm avec contours interpolés, marqueurs et statistiques synthétiques." hidden markdown>

![Carte wafer 200 mm et statistiques](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-mask" aria-labelledby="sv-tab-map-mask" data-title="Carte 2D masquée par seuil" data-badge="2D Map" data-desc="Carte hyperspectrale 2D filtrée isolant les régions actives valides par masquage de seuil interactif." hidden markdown>

![Carte 2D masquée par seuil](assets/visualization/map_2d_masked_area.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[API Python Maps →](api/2dmap.md)
[Tester en direct ↑](#sv-workbench){ data-sv-wb-jump="maps" }
</div>
</article>

<article class="sv-card" data-sv-reveal style="--sv-reveal-delay: 170ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="multivariate-analysis-pca-nmf" class="sv-card__title">Analyse multivariée (PCA &amp; NMF)</h3>
<span class="sv-card__badge">MVA</span>
</div>
<p class="sv-card__desc"><strong>PCA</strong> (par SVD) et démixage <strong>NMF</strong> intégrés dans les espaces <strong>Spectra</strong> et <strong>Maps</strong>, avec graphique des valeurs propres (<i>scree</i>), <i>loadings</i>, cartes thermiques spatiales des scores et résidus.</p>
<div class="sv-chip-row">
<span class="sv-chip">SVD PCA</span>
<span class="sv-chip">NMF Unmixing</span>
<span class="sv-chip">Cartes des scores</span>
<span class="sv-chip">Résidus</span>
</div>
</div>
<div class="sv-card__stage sv-card__stage--dark" markdown>
<div class="sv-stage-panel sv-zoomable" data-title="Tableau de bord MVA (PCA)" data-badge="PCA &amp; NMF" data-desc="Analyse en composantes principales par SVD sur une carte hyperspectrale MoS2 : scree plot, loadings, carte spatiale PC1 et nuage de scores." markdown>

![Tableau de bord MVA](assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Manuel MVA →](user_manual/mva.md)
[Architecture MVA →](developer/mva.md)
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-graphs" markdown>
<div class="sv-split" data-sv-tabs markdown>

<div class="sv-split__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Espace Graphs</span>

## Graphiques prêts pour la publication { #publication-ready-graphs }

<p class="sv-subtitle">Un espace MDI dédié aux manuscrits scientifiques et rapports de laboratoire : changez de préréglage éditorial en direct, composez des figures multi-panneaux et exportez en vectoriel ou haute résolution.</p>

<ul class="sv-feature-list">
<li><strong>20 styles de tracés natifs</strong> — dispersion, boîte, violon, cascade, contour, <i>wafer</i>, carte 2D, matrice de corrélation, KDE, ECDF et plus</li>
<li><strong>10 préréglages éditoriaux</strong> — Nature, Minimal, Classic Serif et Grayscale Print-Ready avec aperçu en direct</li>
<li><strong>Axes de précision &amp; mise en page</strong> — axes jumeaux ou brisés, encarts de zoom, annotations et historique annuler/rétablir</li>
<li><strong>Export reproductible</strong> — PNG, TIFF, SVG, PDF et EPS jusqu’à 1200 DPI directement depuis la mémoire</li>
</ul>

<div class="sv-split__actions" markdown>
[Explorer les 40 figures natives](data_visualization.md){ .sv-btn .sv-btn--surface-primary }
[Guide Graphs →](user_manual/graphs.md){ .sv-btn .sv-btn--surface-secondary }
[Tester en direct ↑](#sv-workbench){ .sv-btn .sv-btn--surface-secondary data-sv-wb-jump="graphs" }
</div>
</div>

<div class="sv-spotlight-frame" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-spotlight-frame__bar">
<div class="sv-switch" role="tablist" aria-label="Exemples de graphiques de publication">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-g-presets" id="sv-tab-g-presets" data-sv-tab-target="sv-g-presets">Multi-panneaux</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-twin" id="sv-tab-g-twin" tabindex="-1" data-sv-tab-target="sv-g-twin">Axes jumeaux</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-inset" id="sv-tab-g-inset" tabindex="-1" data-sv-tab-target="sv-g-inset">Annotations &amp; zoom</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-corr" id="sv-tab-g-corr" tabindex="-1" data-sv-tab-target="sv-g-corr">Corrélation</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-waterfall" id="sv-tab-g-waterfall" tabindex="-1" data-sv-tab-target="sv-g-waterfall">Cascade</button>
</div>
</div>
<div class="sv-spotlight-frame__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-g-presets" aria-labelledby="sv-tab-g-presets" data-title="Compositeur multi-panneaux &amp; préréglages" data-badge="Multi-Panel" data-desc="Mise en page multi-panneaux comparant les préréglages Nature, Minimal, Classic Serif et Grayscale Print-Ready." markdown>

![Compositeur multi-panneaux et préréglages](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-twin" aria-labelledby="sv-tab-g-twin" data-title="Axes jumeaux &amp; échelle logarithmique" data-badge="Twin Axes" data-desc="Graphique scientifique à double axe Y combinant échelles linéaire et logarithmique." hidden markdown>

![Axes jumeaux et échelle logarithmique](assets/visualization/graph_custom_twin_log.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-inset" aria-labelledby="sv-tab-g-inset" data-title="Annotations &amp; encart de zoom" data-badge="Inset" data-desc="Annotations détaillées accompagnées d’un encart de zoom agrandi." hidden markdown>

![Annotations et encart de zoom](assets/visualization/graph_custom_annotations_inset.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-corr" aria-labelledby="sv-tab-g-corr" data-title="Matrice de corrélation" data-badge="corr_matrix" data-desc="Matrice de corrélation multivariée annotée calculée à partir des paramètres ajustés." hidden markdown>

![Matrice de corrélation](assets/visualization/graph_corr_matrix.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-waterfall" aria-labelledby="sv-tab-g-waterfall" data-title="Graphique en cascade" data-badge="waterfall" data-desc="Visualisation en cascade décalée comparant plusieurs profils spectraux." hidden markdown>

![Graphique en cascade](assets/visualization/graph_waterfall.png){ loading=lazy decoding=async }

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
<span>Serveur MCP · 127.0.0.1:8765/mcp</span>
</span>
<button type="button" class="sv-trace__pause" aria-label="Mettre l’animation en pause" aria-pressed="false" data-label-pause="Mettre l’animation en pause" data-label-play="Lire l’animation">
<svg class="sv-icon-pause" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-icon-play" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
</div>
<div class="sv-trace__body" markdown>
<div class="sv-trace__prompt">
<span class="sv-trace__prompt-label">Requête</span>
« Ajuste les pics MoS₂ E¹₂g et A₁g sur le wafer 200 mm et trace un graphique en boîte par zone. »
</div>
<div class="sv-trace__steps">
<div class="sv-trace__step is-active">
<span class="sv-trace__tag sv-trace__tag--inspect">Inspect</span>
<div class="sv-trace__cmd"><code>detect_peaks(range=[360, 430])</code><span>Balayage p95 · 2 modes détectés</span></div>
<span class="sv-trace__ms">42 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--fit">Fit</span>
<div class="sv-trace__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 spectres convergés · VBF Engine</span></div>
<span class="sv-trace__ms">312 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--map">Map</span>
<div class="sv-trace__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>Statistiques wafer 200 mm calculées</span></div>
<span class="sv-trace__ms">88 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--plot">Plot</span>
<div class="sv-trace__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Publié en mémoire dans Graphs MDI</span></div>
<span class="sv-trace__ms">64 ms</span>
</div>
</div>
<div class="sv-trace__result" markdown>
<div class="sv-trace__thumb sv-zoomable" data-title="Carte wafer 200 mm &amp; statistiques" data-badge="Résultat MCP" data-desc="Générée directement par le moteur natif SPECTROview via les outils MCP." markdown>

![Résultat carte wafer 200 mm](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-trace__result-text">
<strong>✓ ok: true · R² moy. = 0,996</strong>
<span>Aucun aller-retour CSV. Exécuté nativement dans SPECTROview et transmis directement à Graphs.</span>
</div>
</div>
</div>
</div>

<div class="sv-split__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">Spectroscopie assistée par IA</span>

## Spectroscopie assistée par IA { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Pilotez Spectra, Maps et Graphs en langage naturel grâce au Chat IA intégré (optionnel) ou connectez des harnais IA externes via le serveur local Model Context Protocol (MCP).</p>

<ul class="sv-feature-list">
<li><strong>Chat IA intégré</strong> — modèles locaux privés <strong>Ollama</strong> ou LLM cloud (OpenAI, Anthropic, Gemini, DeepSeek, Mistral, Custom)</li>
<li><strong>Catalogue MCP unifié</strong> — <strong>74 outils typés</strong>, 11 ressources en lecture seule et 3 invites de workflow en boucle locale HTTP</li>
<li><strong>Compétences IA personnalisées</strong> — protocoles d’ajustement de laboratoire et interrogation à la demande de bases CSV/JSON locales</li>
<li><strong>Harnais externes</strong> — connectez Claude Code, Claude Desktop, Cursor, VS Code ou Antigravity en une commande</li>
</ul>

<div class="sv-split__actions" markdown>
[Chat IA](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[Outils MCP](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[Compétences IA](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-quickstart" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Démarrez en quelques secondes</span>

## Démarrage rapide { #quick-start }

<p class="sv-subtitle">Exécutez SPECTROview en application de bureau autonome sans installation Python, ou installez la bibliothèque scriptable depuis PyPI.</p>
</div>

<div class="sv-quickstart" markdown>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-qs-card__title">Application de bureau (recommandé)</h3>
<p class="sv-qs-card__desc">Installateurs natifs précompilés depuis GitHub Releases — aucun environnement Python requis.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (mises à jour auto.) ou <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 ou ultérieur)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) ou <code>.AppImage</code></span></li>
</ul>

<div class="sv-qs-card__footer" markdown>
[Télécharger sur Releases](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Guide d’installation →](user_manual/installation.md)
</div>
</div>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 70ms;" markdown>
<h3 id="python-package-api" class="sv-qs-card__title">Paquet Python &amp; API</h3>
<p class="sv-qs-card__desc">Nécessite <strong>Python &ge; 3.12</strong>. Installez depuis PyPI pour lancer l’application ou automatiser vos traitements.</p>

<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Copié">Copier</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-qs-card__footer" markdown>
[Référence API →](api/index.md)
[Guide développeur →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Explorer la documentation</span>

## Documentation { #documentation }

<p class="sv-subtitle">Accédez directement aux guides pas à pas, aux galeries natives, à l’architecture interne et à l’API Python publique.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Installation</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Installateurs de bureau Windows, macOS et Linux, ainsi que PyPI.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>Manuel utilisateur</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Guides complets, du chargement des données aux graphiques publiables.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Visualisation de données</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 figures natives couvrant 20 styles, 10 préréglages et 15 jeux de données.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Analyse multivariée</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">PCA (SVD) et démixage NMF avec cartes spatiales des scores.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>Fonctionnalités IA</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Chat IA, 74 outils MCP locaux et Compétences IA réutilisables.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Guide développeur</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Architecture MVVM, SpectraStore et moteur d’optimisation VBF.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>Référence API</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Modules pour spectres, cartes 2D, graphiques et calculateurs.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>Historique des versions</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Dernières versions, nouveautés, gains de performance et correctifs.</span>
</a>

</div>
</section>

<section class="sv-section sv-section--last" id="sec-citation" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Science ouverte</span>

## Citation &amp; remerciements { #citation }
</div>

<div class="sv-closing" data-sv-reveal markdown>
<div class="sv-closing__col" markdown>
<h3 id="cite-spectroview" class="sv-closing__title">Citer SPECTROview</h3>
<blockquote class="sv-cite-quote">
Le, Van Hoan. « SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization. » <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a>
</blockquote>
<details class="sv-bibtex" markdown>
<summary>BibTeX</summary>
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
</details>
</div>

<div class="sv-closing__col" markdown>
<h3 id="acknowledgements" class="sv-closing__title">Remerciements</h3>
<p class="sv-closing__text">Ce travail a été réalisé au CEA — Plateforme de Nanocaractérisation (PFNC) et soutenu par le programme « Recherche Technologique de Base » de l’Agence Nationale de la Recherche (ANR).</p>
<div class="sv-closing__links" markdown>
[GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
[PyPI](https://pypi.org/project/spectroview/){ .sv-pill-link }
[Versions](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-pill-link }
[GPL-3.0](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE){ .sv-pill-link }
</div>
</div>
</div>

</section>

</div>
