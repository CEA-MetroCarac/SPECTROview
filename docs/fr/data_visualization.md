---
hide:
  - navigation
  - toc
---

# Visualisation de données { #data-visualization }

<div class="viz-hero" markdown>

Explorez la vitrine visuelle complète de **SPECTROview** — alimentée par une collection dédiée de jeux de données scientifiques synthétiques reproductibles et **40 figures natives** exportées directement depuis les moteurs de rendu **Spectra Viewer**, **Map Viewer** et **Graph Workspace** de l'application.

<div class="viz-stats">
  <span class="viz-stat">3 espaces de travail</span>
  <span class="viz-stat">40 figures natives</span>
  <span class="viz-stat">20 styles de graphiques</span>
  <span class="viz-stat">10 préréglages de style</span>
  <span class="viz-stat">15 jeux de données dédiés</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-viewer">Spectra Viewer (8)</a>
  <a class="viz-jump-pill" href="#map-viewer">Map Viewer (8)</a>
  <a class="viz-jump-pill" href="#graph-workspace">Espace Graphs (20 styles)</a>
  <a class="viz-jump-pill" href="#advanced-customization-style-presets">Personnalisation &amp; préréglages</a>
  <a class="viz-jump-pill" href="#dedicated-datasets-coverage-matrix">Jeux de données &amp; matrice</a>
</div>

</div>

---

## Spectra Viewer { #spectra-viewer }

Le **Spectra Viewer** (`VSpectraViewer`) prend en charge l'inspection 1D interactive, la superposition multi-spectres, la normalisation visuelle non destructive, l'échelle logarithmique, l'affichage des lignes de base et déconvolutions VBF, les barres de couleur liées aux jetons de noms de fichiers, les cartes thermiques 2D, les rubans spectraux 3D et les courbes de variation RGB en temps réel (`VLiveMaps`). Chaque figure ci-dessous est générée nativement par **SPECTROview** à partir des jeux de données dédiés situés dans `docs/assets/datasets/spectra/`.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Spectre Raman MoS2/Si contraint avec bornes RGB](../assets/visualization/spectra_single_raman_brackets.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Spectre simple &amp; bornes RGB</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Spectre Raman d'une hétérostructure MoS<sub>2</sub>/Si contrainte (modes E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA(M) et Si) avec fenêtres d'intégration rouge, bleue et verte déplaçables pilotant Live Maps.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt)</div>
<div class="viz-card__meta-item">**Config :** Light Mode · R [374–394], B [396–416], G [510–532] cm<sup>−1</sup></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Spectre Raman graphène CVD avec ligne de base arPLS, ajustement VBF et résidu](../assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Ligne de base, ajustement VBF &amp; résidu</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Spectre Raman de graphène CVD défectueux avec forte fluorescence large bande, ligne de base arPLS, quatre pics superposés déconvolués (D, G, D', 2D), résidu et seuil de bruit détecté (R<sup>2</sup> = 0.9971).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>raw</code>, <code>bestfit</code>, <code>bestfit_colorful</code>, <code>show_peak_label</code>, <code>residual</code>, <code>noise_level</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Déclin TRPL bi-exponentiel pérovskite en échelle log et style points](../assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Échelle log &amp; style points (TRPL)</div>
<span class="viz-badge">DecayBiExp</span>
</div>
<p class="viz-card__desc">Photoluminescence résolue en temps d'une pérovskite s'étendant sur quatre décades, affichée en style points sur axe Y logarithmique avec ajustement natif VBF <code>DecayBiExp</code> (R<sup>2</sup> = 0.9999).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>xaxis='Time (ns)'</code> · <code>yscale='Log'</code> · <code>plotstyle='dot'</code> · <code>grid=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Série PL InGaN/GaN en température avec décalage Y et barre de couleur](../assets/visualization/spectra_overlay_waterfall_shift.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Superposition multi-spectres &amp; décalage Y</div>
<span class="viz-badge">Token Colorbar</span>
</div>
<p class="viz-card__desc">Neuf spectres PL de puits quantique InGaN/GaN (80–320 K) empilés par le curseur de décalage vertical, illustrant le décalage de Varshni, l'élargissement thermique et la barre de couleur extraite des noms de fichiers.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>DEFAULT_COLORS</code> · <code>slider_y_shift=22</code> · <code>legend_colorbar=True</code> (jeton <code>080K</code>)</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Comparaison côte à côte PL InGaN brute vs normalisée](../assets/visualization/spectra_normalization_comparison.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Comparaison brute vs. normalisée</div>
<span class="viz-badge">Normalization</span>
</div>
<p class="viz-card__desc">Comparaison visuelle non destructive entre la série PL brute (à gauche) et les courbes normalisées au maximum (à droite), révélant le décalage et l'extinction de l'épaulement d'exciton localisé sans modifier les données.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>DEFAULT_COLORS</code> · <code>btn_norm=False</code> vs. <code>btn_norm=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Mode carte thermique 2D SpectraViewer pour série PL InGaN](../assets/visualization/spectra_heatmap_mode.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Mode carte thermique 2D</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Image d'intensité 2D continue générée directement depuis la série de 9 spectres PL dans SpectraViewer, avec interpolation de l'axe Y extrait automatiquement des températures présentes dans les noms de fichiers.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>heatmap=True</code> · <code>heatmap_interp=300</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Ruban spectral 3D SpectraViewer de la série PL InGaN](../assets/visualization/spectra_3d_view.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Vue spectrale 3D interactive</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Vue 3D vectorisée affichant la longueur d'onde (X), la température extraite (Y) et l'intensité PL (Z) avec rotation orbitale fluide assurée par <code>FastLine3DCollection</code>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>view_3d=True</code> · <code>elev=24°</code> · <code>azim=−58°</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Courbes de variation 1D RGB Live Maps pour la série PL InGaN](../assets/visualization/spectra_live_rgb_variation.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Variations de série RGB en direct</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Trois panneaux 1D synchronisés suivant l'intensité intégrée de l'exciton libre (Rouge), de l'épaulement localisé (Bleu) et leur rapport R/B en direct (Vert) le long de la série thermique.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Config :** R [435–452], B [456–478] nm · G = rapport R/B</div>
</div>
</div>
</div>

</div>

---

## Map Viewer { #map-viewer }

Le **Map Viewer** (`VMapViewer`) et **Live Maps** (`VLiveMaps`) visualisent les grilles hyperspectrales 2D régulières, les wafers circulaires à points dispersés, les profils linéaires 1D colinéaires, le lissage bilinéaire, le masquage par seuil, les paramètres ajustés par VBF, les encarts statistiques et les coupes interactives à 2 points.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte d'intensité intégrée 2D du flocon MoS2](../assets/visualization/map_2d_intensity.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Carte d'intensité spatiale 2D</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Intensité maximale Raman dans la fenêtre des phonons optiques de MoS<sub>2</sub> sur le balayage expérimental réel 40 × 38 (15,6 × 14,8 µm, pas de 0,4 µm), avec filtrage des valeurs aberrantes supprimant un pic cosmique.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>2Dmap</code> · <code>Intensity</code> · X [375–415] cm<sup>−1</sup> · <code>jet</code> · filtre aberrants</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte de position du pic A1g ajusté de MoS2](../assets/visualization/map_2d_peak_position.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Carte de position du pic ajusté</div>
<span class="viz-badge">VBF Map</span>
</div>
<p class="viz-card__desc">Carte spatiale du centre du pic A<sub>1g</sub> ajusté par VBF sur le flocon CVD MoS<sub>2</sub> expérimental (~403,6–404,5 cm<sup>−1</sup>), révélant un léger raidissement le long du bord gauche, substrat masqué.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>x0_A1g</code> · masque <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte FWHM A1g lissée du flocon MoS2 expérimental](../assets/visualization/map_2d_fwhm_smoothed.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Carte FWHM lissée</div>
<span class="viz-badge">Smoothing</span>
</div>
<p class="viz-card__desc">Carte de largeur à mi-hauteur A<sub>1g</sub> interpolée bilinéairement (~3,8–5,2 cm<sup>−1</sup>) mettant en évidence les variations locales de cristallinité sur le flocon monocouche expérimental, substrat masqué.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>fwhm_A1g</code> · <code>Smoothing=True</code> · masque <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte d'amplitude A1g masquée de MoS2](../assets/visualization/map_2d_masked_area.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Carte d'amplitude masquée par seuil</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Le masquage numérique (<code>ampli_A1g &gt; 80</code>) rend les pixels du substrat transparents (NaN) afin de concentrer le contraste exclusivement sur le flocon MoS<sub>2</sub> expérimental (80–480 coups).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config :** <code>ampli_A1g</code> · masque <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Sélection interactive 2 points et profil de coupe superposé](../assets/visualization/map_2d_selection_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Sélection de pixels &amp; profil superposé</div>
<span class="viz-badge">Cross-Section</span>
</div>
<p class="viz-card__desc">La sélection de deux pixels sur une carte 2D affiche des encadrés rouges, un segment pointillé et un profil d'amplitude tracé directement au-dessus de la coupe traversant le flocon MoS<sub>2</sub> expérimental.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config :** points <code>(1760.2, 68.9)</code> &amp; <code>(1772.2, 68.9)</code> · masque <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte wafer Si 200 mm (49 pts) avec position de pic VBF et statistiques](../assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Carte wafer 200 mm &amp; encart statistiques</div>
<span class="viz-badge">Wafer_200mm</span>
</div>
<p class="viz-card__desc">Carte de wafer semi-conducteur polaire de 49 sites (motif 1 + 8 + 16 + 24 aligné sur <code>wafers_NEW.maps</code>) interpolée dans un contour circulaire de 200 mm avec marqueurs de mesure, palette par défaut <code>jet</code>, gradient radial de contrainte, point chaud thermique et statistiques.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>Wafer_200mm</code> · <code>x0_Si</code> · <code>show_stats=True</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Live Maps RGB 2D multi-canaux du flocon MoS2 et substrat Si](../assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Live Maps RGB multi-canaux</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Trois cartes spatiales synchronisées mises à jour simultanément lorsque les bornes spectrales sont déplacées sur E<sub>2g</sub><sup>1</sup> (Rouge), A<sub>1g</sub> (Bleu) et leur rapport d'intensité E<sub>2g</sub><sup>1</sup> / A<sub>1g</sub> (Vert) sur la carte MoS<sub>2</sub> réelle.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Config :** R [378–392], B [398–412] cm<sup>−1</sup> · G = rapport R/B</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Profil linéaire 1D colinéaire d'hétérojonction dans Live Maps](../assets/visualization/maps_1d_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Profil linéaire 1D</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">La détection automatique de colinéarité bascule Live Maps en profils 1D traversant une hétérojonction Si / Si<sub>0,7</sub>Ge<sub>0,3</sub> / Si contraint, affichant Si–Si, Si–Ge et le rapport R/B en direct.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv)</div>
<div class="viz-card__meta-item">**Config :** R [510–530], B [395–418] cm<sup>−1</sup> · G = rapport R/B</div>
</div>
</div>
</div>

</div>

---

## Espace Graphs { #graph-workspace }

L'espace **Graphs** (`VGraph`) propose **20 styles de graphiques enregistrés** dans `spectroview/model/graphs/plot_registry.py`, partagés à l'identique entre l'interface graphique, l'API Python (`spectroview.api.graphs`) et les outils MCP.

### Graphiques standard & XY { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Graphique Point : aire du pic Si par zone et recette](../assets/visualization/graph_point.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Synthèse statistique par points affichant les moyennes de groupe avec intervalles de confiance à 95 %, décalage par catégorie Z et lignes de liaison entre zones radiales du wafer.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>error_bar_type='ci95'</code> · <code>join=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Nuage de points : position Raman Si vs FWHM](../assets/visualization/graph_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Scatter</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Observations individuelles (X, Y) colorées par catégorie Z (zone radiale), révélant la corrélation inverse entre la position du pic Raman et l'élargissement spectral.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>scatter_size=42</code> · <code>alpha=0.82</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Graphique en lignes : position du pic Si par emplacement wafer](../assets/visualization/graph_line.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Courbes de tendance moyenne sur six emplacements de wafer groupées par recette (As-Grown vs Rapid Anneal) avec barres d'intervalle de confiance à 95 % automatiques.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>error_bar_type='ci95'</code> · <code>DEFAULT_COLORS</code> · <code>line_width=2.0</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Graphique ligne + points : FWHM Si par emplacement et zone](../assets/visualization/graph_line_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line + Scatter</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Combinaison de lignes reliées et de marqueurs discrets soulignant l'évolution de la largeur spectrale d'un emplacement wafer à l'autre selon les zones Center, Mid et Edge.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>DEFAULT_COLORS</code> · <code>line_width=1.8</code> · <code>scatter_size=55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Diagramme en barres : amplitude moyenne Si par quadrant et zone](../assets/visualization/graph_bar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Bar</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Diagramme en barres groupées présentant l'amplitude Raman moyenne du Si par quadrant et zone radiale avec barres d'erreur d'écart-type (±1σ).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>show_bar_plot_error_bar=True</code> · <code>sd</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Graphique en escalier : profil de diffraction XRD (0002)](../assets/visualization/graph_step.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Step</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Courbes en escalier constantes par morceaux comparant les réflexions de Bragg XRD (0002) GaN/AlN/Saphir avant et après recuit avec remplissage translucide.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>step_where='mid'</code> · <code>step_fill=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Barres d'erreur : étalonnage contrainte Raman avec incertitudes X et Y](../assets/visualization/graph_errorbar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Error Bar</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Séries d'étalonnage affichant simultanément les colonnes d'incertitude numériques explicites <code>xerr</code> et <code>yerr</code> pour Si (100), Si (111) et SiGe 20 %.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>xerr_col</code> &amp; <code>yerr_col</code> · <code>connect=True</code></div>
</div>
</div>
</div>

</div>

### Graphiques statistiques & distributions { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Boîtes à moustaches : distribution FWHM Si par quadrant et zone](../assets/visualization/graph_box.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Box</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Résumé en cinq nombres avec encoche médiane comparant la dispersion de la FWHM Si par quadrant et zone radiale, avec affichage des valeurs aberrantes.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>box_notch=False</code> · <code>box_show_fliers=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Diagramme violon : distribution de contrainte biaxiale par zone et recette](../assets/visualization/graph_violin.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Violin</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Densités lissées par noyau révélant les distributions bimodales et asymétriques de contrainte biaxiale par zone du wafer et recette thermique avec quartiles intégrés.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>violin_show_box=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Histogramme avec KDE : position du pic Si par recette](../assets/visualization/graph_histogram.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Histogram</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Distribution de fréquence univariée séparée par recette avec classes translucides et courbes KDE superposées ; gère aussi les modes marche, densité, empilé et CDF.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>hist_bins=24</code> · <code>hist_kde=True</code> · <code>alpha=0.55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Densité KDE : estimation de densité de la contrainte wafer par zone](../assets/visualization/graph_kde.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Density (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Estimation lissée et remplie de la densité par noyau distinguant les régimes de contrainte en tension et compression entre Center, Mid et Edge avec largeur de bande réglable.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>kde_fill=True</code> · <code>kde_bw_adjust=0.9</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Courbe ECDF : fonction de répartition empirique de la position Si](../assets/visualization/graph_ecdf.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Fonction de répartition cumulée empirique exacte et sans regroupement en classes comparant les wafers As-Grown et Rapid Anneal pour lire instantanément quantiles et dérives.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>line_width=2.1</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Graphique Strip : observations individuelles d'amplitude Si](../assets/visualization/graph_strip.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Nuage catégoriel avec gigue horizontale déterministe et séparation par teinte Z exposant chaque mesure brute d'amplitude derrière les indicateurs statistiques.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>strip_jitter=0.22</code> · <code>DEFAULT_COLORS</code> · <code>alpha=0.78</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Histogramme 2D (Hexbin) : densité position Si vs FWHM](../assets/visualization/graph_hist2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Histogram</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Regroupement bivarié hexagonal (mode rectangulaire également disponible) conçu pour synthétiser les nuages denses (X, Y) sans superposition excessive.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>hist2d_mode='hexbin'</code> · <code>bins=16</code> · <code>jet</code></div>
</div>
</div>
</div>

</div>

### Graphiques spectroscopiques & multivariés { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Courbe de tendance : étalonnage linéaire de contrainte avec IC 95 % et équations](../assets/visualization/graph_trendline.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Trendline</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Régression polynomiale (ordres 1 à 10) avec bandes de confiance à 95 % par matériau, contraintes d'ancrage optionnelles et encadré affichant les équations et valeurs de R<sup>2</sup>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>order=1</code> · <code>show_ci=True</code> · <code>show_eq_box=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Cascade Waterfall : série Raman MoS2 selon le nombre de couches](../assets/visualization/graph_waterfall.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Waterfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Courbes spectrales multi-Y décalées verticalement de la monocouche au massif MoS<sub>2</sub> avec remplissage translucide, illustrant l'adoucissement opposé de E<sub>2g</sub><sup>1</sup> et le raidissement de A<sub>1g</sub>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>waterfall_fill=True</code> · <code>DEFAULT_COLORS</code> · décalage auto</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Matrice de corrélation : corrélation de Pearson des paramètres Si](../assets/visualization/graph_corr_matrix.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Correlation Matrix</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Carte thermique annotée des corrélations de Pearson (Spearman et Kendall également supportés) quantifiant les couplages entre position, FWHM, amplitude, aire, contrainte et température.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>corr_method='pearson'</code> · <code>corr_annotate=True</code> · <code>x_rot=30</code></div>
</div>
</div>
</div>

</div>

### Graphiques spatiaux & cartographie { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte wafer : contrainte biaxiale sur wafer 200 mm](../assets/visualization/graph_wafer.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Carte thermique circulaire d'un wafer 200 mm interpolée sur 49 sites polaires (alignés sur <code>wafers_NEW.maps</code>) avec marqueurs de sites, palette par défaut <code>jet</code> et statistiques résumées (Mean, 3σ, Min, Max).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>Slot_1</code> · <code>wafer_size=200</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte 2D : séparation de modes MoS2 depuis la grille ajustée VBF](../assets/visualization/graph_2dmap.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Map</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Carte thermique 2D régulière pivotée sur les coordonnées (X, Y) affichant l'écart modal réel ajusté par VBF (Δω = A<sub>1g</sub> − E<sub>2g</sub><sup>1</sup> ≈ 19,0–19,7 cm<sup>−1</sup>) exporté depuis <code>2_MoS2_map.txt</code> avec lissage bilinéaire.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>heatmap_smoothing=True</code> · <code>zmin=18.9</code> · <code>zmax=19.8</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte de contour : iso-lignes de contrainte biaxiale sur wafer 200 mm](../assets/visualization/graph_contour.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Carte de contour remplie générée directement depuis des mesures wafer irrégulières (X, Y, Z) avec 12 niveaux étiquetés soulignant le gradient radial et le point chaud thermique.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>contour_levels=12</code> · <code>filled=True</code> · <code>labels=True</code></div>
</div>
</div>
</div>

</div>

---

## Personnalisation avancée & préréglages de style { #advanced-customization-style-presets }

Chaque graphique `MGraph` prend en charge les axes secondaires/tertiaires (`y2`, `y3`, `x2`), les échelles linéaire/log/symlog, les titres et sous-titres, le contrôle fin des bordures/graduations/grilles, les annotations interactives (`vline`, `hline`, `vspan`, `hspan`, `box`, `arrow`, `text`, `callout`), les encarts de zoom, les axes interrompus X/Y, les préréglages en un clic et la composition multi-panneaux (`compose_multipanel_figure_from_widgets`).

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Double axe Y : intensité PL en échelle log et largeur de bande interdite de Varshni](../assets/visualization/graph_custom_twin_log.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Axes doubles, échelle log &amp; sous-titre</div>
<span class="viz-badge">y2 + ylogscale</span>
</div>
<p class="viz-card__desc">Affichage simultané de l'extinction thermique PL sur trois décades (axe Y gauche logarithmique) et de la réduction du gap selon Varshni (axe droit <code>y2</code>), avec sous-titre, grille pointillée et graduations internes.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>ylogscale=True</code> · <code>y2='Bandgap_eV'</code> · <code>tick_direction='in'</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 1L vs massif avec annotations span, ligne, flèche et encart de zoom](../assets/visualization/graph_custom_annotations_inset.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Annotations &amp; encart de zoom</div>
<span class="viz-badge">Inset + Callout</span>
</div>
<p class="viz-card__desc">Associe une zone ombrée verticale (<code>vspan</code>), une ligne de référence pointillée (<code>vline</code>), une flèche annotée (<code>callout</code>) et un encart grossi lié zoomant sur le doublet E<sub>2g</sub><sup>1</sup>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>inset_enabled=True</code> · <code>inset_xmin=377</code> · <code>inset_xmax=391</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Spectre Raman large Si et graphène avec axe X interrompu](../assets/visualization/graph_custom_broken_axis.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Axe X interrompu</div>
<span class="viz-badge">axis_breaks</span>
</div>
<p class="viz-card__desc">Coupe une acquisition Raman étendue sur la fenêtre silencieuse plate (600–1250 cm<sup>−1</sup>) avec repères de cassure diagonaux pour valoriser simultanément le pic Si (~520 cm<sup>−1</sup>) et les bandes D/G du graphène.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>axis_breaks={'x': {'start': 600, 'end': 1250}}</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Figure multi-panneaux 2x2 comparant quatre préréglages de style](../assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Compositeur multi-panneaux &amp; préréglages</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Quatre graphiques d'étalonnage identiques habillés par des préréglages intégrés (<code>publication</code>, <code>minimal</code>, <code>classic_scientific</code>, <code>grayscale</code>) et assemblés nativement avec étiquettes d'axes partagées.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Jeu de données :** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Config :** <code>compose_multipanel_figure_from_widgets(rows=2, cols=2)</code></div>
</div>
</div>
</div>

</div>

### Référence des préréglages de style intégrés { #built-in-style-presets-themes }

Les **10 préréglages de style intégrés** sont définis dans `spectroview/model/graphs/style_presets.py` et séparent proprement l'apparence visuelle des liaisons de données et annotations :

| Préréglage | Thème | Palette | Description |
|---|---|---|---|
| `spectroview_light` | Clair | `default` | Style d'analyse clair SPECTROview par défaut. |
| `spectroview_dark` | Sombre | `tol_bright` | Thème sombre SPECTROview avec grille pointillée discrète et palette Tol Bright. |
| `publication` | Clair | `publication_nature` | Style revue scientifique avec graduations internes, secondaires et palette inspirée de Nature. |
| `minimal` | Clair | `tol_muted` | Style épuré sans bordures haut/droite, grille légère, légende sans cadre et palette Tol Muted. |
| `classic_scientific` | Clair | `Dark2` | Style académique classique avec police serif, cadre fermé et palette Dark2. |
| `presentation` | Clair | `tol_bright` | Style haute lisibilité pour diapositives avec grandes polices et traits épais. |
| `high_contrast` | Clair | `high_contrast` | Style accessible à fort contraste avec axes renforcés et couleurs vives. |
| `grayscale` | Clair | `grayscale` | Style monochrome prêt pour l'impression en niveaux de gris distincts. |
| `colorblind_safe` | Clair | `okabe_ito` | Palette Okabe-Ito adaptée aux daltoniens avec grille légère épurée. |
| `dark_presentation` | Sombre | `okabe_ito` | Style présentation sur fond sombre à haute lisibilité avec palette Okabe-Ito. |

---

## Jeux de données dédiés & matrice de couverture { #dedicated-datasets-coverage-matrix }

Tous les jeux de données ci-dessous se trouvent dans `docs/assets/datasets/` (entièrement séparés de `examples/`), pèsent moins de 1 Mo au total et sont reproductibles de manière déterministe via :

```bash
QT_QPA_PLATFORM=offscreen python3 scripts/generate_doc_visualization_assets.py
```

Les positions de pics, largeurs de raies, lignes de base, relations physiques et niveaux de bruit exacts sont documentés dans [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json).

### Collection de jeux de données { #dataset-collection }

| Jeu de données | Espace | Scénario scientifique | Format &amp; taille |
|---|---|---|---|
| [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt) | Spectra | Spectre Raman MoS<sub>2</sub>/Si contraint (E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA, Si) | TSV 2 col · 500 pts |
| [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt) | Spectra | Graphène CVD défectueux + forte fluorescence | TSV 2 col · 750 pts |
| [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt) | Spectra | Série PL InGaN/GaN 9 spectres (80–320 K, jetons de fichiers) | 9 × TSV 2 col · 320 pts |
| [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt) | Spectra | Déclin TRPL bi-exponentiel pérovskite (4 décades) | TSV 2 col · 320 pts |
| [gaas_si_fano_asymmetric.txt](../assets/datasets/spectra/gaas_si_fano_asymmetric.txt) | Spectra | Résonance Raman de Fano asymétrique dans Si dopé p | TSV 2 col · 350 pts |
| [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt) | Maps | Carte Raman expérimentale réelle MoS<sub>2</sub> CVD 40 × 38 (`examples/`) | Carte tab · 1 520 × 575 |
| [mos2_flake_hyperspectral_map.csv](../assets/datasets/maps/mos2_flake_hyperspectral_map.csv) | Maps | Flocon MoS<sub>2</sub> synthétique 24 × 24 (monocouche, bicouche et joint) | Carte `;` · 576 × 130 |
| [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv) | Maps | Wafer Si 200 mm (motif polaire 49 sites, `wafers_NEW.maps`) | Carte `;` · 49 × 75 |
| [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv) | Maps | Ligne 1D colinéaire Si / Si<sub>0,7</sub>Ge<sub>0,3</sub> / Si contraint | Carte `;` · 45 × 110 |
| [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv) | Graphs | Métrologie wafer multi-lots (6 slots × 49 sites, 3 zones, 4 quadrants, 2 recettes) | Table CSV · 294 × 14 |
| [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv) | Graphs | Étalonnage contrainte Raman avec colonnes d'erreurs X et Y | Table CSV · 36 × 5 |
| [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv) | Graphs | Profil XRD (0002) GaN/AlN/Saphir brut vs recuit | Table CSV · 180 × 3 |
| [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv) | Graphs | Série Raman MoS<sub>2</sub> selon l'épaisseur (1L à massif) | Table CSV · 260 × 6 |
| [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv) | Graphs | Grille Δω MoS<sub>2</sub> réelle ajustée par VBF depuis `2_MoS2_map.txt` | Table CSV · 1 520 × 8 |
| [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv) | Graphs | Intensité PL (3 décades) et gap de Varshni vs température | Table CSV · 16 × 5 |
| [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv) | Graphs | Plage Raman large avec zone silencieuse (600–1250 cm<sup>−1</sup>) | Table CSV · 420 × 3 |
| [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json) | Métadonnées | Graine, paramètres analytiques, modèles physiques et bruit | JSON · 8.3 KB |

### Matrice de couverture des fonctionnalités { #feature-coverage-matrix }

| Espace de travail | Fonctionnalité de visualisation | Jeu de données | Figure présentée |
|---|---|---|---|
| Spectra Viewer | Spectre simple &amp; bornes RGB | `silicon_mos2_single_raman.txt` | `spectra_single_raman_brackets.png` |
| Spectra Viewer | Brut, ligne de base arPLS, pics VBF, étiquettes, résidu &amp; bruit | `graphene_defect_raman_with_bg.txt` | `spectra_raw_baseline_fit_residual.png` |
| Spectra Viewer | Échelle Y log, style points &amp; ajustement `DecayBiExp` | `perovskite_trpl_decay.txt` | `spectra_trpl_log_dot_fit.png` |
| Spectra Viewer | Superposition multi-spectres, décalage Y &amp; barre de couleur | `gan_pl_temperature_series/` | `spectra_overlay_waterfall_shift.png` |
| Spectra Viewer | Normalisation au pic non destructive | `gan_pl_temperature_series/` | `spectra_normalization_comparison.png` |
| Spectra Viewer | Mode carte thermique d'intensité 2D | `gan_pl_temperature_series/` | `spectra_heatmap_mode.png` |
| Spectra Viewer | Vue ruban spectral 3D interactive | `gan_pl_temperature_series/` | `spectra_3d_view.png` |
| Spectra Viewer | Variations RGB Live Maps &amp; rapport R/B | `gan_pl_temperature_series/` | `spectra_live_rgb_variation.png` |
| Map Viewer | Carte d'intensité maximale spatiale 2D (avec filtre aberrants) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_intensity.png` |
| Map Viewer | Carte de position du pic ajusté VBF | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_peak_position.png` |
| Map Viewer | Carte FWHM avec lissage bilinéaire | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_fwhm_smoothed.png` |
| Map Viewer | Masquage par seuil (retrait du substrat) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_masked_area.png` |
| Map Viewer | Sélection interactive 2 points &amp; profil superposé | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_selection_profile.png` |
| Map Viewer | Carte wafer circulaire 200 mm (49 pts) + statistiques | `si_wafer_200mm_strain_map.csv` | `map_wafer_200mm_stats.png` |
| Map Viewer | Live Maps RGB 2D multi-canaux | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_live_rgb_2d.png` |
| Map Viewer | Profil linéaire 1D colinéaire automatique | `heterojunction_linescan_profile.csv` | `maps_1d_profile.png` |
| Graph Workspace | Les 20 styles enregistrés dans `PLOT_STYLES` | `graphs/*.csv` | `graph_<style>.png` (20 figures) |
| Graph Workspace | Double axe (`y2`), échelle log, sous-titre &amp; graduations | `pl_temperature_dual_axis.csv` | `graph_custom_twin_log.png` |
| Graph Workspace | Annotations (`vspan`, `vline`, `callout`) &amp; encart zoom | `mos2_raman_waterfall_series.csv` | `graph_custom_annotations_inset.png` |
| Graph Workspace | Axe X interrompu sautant les zones silencieuses | `graphene_si_wide_raman.csv` | `graph_custom_broken_axis.png` |
| Graph Workspace | Compositeur multi-panneaux &amp; préréglages de style | `calibration_raman_stress_errors.csv` | `graph_style_presets_multipanel.png` |

!!! note "Note d'audit sur les graphiques en aire"
    SPECTROview n'enregistre pas de type autonome `area` dans `PLOT_STYLES` ; les remplissages d'aire sont directement intégrés dans `step` (`step_fill=True`), `kde` (`kde_fill=True`), `waterfall` (`waterfall_fill=True`) et `trendline` (`trendline_show_ci=True`).

Pour des guides détaillés et le pilotage programmatique, consultez :

- [Espace Spectra & Maps](user_manual/spectra_maps.md) — visualiseurs interactifs, normalisation, mode carte thermique, vue 3D et Live Maps.
- [Espace Graphs](user_manual/graphs.md) — boîte de personnalisation, modèles de style, filtrage et formules statistiques.
- [Référence API : Visualisation de données (Graphs)](api/graphs.md) — générez les 20 styles de graphiques par script avec `spectroview.api.graphs`.
