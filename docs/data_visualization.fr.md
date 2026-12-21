---
hide:
  - navigation
  - toc
---

# Visualisation de données { #data-visualization }

<div class="viz-hero" markdown>

Explorez la vitrine visuelle complète de **SPECTROview** — des spectres 1D simples et superposés aux cartes hyperspectrales 2D, ainsi que les **20 styles de graphiques prêts pour la publication** disponibles dans l'espace **Graphs**.

<div class="viz-stats">
  <span class="viz-stat">3 espaces de travail</span>
  <span class="viz-stat">20 styles de graphiques</span>
  <span class="viz-stat">10 préréglages de style</span>
  <span class="viz-stat">Cliquer pour agrandir</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-maps-workspaces">Espaces Spectra &amp; Maps</a>
  <a class="viz-jump-pill" href="#graph-workspace">Espace Graphs (20 styles)</a>
  <a class="viz-jump-pill" href="#built-in-style-presets-themes">Préréglages &amp; thèmes</a>
</div>

</div>

---

## Espaces Spectra & Maps { #spectra-maps-workspaces }

Les espaces **Spectra** et **Maps** associent l'inspection interactive de courbes 1D, la superposition multi-spectres, la sélection de plages spectrales en temps réel, les cartes thermiques d'intensité 2D et la cartographie spatiale pour les grandes acquisitions hyperspectrales.

### Spectres simples et superposés { #single-overlaid-spectra }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Spectre simple avec plages spectrales RGB](user_manual_images/Spectra_Maps/rgb_spectra_bracketing.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Spectre simple &amp; bornes RGB</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Spectre Raman unique avec sélecteurs de plage rouge, bleu et vert déplaçables pilotant en temps réel l'onglet Live Maps.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9653;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_single_fit.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Spectre simple ajusté &amp; ligne de base</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Déconvolution d'un spectre unique montrant la courbe brute, la ligne de base soustraite, les pics individuels, l'ajustement global et le résidu.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Spectres multiples superposés](user_manual_images/Spectra_Maps/spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Spectres multiples superposés</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Superposition simultanée de plusieurs spectres sélectionnés avec curseurs de décalage vertical, légende automatique et thème sombre.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Superposition d'une série spectrale avec palette dégradée](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer_0.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Série spectrale superposée</div>
<span class="viz-badge">Série</span>
</div>
<p class="viz-card__desc">Série ordonnée de spectres en rotation de polarisation affichée avec une palette continue pour suivre l'évolution d'intensité.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Comparaison spectres bruts vs normalisés](user_manual_images/Spectra_Maps/ex_normalization.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Spectres bruts vs normalisés</div>
<span class="viz-badge">Normalisation</span>
</div>
<p class="viz-card__desc">Comparaison non destructive côte à côte des intensités brutes (gauche) et des spectres normalisés (droite) pour révéler les décalages de pics.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte thermique d'intensité 2D pour série spectrale](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Mode carte thermique 2D</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Carte d'intensité 2D continue générée directement depuis une série spectrale dans SpectraViewer, avec lecture de l'axe Y et interpolation fluide.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Courbes de variation RGB Live Spectra](user_manual_images/Spectra_Maps/rgb_live_spectra.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Variation RGB Live Spectra</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Trois courbes de variation 1D synchronisées suivant l'intensité intégrée de la série sélectionnée sur les intervalles rouge, bleu et vert.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9633;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_3d_view.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Vue spectrale 3D interactive</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Vue 3D interactive affichant l'axe spectral (X), l'indice ou paramètre de série (Y) et l'intensité (Z) avec rotation libre de la caméra.</p>
</div>
</div>

</div>

### Cartes spectrales 2D { #2d-spectral-maps }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Aperçu de l'espace Maps avec spectres et carte 2D](paper/fig2.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Aperçu de l'espace Maps</div>
<span class="viz-badge">Maps Workspace</span>
</div>
<p class="viz-card__desc">Flux hyperspectral complet reliant les spectres Raman de MoS<sub>2</sub> superposés, le constructeur de modèle VBF et la carte d'amplitude 2D interactive.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte thermique spatiale 2D dans MapViewer](user_manual_images/Spectra_Maps/heatmap.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Carte thermique spatiale 2D</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Carte spatiale 2D haute résolution affichant l'intensité intégrée ou n'importe quel paramètre ajusté sur une grille de balayage.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte 2D filtrée par masque](user_manual_images/Spectra_Maps/masked_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Carte paramétrique 2D masquée</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Le masquage par seuil numérique isole le feuillet de MoS<sub>2</sub> en filtrant les pixels du substrat sur la carte d'aire ajustée.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Cartes RGB Live multicanaux](user_manual_images/Spectra_Maps/rgb_live_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Cartes Live RGB multicanaux</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Cartes spatiales rouge, bleu et vert côte à côte se mettant à jour instantanément lors du déplacement des bornes sur le spectre Raman.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9472;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/maps_1d_profile.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Profil / balayage ligne 1D</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">La détection automatique de points colinéaires bascule Live Maps en profils 1D superposés selon X, Y ou la distance avec normalisation optionnelle.</p>
</div>
</div>

</div>

---

## Espace Graphs { #graph-workspace }

L'espace **Graphs** propose **20 styles de graphiques pris en charge**, propulsés par un moteur de rendu unique partagé entre l'interface de bureau, l'API Python publique (`spectroview.api.graphs`) et les outils MCP. Chaque style ci-dessous correspond au registre officiel dans `spectroview/model/graphs/plot_registry.py`.

<div class="viz-grid" markdown>

<div class="viz-card viz-card--featured" markdown>
<div class="viz-card__media" markdown>

![Vitrine multi-graphiques de l'espace Graphs](paper/fig6.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Vitrine multi-graphiques de l'espace Graphs</div>
<span class="viz-badge">MDI Workspace</span>
</div>
<p class="viz-card__desc">Plusieurs fenêtres de graphiques MDI interactives — boîtes à moustaches, wafer, histogramme, points et nuage de points — avec filtrage en direct, styles unifiés et export haute résolution.</p>
</div>
</div>

</div>

### Graphiques standard et XY { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9679;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_point.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Graphique statistique par points affichant moyennes et barres d'erreur (IC95, SD ou SEM), décalage par catégorie et lignes de liaison.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8943;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Nuage de points</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Observations individuelles (X, Y) avec regroupement par couleur Z, séries multi-Y, marqueurs dédiés et axes secondaires.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9585;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Ligne</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Courbe reliée prenant en charge le multi-Y, le regroupement Z, différents styles de trait et des bandes ou barres d'erreur statistiques.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9702;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Ligne + Points</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Combinaison de courbes reliées et de marqueurs discrets, idéale pour les courbes d'étalonnage, séries ordonnées et comparaisons.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9605;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_bar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Barres</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Diagramme en barres groupées, empilées, verticales ou horizontales avec largeur et transparence réglables et barres d'erreur optionnelles.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9496;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_step.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Escalier</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Courbe constante par morceaux avec alignement configurable (<code>pre</code>, <code>mid</code>, <code>post</code>) et remplissage optionnel pour spectres discrétisés ou seuils.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9532;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_errorbar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Barres d'erreur</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Séries de données avec colonnes d'incertitude explicites <code>yerr</code>/<code>xerr</code> ou barres agrégées SD, SEM et IC95.</p>
</div>
</div>

</div>

### Graphiques statistiques et distributions { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_box.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Boîte à moustaches</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Résumé statistique en cinq valeurs groupé par catégorie X et nuance Z optionnelle, avec encoche et affichage des valeurs aberrantes.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9671;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_violin.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Violon</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Distributions lissées par noyau par catégorie X avec regroupement Z optionnel et quartiles internes intégrés.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9607;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_histogram.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Histogramme</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Histogramme univarié de X avec nombre de classes configurable, superposition KDE, contour en escalier, densité, empilement et mode CDF.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8767;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_kde.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Densité (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Estimation de densité par noyau lissée sur X avec regroupement par teinte, facteur de lissage ajustable et aire remplie.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8721;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_ecdf.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Fonction de répartition empirique exacte sans découpage en classes, avec vue complémentaire (1 &minus; F(x)) et regroupement Z.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8942;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_strip.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Tracé d'observations catégorielles avec dispersion horizontale déterministe et séparation par nuance Z pour visualiser les points bruts.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9638;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_hist2d.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Histogramme 2D</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Histogramme 2D rectangulaire ou hexagonal haute densité conçu pour les grands jeux bivariés (X, Y) sans superposition excessive.</p>
</div>
</div>

</div>

### Spectroscopie et analyses multivariées { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8599;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_trendline.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Courbe de tendance</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Nuage de points avec régression polynomiale (ordres 1 à 10), point d'ancrage optionnel, bande IC95 analytique et encadré d'équations.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8779;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_waterfall.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Cascade (Waterfall)</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Courbes spectrales décalées verticalement depuis des colonnes multi-Y ou des données groupées par Z, avec espacement automatique ou manuel.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9641;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_corr_matrix.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Matrice de corrélation</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Carte thermique annotée des corrélations (Pearson, Spearman ou Kendall) sur les colonnes Y choisies ou l'ensemble des colonnes numériques.</p>
</div>
</div>

</div>

### Graphiques spatiaux et cartographies { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9673;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_wafer.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Cartographie thermique circulaire de plaquette semi-conductrice avec diamètre réglable (mm), échelles linéaire/log/centrée et statistiques.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_2dmap.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Carte 2D</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Carte thermique régulière pivotée sur les coordonnées uniques (X, Y) colorées par Z, avec lissage bilinéaire et palettes divergentes optionnels.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9678;</span>
<span class="viz-placeholder__label">Capture à ajouter</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_contour.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Carte de lignes de niveau pleines ou filaires compatible avec les grilles régulières et les nuages de points irréguliers (X, Y, Z).</p>
</div>
</div>

</div>

---

## Préréglages de style et thèmes intégrés { #built-in-style-presets-themes }

Chaque graphique **Graphs** peut être restylé en un clic grâce aux **10 préréglages intégrés** définis dans `spectroview/model/graphs/style_presets.py`, en séparant nettement l'apparence visuelle de vos données et annotations.

| Préréglage | Thème | Palette | Description |
|---|---|---|---|
| `spectroview_light` | Clair | `default` | Style clair d'analyse propre par défaut de SPECTROview. |
| `spectroview_dark` | Sombre | `tol_bright` | Thème sombre SPECTROview avec grille pointillée discrète et palette Tol Bright. |
| `publication` | Clair | `publication_nature` | Style clair prêt pour publication avec graduations internes, mineures et couleurs inspirées de Nature. |
| `minimal` | Clair | `tol_muted` | Style minimaliste épuré avec grille subtile, légende sans cadre et palette Tol Muted. |
| `classic_scientific` | Clair | `Dark2` | Style académique classique avec police sérif, graduations internes encadrées et palette Dark2. |
| `presentation` | Clair | `tol_bright` | Style haute lisibilité pour diapositives avec grandes polices, traits épais et couleurs vives. |
| `high_contrast` | Clair | `high_contrast` | Style accessible à fort contraste avec cadres épais et couleurs bien différenciées. |
| `grayscale` | Clair | `grayscale` | Style monochrome prêt pour l'impression avec police sérif et niveaux de gris calibrés. |
| `colorblind_safe` | Clair | `okabe_ito` | Palette Okabe-Ito adaptée au daltonisme avec grille épurée. |
| `dark_presentation` | Sombre | `okabe_ito` | Style de présentation sur fond sombre haute lisibilité avec couleurs Okabe-Ito. |

Pour les guides pas à pas et le scripting Python, consultez :

- [Workspace : Spectra & Maps](user_manual/spectra_maps.md) — visualiseurs interactifs, normalisation, mode carte thermique, vue 3D et Live Maps.
- [Workspace : Graphs](user_manual/graphs.md) — dialogue de personnalisation, modèles de style, filtrage des données et formules statistiques.
- [Référence API : Visualisation de données (Graphs)](api/graphs.md) — générez les 20 styles par programme avec `spectroview.api.graphs`.
