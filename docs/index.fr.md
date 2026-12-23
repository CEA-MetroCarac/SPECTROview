---
hide:
  - navigation
  - toc
  - title
---

<p align="center" class="hero-badges">
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/v/spectroview.svg?color=blue&logo=pypi&logoColor=white" alt="Version PyPI"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/pyversions/spectroview.svg?color=yellow&logo=python&logoColor=white" alt="Versions Python"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/dm/spectroview.svg?color=green&label=downloads" alt="Téléchargements"></a>
    <a href="user_manual/installation/"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="Plateforme"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL_v3-lightgrey.svg" alt="Licence"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/stargazers"><img src="https://img.shields.io/github/stars/CEA-MetroCarac/SPECTROview?style=flat&logo=github&color=blue" alt="Étoiles GitHub"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.softx.2026.102862-blue.svg" alt="DOI"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/Published_in-SoftwareX-orange" alt="SoftwareX"></a>
</p>

<p class="home-lead">
    <b>SPECTROview</b> est une application open source dédiée au traitement, à l'ajustement de pics, à l'analyse multivariée et à la visualisation prête pour la publication de données spectroscopiques — prenant en charge les spectres 1D discrets, les séries in situ, les cartes hyperspectrales 2D et les cartographies de <i>wafers</i>, avec Chat IA et automatisation MCP intégrés.
</p>

<div class="home-stats">
    <span class="home-stat">3 espaces (Spectra · Maps · Graphs)</span>
    <span class="home-stat">8 modèles de pics et décroissances</span>
    <span class="home-stat">20 styles · 10 préréglages</span>
    <span class="home-stat">PCA &amp; NMF (MVA)</span>
    <span class="home-stat">74 outils MCP &amp; Chat IA</span>
    <span class="home-stat">5 langues · Win / macOS / Linux</span>
</div>

---

### :material-star-shooting: **Fonctionnalités clés**

<div class="grid cards cards-2col" markdown>

-   :material-speedometer: __Moteur d'ajustement vectorisé par lots (`VBF Engine`)__

    ---

    Optimiseur matriciel Levenberg-Marquardt par lots avec jacobiens analytiques pour ajuster simultanément de grandes séries spectrales et des cartes 2D ou <i>wafers</i>, avec résidus en direct et compilation des résultats en un clic.

-   :material-chart-multiline: __8 modèles de pics/décroissances et gabarits personnalisés__

    ---

    Concevez, contraignez et réutilisez des modèles d'ajustement JSON combinant **Lorentzian**, **Gaussian**, **Pseudo-Voigt**, **Asymmetric Gaussian/Lorentzian**, **Fano** et des décroissances TRPL **Single/Bi-Exponential** avec lignes de base flexibles.

-   :material-file-import-outline: __Formats propriétaires natifs et métadonnées__

    ---

    Import binaire direct des fichiers Renishaw WiRE (`.wdf`), HORIBA LabSpec 5/6 (`.ngs`, `.ngc`, `.l6s`, `.l6m`), `.spc`, TRPL `.dat`, fichiers texte délimités `.txt`/`.csv` et feuilles `.xlsx`, avec extraction automatique des métadonnées instrument.

-   :material-matrix: __Analyse multivariée (`PCA` & `NMF`)__

    ---

    **PCA** (par SVD) et démixage **NMF** intégrés dans les espaces **Spectra** et **Maps**, avec tableau de bord récapitulatif, graphique des valeurs propres (<i>scree</i>), composantes (<i>loadings</i>), cartes thermiques spatiales des scores, graphiques de scores, résidus et export vers Graphs.

-   :material-chart-bell-curve-cumulative: __Exploration interactive 1D, in situ et hyperspectrale__

    ---

    Prétraitement non destructif (recadrage, ligne de base, lissage, étalonnage X, normalisation), cartes thermiques 2D interactives pour séries, rubans spectraux 3D, cartes 2D/<i>wafers</i> avec masquage par seuil et **RGB Live Maps** multicanaux en temps réel.

-   :material-chart-scatter-plot: __Graphiques prêts pour la publication (20 styles & 10 préréglages)__

    ---

    Espace MDI dédié offrant 20 styles de tracés (dispersion, boîte, violon, cascade, contour, <i>wafer</i>, carte 2D, matrice de corrélation, etc.), 10 préréglages éditoriaux, compositeur multi-panneaux avec aperçu en direct, axes jumeaux/brisés et encarts de zoom.

-   :material-robot-happy-outline: __Agent Chat IA, serveur MCP et compétences IA__

    ---

    Pilotez **Spectra**, **Maps** et **Graphs** en langage naturel via le Chat IA intégré (Ollama local ou LLM cloud), les **Compétences IA** personnalisables ou des harnais IA externes sur le serveur MCP local (74 outils, 11 ressources, 3 invites de workflow).

-   :material-earth: __Application de bureau multiplateforme, API Python et 5 langues__

    ---

    Installateurs prêts à l'emploi pour Windows, macOS (Apple Silicon) et Linux accompagnés d'une API Python scriptable (`pip install spectroview`), de thèmes Clair/Sombre/Sombre doux et d'une interface + documentation complètes en EN, FR, DE, RU et ZH.

</div>

---

### :material-rocket-launch-outline: **Démarrage rapide**

<div class="quick-start-block" markdown>

=== ":material-laptop: Application de bureau (recommandé)"

    Aucune configuration Python requise. Téléchargez le dernier installateur depuis [**GitHub Releases**](https://github.com/CEA-MetroCarac/SPECTROview/releases) :

    - **Windows** : `Setup.exe` *(installateur standard avec mises à jour automatiques)* ou `Portable.zip` *(extraire et exécuter)*
    - **macOS (Apple Silicon)** : `.dmg` *(M1 ou ultérieur — glisser dans Applications)*
    - **Linux** : `.deb` *(Ubuntu / Debian)* ou `.AppImage` *(fichier exécutable autonome)*

    Consultez le [Guide d'installation](user_manual/installation.md) étape par étape pour les conseils de premier lancement.

=== ":material-language-python: Python (pip)"

    Nécessite **Python &ge; 3.12**. Installez depuis PyPI et lancez depuis votre terminal :

    ```bash
    pip install spectroview
    spectroview
    ```

    Consultez le [Guide d'installation](user_manual/installation.md) pour les mises à niveau et versions de développement, ou la [Référence API](api/index.md) pour vos scripts.

</div>

---

### :material-image-multiple-outline: **Aperçu visuel**

Chaque figure ci-dessous a été exportée nativement depuis les moteurs de rendu de **SPECTROview**. Cliquez sur un aperçu pour l'ouvrir en plein écran.

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Ligne de base, ajustement VBF et résidu](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Ligne de base, ajustement VBF &amp; résidu</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Spectre Raman de graphène CVD avec soustraction de ligne de base, déconvolution multi-pics VBF (D, G, D', 2D), courbe de résidu et bande de bruit.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![RGB Live Maps multicanaux](assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">RGB Live Maps multicanaux</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Cartes temps réel des canaux Rouge, Bleu et Vert et rapports d'intensité spectrale calculés directement depuis les fenêtres d'intégration déplaçables.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Carte wafer 200 mm et statistiques](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Carte wafer 200 mm &amp; statistiques</div>
<span class="viz-badge">Wafer Map</span>
</div>
<p class="viz-card__desc">Cartographie spatiale de position de pic sur un wafer Si 200 mm avec contours interpolés, marqueurs de mesure et statistiques synthétiques intégrées.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Compositeur multi-panneaux et préréglages de style](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Compositeur multi-panneaux &amp; préréglages</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Mise en page multi-panneaux prête pour la publication comparant des préréglages éditoriaux (Nature, Minimal, Classic Serif et Grayscale Print-Ready).</p>
</div>
</div>

</div>

<div class="home-gallery-cta" markdown>
[Explorer les 40 figures natives et 15 jeux de données](data_visualization.md){ .md-button .md-button--primary }
</div>

---

### :material-play-circle-outline: **Démonstrations**

=== ":material-view-dashboard: Aperçu des espaces de travail"

    <p align="center">Des espaces dédiés aux spectres discrets, aux cartes hyperspectrales et à la visualisation prête pour la publication.</p>

    <div align="center" markdown>
    ![Aperçu général de SPECTROview](assets/overview.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bell-curve: Moteur d'ajustement"

    <p align="center">Concevez des modèles d'ajustement personnalisés et traitez simultanément plusieurs spectres avec le moteur VBF.</p>

    <div align="center" markdown>
    ![Démonstration du flux d'ajustement](assets/fitting.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bar: Graphiques prêts pour la publication"

    <p align="center">Générez rapidement des visualisations prêtes pour la publication grâce à l'espace intégré Graphs.</p>

    <div align="center" markdown>
    ![Démonstration de tracé et de visualisation](assets/graphs.gif){ loading=lazy width="90%" }
    </div>

=== ":material-robot-happy-outline: Agent IA et MCP"

    <p align="center">Pilotez Spectra, Maps et Graphs en langage naturel via le Chat IA intégré ou des harnais MCP externes.</p>

    <div align="center" markdown>
    ![Démonstration de l'agent IA](assets/ai_agent.gif){ loading=lazy width="90%" }
    </div>

---

### :material-book-open-page-variant: **Documentation**

<div class="grid cards cards-2col" markdown>

-   [:material-download-circle: **Installation**](user_manual/installation.md)
    <br> Téléchargez l'application de bureau pour Windows, macOS ou Linux (sans Python requis), ou installez-la via PyPI (`pip`).

-   [:material-account-hard-hat: **Manuel utilisateur**](user_manual/index.md)
    <br> Guides étape par étape couvrant toutes les fonctionnalités, du chargement des données jusqu'à l'ajustement et la visualisation avancés.

-   [:material-image-multiple-outline: **Visualisation de données**](data_visualization.md)
    <br> Parcourez 40 figures natives couvrant 20 styles de tracés, 10 préréglages et 15 jeux de données reproductibles.

-   [:material-matrix: **Analyse multivariée (MVA)**](user_manual/mva.md)
    <br> Exécutez des analyses PCA (SVD) et NMF avec graphique <i>scree</i>, <i>loadings</i>, cartes thermiques des scores et résidus.

-   [:material-robot-happy-outline: **Fonctionnalités IA**](user_manual/ai_chat.md)
    <br> Pilotez chaque espace via le [Chat IA](user_manual/ai_chat.md), les [Outils MCP](user_manual/mcp_tools.md) et les [Compétences IA](user_manual/ai_skills.md) personnalisables.

-   [:material-code-tags: **Guide développeur**](developer/index.md)
    <br> Vue d'ensemble de l'architecture, fonctionnement interne du pipeline de données et recommandations pour les contributeurs.

-   [:material-api: **Référence API**](api/index.md)
    <br> Référence détaillée de tous les modules : traitement des spectres, cartes 2D, graphiques et calculateurs.

-   [:material-format-list-bulleted: **Historique des versions**](changelog.md)
    <br> Dernières mises à jour, notes de version, corrections de bugs et nouvelles fonctionnalités.

</div>

---

### :material-hand-heart-outline: **Remerciements**

Ce travail a été réalisé au CEA — Plateforme de Nanocaractérisation (PFNC) et soutenu par le programme « Recherche Technologique de Base » de l'Agence Nationale de la Recherche (ANR).

---

### :material-format-quote-open: **Citation**

Si vous utilisez **SPECTROview** dans vos travaux, merci de citer :

> Le, Van Hoan. "SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization." *SoftwareX* 35 (September 2026): 102862. [https://doi.org/10.1016/j.softx.2026.102862](https://doi.org/10.1016/j.softx.2026.102862).

??? note "BibTeX"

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
