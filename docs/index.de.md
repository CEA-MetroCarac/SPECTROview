---
hide:
  - navigation
  - toc
  - title
---

<p align="center" class="hero-badges">
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/v/spectroview.svg?color=blue&logo=pypi&logoColor=white" alt="PyPI-Version"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/pyversions/spectroview.svg?color=yellow&logo=python&logoColor=white" alt="Python-Versionen"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/dm/spectroview.svg?color=green&label=downloads" alt="Downloads"></a>
    <a href="user_manual/installation/"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="Plattform"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL_v3-lightgrey.svg" alt="Lizenz"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/stargazers"><img src="https://img.shields.io/github/stars/CEA-MetroCarac/SPECTROview?style=flat&logo=github&color=blue" alt="GitHub-Sterne"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.softx.2026.102862-blue.svg" alt="DOI"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/Published_in-SoftwareX-orange" alt="SoftwareX"></a>
</p>

<p class="home-lead">
    <b>SPECTROview</b> ist eine Open-Source-Anwendung für interaktive spektroskopische Datenverarbeitung, Peak-Fitting, multivariate Analyse und publikationsreife Visualisierung — mit Unterstützung für diskrete 1D-Spektren, In-situ-Messreihen, hyperspektrale 2D-Karten und Wafer-Karten sowie integriertem KI-Chat und MCP-Automatisierung.
</p>

<div class="home-stats">
    <span class="home-stat">3 Arbeitsbereiche (Spektren · Karten · Diagramme)</span>
    <span class="home-stat">8 Peak- &amp; Abklingmodelle</span>
    <span class="home-stat">20 Plot-Stile · 10 Presets</span>
    <span class="home-stat">PCA &amp; NMF (MVA)</span>
    <span class="home-stat">74 MCP-Tools &amp; KI-Chat</span>
    <span class="home-stat">5 Sprachen · Win / macOS / Linux</span>
</div>

---

### :material-star-shooting: **Hauptfunktionen** { #key-features }

<div class="grid cards cards-2col" markdown>

-   :material-speedometer: __Vektorisierte Batch-Fit-Engine (`VBF Engine`)__

    ---

    Batch-basierter Levenberg-Marquardt-Matrixoptimierer mit analytischen Jacobi-Matrizen zum gleichzeitigen Anpassen großer Spektrenserien sowie 2D- und Wafer-Karten — inklusive Live-Residuen und Ergebnisbündelung mit einem Klick.

-   :material-chart-multiline: __8 Peak- & Abklingmodelle + eigene Vorlagen__

    ---

    Erstellen, beschränken und speichern Sie wiederverwendbare JSON-Fit-Modelle mit **Lorentzian**, **Gaussian**, **Pseudo-Voigt**, **Asymmetric Gaussian/Lorentzian**, **Fano** und **Single/Bi-Exponential** TRPL-Abklingprofilen samt flexibler Basislinien.

-   :material-file-import-outline: __Native Herstellerformate & Metadaten__

    ---

    Direkter Binärimport für Renishaw WiRE (`.wdf`), HORIBA LabSpec 5/6 (`.ngs`, `.ngc`, `.l6s`, `.l6m`), `.spc`, TRPL `.dat`, getrennte Textdateien (`.txt`/`.csv`) und `.xlsx`-Tabellen — inklusive automatischem Auslesen von Gerätemetadaten.

-   :material-matrix: __Multivariate Analyse (`PCA` & `NMF`)__

    ---

    Integrierte SVD-basierte **PCA** und **NMF**-Endmember-Entmischung in den Arbeitsbereichen **Spektren** und **Karten** mit Übersichts-Dashboard, Scree-Plot, Loadings, räumlichen Score-Heatmaps, Score-Plots, Residuen und Export nach Diagramme (Graphs).

-   :material-chart-bell-curve-cumulative: __Interaktive 1D-, In-situ- & Hyperspektralanalyse__

    ---

    Nicht-destruktive Vorverarbeitung (Zuschneiden, Basislinie, Glättung, X-Kalibrierung, Normierung), interaktive 2D-Serien-Heatmaps, 3D-Spektrenbänder, schwellenwertmaskierte 2D-/Wafer-Karten und mehrkanalige **RGB Live Maps** in Echtzeit.

-   :material-chart-scatter-plot: __Publikationsreife Diagramme (20 Stile & 10 Presets)__

    ---

    Dedizierter MDI-Plot-Arbeitsbereich mit 20 Plot-Stilen (Scatter, Box, Violin, Waterfall, Contour, Wafer, 2D-Karte, Korrelationsmatrix u. v. m.), 10 publikationstauglichen Stil-Presets, Multi-Panel-Composer mit Live-Vorschau, Zwillings-/gebrochenen Achsen und Zoom-Insets.

-   :material-robot-happy-outline: __KI-Chat-Agent, MCP-Server & KI-Fähigkeiten__

    ---

    Steuern Sie **Spektren**, **Karten** und **Diagramme** in natürlicher Sprache über den integrierten KI-Chat (lokales Ollama oder Cloud-LLMs), anpassbare **KI-Fähigkeiten** oder externe KI-Harnesses per lokalem MCP-Server (74 Tools, 11 Ressourcen, 3 Workflow-Prompts).

-   :material-earth: __Plattformübergreifende Desktop-App, Python-API & 5 Sprachen__

    ---

    Sofort einsatzbereite Desktop-Installer für Windows, macOS (Apple Silicon) und Linux sowie eine skriptfähige Python-API (`pip install spectroview`), Hell-/Dunkel-/Soft-Dark-Designs und vollständige Oberfläche + Dokumentation in EN, FR, DE, RU und ZH.

</div>

---

### :material-rocket-launch-outline: **Schnellstart** { #quick-start }

<div class="quick-start-block" markdown>

=== ":material-laptop: Desktop-App (empfohlen)"

    Keine Python-Einrichtung erforderlich. Laden Sie den aktuellen Installer von [**GitHub Releases**](https://github.com/CEA-MetroCarac/SPECTROview/releases) herunter:

    - **Windows**: `Setup.exe` *(Standard-Installer mit automatischen Updates)* oder `Portable.zip` *(entpacken und starten)*
    - **macOS (Apple Silicon)**: `.dmg` *(M1 oder neuer — in Programme ziehen)*
    - **Linux**: `.deb` *(Ubuntu / Debian)* oder `.AppImage` *(ausführbare Einzeldatei)*

    Folgen Sie dem schrittweisen [Installationshandbuch](user_manual/installation.md) für Hinweise zum ersten Start.

=== ":material-language-python: Python (pip)"

    Erfordert **Python &ge; 3.12**. Direkt von PyPI installieren und im Terminal starten:

    ```bash
    pip install spectroview
    spectroview
    ```

    Hinweise zu Updates und Entwicklerversionen finden Sie im [Installationshandbuch](user_manual/installation.md), skriptbasierte Workflows in der [API-Referenz](api/index.md).

</div>

---

### :material-image-multiple-outline: **Visuelle Galerie** { #visual-showcase }

Jede Abbildung unten wurde nativ mit den Rendering-Engines von **SPECTROview** exportiert. Klicken Sie auf eine Vorschau für die Vollbildansicht.

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Basislinie, VBF-Fit und Residuum](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Basislinie, VBF-Fit &amp; Residuum</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">CVD-Graphen-Raman-Spektrum mit Basislinienkorrektur, Multi-Peak-VBF-Entfaltung (D, G, D', 2D), Residuenkurve und Rauschband.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Mehrkanalige RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Mehrkanalige RGB Live Maps</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Echtzeit-Karten für Rot-, Blau- und Grünkanal sowie spektrale Intensitätsverhältnisse, direkt aus verschiebbaren Integrationsfenstern berechnet.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![200-mm-Wafer-Karte und Statistiken](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">200-mm-Wafer-Karte &amp; Statistiken</div>
<span class="viz-badge">Wafer Map</span>
</div>
<p class="viz-card__desc">Räumliche Kartierung der Peak-Position auf einem 200-mm-Si-Wafer mit interpolierten Konturen, Messpunkten und integrierter Statistikbox.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Multi-Panel-Composer und Stil-Presets](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Panel-Composer &amp; Stil-Presets</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Publikationsreifes Multi-Panel-Layout zum Vergleich journalorientierter Stil-Presets (Nature, Minimal, Classic Serif und Grayscale Print-Ready).</p>
</div>
</div>

</div>

<div class="home-gallery-cta" markdown>
[Alle 40 nativen Abbildungen &amp; 15 Datensätze erkunden](data_visualization.md){ .md-button .md-button--primary }
</div>

---

### :material-play-circle-outline: **Demonstrationen** { #demonstrations }

=== ":material-view-dashboard: Überblick über die Arbeitsbereiche"

    <p align="center">Dedizierte Arbeitsbereiche für diskrete Spektren, hyperspektrale Karten und publikationsreife Visualisierung.</p>

    <div align="center" markdown>
    ![Allgemeiner Überblick über SPECTROview](assets/overview.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bell-curve: Fit-Engine"

    <p align="center">Entwickeln Sie benutzerdefinierte Fit-Modelle und verarbeiten Sie mehrere Spektren gleichzeitig mit der VBF-Engine.</p>

    <div align="center" markdown>
    ![Demonstration des Fit-Workflows](assets/fitting.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bar: Publikationsreife Diagramme"

    <p align="center">Erstellen Sie schnell publikationsreife Datenvisualisierungen mit dem integrierten Arbeitsbereich Diagramme (Graphs).</p>

    <div align="center" markdown>
    ![Demonstration der Diagrammerstellung und Visualisierung](assets/graphs.gif){ loading=lazy width="90%" }
    </div>

=== ":material-robot-happy-outline: KI-Agent & MCP"

    <p align="center">Steuern Sie Spektren, Karten und Diagramme in natürlicher Sprache per integriertem KI-Chat oder externen MCP-Harnesses.</p>

    <div align="center" markdown>
    ![Demonstration des KI-Chat-Agenten](assets/ai_agent.gif){ loading=lazy width="90%" }
    </div>

---

### :material-book-open-page-variant: **Dokumentation** { #documentation }

<div class="grid cards cards-2col" markdown>

-   [:material-download-circle: **Installation**](user_manual/installation.md)
    <br> Laden Sie die Desktop-App für Windows, macOS oder Linux herunter (kein Python erforderlich) oder installieren Sie SPECTROview über PyPI (`pip`).

-   [:material-account-hard-hat: **Benutzerhandbuch**](user_manual/index.md)
    <br> Schritt-für-Schritt-Anleitungen zu allen Funktionen – vom Laden der Daten bis zur fortgeschrittenen Kurvenanpassung und Visualisierung.

-   [:material-image-multiple-outline: **Datenvisualisierung**](data_visualization.md)
    <br> Durchsuchen Sie 40 native Abbildungen für 20 Plot-Stile, 10 Stil-Presets und 15 reproduzierbare Datensätze.

-   [:material-matrix: **Multivariate Analyse (MVA)**](user_manual/mva.md)
    <br> Führen Sie SVD-basierte PCA und NMF-Entmischung mit Scree-Plot, Loadings, Score-Heatmaps und Residuen durch.

-   [:material-robot-happy-outline: **KI-Funktionen**](user_manual/ai_chat.md)
    <br> Steuern Sie jeden Arbeitsbereich über [KI-Chat](user_manual/ai_chat.md), [MCP-Tools](user_manual/mcp_tools.md) und anpassbare [KI-Fähigkeiten](user_manual/ai_skills.md).

-   [:material-code-tags: **Entwicklerhandbuch**](developer/index.md)
    <br> Architekturübersicht, interne Funktionsweise der Datenpipeline und Beitragsrichtlinien für Entwickler.

-   [:material-api: **API-Referenz**](api/index.md)
    <br> Detaillierte Referenz aller Module: Spektrenverarbeitung, 2D-Karten, Diagramme und Rechner.

-   [:material-format-list-bulleted: **Änderungsprotokoll**](changelog.md)
    <br> Aktuelle Updates, Versionshinweise, Fehlerbehebungen und Ankündigungen neuer Funktionen.

</div>

---

### :material-hand-heart-outline: **Danksagung** { #acknowledgements }

Diese Arbeit wurde am CEA — Plattform für Nanocharakterisierung (PFNC) durchgeführt und durch das Programm „Recherche Technologique de Base“ der französischen Nationalen Forschungsagentur (ANR) gefördert.

---

### :material-format-quote-open: **Zitation** { #citation }

Wenn Sie **SPECTROview** in Ihren Arbeiten verwenden, zitieren Sie bitte:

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
