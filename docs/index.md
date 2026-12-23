---
hide:
  - navigation
  - toc
  - title
---

<p align="center" class="hero-badges">
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/v/spectroview.svg?color=blue&logo=pypi&logoColor=white" alt="PyPI version"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/pyversions/spectroview.svg?color=yellow&logo=python&logoColor=white" alt="Python Versions"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/dm/spectroview.svg?color=green&label=downloads" alt="Downloads"></a>
    <a href="user_manual/installation/"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="Platform"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL_v3-lightgrey.svg" alt="License"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/stargazers"><img src="https://img.shields.io/github/stars/CEA-MetroCarac/SPECTROview?style=flat&logo=github&color=blue" alt="GitHub Stars"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.softx.2026.102862-blue.svg" alt="DOI"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/Published_in-SoftwareX-orange" alt="SoftwareX"></a>
</p>

<p class="home-lead">
    <b>SPECTROview</b> is an open-source application for interactive spectroscopic data processing, peak fitting, multivariate analysis, and publication-ready visualization—supporting discrete 1D spectra, in-situ series, 2D hyperspectral maps, and wafer maps, with built-in AI Chat and MCP automation.
</p>

<div class="home-stats">
    <span class="home-stat">3 Workspaces (Spectra · Maps · Graphs)</span>
    <span class="home-stat">8 Peak &amp; Decay Models</span>
    <span class="home-stat">20 Plot Styles · 10 Presets</span>
    <span class="home-stat">PCA &amp; NMF (MVA)</span>
    <span class="home-stat">74 MCP Tools &amp; AI Chat</span>
    <span class="home-stat">5 Languages · Win / macOS / Linux</span>
</div>

---

### :material-star-shooting: **Key Features**

<div class="grid cards cards-2col" markdown>

-   :material-speedometer: __Vectorized Batch Fit Engine (`VBF Engine`)__

    ---

    Batched Levenberg-Marquardt matrix optimizer with analytical Jacobians for simultaneously fitting large spectral series and 2D or wafer maps, complete with live residuals and one-click result compilation.

-   :material-chart-multiline: __8 Peak & Decay Models + Custom Templates__

    ---

    Build, constrain, and reuse JSON fit model templates with **Lorentzian**, **Gaussian**, **Pseudo-Voigt**, **Asymmetric Gaussian/Lorentzian**, **Fano**, and **Single/Bi-Exponential** TRPL decay profiles plus flexible baselines.

-   :material-file-import-outline: __Native Vendor Formats & Metadata__

    ---

    Direct binary import for Renishaw WiRE (`.wdf`), HORIBA LabSpec 5/6 (`.ngs`, `.ngc`, `.l6s`, `.l6m`), `.spc`, TRPL `.dat`, delimited `.txt`/`.csv`, and `.xlsx` sheets—with automatic instrument metadata extraction.

-   :material-matrix: __Multivariate Analysis (`PCA` & `NMF`)__

    ---

    Built-in SVD-based **PCA** and **NMF** endmember unmixing in both **Spectra** and **Maps** workspaces, featuring summary dashboards, scree plots, loadings, spatial component score heatmaps, score plots, residuals, and Graphs export.

-   :material-chart-bell-curve-cumulative: __Interactive 1D, In-Situ & Hyperspectral Exploration__

    ---

    Non-destructive preprocessing (cropping, baseline, smoothing, X-calibration, normalization), interactive 2D series heatmaps, 3D spectral ribbons, threshold-masked 2D/wafer maps, and real-time multi-channel **RGB Live Maps**.

-   :material-chart-scatter-plot: __Publication-Ready Graphs (20 Styles & 10 Presets)__

    ---

    Dedicated MDI plotting workspace with 20 plot styles (scatter, box, violin, waterfall, contour, wafer, 2D map, correlation matrix, and more), 10 journal-ready style presets, live-preview multi-panel composer, twin/broken axes, and zoom insets.

-   :material-robot-happy-outline: __AI Chat Agent, MCP Server & AI Skills__

    ---

    Drive **Spectra**, **Maps**, and **Graphs** in natural language via the built-in AI Chat (local Ollama or cloud LLMs), customizable **AI Skills**, or external AI harnesses over the local MCP server (74 tools, 11 resources, 3 workflow prompts).

-   :material-earth: __Cross-Platform Desktop App, Python API & 5 Languages__

    ---

    Ready-to-use desktop installers for Windows, macOS (Apple Silicon), and Linux alongside a scriptable Python API (`pip install spectroview`), Light/Dark/Soft-Dark themes, and full GUI + documentation in EN, FR, DE, RU, and ZH.

</div>

---

### :material-rocket-launch-outline: **Quick Start**

<div class="quick-start-block" markdown>

=== ":material-laptop: Desktop App (Recommended)"

    No Python setup required. Download the latest installer from [**GitHub Releases**](https://github.com/CEA-MetroCarac/SPECTROview/releases):

    - **Windows**: `Setup.exe` *(standard installer with automatic updates)* or `Portable.zip` *(extract and run)*
    - **macOS (Apple Silicon)**: `.dmg` *(M1 or newer — drag into Applications)*
    - **Linux**: `.deb` *(Ubuntu / Debian)* or `.AppImage` *(single runnable file)*

    Follow the step-by-step [Installation Guide](user_manual/installation.md) for first-launch tips.

=== ":material-language-python: Python (pip)"

    Requires **Python &ge; 3.12**. Install from PyPI and launch from your terminal:

    ```bash
    pip install spectroview
    spectroview
    ```

    See the [Installation Guide](user_manual/installation.md) for upgrades and development builds, or explore the [API Reference](api/index.md) for scripted workflows.

</div>

---

### :material-image-multiple-outline: **Visual Showcase**

Every figure below was exported natively from **SPECTROview**'s rendering engines. Click any preview to inspect it fullscreen.

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Baseline, VBF Fit & Residual](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Baseline, VBF Fit &amp; Residual</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">CVD graphene Raman spectrum with baseline subtraction, multi-peak VBF deconvolution (D, G, D', 2D), residual curve, and noise band.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Multi-Channel RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Channel RGB Live Maps</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Real-time Red, Blue, and Green channel maps and spectral intensity ratios computed directly from draggable integration windows.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![200 mm Wafer Map & Statistics](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">200 mm Wafer Map &amp; Statistics</div>
<span class="viz-badge">Wafer Map</span>
</div>
<p class="viz-card__desc">Spatial peak position mapping across a 200 mm Si wafer with interpolated contours, measurement markers, and inline summary statistics.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Multi-Panel Composer & Style Presets](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Panel Composer &amp; Style Presets</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Publication-ready multi-panel layout comparing journal-inspired style presets (Nature, Minimal, Classic Serif, and Grayscale Print-Ready).</p>
</div>
</div>

</div>

<div class="home-gallery-cta" markdown>
[Explore All 40 Native Figures &amp; 15 Datasets](data_visualization.md){ .md-button .md-button--primary }
</div>

---

### :material-play-circle-outline: **Demonstrations**

=== ":material-view-dashboard: Workspaces Overview"

    <p align="center">Dedicated workspaces for discrete spectra, hyperspectral maps, and publication-ready visualization.</p>

    <div align="center" markdown>
    ![General overview of SPECTROview](assets/overview.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bell-curve: Fitting Engine"

    <p align="center">Design custom fit models and simultaneously process multiple spectra with the VBF Engine.</p>

    <div align="center" markdown>
    ![Fitting workflow demo](assets/fitting.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bar: Publication-Ready Graphs"

    <p align="center">Rapidly generate publication-ready data visualizations with the built-in Graphs workspace.</p>

    <div align="center" markdown>
    ![Plotting and visualization demo](assets/graphs.gif){ loading=lazy width="90%" }
    </div>

=== ":material-robot-happy-outline: AI Agent & MCP"

    <p align="center">Drive Spectra, Maps, and Graphs in plain language via the built-in AI Chat or external MCP harnesses.</p>

    <div align="center" markdown>
    ![AI Chat Agent demo](assets/ai_agent.gif){ loading=lazy width="90%" }
    </div>

---

### :material-book-open-page-variant: **Documentation**

<div class="grid cards cards-2col" markdown>

-   [:material-download-circle: **Installation**](user_manual/installation.md)
    <br> Download the Desktop App for Windows, macOS, or Linux (no Python required), or install via PyPI (`pip`).

-   [:material-account-hard-hat: **User Manual**](user_manual/index.md)
    <br> Step-by-step guides covering all features, from data loading to advanced fitting and visualization.

-   [:material-image-multiple-outline: **Data Visualization**](data_visualization.md)
    <br> Browse 40 native figures across 20 plot styles, 10 style presets, and 15 reproducible datasets.

-   [:material-matrix: **Multivariate Analysis (MVA)**](user_manual/mva.md)
    <br> Run SVD-based PCA and NMF endmember unmixing with scree plots, loadings, score heatmaps, and residuals.

-   [:material-robot-happy-outline: **AI Features**](user_manual/ai_chat.md)
    <br> Drive every workspace via [AI Chat](user_manual/ai_chat.md), [MCP Tools](user_manual/mcp_tools.md), and customizable [AI Skills](user_manual/ai_skills.md).

-   [:material-code-tags: **Developer Guide**](developer/index.md)
    <br> Architecture overview, data pipeline internals, and contribution guidelines for developers.

-   [:material-api: **API Reference**](api/index.md)
    <br> Detailed reference for all modules: spectra processing, 2D maps, graphs, and calculators.

-   [:material-format-list-bulleted: **Changelog**](changelog.md)
    <br> Latest updates, release notes, bug fixes, and new feature announcements.

</div>

---

### :material-hand-heart-outline: **Acknowledgements**

This work was carried out at the CEA — Platform for Nanocharacterisation (PFNC) and supported by the "Recherche Technologique de Base" program of the French National Research Agency (ANR).

---

### :material-format-quote-open: **Citation**

If you use **SPECTROview** in your work, please cite:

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
