---
hide:
  - navigation
  - toc
  - title
---

<p align="center" class="hero-badges">
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/v/spectroview.svg?color=blue&logo=pypi&logoColor=white" alt="PyPI 版本"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/pyversions/spectroview.svg?color=yellow&logo=python&logoColor=white" alt="Python 版本"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/dm/spectroview.svg?color=green&label=downloads" alt="下载量"></a>
    <a href="user_manual/installation/"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="支持平台"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL_v3-lightgrey.svg" alt="许可证"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/stargazers"><img src="https://img.shields.io/github/stars/CEA-MetroCarac/SPECTROview?style=flat&logo=github&color=blue" alt="GitHub 星标"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.softx.2026.102862-blue.svg" alt="DOI"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/Published_in-SoftwareX-orange" alt="SoftwareX"></a>
</p>

<p class="home-lead">
    <b>SPECTROview</b> 是一款用于交互式光谱数据处理、峰拟合、多元分析与发表级可视化的开源应用程序——支持离散一维光谱、原位 (in-situ) 序列、二维高光谱图谱和晶圆图，并内置 AI 对话与 MCP 自动化能力。
</p>

<div class="home-stats">
    <span class="home-stat">3 大工作区（光谱 · 二维图谱 · 图表）</span>
    <span class="home-stat">8 种峰形与衰减模型</span>
    <span class="home-stat">20 种图表样式 · 10 套预设</span>
    <span class="home-stat">PCA &amp; NMF (MVA)</span>
    <span class="home-stat">74 个 MCP 工具 &amp; AI 对话</span>
    <span class="home-stat">5 种语言 · Win / macOS / Linux</span>
</div>

---

### :material-star-shooting: **核心功能** { #key-features }

<div class="grid cards cards-2col" markdown>

-   :material-speedometer: __向量化批量拟合引擎 (`VBF Engine`)__

    ---

    基于解析雅可比矩阵的批量 Levenberg-Marquardt 矩阵优化器，可同时拟合大规模光谱序列以及二维或晶圆图谱，并支持实时残差显示与一键汇总结果。

-   :material-chart-multiline: __8 种峰形与衰减模型及自定义模板__

    ---

    使用 **Lorentzian**、**Gaussian**、**Pseudo-Voigt**、**Asymmetric Gaussian/Lorentzian**、**Fano** 及 **Single/Bi-Exponential** TRPL 衰减模型与灵活基线，构建、约束并保存可复用的 JSON 拟合模型模板。

-   :material-file-import-outline: __原生仪器格式与元数据导入__

    ---

    直接二进制读取 Renishaw WiRE (`.wdf`)、HORIBA LabSpec 5/6 (`.ngs`、`.ngc`、`.l6s`、`.l6m`)、`.spc`、TRPL `.dat`、分隔文本 `.txt`/`.csv` 与 `.xlsx` 表格，并自动提取仪器元数据。

-   :material-matrix: __多元分析 (`PCA` & `NMF`)__

    ---

    在 **光谱** 与 **二维图谱** 工作区中内置基于 SVD 的 **PCA** 与 **NMF** 端元解混，提供总览仪表板、碎石图 (scree plot)、载荷谱、空间得分热图、得分图、残差图及导出至图表工作区功能。

-   :material-chart-bell-curve-cumulative: __交互式一维、原位与高光谱探索__

    ---

    支持无损预处理（裁剪、基线扣除、平滑、X 轴校准、归一化）、交互式二维序列热图、三维光谱丝带视图、阈值掩膜二维/晶圆图谱以及实时多通道 **RGB Live Maps**。

-   :material-chart-scatter-plot: __发表级图表（20 种样式 & 10 套预设）__

    ---

    专用 MDI 绘图工作区，涵盖 20 种图表样式（散点图、箱线图、小提琴图、瀑布图、等高线、晶圆图、二维热图、相关系数矩阵等）、10 套期刊级样式预设、实时预览多面板拼图器、双轴/断轴与放大插图。

-   :material-robot-happy-outline: __AI 对话智能体、MCP 服务器与 AI 技能__

    ---

    通过内置 AI 对话（本地 Ollama 或云端 LLM）、可定制的 **AI 技能** 或本地 MCP 服务器（74 个工具、11 个资源、3 个工作流提示）使用自然语言驱动 **光谱**、**二维图谱** 与 **图表** 工作区。

-   :material-earth: __跨平台桌面应用、Python API 与 5 种语言__

    ---

    提供适用于 Windows、macOS（Apple Silicon）和 Linux 的开箱即用桌面安装包及可脚本化 Python API（`pip install spectroview`），支持浅色/深色/柔和深色主题，界面与文档完整覆盖 EN、FR、DE、RU 和 ZH。

</div>

---

### :material-rocket-launch-outline: **快速开始** { #quick-start }

<div class="quick-start-block" markdown>

=== ":material-laptop: 桌面应用（推荐）"

    无需配置 Python 环境。从 [**GitHub Releases**](https://github.com/CEA-MetroCarac/SPECTROview/releases) 下载最新安装包：

    - **Windows**：`Setup.exe` *(支持自动更新的标准安装器)* 或 `Portable.zip` *(解压即用)*
    - **macOS (Apple Silicon)**：`.dmg` *(M1 及以上芯片 — 拖入“应用程序”)*
    - **Linux**：`.deb` *(Ubuntu / Debian)* 或 `.AppImage` *(单文件可直接运行)*

    首次启动提示请参阅分步 [安装指南](user_manual/installation.md)。

=== ":material-language-python: Python (pip)"

    需要 **Python &ge; 3.12**。从 PyPI 安装并在终端启动：

    ```bash
    pip install spectroview
    spectroview
    ```

    升级与开发版本命令请参阅 [安装指南](user_manual/installation.md)，脚本化分析请参阅 [API 参考](api/index.md)。

</div>

---

### :material-image-multiple-outline: **可视化精选** { #visual-showcase }

以下每幅图像均由 **SPECTROview** 渲染引擎原生导出。点击任意预览图即可全屏查看。

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![基线、VBF 拟合与残差](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">基线、VBF 拟合与残差</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">CVD 石墨烯拉曼光谱的基线扣除、多峰 VBF 解卷积（D、G、D'、2D）、残差曲线与噪声带。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![多通道 RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">多通道 RGB Live Maps</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">由可拖动积分窗口实时计算的红、蓝、绿三通道分布图及光谱强度比值图。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![200 mm 晶圆图与统计](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">200 mm 晶圆图与统计</div>
<span class="viz-badge">Wafer Map</span>
</div>
<p class="viz-card__desc">200 mm 硅晶圆上的峰位空间分布图，包含插值等值线、测量点标记与内嵌统计摘要。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![多面板拼图器与样式预设](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">多面板拼图器与样式预设</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">发表级多面板排版，直观对比期刊风格样式预设（Nature、Minimal、Classic Serif 与 Grayscale Print-Ready）。</p>
</div>
</div>

</div>

<div class="home-gallery-cta" markdown>
[浏览全部 40 幅原生图像与 15 套数据集](data_visualization.md){ .md-button .md-button--primary }
</div>

---

### :material-play-circle-outline: **功能演示** { #demonstrations }

=== ":material-view-dashboard: 工作区概览"

    <p align="center">面向离散光谱、高光谱图谱与发表级可视化的专用工作区。</p>

    <div align="center" markdown>
    ![SPECTROview 总体概览](assets/overview.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bell-curve: 拟合引擎"

    <p align="center">设计自定义拟合模型，并使用 VBF 引擎同时处理多条光谱。</p>

    <div align="center" markdown>
    ![拟合工作流程演示](assets/fitting.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bar: 发表级图表"

    <p align="center">借助内置的 <b>图表</b> (Graphs) 工作区，快速生成可用于论文发表的数据可视化图表。</p>

    <div align="center" markdown>
    ![绘图与可视化演示](assets/graphs.gif){ loading=lazy width="90%" }
    </div>

=== ":material-robot-happy-outline: AI 智能体与 MCP"

    <p align="center">通过内置 AI 对话或外部 MCP 宿主，使用自然语言驱动光谱、二维图谱与图表工作区。</p>

    <div align="center" markdown>
    ![AI 对话智能体演示](assets/ai_agent.gif){ loading=lazy width="90%" }
    </div>

---

### :material-book-open-page-variant: **文档** { #documentation }

<div class="grid cards cards-2col" markdown>

-   [:material-download-circle: **安装**](user_manual/installation.md)
    <br> 下载适用于 Windows、macOS 或 Linux 的桌面应用（无需安装 Python），或通过 PyPI (`pip`) 安装。

-   [:material-account-hard-hat: **用户手册**](user_manual/index.md)
    <br> 涵盖所有功能的分步指南，从数据加载到高级拟合与可视化。

-   [:material-image-multiple-outline: **数据可视化**](data_visualization.md)
    <br> 浏览涵盖 20 种图表样式、10 套样式预设和 15 套可复现数据集的 40 幅原生图像。

-   [:material-matrix: **多元分析 (MVA)**](user_manual/mva.md)
    <br> 运行基于 SVD 的 PCA 与 NMF 端元解混，查看碎石图、载荷谱、得分热图与残差。

-   [:material-robot-happy-outline: **AI 功能**](user_manual/ai_chat.md)
    <br> 通过 [AI 对话](user_manual/ai_chat.md)、[MCP 工具](user_manual/mcp_tools.md) 与可定制的 [AI 技能](user_manual/ai_skills.md) 驱动所有工作区。

-   [:material-code-tags: **开发者指南**](developer/index.md)
    <br> 架构概览、数据流水线内部原理及开发者贡献指南。

-   [:material-api: **API 参考**](api/index.md)
    <br> 全部模块的详细参考：光谱处理、二维图谱、图表与计算器。

-   [:material-format-list-bulleted: **更新日志**](changelog.md)
    <br> 最新更新、发行说明、错误修复与新功能发布公告。

</div>

---

### :material-hand-heart-outline: **致谢** { #acknowledgements }

本工作于 CEA — 纳米表征平台 (PFNC) 完成，并获得法国国家研究署 (ANR)“基础技术研究（Recherche Technologique de Base）”计划的资助。

---

### :material-format-quote-open: **引用信息** { #citation }

如果您在工作中使用了 **SPECTROview**，请引用：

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
