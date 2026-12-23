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
[5 种语言](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
</div>
<div class="sv-trust-bar__metrics">
<span><strong>3</strong> 大工作区</span>
<span><strong>8</strong> 种拟合模型</span>
<span><strong>20</strong> 种图表样式</span>
<span><strong>74</strong> 个 MCP 工具</span>
</div>
</div>

<section class="sv-section" id="sec-engine" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">光谱与二维图谱工作区</span>

## 核心科学计算引擎 { #core-scientific-engine }

<p class="sv-subtitle">基于向量化、非破坏性架构，高效且可复现地处理离散一维光谱、原位 (in-situ) 序列、二维高光谱图谱与晶圆图谱。</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="vectorized-batch-fit-vbf-engine" class="sv-card__title">向量化批量拟合引擎 (VBF Engine)</h3>
<span class="sv-card__badge">8 种模型</span>
</div>
<p class="sv-card__desc">基于解析雅可比矩阵的批量 Levenberg-Marquardt 矩阵优化器，可同时拟合大规模序列与晶圆图谱，提供实时残差与可复用 JSON 拟合模板。</p>
<div class="sv-switch" role="tablist" aria-label="VBF 拟合示例">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-vbf-graphene" id="sv-tab-vbf-graphene" data-sv-tab-target="sv-vbf-graphene">石墨烯 VBF 拟合</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-vbf-trpl" id="sv-tab-vbf-trpl" tabindex="-1" data-sv-tab-target="sv-vbf-trpl">TRPL 衰减拟合</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-vbf-graphene" aria-labelledby="sv-tab-vbf-graphene" data-title="基线扣除、VBF 拟合与残差" data-badge="VBF Fit" data-desc="CVD 石墨烯拉曼光谱的基线扣除、多峰 VBF 分峰拟合（D、G、D'、2D）、残差曲线与噪声带。" markdown>

![基线扣除、VBF 拟合与残差](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-vbf-trpl" aria-labelledby="sv-tab-vbf-trpl" data-title="TRPL 双指数衰减拟合" data-badge="TRPL" data-desc="对数坐标时间分辨光致发光衰减的双指数拟合与残差诊断。" hidden markdown>

![TRPL 双指数衰减拟合](assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[光谱与二维图谱手册 →](user_manual/spectra_maps.md)
[VBF 引擎架构 →](developer/vbf_engine.md)
[实时体验 ↑](#sv-workbench){ data-sv-wb-jump="spectra" }
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 70ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="native-vendor-formats-series" class="sv-card__title">原生仪器格式与光谱序列</h3>
<span class="sv-card__badge">非破坏性</span>
</div>
<p class="sv-card__desc">直接二进制导入并自动提取仪器元数据，支持非破坏性预处理、二维序列热图以及三维光谱带视图。</p>
<div class="sv-chip-row">
<span class="sv-chip">.wdf</span>
<span class="sv-chip">.ngs/.ngc</span>
<span class="sv-chip">.l6s/.l6m</span>
<span class="sv-chip">.spc</span>
<span class="sv-chip">.dat</span>
<span class="sv-chip">.txt/.csv</span>
<span class="sv-chip">.xlsx</span>
</div>
<div class="sv-switch" role="tablist" aria-label="光谱序列视图">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-series-heat" id="sv-tab-series-heat" data-sv-tab-target="sv-series-heat">二维热图</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-series-3d" id="sv-tab-series-3d" tabindex="-1" data-sv-tab-target="sv-series-3d">三维光谱带</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-series-heat" aria-labelledby="sv-tab-series-heat" data-title="二维序列热图模式" data-badge="SpectraViewer" data-desc="以连续二维强度热图展示随温度变化的 InGaN 光致发光光谱序列。" markdown>

![二维序列热图模式](assets/visualization/spectra_heatmap_mode.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-series-3d" aria-labelledby="sv-tab-series-3d" data-title="三维光谱带视图" data-badge="3D 视图" data-desc="变温 InGaN 光致发光光谱的交互式三维带状可视化。" hidden markdown>

![三维光谱带视图](assets/visualization/spectra_3d_view.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[支持的数据格式 →](user_manual/supported_data.md)
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="hyperspectral-wafer-rgb-live-maps" class="sv-card__title">高光谱、晶圆与 RGB 实时图谱</h3>
<span class="sv-card__badge">实时计算</span>
</div>
<p class="sv-card__desc">支持二维材料薄片与 200 mm 晶圆的空间峰位分析，具备阈值掩膜、插值等高线、内嵌统计与可拖拽 RGB 积分窗口。</p>
<div class="sv-switch" role="tablist" aria-label="空间成像模式">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-map-rgb" id="sv-tab-map-rgb" data-sv-tab-target="sv-map-rgb">RGB 实时图谱</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-wafer" id="sv-tab-map-wafer" tabindex="-1" data-sv-tab-target="sv-map-wafer">200 mm 晶圆</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-mask" id="sv-tab-map-mask" tabindex="-1" data-sv-tab-target="sv-map-mask">掩膜二维图</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-map-rgb" aria-labelledby="sv-tab-map-rgb" data-title="多通道 RGB Live Maps" data-badge="Live Maps" data-desc="由可拖拽光谱积分窗口实时计算的红、蓝、绿通道分布图及强度比值图。" markdown>

![多通道 RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-wafer" aria-labelledby="sv-tab-map-wafer" data-title="200 mm 晶圆图与统计" data-badge="Wafer Map" data-desc="200 mm 硅晶圆空间峰位分布图，包含插值等高线、测量点标记与内嵌统计摘要。" hidden markdown>

![200 mm 晶圆图与统计](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-mask" aria-labelledby="sv-tab-map-mask" data-title="阈值掩膜二维图谱" data-badge="2D Map" data-desc="通过交互式阈值掩膜过滤无效背景后保留的高光谱活性区域。" hidden markdown>

![阈值掩膜二维图谱](assets/visualization/map_2d_masked_area.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[二维图谱 Python API →](api/2dmap.md)
[实时体验 ↑](#sv-workbench){ data-sv-wb-jump="maps" }
</div>
</article>

<article class="sv-card" data-sv-reveal style="--sv-reveal-delay: 170ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="multivariate-analysis-pca-nmf" class="sv-card__title">多元分析 (PCA &amp; NMF)</h3>
<span class="sv-card__badge">MVA</span>
</div>
<p class="sv-card__desc">在 <strong>光谱</strong> 与 <strong>二维图谱</strong> 工作区中内置基于 SVD 的 <strong>PCA</strong> 与 <strong>NMF</strong> 端元解混，提供碎石图、载荷谱、空间得分热图与残差分析。</p>
<div class="sv-chip-row">
<span class="sv-chip">SVD PCA</span>
<span class="sv-chip">NMF 解混</span>
<span class="sv-chip">得分热图</span>
<span class="sv-chip">残差分析</span>
</div>
</div>
<div class="sv-card__stage sv-card__stage--dark" markdown>
<div class="sv-stage-panel sv-zoomable" data-title="MVA 总览仪表板 (PCA)" data-badge="PCA &amp; NMF" data-desc="MoS2 高光谱图谱的 SVD 主成分分析结果：碎石图、载荷谱、PC1 空间热图与得分散点图。" markdown>

![MVA 总览仪表板](assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[MVA 用户手册 →](user_manual/mva.md)
[MVA 内部机制 →](developer/mva.md)
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-graphs" markdown>
<div class="sv-split" data-sv-tabs markdown>

<div class="sv-split__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">图表工作区</span>

## 发表级科研图表 { #publication-ready-graphs }

<p class="sv-subtitle">专为学术论文与实验报告设计的 MDI 绘图工作区——实时切换期刊预设、编排多面板组合图，并导出清晰的矢量或高 DPI 位图。</p>

<ul class="sv-feature-list">
<li><strong>20 种原生图表样式</strong> — 散点、箱线、小提琴、瀑布、等高线、晶圆图、二维图谱、相关矩阵、KDE、ECDF 等</li>
<li><strong>10 套期刊风格预设</strong> — Nature、Minimal、Classic Serif 与灰度印刷模式实时预览</li>
<li><strong>精密坐标轴与排版</strong> — 双轴、断轴、局部放大插图、标注与撤销/重做历史记录</li>
<li><strong>可复现导出</strong> — 直接从内存拟合结果导出 PNG、TIFF、SVG、PDF 与 EPS（最高 1200 DPI）</li>
</ul>

<div class="sv-split__actions" markdown>
[浏览全部 40 幅原生图表](data_visualization.md){ .sv-btn .sv-btn--surface-primary }
[图表指南 →](user_manual/graphs.md){ .sv-btn .sv-btn--surface-secondary }
[实时体验 ↑](#sv-workbench){ .sv-btn .sv-btn--surface-secondary data-sv-wb-jump="graphs" }
</div>
</div>

<div class="sv-spotlight-frame" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-spotlight-frame__bar">
<div class="sv-switch" role="tablist" aria-label="发表级图表示例">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-g-presets" id="sv-tab-g-presets" data-sv-tab-target="sv-g-presets">多面板排版</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-twin" id="sv-tab-g-twin" tabindex="-1" data-sv-tab-target="sv-g-twin">双轴对数</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-inset" id="sv-tab-g-inset" tabindex="-1" data-sv-tab-target="sv-g-inset">标注与插图</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-corr" id="sv-tab-g-corr" tabindex="-1" data-sv-tab-target="sv-g-corr">相关矩阵</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-waterfall" id="sv-tab-g-waterfall" tabindex="-1" data-sv-tab-target="sv-g-waterfall">瀑布图</button>
</div>
</div>
<div class="sv-spotlight-frame__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-g-presets" aria-labelledby="sv-tab-g-presets" data-title="多面板组合器与风格预设" data-badge="Multi-Panel" data-desc="对比 Nature、Minimal、Classic Serif 与灰度印刷预设的发表级多面板排版。" markdown>

![多面板组合器与风格预设](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-twin" aria-labelledby="sv-tab-g-twin" data-title="双 Y 轴与对数刻度" data-badge="Twin Axes" data-desc="在同一发表级图框内结合线性与对数刻度的双纵轴科学图表。" hidden markdown>

![双 Y 轴与对数刻度](assets/visualization/graph_custom_twin_log.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-inset" aria-labelledby="sv-tab-g-inset" data-title="标注与局部放大插图" data-badge="Inset" data-desc="精细引线标注搭配交互式局部放大插图区域。" hidden markdown>

![标注与局部放大插图](assets/visualization/graph_custom_annotations_inset.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-corr" aria-labelledby="sv-tab-g-corr" data-title="相关性矩阵" data-badge="corr_matrix" data-desc="直接基于拟合光谱参数计算的带标注多元相关性矩阵。" hidden markdown>

![相关性矩阵](assets/visualization/graph_corr_matrix.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-waterfall" aria-labelledby="sv-tab-g-waterfall" data-title="瀑布图" data-badge="waterfall" data-desc="清晰对比不同工艺条件下光谱轮廓变化的偏移瀑布图。" hidden markdown>

![瀑布图](assets/visualization/graph_waterfall.png){ loading=lazy decoding=async }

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
<span>MCP 服务器 · 127.0.0.1:8765/mcp</span>
</span>
<button type="button" class="sv-trace__pause" aria-label="暂停轨迹动画" aria-pressed="false" data-label-pause="暂停轨迹动画" data-label-play="播放轨迹动画">
<svg class="sv-icon-pause" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-icon-play" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
</div>
<div class="sv-trace__body" markdown>
<div class="sv-trace__prompt">
<span class="sv-trace__prompt-label">指令</span>
“对 200 mm 晶圆上的 MoS₂ E¹₂g 与 A₁g 峰执行批量拟合，并绘制分区箱线图。”
</div>
<div class="sv-trace__steps">
<div class="sv-trace__step is-active">
<span class="sv-trace__tag sv-trace__tag--inspect">Inspect</span>
<div class="sv-trace__cmd"><code>detect_peaks(range=[360, 430])</code><span>p95 图谱扫描 · 定位 2 个拉曼模</span></div>
<span class="sv-trace__ms">42 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--fit">Fit</span>
<div class="sv-trace__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 条光谱收敛 · VBF Engine</span></div>
<span class="sv-trace__ms">312 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--map">Map</span>
<div class="sv-trace__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>已计算 200 mm 晶圆统计量</span></div>
<span class="sv-trace__ms">88 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--plot">Plot</span>
<div class="sv-trace__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>内存直通发布至图表工作区</span></div>
<span class="sv-trace__ms">64 ms</span>
</div>
</div>
<div class="sv-trace__result" markdown>
<div class="sv-trace__thumb sv-zoomable" data-title="200 mm 晶圆图与统计" data-badge="MCP 结果" data-desc="通过 MCP 工具由 SPECTROview 原生引擎直接生成。" markdown>

![200 mm 晶圆图结果](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-trace__result-text">
<strong>✓ ok: true · 平均 R² = 0.996</strong>
<span>无需导出 CSV，直接在 SPECTROview 实时引擎中执行并推送至图表工作区。</span>
</div>
</div>
</div>
</div>

<div class="sv-split__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">AI 辅助光谱分析</span>

## AI 辅助光谱分析 { #ai-assisted-spectroscopy }

<p class="sv-subtitle">通过可选的内置 AI 对话以自然语言操控光谱、二维图谱与图表工作区，或借助本地 Model Context Protocol (MCP) 服务器连接外部 AI 智能体。</p>

<ul class="sv-feature-list">
<li><strong>内置 AI 对话</strong> — 支持本地隐私模型 <strong>Ollama</strong> 及主流云端 LLM（OpenAI、Anthropic、Gemini、DeepSeek、Mistral 与自定义端点）</li>
<li><strong>统一 MCP 工具目录</strong> — 本地环回 HTTP 提供 <strong>74 个类型化工具</strong>、11 个只读资源与 3 个工作流提示词</li>
<li><strong>个性化 AI 技能</strong> — 注入实验室拟合规范并按需检索本地 CSV/JSON 参考数据库</li>
<li><strong>外部 AI 客户端</strong> — 一条命令接入 Claude Code、Claude Desktop、Cursor、VS Code 或 Antigravity</li>
</ul>

<div class="sv-split__actions" markdown>
[AI 对话](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[MCP 工具](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[AI 技能](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-quickstart" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">数秒即可开始</span>

## 快速开始 { #quick-start }

<p class="sv-subtitle">免配置 Python 环境直接运行跨平台桌面应用，或从 PyPI 安装可编程的 Python 包。</p>
</div>

<div class="sv-quickstart" markdown>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-qs-card__title">桌面应用（推荐）</h3>
<p class="sv-qs-card__desc">从 GitHub Releases 下载预编译原生安装包，无需安装 Python 环境。</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code>（自动更新）或 <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code>（M1 及以上）</span></li>
<li><strong>Linux</strong><span><code>.deb</code>（Ubuntu / Debian）或 <code>.AppImage</code></span></li>
</ul>

<div class="sv-qs-card__footer" markdown>
[前往 Releases 下载](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[安装指南 →](user_manual/installation.md)
</div>
</div>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 70ms;" markdown>
<h3 id="python-package-api" class="sv-qs-card__title">Python 包与 API</h3>
<p class="sv-qs-card__desc">需要 <strong>Python &ge; 3.12</strong>。通过 PyPI 安装以启动桌面端或编排自动化脚本。</p>

<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="已复制">复制</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-qs-card__footer" markdown>
[API 参考 →](api/index.md)
[开发者指南 →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">浏览文档</span>

## 文档中心 { #documentation }

<p class="sv-subtitle">直达分步使用指南、原生可视化图库、底层架构解析与公开 Python API。</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>安装指南</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Windows、macOS 与 Linux 桌面安装包及 PyPI 配置方法。</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>用户手册</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">从数据加载到峰拟合与发表级绘图的完整步骤指南。</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>数据可视化</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">涵盖 20 种样式、10 套预设与 15 组数据集的 40 幅原生图。</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>多元分析</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">基于 SVD 的 PCA 与 NMF 解混及空间得分热图。</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>AI 功能</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">AI 对话、74 个本地 MCP 工具与可复用科研 AI 技能。</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>开发者指南</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">MVVM 架构、SpectraStore 内部机制与 VBF 优化器设计。</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>API 参考</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">覆盖光谱、二维图谱、图表与计算器的编程接口。</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>更新日志</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">最新版本动态、新功能特性、性能优化与问题修复。</span>
</a>

</div>
</section>

<section class="sv-section sv-section--last" id="sec-citation" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">开放科学</span>

## 引用与致谢 { #citation }
</div>

<div class="sv-closing" data-sv-reveal markdown>
<div class="sv-closing__col" markdown>
<h3 id="cite-spectroview" class="sv-closing__title">引用 SPECTROview</h3>
<blockquote class="sv-cite-quote">
Le, Van Hoan. “SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.” <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a>
</blockquote>
<details class="sv-bibtex" markdown>
<summary>BibTeX</summary>
<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="" data-sv-copied="已复制">复制</button>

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
<h3 id="acknowledgements" class="sv-closing__title">致谢</h3>
<p class="sv-closing__text">本工作于 CEA 纳米表征平台 (PFNC) 完成，并获得法国国家研究署 (ANR) “Recherche Technologique de Base” 计划资助。</p>
<div class="sv-closing__links" markdown>
[GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
[PyPI](https://pypi.org/project/spectroview/){ .sv-pill-link }
[发行版](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-pill-link }
[GPL-3.0](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE){ .sv-pill-link }
</div>
</div>
</div>

</section>

</div>
