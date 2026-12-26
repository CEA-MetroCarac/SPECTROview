---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<section class="sv-section" id="sec-workspaces" markdown>

<div class="sv-section-header sv-section-header--center" data-sv-reveal markdown>
<span class="sv-eyebrow">核心平台</span>

## 三大原生工作区，一套统一引擎。 { #workspaces-overview }

<p class="sv-subtitle">从原始仪器二进制文件出发，无缝衔接定量分峰拟合、晶圆空间计量、多元解混与发表级图表排版。</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-spectra" class="sv-card__title">Spectra</h3>
<span class="sv-card__badge">非破坏性</span>
</div>
<p class="sv-card__desc">原生读取厂商二进制格式并自动提取元数据，无损扣基线，支持以二维热图或三维光谱带浏览序列数据。</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Spectra 示例">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-sp-fit" id="sv-tab-sp-fit" data-sv-tab-target="sv-sp-fit">拉曼拟合</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-sp-series" id="sv-tab-sp-series" tabindex="-1" data-sv-tab-target="sv-sp-series">2D &amp; 3D 序列</button>
</div>
<div class="sv-card__meta-links" markdown>
[手册 →](user_manual/spectra_maps.md)
[格式 →](user_manual/supported_data.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="暂停格式动画" aria-pressed="false" data-label-pause="暂停格式动画" data-label-play="恢复格式动画">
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
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-sp-fit" aria-labelledby="sv-tab-sp-fit" data-title="缺陷 CVD 石墨烯 — 基线与 VBF 分峰拟合" data-badge="Spectra" data-desc="荧光基线扣除、洛伦兹多峰拟合（D、G、D'、2D）与残差诊断。" markdown>

![缺陷 CVD 石墨烯拉曼拟合](../assets/home/showcase_spectra_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-sp-series" aria-labelledby="sv-tab-sp-series" data-title="InGaN 变温 PL 光谱序列" data-badge="序列" data-desc="80–320 K InGaN 光致发光序列的二维强度热图与三维光谱带对比。" hidden markdown>

![InGaN PL 二维热图与三维光谱带](../assets/home/showcase_heatmap_3d_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-maps" class="sv-card__title">Maps</h3>
<span class="sv-card__badge">实时更新</span>
</div>
<p class="sv-card__desc">探索二维薄片与 200 mm 晶圆的空间峰位偏移，支持等值线插值、阈值掩膜、统计摘要以及实时 RGB 积分窗口。</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Maps 示例">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-mp-wafer" id="sv-tab-mp-wafer" data-sv-tab-target="sv-mp-wafer">晶圆与薄片</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-mp-rgb" id="sv-tab-mp-rgb" tabindex="-1" data-sv-tab-target="sv-mp-rgb">RGB 实时图谱</button>
</div>
<div class="sv-card__meta-links" markdown>
[Maps API →](api/2dmap.md)
[架构 →](developer/maps.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-mp-wafer" aria-labelledby="sv-tab-mp-wafer" data-title="200 mm 晶圆与掩膜 MoS₂ 图谱" data-badge="Maps" data-desc="200 mm 硅晶圆应力等值线插值图与阈值掩膜 MoS₂ A₁g 峰位热图。" markdown>

![200 mm 硅晶圆与掩膜 MoS2 图谱](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-mp-rgb" aria-labelledby="sv-tab-mp-rgb" data-title="多通道 RGB Live Maps" data-badge="RGB Live" data-desc="直接由光谱积分窗口实时提取的红（E¹₂g）、蓝（A₁g）、绿（Si）空间分布图。" hidden markdown>

![MoS2 多通道 RGB Live Maps](../assets/home/showcase_rgb_live_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-graphs" class="sv-card__title">Graphs</h3>
<span class="sv-card__badge">20 种样式 · 10 套预设</span>
</div>
<p class="sv-card__desc">在独立 MDI 绘图工作区排版发表级多面板图表——双轴、放大插图、比例尺与期刊预设实时预览。</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Graphs 示例">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-gr-panel" id="sv-tab-gr-panel" data-sv-tab-target="sv-gr-panel">多面板排版</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-gr-ui" id="sv-tab-gr-ui" tabindex="-1" data-sv-tab-target="sv-gr-ui">真实对话框</button>
</div>
<div class="sv-card__meta-links" markdown>
[40 张原生图 →](data_visualization.md)
[指南 →](user_manual/graphs.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-gr-panel" aria-labelledby="sv-tab-gr-panel" data-title="多面板发表级排版图" data-badge="Graphs MDI" data-desc="基于 SPECTROview 示例数据生成的四联图：拉曼瀑布图、晶圆分区小提琴图、应力标定曲线与相关性矩阵。" markdown>

![Graphs 多面板发表级排版图](../assets/home/showcase_graphs_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-gr-ui" aria-labelledby="sv-tab-gr-ui" data-title="Customize Graph 对话框（深色模式）" data-badge="真实界面" data-desc="SPECTROview 真实图表自定义对话框，支持坐标范围、对数刻度与断轴设置。" hidden markdown>

![SPECTROview 真实 Customize Graph 对话框](../assets/home/showcase_customize_graph.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-pausable style="--sv-reveal-delay: 180ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="scientific-data-processing" class="sv-card__title">科学数据处理</h3>
<span class="sv-card__badge">PCA &amp; NMF</span>
</div>
<p class="sv-card__desc">在 Spectra 与 Maps 中内置 SVD-PCA 与 NMF 端元解混，一站呈现碎石图、载荷谱、空间得分图与残差。</p>
<div class="sv-card__controls" markdown>
<div class="sv-card__meta-links" markdown>
[MVA 手册 →](user_manual/mva.md)
[MVA 原理 →](developer/mva.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="暂停流水线动画" aria-pressed="false" data-label-pause="暂停流水线动画" data-label-play="恢复流水线动画">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-pipeline">
<span class="sv-pipe-step" style="--step-delay: 0s;">张量</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 2s;">基线</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 4s;">PCA / NMF</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 6s;">导出</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable" data-title="MVA 汇总面板 — SVD PCA（MoS₂ 图谱）" data-badge="MVA" data-desc="MoS₂ 高光谱图谱的主成分分析：碎石图、载荷谱、PC1 空间得分图与散点投影。" markdown>

![MVA 汇总面板 SVD PCA](../assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-fitting" markdown>
<div class="sv-spotlight-split" markdown>

<div class="sv-spotlight__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">光谱拟合</span>

## 向量化批量拟合引擎 { #spectral-fitting }

<p class="sv-subtitle">采用基于解析雅可比矩阵的批量 Levenberg-Marquardt 张量优化器，同步拟合整组序列与高光谱晶圆图谱，彻底告别逐条 Python 循环。</p>

<div class="sv-metrics-row">
<div class="sv-metric"><strong>0.74 s</strong><span>1,520 条图谱</span></div>
<div class="sv-metric"><strong>8</strong><span>解析模型</span></div>
<div class="sv-metric"><strong>0.999</strong><span>平均 R²</span></div>
</div>

<ul class="sv-feature-list">
<li><strong>峰形与衰减模型</strong> — Lorentzian、Gaussian、Pseudo-Voigt、非对称 Gaussian 与 Lorentzian、Fano 以及单/双指数 TRPL</li>
<li><strong>可复用拟合模板</strong> — 锁定参数、关联表达式、设定边界并保存/加载 JSON 拟合配方</li>
<li><strong>无损处理流程</strong> — 实时残差带、噪声估计，随时一键还原原始光谱</li>
</ul>

<div class="sv-actions-inline" markdown>
[VBF 架构 →](developer/vbf_engine.md){ .sv-btn .sv-btn--surface-primary }
[Spectra API →](api/spectra.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

<div class="sv-spotlight-panel" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 80ms;" markdown>
<button type="button" class="sv-demo-toggle" aria-label="暂停收敛动画" aria-pressed="false" data-label-pause="暂停收敛动画" data-label-play="恢复收敛动画">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-spotlight-panel__bar">
<div class="sv-switch" role="tablist" aria-label="光谱拟合视图">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-fit-mos2" id="sv-tab-fit-mos2" data-sv-tab-target="sv-fit-mos2">MoS₂ / Si 堆叠</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-trpl" id="sv-tab-fit-trpl" tabindex="-1" data-sv-tab-target="sv-fit-trpl">TRPL 衰减</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-ui" id="sv-tab-fit-ui" tabindex="-1" data-sv-tab-target="sv-fit-ui">拟合建模面板</button>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-fit-mos2" aria-labelledby="sv-tab-fit-mos2" data-title="MoS₂ / Si 堆叠 VBF 拟合" data-badge="VBF Engine" data-desc="三条 MoS₂/Si 像元光谱同步洛伦兹分峰拟合，平均 R² = 0.999。" markdown>

![MoS2 与 Si 堆叠 VBF 拟合](../assets/home/hero_spectra.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-trpl" aria-labelledby="sv-tab-fit-trpl" data-title="钙钛矿 TRPL 双指数衰减拟合" data-badge="TRPL" data-desc="对数坐标光子计数衰减曲线，分离快寿命 (τ₁) 与慢寿命 (τ₂) 并显示加权残差。" hidden markdown>

![钙钛矿 TRPL 双指数衰减拟合](../assets/home/showcase_trpl_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-ui" aria-labelledby="sv-tab-fit-ui" data-title="真实 Fit Model Builder（深色模式）" data-badge="真实界面" data-desc="SPECTROview 原生拟合建模面板，支持硅峰校准、基线扣除、参数表与 JSON 配方加载。" hidden markdown>

![SPECTROview 真实 Fit Model Builder 界面](../assets/home/showcase_fit_builder.png){ loading=lazy decoding=async }

</div>
<div class="sv-telemetry" aria-hidden="true">
<div class="sv-telemetry__row">
<span>VBF 张量批处理 · (1520, 480)</span>
<strong>1,520 / 1,520 · 0.74 s · R² = 0.999</strong>
</div>
<div class="sv-telemetry__track"><div class="sv-telemetry__fill"></div></div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-spotlight-split sv-spotlight-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-tabs data-sv-reveal markdown>
<button type="button" class="sv-demo-toggle" aria-label="暂停追踪动画" aria-pressed="false" data-label-pause="暂停追踪动画" data-label-play="恢复追踪动画">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-trace__chrome">
<div class="sv-switch" role="tablist" aria-label="AI 工作流视图">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-ai-trace-pane" id="sv-tab-ai-trace" data-sv-tab-target="sv-ai-trace-pane">MCP 追踪</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-ai-chat-pane" id="sv-tab-ai-chat" tabindex="-1" data-sv-tab-target="sv-ai-chat-pane">AI 对话与技能</button>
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
<span class="sv-ledger__cmd"><code>detect_peaks(range=[360, 430])</code><span>p95 图谱扫描 · 定位 2 个拉曼模式</span></span>
<span class="sv-ledger__ms">42 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "converged": "49/49", "mean_r2": 0.9962, "engine": "VBF-LM"}' data-timing="run_batch_fit_workflow · 312 ms total (tensorize: 18 ms, solve: 281 ms)">
<span class="sv-ledger__tag sv-ledger__tag--fit">Fit</span>
<span class="sv-ledger__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 条晶圆光谱收敛</span></span>
<span class="sv-ledger__ms">312 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "param": "Si_Position_cm1", "mean": 519.83, "sigma": 0.23, "zones": 3}' data-timing="get_map_heatmap · 88 ms total (interp: 64 ms, stats: 24 ms)">
<span class="sv-ledger__tag sv-ledger__tag--map">Map</span>
<span class="sv-ledger__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>已计算 200 mm 晶圆统计</span></span>
<span class="sv-ledger__ms">88 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "graph_id": 7, "style": "wafer", "preset": "Nature", "in_memory": true}' data-timing="plot_graph · 64 ms total (render: 52 ms, publish: 12 ms)">
<span class="sv-ledger__tag sv-ledger__tag--plot">Plot</span>
<span class="sv-ledger__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>内存直推至 Graphs MDI</span></span>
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
按实验室规范拟合 200 mm 硅晶圆应力图谱，并突出中心区域的峰位偏移。
</div>
<div class="sv-chat-bubble sv-chat-bubble--assistant">
<span class="sv-skill-pill">✓ Skill · si-wafer-metrology.md</span>
<div>已完成 <strong>49/49</strong> 条光谱洛伦兹 VBF 拟合（<strong>平均 R² = 0.996</strong>）。Si 峰位均值 <strong>519.83 ± 0.23 cm⁻¹</strong>，结果已推送至 Graphs。</div>
</div>
<div class="sv-chat-media sv-zoomable" data-title="200 mm 硅晶圆与 MoS₂ 输出结果" data-badge="AI 结果" data-desc="由 SPECTROview 原生引擎在内存中直接生成的空间结果。" markdown>

![200 mm 硅晶圆与 MoS2 图谱输出](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
</div>
</div>
</div>

<div class="sv-spotlight__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">AI 功能</span>

## AI 辅助光谱分析 { #ai-assisted-spectroscopy }

<p class="sv-subtitle">通过可选内置 AI 对话以自然语言操作 Spectra、Maps 与 Graphs，或将外部智能体接入本地 MCP 服务器直接驱动桌面引擎。</p>

<ul class="sv-feature-list">
<li><strong>AI 对话</strong> — 支持本地隐私模型 <strong>Ollama</strong> 或云端大模型（OpenAI、Anthropic、Gemini、DeepSeek、Mistral）</li>
<li><strong>74 个 MCP 工具</strong> — 提供强类型桌面操作、11 项只读资源与 3 套工作流提示词</li>
<li><strong>AI 技能</strong> — 按需注入实验室拟合规范与本地 CSV/JSON 参考数据库</li>
<li><strong>零 CSV 往返</strong> — 直接在内存数组上运算并将成图推送至 Graphs MDI</li>
</ul>

<div class="sv-actions-inline" markdown>
[AI 对话](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[MCP 工具](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[AI 技能](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-dev" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">开发者体验</span>

## 数秒即可启动 { #quick-start }

<p class="sv-subtitle">安装跨平台原生桌面应用无需配置 Python，或直接通过 PyPI 编写自动化光谱分析脚本。</p>
</div>

<div class="sv-dev-grid" markdown>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-dev-card__title">桌面应用（推荐）</h3>
<p class="sv-dev-card__desc">来自 GitHub Releases 的预构建原生安装包——开箱即用，无需 Python 环境。</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code>（自动更新）或 <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code>（M1 及更新机型）</span></li>
<li><strong>Linux</strong><span><code>.deb</code>（Ubuntu / Debian）或 <code>.AppImage</code></span></li>
</ul>

<div class="sv-dev-card__footer" markdown>
[下载安装包](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[安装指南 →](user_manual/installation.md)
</div>
</div>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<h3 id="python-package-api" class="sv-dev-card__title">Python 包与 API</h3>
<p class="sv-dev-card__desc">需要 <strong>Python &ge; 3.12</strong>。安装后可直接启动桌面端或自动化拟合与绘图。</p>

<div class="sv-cmd-box sv-cmd-box--prompt" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="已复制">复制</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-dev-card__footer" markdown>
[API 参考 →](api/index.md)
[开发者指南 →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section sv-section--tight" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">浏览文档</span>

## 文档中心 { #documentation }

<p class="sv-subtitle">分步教程、40 张原生图库示例、MVVM 架构剖析与完整的 Python API 文档。</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>安装指南</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Windows、macOS 与 Linux 安装包以及 PyPI 配置。</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>用户手册</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">从数据加载、分峰拟合到发表级排版的完整教程。</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>数据可视化</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">涵盖 20 种绘图样式、10 套预设与 15 组数据的 40 张原生图。</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>多元分析</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">SVD-PCA 与 NMF 端元解混及空间得分热图。</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>AI 功能</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">AI 对话、74 个本地 MCP 工具与可复用科学技能。</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>开发者指南</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">MVVM 架构、SpectraStore 内核与 VBF 优化器设计。</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>API 参考</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">面向光谱、二维图谱、图表与计算器的编程模块。</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>更新日志</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">最新版本发布记录、性能提升与问题修复。</span>
</a>

</div>
</section>

<section class="sv-eco" id="sec-ecosystem" data-sv-reveal markdown>
<div class="sv-eco__grid" aria-hidden="true"></div>
<canvas class="sv-eco__canvas" aria-hidden="true"></canvas>
<div class="sv-eco__orbs" aria-hidden="true"><span></span><span></span><span></span></div>

<div class="sv-eco__content" markdown>
<span class="sv-eyebrow">开放科学 · GPL-3.0</span>

## 开源光谱分析生态 { #citation }

<p class="sv-eco__text">由法国 CEA 纳米表征平台（PFNC）开发，获法国国家研究署（ANR）“Recherche Technologique de Base”计划资助。发表于 <em>SoftwareX</em> 35（2026）。</p>

<div class="sv-eco__cta-grid" markdown>
[访问 GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-btn .sv-btn--primary }
[用户手册](user_manual/index.md){ .sv-btn .sv-btn--secondary }
[40 张原生图](data_visualization.md){ .sv-btn .sv-btn--secondary }
[SoftwareX 2026 DOI](https://doi.org/10.1016/j.softx.2026.102862){ .sv-btn .sv-btn--secondary }
</div>

<details class="sv-bibtex" markdown>
<summary>引用 SPECTROview（BibTeX）</summary>
<div class="sv-bibtex-wrap" markdown>
<p class="sv-cite-line">Le, Van Hoan. “SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.” <em>SoftwareX</em> 35（2026 年 9 月）: 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a></p>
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
</div>
</details>
</div>
</section>

</div>
