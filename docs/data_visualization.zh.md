---
hide:
  - navigation
  - toc
---

# 数据可视化 { #data-visualization }

<div class="viz-hero" markdown>

浏览 **SPECTROview** 的完整可视化画廊——涵盖单条与叠加一维光谱、高光谱二维图谱，以及 **图表**（Graphs）工作区中全部 **20 种出版级绘图样式**。

<div class="viz-stats">
  <span class="viz-stat">3 个工作区</span>
  <span class="viz-stat">20 种图表样式</span>
  <span class="viz-stat">10 种样式预设</span>
  <span class="viz-stat">点击图片放大查看</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-maps-workspaces">光谱与二维图谱</a>
  <a class="viz-jump-pill" href="#graph-workspace">图表工作区（20 种样式）</a>
  <a class="viz-jump-pill" href="#built-in-style-presets-themes">样式预设与主题</a>
</div>

</div>

---

## 光谱与二维图谱工作区 { #spectra-maps-workspaces }

**光谱**（Spectra）与 **二维图谱**（Maps）工作区融合了交互式一维曲线分析、多光谱叠加、实时光谱范围框选、二维强度热图以及大型高光谱数据的空间映射能力。

### 单光谱与叠加光谱 { #single-overlaid-spectra }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![带 RGB 范围选框的单条光谱](user_manual_images/Spectra_Maps/rgb_spectra_bracketing.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">单光谱与 RGB 范围选框</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">单条拉曼光谱配备可拖动的红、蓝、绿三个光谱区间选择器，实时驱动 <strong>实时图谱</strong>（Live Maps）面板联动更新。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9653;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_single_fit.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">单光谱拟合与基线扣除</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">展示单条光谱的分峰拟合结果，包含原始曲线、扣除的基线、各独立峰分量、总拟合曲线及残差曲线。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![多条光谱叠加显示](user_manual_images/Spectra_Maps/spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">多光谱叠加显示</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">同时叠加显示多条选中的图谱光谱，支持垂直偏移滑块、自动图例标签和深色主题渲染。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![渐变配色光谱序列叠加](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer_0.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">光谱序列叠加</div>
<span class="viz-badge">序列</span>
</div>
<p class="viz-card__desc">使用连续渐变色带绘制有序的偏振旋转光谱序列，直观呈现强度随测量步骤的变化趋势。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![原始光谱与归一化光谱对比](user_manual_images/Spectra_Maps/ex_normalization.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">原始与归一化光谱对比</div>
<span class="viz-badge">归一化</span>
</div>
<p class="viz-card__desc">并排无损对比原始强度曲线（左）与峰值归一化光谱（右），便于观察细微的峰位移动。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![光谱序列二维强度热图](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">二维强度热图模式</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">在 SpectraViewer 中直接从光谱序列生成连续二维强度图谱，支持 Y 轴文件名参数解析和平滑插值。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![RGB 实时光谱变化曲线](user_manual_images/Spectra_Maps/rgb_live_spectra.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">RGB 实时光谱变化曲线</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">三条同步联动的一维变化曲线，实时追踪红、蓝、绿三个光谱区间内所选光谱序列的积分强度。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9633;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_3d_view.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">交互式 3D 光谱视图</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">交互式三维带状视图呈现光谱轴（X）、序列索引或解析参数（Y）与强度（Z），支持自由旋转视角。</p>
</div>
</div>

</div>

### 二维光谱图谱 { #2d-spectral-maps }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![二维图谱工作区总览](paper/fig2.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">二维图谱工作区总览</div>
<span class="viz-badge">Maps Workspace</span>
</div>
<p class="viz-card__desc">完整的高光谱分析界面，联动 MoS<sub>2</sub> 拉曼光谱叠加视图、VBF 拟合模型构建器与交互式二维振幅热图。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MapViewer 二维空间热图](user_manual_images/Spectra_Maps/heatmap.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">二维空间热图</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">高分辨率二维空间热图，展示光栅扫描网格上的积分光谱强度或任意已拟合的峰参数。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![掩膜过滤后的二维参数图](user_manual_images/Spectra_Maps/masked_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">掩膜二维参数图</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">通过数值阈值掩膜滤除背景衬底像素，在拟合面积热图中精准隔离目标 MoS<sub>2</sub> 薄片区域。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![多通道 RGB 实时图谱](user_manual_images/Spectra_Maps/rgb_live_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">多通道 RGB 实时图谱</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">并排显示红、蓝、绿三通道二维空间热图，在拉曼光谱上拖动区间选框时立即同步刷新。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9472;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/maps_1d_profile.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">一维线扫描 / 剖面图</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">自动检测共线坐标并将实时图谱切换为沿 X、Y 或距离方向的一维叠加剖面曲线，支持可选归一化。</p>
</div>
</div>

</div>

---

## 图表工作区 { #graph-workspace }

**图表**工作区提供 **20 种内置绘图样式**，由桌面界面、公开 Python API（`spectroview.api.graphs`）和 MCP 工具共享同一套渲染后端。以下所有样式均与 `spectroview/model/graphs/plot_registry.py` 中的权威注册表严格对应。

<div class="viz-grid" markdown>

<div class="viz-card viz-card--featured" markdown>
<div class="viz-card__media" markdown>

![图表工作区多图展示](paper/fig6.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">图表工作区多图展示</div>
<span class="viz-badge">MDI Workspace</span>
</div>
<p class="viz-card__desc">多个交互式 MDI 图表窗口——包括箱线图、晶圆图、直方图、点图和散点图——支持动态过滤、统一样式配置与出版级导出。</p>
</div>
</div>

</div>

### 标准与 XY 图表 { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9679;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_point.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">点图</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">统计点图，显示均值标记及可选的 CI95、SD 或 SEM 误差棒，支持分组偏移和连线。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8943;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">散点图</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">展示独立的 (X, Y) 观测点，支持分类 Z 分组着色、多 Y 系列、独立标记样式与双轴叠加。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9585;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">折线图</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">连续折线图，支持多 Y 系列、Z 分组着色、多种线型以及可选的误差带或误差棒。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9702;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">折线 + 散点</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">结合连线与离散数据点标记，非常适合校准曲线、有序数据序列和多组曲线对比。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9605;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_bar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">柱状图</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">支持分组、堆叠、垂直或水平布局的柱状图，可调节柱宽、透明度与统计误差棒。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9496;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_step.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">阶梯图</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">分段常数阶梯图，支持对齐模式（<code>pre</code>、<code>mid</code>、<code>post</code>）和可选填充，适用于分箱光谱或阈值曲线。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9532;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_errorbar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">误差棒图</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">支持显式数值 <code>yerr</code>/<code>xerr</code> 不确定度列或自动聚合的 SD、SEM、CI95 误差棒。</p>
</div>
</div>

</div>

### 统计与分布图表 { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_box.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">箱线图</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">按 X 分类和可选 Z 分组展示五数概括统计特征，支持凹口显示和离群点开关。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9671;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_violin.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">小提琴图</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">沿 X 类别绘制核密度平滑分布曲线，支持 Z 分组着色并内嵌四分位数箱体标记。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9607;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_histogram.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">直方图</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">单变量 X 分布直方图，支持自定义分箱数、分组着色、KDE 曲线叠加、阶梯轮廓、密度、堆叠和累积模式。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8767;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_kde.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">核密度图 (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">平滑的单变量核密度估计曲线，支持分组着色、带宽倍率调节和面积填充。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8721;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_ecdf.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">经验累积分布 (ECDF)</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">精确且无需分箱的经验累积分布函数，支持互补视图（1 &minus; F(x)）和 Z 分组对比。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8942;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_strip.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">条带散点图</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">采用确定性水平抖动与可选 Z 分组错位的分类观测图，直观暴露原始样本分布。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9638;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_hist2d.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">二维直方图</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">矩形或六边形（hexbin）二维高密度直方图，专为大型双变量 (X, Y) 数据集设计，避免散点严重重叠。</p>
</div>
</div>

</div>

### 光谱与多元分析图表 { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8599;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_trendline.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">趋势线</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">散点图叠加多项式回归拟合（1–10 阶），支持锚点约束、解析 95% 置信区间带以及实时拟合方程框。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8779;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_waterfall.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">瀑布图</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">将宽表多 Y 列或长表 Z 分组光谱按垂直偏移堆叠展示，支持自动或自定义间距及可选填充。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9641;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_corr_matrix.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title"><strong>相关矩阵</strong> (Correlation Matrix)</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">带数值标注的相关系数热图（Pearson、Spearman 或 Kendall），适用于所选 Y 列或全部数值列。</p>
</div>
</div>

</div>

### 空间与映射图表 { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9673;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_wafer.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">晶圆图</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">圆形半导体晶圆空间热图，支持自定义直径（mm）、线性/对数/居中色阶以及统计摘要叠加显示。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_2dmap.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">二维图谱</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">基于唯一 (X, Y) 网格坐标与 Z 着色的规则二维热图，支持双线性插值平滑和发散色带。</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9678;</span>
<span class="viz-placeholder__label">截图待补充</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_contour.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">等高线图</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">填充或线条等高线图，同时支持规则网格和不规则离散 (X, Y, Z) 坐标点及可选等值线标签。</p>
</div>
</div>

</div>

---

## 内置样式预设与主题 { #built-in-style-presets-themes }

图表工作区中的每幅图都可通过 `spectroview/model/graphs/style_presets.py` 定义的 **10 种内置样式预设**一键切换外观，保持视觉样式与数据绑定、标注完全解耦。

| 预设名称 | 主题 | 配色方案 | 说明 |
|---|---|---|---|
| `spectroview_light` | 浅色 | `default` | SPECTROview 默认清晰浅色分析样式。 |
| `spectroview_dark` | 深色 | `tol_bright` | 深色主题，搭配淡点状网格和 Tol Bright 配色。 |
| `publication` | 浅色 | `publication_nature` | 期刊出版级浅色样式，内向主次刻度与 Nature 风格配色。 |
| `minimal` | 浅色 | `tol_muted` | 极简去顶右边框样式，搭配柔和网格、无框图例和 Tol Muted。 |
| `classic_scientific` | 浅色 | `Dark2` | 经典衬线教材/APS 学术风格，全边框内向刻度与 Dark2 配色。 |
| `presentation` | 浅色 | `tol_bright` | 高可读性演示文稿样式，大字号、粗线条与明亮配色。 |
| `high_contrast` | 浅色 | `high_contrast` | 无障碍高对比度样式，加粗坐标轴与鲜明配色。 |
| `grayscale` | 浅色 | `grayscale` | 适合黑白印刷的灰度样式，衬线字体与亮度区分灰阶。 |
| `colorblind_safe` | 浅色 | `okabe_ito` | 色盲友好的 Okabe-Ito 配色方案与清爽网格。 |
| `dark_presentation` | 深色 | `okabe_ito` | 深色背景高可读性演示样式，搭配 Okabe-Ito 配色。 |

如需详细操作步骤与脚本示例，请参阅：

- [光谱与二维图谱工作区](user_manual/spectra_maps.md) — 交互式视图、归一化、热图模式、3D 视图和实时图谱。
- [图表工作区](user_manual/graphs.md) — 图表自定义对话框、样式模板、数据筛选和统计公式。
- [API 参考：数据可视化（图表）](api/graphs.md) — 通过 `spectroview.api.graphs` 以编程方式生成全部 20 种样式。
