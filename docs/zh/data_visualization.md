---
hide:
  - navigation
  - toc
---

# 数据可视化 { #data-visualization }

<div class="viz-hero" markdown>

探索 **SPECTROview** 的完整视觉展示 — 基于专用的可复现合成科研数据集，以及直接从 **Spectra Viewer**、**Map Viewer** 和 **Graph Workspace** 原生渲染引擎导出的 **40 张高质量图表**。

<div class="viz-stats">
  <span class="viz-stat">3 个工作区</span>
  <span class="viz-stat">40 张原生图表</span>
  <span class="viz-stat">20 种图表样式</span>
  <span class="viz-stat">10 种样式预设</span>
  <span class="viz-stat">15 组专用数据集</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-viewer">光谱查看器 (8)</a>
  <a class="viz-jump-pill" href="#map-viewer">图谱查看器 (8)</a>
  <a class="viz-jump-pill" href="#graph-workspace">图表工作区 (20 种)</a>
  <a class="viz-jump-pill" href="#advanced-customization-style-presets">高级定制与预设</a>
  <a class="viz-jump-pill" href="#dedicated-datasets-coverage-matrix">数据集与覆盖矩阵</a>
</div>

</div>

---

## 光谱查看器 { #spectra-viewer }

**光谱查看器** (`VSpectraViewer`) 支持交互式一维查看、多光谱叠加、非破坏性峰值归一化、对数坐标、基线与 VBF 分峰拟合叠加、基于文件名标记的系列色条、二维强度热图、三维光谱丝带以及实时 RGB 区间曲线 (`VLiveMaps`)。以下每张图均由 **SPECTROview** 使用 `docs/assets/datasets/spectra/` 下的专用数据集原生渲染。

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![带 RGB 区间框选的应变 MoS2/Si 拉曼光谱](../assets/visualization/spectra_single_raman_brackets.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">单光谱与 RGB 区间框选</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">应变 MoS<sub>2</sub>/Si 异质结构拉曼光谱（E<sub>2g</sub><sup>1</sup>、A<sub>1g</sub>、2LA(M) 与 Si 峰），配合可拖动的红、蓝、绿积分窗口实时驱动 Live Maps。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt)</div>
<div class="viz-card__meta-item">**配置：** Light Mode · R [374–394], B [396–416], G [510–532] cm<sup>−1</sup></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![含 arPLS 基线、VBF 拟合与残差的缺陷 CVD 石墨烯拉曼光谱](../assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">基线、VBF 拟合与残差</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">具有强荧光背景的缺陷 CVD 石墨烯拉曼光谱，同时显示 arPLS 基线、四个重叠分峰（D、G、D'、2D）、拟合残差曲线及检测到的噪声水平（R<sup>2</sup> = 0.9971）。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>raw</code>, <code>bestfit</code>, <code>bestfit_colorful</code>, <code>show_peak_label</code>, <code>residual</code>, <code>noise_level</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![对数坐标散点样式的钙钛矿双指数 TRPL 衰减](../assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">对数坐标与散点样式（TRPL）</div>
<span class="viz-badge">DecayBiExp</span>
</div>
<p class="viz-card__desc">跨越四个数量级的卤化铅钙钛矿时间分辨光致发光衰减，采用对数 Y 轴与离散点样式显示，并叠加原生 VBF <code>DecayBiExp</code> 拟合（R<sup>2</sup> = 0.9999）。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>xaxis='Time (ns)'</code> · <code>yscale='Log'</code> · <code>plotstyle='dot'</code> · <code>grid=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![带 Y 偏移与色条标记的 InGaN/GaN 量子阱变温 PL 系列](../assets/visualization/spectra_overlay_waterfall_shift.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">多光谱叠加与 Y 轴偏移</div>
<span class="viz-badge">Token Colorbar</span>
</div>
<p class="viz-card__desc">九条 InGaN/GaN 量子阱变温 PL 光谱（80–320 K），通过垂直偏移滑块堆叠展示 Varshni 红移、热展宽以及从文件名自动解析的温度色条。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>DEFAULT_COLORS</code> · <code>slider_y_shift=22</code> · <code>legend_colorbar=True</code>（标记 <code>080K</code>）</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![原始与峰值归一化 InGaN PL 光谱并排对比](../assets/visualization/spectra_normalization_comparison.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">原始与归一化对比</div>
<span class="viz-badge">Normalization</span>
</div>
<p class="viz-card__desc">非破坏性视图级对比：左侧为原始 PL 系列，右侧为峰值归一化曲线，在不修改底层数据的前提下突出局域激子肩峰的红移与猝灭。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>DEFAULT_COLORS</code> · <code>btn_norm=False</code> vs. <code>btn_norm=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![SpectraViewer 二维强度热图模式的 InGaN PL 系列](../assets/visualization/spectra_heatmap_mode.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">二维强度热图模式</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">在 SpectraViewer 内直接由 9 条 PL 光谱合成连续二维强度图，Y 轴温度数值从文件名标记自动解析并平滑插值。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>heatmap=True</code> · <code>heatmap_interp=300</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![SpectraViewer 交互式三维光谱丝带视图](../assets/visualization/spectra_3d_view.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">交互式三维光谱视图</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">由 <code>FastLine3DCollection</code> 驱动的向量化三维视图，以波长为 X、温度为 Y、PL 强度为 Z，支持流畅的鼠标自由旋转。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>view_3d=True</code> · <code>elev=24°</code> · <code>azim=−58°</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![InGaN PL 系列实时 RGB 变化曲线](../assets/visualization/spectra_live_rgb_variation.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">实时 RGB 系列变化曲线</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">三个同步一维面板实时追踪自由激子（红）、局域激子肩峰（蓝）积分强度以及二者的实时 R/B 比值（绿）随温度的演变。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**配置：** R [435–452], B [456–478] nm · G = R/B 比值</div>
</div>
</div>
</div>

</div>

---

## 图谱查看器 { #map-viewer }

**图谱查看器** (`VMapViewer`) 与 **实时图谱** (`VLiveMaps`) 支持规则二维高光谱网格、圆形离散晶圆图、共线一维线扫描剖面、双线性平滑、阈值掩膜、VBF 拟合参数成图、统计信息框及交互式两点剖面叠加。

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 薄片二维积分强度图](../assets/visualization/map_2d_intensity.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">二维空间强度图</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">在真实实验 40 × 38 扫描（15.6 × 14.8 µm，步长 0.4 µm）上的 MoS<sub>2</sub> 光学声子窗口峰值拉曼强度图，启用内置离群值过滤以抑制宇宙射线尖峰并清晰呈现三角形 CVD 薄片。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>2Dmap</code> · <code>Intensity</code> · X [375–415] cm<sup>−1</sup> · <code>jet</code> · 离群值过滤</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 A1g 拟合峰位图](../assets/visualization/map_2d_peak_position.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">拟合峰位分布图</div>
<span class="viz-badge">VBF Map</span>
</div>
<p class="viz-card__desc">真实实验 CVD MoS<sub>2</sub> 薄片上 VBF 拟合的 A<sub>1g</sub> 峰位空间分布（~403.6–404.5 cm<sup>−1</sup>），在掩膜移除衬底像素后清晰显示左侧边缘的轻微蓝移。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>x0_A1g</code> · 掩膜 <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![平滑处理的实验 MoS2 A1g 半高宽分布图](../assets/visualization/map_2d_fwhm_smoothed.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">平滑 FWHM 分布图</div>
<span class="viz-badge">Smoothing</span>
</div>
<p class="viz-card__desc">双线性插值平滑后的 A<sub>1g</sub> 线宽图（~3.8–5.2 cm<sup>−1</sup>），在掩膜移除衬底后展示实验单层薄片内部的局部结晶度变化。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>fwhm_A1g</code> · <code>Smoothing=True</code> · 掩膜 <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![阈值掩膜后的 MoS2 A1g 振幅图](../assets/visualization/map_2d_masked_area.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">阈值掩膜振幅图</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">通过数值阈值掩膜（<code>ampli_A1g &gt; 80</code>）将裸露衬底像素设为透明 NaN，使色彩对比度完全集中于实验 MoS<sub>2</sub> 薄片（80–480 计数）。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**配置：** <code>ampli_A1g</code> · 掩膜 <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![交互式两点选择与叠加截面高度剖面](../assets/visualization/map_2d_selection_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">像素选择与剖面叠加</div>
<span class="viz-badge">Cross-Section</span>
</div>
<p class="viz-card__desc">在二维图谱上选取任意两个像素即可绘出红色高亮框、虚线连接以及位于实验 MoS<sub>2</sub> 薄片横截路径正上方的实时振幅截面曲线。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**配置：** 坐标点 <code>(1760.2, 68.9)</code> 与 <code>(1772.2, 68.9)</code> · 掩膜 <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![含 VBF 峰位与统计框的 200 mm Si 晶圆图（49 点）](../assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">200 mm 晶圆图与统计框</div>
<span class="viz-badge">Wafer_200mm</span>
</div>
<p class="viz-card__desc">将极坐标 49 个测量点（1 + 8 + 16 + 24 布局，与 <code>wafers_NEW.maps</code> 一致）插值到 200 mm 圆形晶圆轮廓上，配备测点标记、默认 <code>jet</code> 色图、径向应力梯度、热滑移热点及统计信息浮框。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>Wafer_200mm</code> · <code>x0_Si</code> · <code>show_stats=True</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 薄片与 Si 衬底多通道二维 RGB 实时图谱](../assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">多通道 RGB 实时图谱</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">在真实 MoS<sub>2</sub> 图谱上拖动 E<sub>2g</sub><sup>1</sup>（红）与 A<sub>1g</sub>（蓝）光谱区间框时，三张空间热图及实时 E<sub>2g</sub><sup>1</sup> / A<sub>1g</sub> 强度比（绿）同步刷新。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**配置：** R [378–392], B [398–412] cm<sup>−1</sup> · G = R/B 比值</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Live Maps 中的一维共线异质结线扫描剖面](../assets/visualization/maps_1d_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">一维线扫描 / 剖面图</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">自动共线检测将 Live Maps 切换至横跨 Si / Si<sub>0.7</sub>Ge<sub>0.3</sub> / 应变 Si 异质结的一维空间剖面，实时显示 Si–Si、Si–Ge 及 R/B 比值。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv)</div>
<div class="viz-card__meta-item">**配置：** R [510–530], B [395–418] cm<sup>−1</sup> · G = R/B 比值</div>
</div>
</div>
</div>

</div>

---

## 图表工作区 { #graph-workspace }

**图表工作区**（Graphs，`VGraph`）提供在 `spectroview/model/graphs/plot_registry.py` 中注册的全部 **20 种图表样式**，桌面界面、Python API（`spectroview.api.graphs`）和 MCP 工具共享同一渲染后端。

### 标准与 XY 图表 { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![点图：按晶圆区域与工艺划分的 Si 峰面积](../assets/visualization/graph_point.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">统计点图展示分组均值与 95% 置信区间误差棒，支持色相错开及连接线以比较各径向区域差异。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>error_bar_type='ci95'</code> · <code>join=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![散点图：Si 拉曼峰位与 FWHM 关系](../assets/visualization/graph_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Scatter</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">按分类 Z 色相（径向区域）着色的单个 (X, Y) 观测点，直观揭示峰位移动与线宽展宽之间的负相关关系。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>scatter_size=42</code> · <code>alpha=0.82</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![折线图：各晶圆槽位 Si 峰位变化](../assets/visualization/graph_line.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">按工艺配方（As-Grown 与 Rapid Anneal）分组的六个晶圆槽位均值趋势线，附带自动计算的 95% 置信区间误差棒。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>error_bar_type='ci95'</code> · <code>DEFAULT_COLORS</code> · <code>line_width=2.0</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![折线 + 散点图：各区域晶圆槽位 Si 线宽](../assets/visualization/graph_line_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line + Scatter</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">结合连线与离散标记点，清晰突出 Center、Mid 和 Edge 区域线宽随槽位的演变规律。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>DEFAULT_COLORS</code> · <code>line_width=1.8</code> · <code>scatter_size=55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![柱状图：按象限和区域统计的平均 Si 振幅](../assets/visualization/graph_bar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Bar</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">分组柱状图对比各晶圆象限和径向区域的平均 Si 拉曼振幅，并叠加 ±1σ 标准差误差棒。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>show_bar_plot_error_bar=True</code> · <code>sd</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![阶梯图：分箱 XRD (0002) 衍射谱](../assets/visualization/graph_step.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Step</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">分段常数阶梯曲线对比退火前后分箱 GaN/AlN/蓝宝石 XRD (0002) 布拉格衍射峰，并带有半透明面积填充。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>step_where='mid'</code> · <code>step_fill=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![误差棒图：含显式 X 和 Y 不确定度的拉曼应力标定](../assets/visualization/graph_errorbar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Error Bar</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">在 Si (100)、Si (111) 与 SiGe 20% 标定序列上同时绘制显式数值误差列 <code>xerr</code> 和 <code>yerr</code>。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>xerr_col</code> 与 <code>yerr_col</code> · <code>connect=True</code></div>
</div>
</div>
</div>

</div>

### 统计与分布图表 { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![箱线图：按象限和区域的 Si FWHM 分布](../assets/visualization/graph_box.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Box</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">带凹口中位数的五数概括对比各象限与径向区域的 Si FWHM 离散度，并显示异常值以识别局部展宽。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>box_notch=False</code> · <code>box_show_fliers=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![小提琴图：按区域与配方的双轴应力分布](../assets/visualization/graph_violin.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Violin</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">核平滑小提琴密度图揭示各晶圆区域和热工艺下应力的双峰与偏态特征，并内置四分位条。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>violin_show_box=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![直方图与 KDE：按配方统计的 Si 峰位分布](../assets/visualization/graph_histogram.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Histogram</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">按配方拆分的单变量频数直方图，叠加半透明柱与平滑 KDE 曲线；亦支持阶梯、密度、堆叠和 CDF 模式。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>hist_bins=24</code> · <code>hist_kde=True</code> · <code>alpha=0.55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![KDE 密度图：按区域估计晶圆应力核密度](../assets/visualization/graph_kde.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Density (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">填充式核密度估计清晰区分 Center、Mid、Edge 区域的拉应力与压应力分布，带宽系数可调。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>kde_fill=True</code> · <code>kde_bw_adjust=0.9</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![ECDF 曲线：Si 峰位经验累积分布](../assets/visualization/graph_ecdf.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">无需分箱的精确经验累积分布函数，便于直接对比 As-Grown 与 Rapid Anneal 晶圆的分位数及工艺偏移。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>line_width=2.1</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Strip 条带图：按区域与象限的单个 Si 振幅观测值](../assets/visualization/graph_strip.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">带有确定性水平抖动与色相错开的分类散点带，完整揭示统计摘要背后的每一条原始振幅测量。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>strip_jitter=0.22</code> · <code>DEFAULT_COLORS</code> · <code>alpha=0.78</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![二维直方图（Hexbin）：Si 峰位与 FWHM 密度](../assets/visualization/graph_hist2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Histogram</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">六边形双变量密度分箱（亦支持矩形网格模式），适合无过绘制地呈现大规模 (X, Y) 点云。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>hist2d_mode='hexbin'</code> · <code>bins=16</code> · <code>jet</code></div>
</div>
</div>
</div>

</div>

### 光谱与多元分析图表 { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![趋势线图：带 95% 置信区间与方程的线性拉曼应力标定](../assets/visualization/graph_trendline.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Trendline</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">支持 1–10 阶多项式回归、各材料 95% 置信带、可选锚点约束以及自动生成的回归方程与 R<sup>2</sup> 信息框。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>order=1</code> · <code>show_ci=True</code> · <code>show_eq_box=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![瀑布图：随层数变化的 MoS2 拉曼系列](../assets/visualization/graph_waterfall.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Waterfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">从单层到块体 MoS<sub>2</sub> 垂直偏移的多 Y 光谱曲线，配半透明面积填充，直观呈现 E<sub>2g</sub><sup>1</sup> 软化与 A<sub>1g</sub> 硬化趋势。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>waterfall_fill=True</code> · <code>DEFAULT_COLORS</code> · 自动偏移</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![相关性矩阵：Si 拟合参数皮尔逊相关性](../assets/visualization/graph_corr_matrix.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Correlation Matrix</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">带数值标注的皮尔逊相关热图（亦支持斯皮尔曼与肯德尔系数），量化峰位、半高宽、振幅、面积、应力与温度之间的耦合关系。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>corr_method='pearson'</code> · <code>corr_annotate=True</code> · <code>x_rot=30</code></div>
</div>
</div>
</div>

</div>

### 空间与映射图表 { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![晶圆图：200 mm 晶圆双轴应力分布](../assets/visualization/graph_wafer.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">在 49 个极坐标测量点（与 <code>wafers_NEW.maps</code> 一致）上插值生成的 200 mm 圆形晶圆热图，含测点标记、默认 <code>jet</code> 配色与底部统计信息（Mean、3σ、Min、Max）。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>Slot_1</code> · <code>wafer_size=200</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![二维图谱：来自 VBF 拟合网格的 MoS2 模裂距](../assets/visualization/graph_2dmap.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Map</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">基于唯一 (X, Y) 坐标透视的规则二维热图，以双线性平滑显示导出自 <code>2_MoS2_map.txt</code> 的真实 VBF 拟合模裂距（Δω = A<sub>1g</sub> − E<sub>2g</sub><sup>1</sup> ≈ 19.0–19.7 cm<sup>−1</sup>）。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>heatmap_smoothing=True</code> · <code>zmin=18.9</code> · <code>zmax=19.8</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![等高线图：200 mm 晶圆双轴应力等值线](../assets/visualization/graph_contour.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">直接由非规则离散 (X, Y, Z) 晶圆测点生成的填充式等值线图，12 条标注等值线勾勒出径向梯度与局部热斑。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>contour_levels=12</code> · <code>filled=True</code> · <code>labels=True</code></div>
</div>
</div>
</div>

</div>

---

## 高级定制与样式预设 { #advanced-customization-style-presets }

每张 `MGraph` 图表均支持次/第三坐标轴（`y2`、`y3`、`x2`）、线性/对数/对称对数坐标、主副标题、边框/刻度/网格精细控制、交互式标注（`vline`、`hline`、`vspan`、`hspan`、`box`、`arrow`、`text`、`callout`）、局部放大插图、断轴（X/Y）、一键样式预设以及多面板拼图（`compose_multipanel_figure_from_widgets`）。

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![双 Y 轴：对数 PL 强度与 Varshni 带隙温度依赖](../assets/visualization/graph_custom_twin_log.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">双轴、对数刻度与副标题</div>
<span class="viz-badge">y2 + ylogscale</span>
</div>
<p class="viz-card__desc">同时呈现跨三个数量级的热猝灭 PL 强度（左对数 Y 轴）与 Varshni 带隙收缩（右 <code>y2</code> 轴），并启用副标题、点状网格与朝内次刻度。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>ylogscale=True</code> · <code>y2='Bandgap_eV'</code> · <code>tick_direction='in'</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![含区间阴影、参考线、标注箭头与放大插图的 MoS2 1L 与块体对比](../assets/visualization/graph_custom_annotations_inset.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">标注与局部放大插图</div>
<span class="viz-badge">Inset + Callout</span>
</div>
<p class="viz-card__desc">结合半透明垂直区间（<code>vspan</code>）、参考虚线（<code>vline</code>）、带箭头说明标注（<code>callout</code>）以及指向 E<sub>2g</sub><sup>1</sup> 双峰的联动放大插图。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>inset_enabled=True</code> · <code>inset_xmin=377</code> · <code>inset_xmax=391</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![使用断轴展示的宽范围 Si 与石墨烯拉曼光谱](../assets/visualization/graph_custom_broken_axis.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">X 轴断轴</div>
<span class="viz-badge">axis_breaks</span>
</div>
<p class="viz-card__desc">在平坦无峰区间（600–1250 cm<sup>−1</sup>）插入斜向断轴标记，使尖锐的 Si 峰（~520 cm<sup>−1</sup>）与石墨烯 D/G 峰同时清晰饱满。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>axis_breaks={'x': {'start': 600, 'end': 1250}}</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![对比四种内置样式预设的 2x2 多面板图](../assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">多面板拼图与样式预设</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">四幅绑定相同的应力标定图分别应用内置预设（<code>publication</code>、<code>minimal</code>、<code>classic_scientific</code>、<code>grayscale</code>），原生合成为共享外轴标签的出版级网格。</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**数据集：** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**配置：** <code>compose_multipanel_figure_from_widgets(rows=2, cols=2)</code></div>
</div>
</div>
</div>

</div>

### 内置样式预设参考 { #built-in-style-presets-themes }

全部 **10 种内置样式预设** 均定义在 `spectroview/model/graphs/style_presets.py` 中，将视觉格式与数据绑定及标注完全解耦：

| 预设 | 主题 | 配色方案 | 说明 |
|---|---|---|---|
| `spectroview_light` | 浅色 | `default` | SPECTROview 默认清爽浅色分析风格。 |
| `spectroview_dark` | 深色 | `tol_bright` | SPECTROview 深色主题，配细点状网格与 Tol Bright 配色。 |
| `publication` | 浅色 | `publication_nature` | 期刊发表风格，内向刻度、次刻度与 Nature 风格配色。 |
| `minimal` | 浅色 | `tol_muted` | 极简去顶/右边框风格，细微网格、无框图例与 Tol Muted 配色。 |
| `classic_scientific` | 浅色 | `Dark2` | 经典衬线学术/APS 风格，四面闭合内向刻度与 Dark2 配色。 |
| `presentation` | 浅色 | `tol_bright` | 高可读性演示风格，大字号、粗线条与明亮配色。 |
| `high_contrast` | 浅色 | `high_contrast` | 强调无障碍的高对比粗框风格。 |
| `grayscale` | 浅色 | `grayscale` | 适合黑白印刷的灰度衬线风格。 |
| `colorblind_safe` | 浅色 | `okabe_ito` | 色盲友好的 Okabe-Ito 配色与清爽去框网格。 |
| `dark_presentation` | 深色 | `okabe_ito` | 深色背景高对比演示风格，配 Okabe-Ito 配色。 |

---

## 专用数据集与功能覆盖矩阵 { #dedicated-datasets-coverage-matrix }

以下所有数据集均存放在 `docs/assets/datasets/`（与 `examples/` 完全分离），总大小不到 1 MB，可通过以下命令确定性重新生成：

```bash
QT_QPA_PLATFORM=offscreen python3 scripts/generate_doc_visualization_assets.py
```

精确的分析峰位、线宽、基线、物理关系及噪声参数记录在 [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json)。

### 数据集清单 { #dataset-collection }

| 数据集 | 工作区 | 科研场景 | 格式与规模 |
|---|---|---|---|
| [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt) | Spectra | 应变 MoS<sub>2</sub>/Si 拉曼光谱（E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA, Si） | 2 列 TSV · 500 点 |
| [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt) | Spectra | 缺陷 CVD 石墨烯 + 强荧光背景 | 2 列 TSV · 750 点 |
| [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt) | Spectra | 9 条 InGaN/GaN 量子阱变温 PL（80–320 K 标记） | 9 × TSV · 320 点 |
| [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt) | Spectra | 钙钛矿双指数 TRPL 衰减（4 个数量级） | 2 列 TSV · 320 点 |
| [gaas_si_fano_asymmetric.txt](../assets/datasets/spectra/gaas_si_fano_asymmetric.txt) | Spectra | 重掺杂 p-Si 非对称 Fano 拉曼共振 | 2 列 TSV · 350 点 |
| [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt) | Maps | 真实实验 40 × 38 CVD 单层 MoS<sub>2</sub> 拉曼图谱（`examples/`） | 制表符图谱 · 1,520 × 575 |
| [mos2_flake_hyperspectral_map.csv](../assets/datasets/maps/mos2_flake_hyperspectral_map.csv) | Maps | 合成 24 × 24 MoS<sub>2</sub> 薄片（单层、双层与晶界） | 分号图谱 · 576 × 130 |
| [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv) | Maps | 200 mm Si 晶圆（极坐标 49 点布局，`wafers_NEW.maps`） | 分号图谱 · 49 × 75 |
| [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv) | Maps | 共线一维 Si / Si<sub>0.7</sub>Ge<sub>0.3</sub> / Si 线扫描 | 分号图谱 · 45 × 110 |
| [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv) | Graphs | 多批次晶圆量测（6 槽位 × 49 点、3 区域、4 象限、2 配方） | CSV 表 · 294 × 14 |
| [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv) | Graphs | 含显式 X 与 Y 误差列的拉曼应力标定 | CSV 表 · 36 × 5 |
| [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv) | Graphs | 退火前后分箱 GaN/AlN/蓝宝石 XRD (0002) | CSV 表 · 180 × 3 |
| [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv) | Graphs | 层数依赖 MoS<sub>2</sub> 拉曼系列（1L 至块体） | CSV 表 · 260 × 6 |
| [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv) | Graphs | 导出自 `2_MoS2_map.txt` 的真实 VBF 拟合 MoS<sub>2</sub> 模裂距网格 | CSV 表 · 1,520 × 8 |
| [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv) | Graphs | PL 强度（3 个数量级）与 Varshni 带隙 | CSV 表 · 16 × 5 |
| [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv) | Graphs | 含静默窗口（600–1250 cm<sup>−1</sup>）的宽范围拉曼谱 | CSV 表 · 420 × 3 |
| [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json) | 元数据 | 随机种子、解析峰参数、物理模型与噪声说明 | JSON · 8.3 KB |

### 功能覆盖矩阵 { #feature-coverage-matrix }

| 工作区 | 可视化功能 | 数据集 | 展示图表 |
|---|---|---|---|
| Spectra Viewer | 单光谱与 RGB 区间框选 | `silicon_mos2_single_raman.txt` | `spectra_single_raman_brackets.png` |
| Spectra Viewer | 原始曲线、arPLS 基线、VBF 分峰、标签、残差与噪声 | `graphene_defect_raman_with_bg.txt` | `spectra_raw_baseline_fit_residual.png` |
| Spectra Viewer | 对数 Y 轴、散点样式与 `DecayBiExp` 拟合 | `perovskite_trpl_decay.txt` | `spectra_trpl_log_dot_fit.png` |
| Spectra Viewer | 多光谱叠加、Y 偏移与文件名标记色条 | `gan_pl_temperature_series/` | `spectra_overlay_waterfall_shift.png` |
| Spectra Viewer | 非破坏性峰值归一化 | `gan_pl_temperature_series/` | `spectra_normalization_comparison.png` |
| Spectra Viewer | 二维光谱强度热图模式 | `gan_pl_temperature_series/` | `spectra_heatmap_mode.png` |
| Spectra Viewer | 交互式三维光谱丝带视图 | `gan_pl_temperature_series/` | `spectra_3d_view.png` |
| Spectra Viewer | Live Maps 一维 RGB 系列与 R/B 比值 | `gan_pl_temperature_series/` | `spectra_live_rgb_variation.png` |
| Map Viewer | 二维空间峰值强度热图（含离群值过滤） | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_intensity.png` |
| Map Viewer | VBF 拟合峰位分布图 | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_peak_position.png` |
| Map Viewer | 双线性平滑 FWHM 分布图 | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_fwhm_smoothed.png` |
| Map Viewer | 阈值掩膜过滤（去除衬底） | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_masked_area.png` |
| Map Viewer | 交互式两点选择与剖面叠加 | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_selection_profile.png` |
| Map Viewer | 200 mm 圆形晶圆图（49 点）与统计框 | `si_wafer_200mm_strain_map.csv` | `map_wafer_200mm_stats.png` |
| Map Viewer | 多通道二维 RGB 实时图谱 | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_live_rgb_2d.png` |
| Map Viewer | 自动共线一维线扫描剖面 | `heterojunction_linescan_profile.csv` | `maps_1d_profile.png` |
| Graph Workspace | 全部 20 种已注册 `PLOT_STYLES` | `graphs/*.csv` | `graph_<style>.png`（20 张） |
| Graph Workspace | 双轴（`y2`）、对数刻度、副标题与刻度 | `pl_temperature_dual_axis.csv` | `graph_custom_twin_log.png` |
| Graph Workspace | 标注（`vspan`、`vline`、`callout`）与放大插图 | `mos2_raman_waterfall_series.csv` | `graph_custom_annotations_inset.png` |
| Graph Workspace | 跳过无峰区间的 X 轴断轴 | `graphene_si_wide_raman.csv` | `graph_custom_broken_axis.png` |
| Graph Workspace | 多面板拼图与内置样式预设 | `calibration_raman_stress_errors.csv` | `graph_style_presets_multipanel.png` |

!!! note "关于面积图的审计说明"
    SPECTROview 未在 `PLOT_STYLES` 中注册独立的 `area` 类型；填充面积直接集成在 `step`（`step_fill=True`）、`kde`（`kde_fill=True`）、`waterfall`（`waterfall_fill=True`）和 `trendline`（`trendline_show_ci=True`）中。

更多工作流说明与编程接口请参见：

- [光谱与二维图谱工作区](user_manual/spectra_maps.md) — 交互式查看器、归一化、热图模式、三维视图与 Live Maps。
- [图表工作区](user_manual/graphs.md) — 图表定制对话框、样式模板、数据筛选与统计公式。
- [API 参考：数据可视化（图表）](api/graphs.md) — 使用 `spectroview.api.graphs` 以代码生成全部 20 种图表样式。
