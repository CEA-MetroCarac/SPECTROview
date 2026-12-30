# **拉曼光谱数据的多元分析 (MVA)** { #multivariate-analysis-mva-of-raman-spectroscopic-data }

本文档提供 `SPECTROview` 中所实现多元分析 (MVA) 功能的技术概览。

## **架构** { #architecture }

MVA 功能遵循 MVVM (Model-View-ViewModel) 架构模式：

- **Model** (`spectroview/model/analysis/m_mva.py`, `spectroview/model/analysis/m_cls.py`)：包含 MVA 技术的核心数学实现，涵盖经典最小二乘法 (CLS / E-CLS)、主成分分析 (PCA) 和非负矩阵分解 (NMF)。`m_cls.py` 提供纯 NumPy 向量化的 Schur 补扩展 CLS 引擎，集成正交归一化勒让德多项式基线投影、混合 Gram 矩阵坐标下降 (HALS) 与延迟加载的 `scipy.optimize.nnls` 主动集回退、基于 $O(K^2)$ 迹恒等式的残差/$R^2$/$\Delta\%$ 指标以及方差膨胀因子 (VIF) 共线性诊断。`m_mva.py` 同时定义了持久化容器（`MVAResultEntry`、`MapMVAState`）及基于 `allow_pickle=False` 的序列化辅助函数（`serialize_map_mva_state`、`deserialize_map_mva_state`、`serialize_cls_references`、`deserialize_cls_references`），存储在 `MapData.mva_state` 与 `SpectraStore.mva_cls_references` 中。仅使用标准数值计算库（`numpy`、`scipy`），无需引入 `scikit-learn` 等额外依赖。
- **ViewModel** (`spectroview/viewmodel/analysis/vm_mva.py`, `spectroview/viewmodel/analysis/vm_mva_thread.py`)：负责编排数据流。它从激活光谱中提取经过预处理的数据，调用 Model 执行分解计算（数据规模超过 `ASYNC_ELEMENTS_THRESHOLD = 250_000` 个元素时自动调度至后台 `QThread` 工作线程 `MVAThread`），缓存计算结果，管理来自 `Spectra Viewer` 当前所选光谱（启用**平均所选光谱**时则取其平均光谱）及通过 `m_io` 加载的外部文件的 CLS 参考光谱，将 CLS 图谱指标推送至 `Map Viewer`，非破坏性地合成相加/相减数据集，并计算逐条光谱的重构误差。
- **View** (`spectroview/view/components/lower_tabs/mva/`: `v_mva.py`, `v_cls_controls.py`, `v_mva_plots.py`, `v_mva_options.py`)：提供用户界面，包含 7 个分页绘图面板（**摘要** (Summary)、**单谱拟合** (Spectrum Fit)、**碎石图** (Scree Plot)、**载荷 (Loadings)**、**热图** (Heatmap)、**得分 (Scores)**、**残差** (Residuals)）、交互式参数与 CLS 参考光谱控件（`VCLSControls`），以及每个图表底部的主题化控制栏（重置视图/Home、平移、缩放、实时坐标、复制到剪贴板 / `Ctrl + Click` 复制 TSV 数据和导出图像）。

## **算法实现** { #algorithm-implementation }

CLS 引擎基于 Schur 补勒让德投影与批量 Gram 矩阵 HALS/NNLS，而 `SPECTROview` 中的 PCA 实现基于对均值中心化数据的奇异值分解 (SVD)。

### **可视化增强** { #visualization-enhancements }

`SPECTROview` 提供了功能完善的分页图表界面来可视化分析结果：

- **摘要**：2×2 仪表盘，同屏展示单谱拟合/误差概览（CLS）、碎石图（仅 PCA）、载荷以及主要得分/诊断投影
- **单谱拟合**（仅 CLS）：堆叠显示实测光谱、拟合总和、基线与各单组分曲线，配套同步残差子图、$R^2$/$\Delta\%$ 指标角标及 `◀ / ▶` 光谱切换按钮
- **碎石图**（仅 PCA）：各主成分方差贡献率柱状图 + 累计方差曲线
- **载荷 (Loadings)**：叠加显示各组分的光谱载荷轮廓，并采用曲线下填充（fill-between）增强视觉清晰度
- **热图**：通过 `pcolormesh`（规则网格）、`PatchCollection`（不规则网格 ≤ 2,000 点）或 `scatter`（大型不规则网格）绘制所选组分得分的二维空间分布图（以及 CLS 的 `Fit Error (RMSE)`、`Fit Error (%)`、`1 - R²` 与 `Dominant Component`），复用 `map_selection.MapCanvasSelector` 支持单击、`Ctrl + Click` 与框选，并在 CLS、PCA 和 NMF 中与 `Map Viewer`、`Live Maps`、`Scores` 及 `Spectra Viewer` 双向同步
- **得分 (Scores)**：复用 `MapCanvasSelector` 与 `resolve_index_selection` 的二维散点图，支持坐标轴选择、单击、`Ctrl + Click` 与框选、未选中点淡化以及与 `Map Viewer`、`Heatmap` 和 `Spectra Viewer` 的双向同步
- **Spectra Viewer 载荷叠加**：当选中单条光谱且启用**在光谱查看器中叠加**时，`VMMVA.build_spectrum_overlay()` 生成忠实于各方法数学模型的贡献载荷数据（`MMVA.reconstruct_pca_spectrum`、`MMVA.reconstruct_nmf_spectrum` 或 `MCLS.reconstruct_spectrum`），并在 `VSpectraViewer` (`v_plot_1d.py`) 中叠加显示及绘制 LabSpec6 风格的彩色 `AnchoredOffsetbox` 读数框
- **残差**：逐条光谱的重构误差，用于评估模型质量

## **已实现的方法** { #implemented-methods }

### **1. 经典最小二乘法 (CLS)** { #1-classical-least-squares-cls }

CLS 将每条实测光谱建模为已知纯组分参考光谱（载荷）的线性组合，并可同步叠加平滑多项式背景基线（Extended CLS / E-CLS）：

$$Y \approx C L + B P^T$$

- **实现细节** (`m_cls.py`)：通过 Schur 补将数据矩阵 $Y$ 与归一化参考载荷 $L$ 正交投影至离散正交归一化勒让德多项式基 $P$（阶数 `0..4`）之外，从而将基线与组分 Gram 矩阵解耦。在非负约束（`non_negative=True`）下，先由向量化批量 Gram 矩阵坐标下降 (HALS) 求解，仅对极少数未收敛行回退至延迟加载的 Lawson–Hanson 主动集算法（`scipy.optimize.nnls`）。小批量（`N <= 16`）直接计算残差范数以避免高背景下的浮点抵消误差，大型高光谱图谱则采用 $O(K^2)$ 迹恒等式实现高速计算。
- **参考光谱加载来源**：
  - **添加所选光谱**（`+ Add selected spectra`）：通过 `get_plotted_spectra_snapshot()` 获取当前在 `VSpectraViewer` 中绘制的所选光谱；若已启用**平均所选光谱**，则将平均光谱作为单个参考载荷添加。
  - 通过 `m_io` 加载的外部光谱文件（打开文件按钮）。
- **参数**：
  - *光谱范围*（单选按钮 **完整重叠区** / **使用缩放范围**）：*完整重叠区*（默认）自动取参考光谱与数据的公共区间并隐藏 `Min`/`Max`；*使用缩放范围* 显示 `Min`/`Max` 并读取 `Spectra Viewer` 当前 X 轴边界。
  - *Reference normalization*（**参考归一化**）：`最大值 = 1`（`"max"`，默认）、`L2 范数 = 1`（`"l2"`）、`面积 = 1`（`"area"`）或 `无（原始）`（`"none"`）。
  - **归一化得分 (%)** (Normalize scores (%))：拟合后将每条光谱的组分得分按百分比归一化至总和 100%（重构/合成仍保留 `raw_scores`）。
  - **非负得分 (NNLS)** (Non-negative scores (NNLS))：强制组分权重满足物理非负约束。
  - **单一主导组分** (Single dominant component)：按最小残差赢家通吃策略分配单一最佳参考光谱。
  - **同步基线拟合** / **阶数**（`0..4`，默认：开启，阶数 `1`）：同步拟合正交归一化勒让德基线。
  - *Ridge α*（仅限 API / `CLSConfig.ridge_alpha`）：可选的 Tikhonov 岭正则化项，用于稳定强重叠参考光谱。
- **图谱联动与非破坏性合成**：
  - **推送至图谱查看器** (Push to Map Viewer，`Maps` 工作区)：基于四舍五入后的 `(Filename, X, Y)` 键将 `CLS_<Ref>`、`CLS_RMSE`、`CLS_ErrorPct` 与 `CLS_R2` 合并写入 `df_fit_results`，且不会覆盖已有的 VBF 峰拟合列。
  - *Sum / Subtract Selected Components*：以非破坏方式生成新数据集，包含所选组分的重构总和或扣除后的残差光谱。
- **可视化图表**：
  - *摘要*：参考载荷、得分分布与拟合误差统计概览。
  - *单谱拟合*：实测/总和/基线/单组分叠加图及配套残差子图（含 `R²` 与 `Δ%` 角标）。
  - *载荷 (Loadings)*：带自定义颜色与标签的归一化参考光谱。
  - *热图*：组分得分以及 `Fit Error (RMSE)`、`Fit Error (%)`、`1 - R²` 与 `Dominant Component`。
  - *热图* 与 *得分 (Scores)*：点击任意像素或数据点即可同步定位到 `Spectra Viewer`（以及 `Maps` 中的 `Map Viewer`），并跳转至*单谱拟合*标签页。

### **2. 主成分分析 (PCA)** { #2-principal-component-analysis-pca }

PCA 是一种降维技术，它通过正交变换将光谱数据映射到新的坐标系中，使数据在任意投影方向上的最大方差落在第一坐标轴（即第一主成分）上。

- **实现细节**：基于奇异值分解（`numpy.linalg.svd`）实现，支持对数据进行可选的均值中心化预处理。
- **参数**：
  - **主成分/组分数** (Components)：要保留的主成分数量（2–50）。
  - **均值中心化** (Mean centering)：是否在 SVD 前减去平均光谱（默认：开启）。这是光谱 PCA 分析的标准做法。
- **可视化图表**：
  - *摘要*：2×2 概览仪表盘，组合展示碎石图、前几个载荷及主要得分投影对。
  - *碎石图*：展示每个主成分所解释的方差百分比及累计方差贡献率。
  - *载荷 (Loadings)*：可视化各主成分的光谱特征贡献，并在图例中标注方差解释率百分比。
  - *热图*：当光谱名称中包含 `(x, y)` 坐标时，绘制可选主成分的二维空间得分分布图。
  - *得分 (Scores)*：展示光谱投影到主成分空间的二维散点图，支持交互式切换坐标轴。
  - *残差*：逐条光谱的 $L_2$ 重构误差，用于评估模型拟合质量。

### **3. 非负矩阵分解 (NMF)** { #3-non-negative-matrix-factorization-nmf }

NMF 将数据矩阵分解为两个非负矩阵（通常记作 $W$ 和 $H$）。该方法尤其适用于光谱数据，因为它能够分解出可加的非负组分，这些组分通常对应于具有明确物理意义的纯物质组分（端元，endmembers）。

- **实现细节**：采用 Lee & Seung 乘法更新规则，通过迭代更新分解矩阵来最小化重构误差的 Frobenius 范数。
- **参数**：
  - **主成分/组分数**：从数据集中提取的非负组分（或端元）数量。
  - **最大迭代次数** (Max Iterations)：允许算法执行的最大乘法更新迭代次数。若算法在达到该上限前尚未收敛，将自动停止。
  - **容差** (Tolerance)：收敛判定阈值。若相邻两次迭代间重构误差的相对变化低于此数值，算法将提前停止。
  - **随机种子** (Random Seed)：用于初始化矩阵的随机数生成器种子。设置固定种子可保证不同次运行间的 NMF 结果完全可复现（默认：42）。
- **可视化图表**：
  - *摘要*：NMF 载荷及主要得分投影的概览仪表盘。
  - *载荷 (Loadings)*：展示非负光谱组分（端元光谱）。
  - *热图*：当光谱名称中包含 `(x, y)` 坐标时，绘制可选 NMF 组分的二维空间丰度分布图。
  - *得分 (Scores)*：展示各组分在整个数据集中的浓度/丰度分布二维散点图。
  - *残差*：逐条光谱的 $L_2$ 重构误差。

> **为什么 NMF 没有碎石图？**  
> 与严格按最大方差解释率对正交主成分进行排序的 PCA 不同，NMF 提取的是相互混合的非正交、可加组分（端元）。由于 NMF 组分既不正交，也不按方差大小依次排列，因此无法为单个组分计算孤立的“方差解释率”百分比。要评估 NMF 模型，请借助**残差**图来判断重构质量，并通过**载荷 (Loadings)** 图确认所提取的组分是否对应于具有物理意义的光谱。

## **用户界面** { #user-interface }

MVA 视图采用左右分栏布局：

### **左侧面板（控制区）** { #left-panel-controls }

- **方法选择**：用于在 `CLS`（默认）、`PCA` 与 `NMF` 之间切换的单选按钮。
- **参数分组**：分别为 CLS（`VCLSControls`：含实时重叠/VIF 诊断的参考光谱表、求解器选项及**图谱与合成** (Map & Synthesis) 操作）、PCA 与 NMF 参数设立的独立分组框，仅显示当前所选方法对应的相关控件。
- **运行与重置按钮**：执行分析（大规模矩阵自动调度至 `MVAThread`）；点击**重置**（`btn_reinit` / `reinit_requested`，运行期间保持可用）可取消后台线程并调用 `vm_mva.clear_results()`（发出 `results_cleared` 清空 `v_mva` 与叠加层）显式清除当前图谱的持久化与显示 MVA 结果，同时保留其他图谱的 MVA 结果、当前图谱上下文与 CLS 参考光谱。
- **导出区域**：将得分（在存在空间坐标时附带 `(X, Y)`）发送至 `Graphs` 工作区。

### **右侧面板（分页图表区）** { #right-panel-tabbed-plots }

每种图表类型在 `QTabWidget` 中各自占据一个独立标签页：

- **摘要**：组合概览网格（单谱拟合/误差概览 [CLS]、碎石图 [PCA]、载荷及主要得分/诊断投影）。
- **单谱拟合**（仅 CLS）：逐条光谱分解叠加图、残差子图与 `◀ / ▶` 导航按钮。
- **碎石图**（仅 PCA）：各主成分解释的方差。
- **载荷 (Loadings)**：光谱载荷/参考轮廓曲线。
- **热图**：所选组分得分或 CLS 误差/主导组分二维空间分布图，在 CLS、PCA 和 NMF 中均支持同步单击、`Ctrl + Click` 与框选（要求具备 `(x, y)` 坐标）。
- **得分 (Scores)**：在 CLS、PCA 和 NMF 中均支持坐标轴选择与同步单击、`Ctrl + Click` 与框选的交互式二维散点图。
- **残差**：逐条光谱的重构质量。

每个标签页底部均内置了主题化控制栏（底层由隐藏的 `matplotlib` `NavigationToolbar2QT` 驱动），支持重置视图（Home）、平移（Pan）、框选缩放（Zoom）、实时坐标显示、**更多视图选项**齿轮菜单（`lower_tabs/mva/v_mva_options.py` 中的 `MVAOptionsMenuMixin`）、复制到剪贴板（`Ctrl + Click` 可复制适用于 Excel 的 TSV 数据）和导出图像操作。所有图表默认使用 `DEFAULT_COLORS` 配色，热图默认使用 `jet` 色标，并支持切换调色板（`get_colors_for_palette`）、热图色标、浅色/深色图表主题、X 轴单位、线宽、点大小、图例显示与外置、载荷曲线下面积填充、网格线、**剔除异常点**（`remove_outlier`，通过共享的 `map_selection.remove_map_outliers` 对连续热图默认启用，对离散的 `Dominant Component` 编号跳过；采用与 `VMapViewer` 一致的 `adjustable="box"` 避免 Matplotlib 固定坐标范围警告）以及复制图像尺寸与主题。

## **数据处理流程** { #data-pipeline }

1. **数据选择**：MVA 仅对 `SPECTROview` 工作区中处于*激活*（已勾选）状态的光谱进行计算。`CLS` 只需 1 条或更多激活光谱（`N >= 1`）并启用至少 1 条参考光谱即可运行，而 `PCA` 与 `NMF` 至少需要 2 条激活光谱（`N >= 2`）。
2. **预处理**：`VMMVA` 直接从 `SpectraStore` 读取数据（存在预处理数据时读取 `md.Y`，否则回退至原始数据 `md.Y0`），这意味着它处理的是已经过用户配置的预处理步骤（`baseline` 扣除、裁剪、X 轴校正）后的数据。
3. **插值对齐**：如果所选光谱（或 CLS 参考光谱）的波数轴不尽相同，系统会自动求取它们的共同重叠范围并插值到统一网格（即当前激活数据集的波数网格）上。
4. **持久化、同步与叠加**：在 `Maps` 模式下，每个 `MapData.mva_state`（`MapMVAState`，不包含在 `_VERSIONED_FIELDS` 中）按方法（`cls`、`pca`、`nmf`）独立持久化分析结果，工作区级 CLS 参考光谱同步保存于 `SpectraStore.mva_cls_references`。在 `Spectra` 模式下，各方法结果持久化在 `VMMVA._spectra_mva_state` 中。切换图谱、切换分析方法单选按钮（`VMVA.method_changed` → `VMMVA.set_active_method()`）或点击 `VMapsList` 空白处均不会销毁已保存的结果；`VMMVA` 会直接恢复对应结果而无需重新计算（通过 `status_updated` 静默更新状态栏），同时 `VMVA` 同步恢复对应参数控件（`_set_method_checked_silently()`、`_apply_payload_params()`、`VCLSControls.apply_config()`），或在尚未分析时发出 `results_cleared` 显示占位符。保存 `.maps` 工作区时（无论通过 `SpectraPersistenceMixin.save_work()` 还是 `service_datasets.save_workspace()`），都会以 `allow_pickle=False` 序列化 `mva_state` 与 `mva_cls_references`，重新打开时按需重建 `data_matrix` 而不重复存储原始光谱矩阵（并在 CLS 单谱拟合、摘要及 TSV 复制中优雅处理 `data_matrix=None` 的情形）。`VMMVA.set_store()` 仅在同一存储实例上镜像 CLS 参考光谱，避免在 `sync_from_store(..., load_cls_refs=True)` 执行前覆盖新加载的 `mva_cls_references`。不含 MVA 数据的旧版 `.maps` 文件以及损坏的 `mva_state` 条目均可安全加载。工作区以 `selected_fnames` 作为唯一真值来源。外部同步辅助方法（`VMVA.set_selected_fnames`、`VMapViewer.set_selected_points`、`VLiveMaps.set_selected_points`、`VSpectraList.set_selected_fnames`）严格静默执行以防止递归信号循环，并由 `_syncing_mva_selection` 防护。
5. **结果导出**：分析结果（CLS 的组分权重与拟合质量指标、PCA 的得分或 NMF 的 $W$ 矩阵）可直接导出至 `Graphs` 工作区，并在存在空间信息时自动附带 `(X, Y)` 坐标。

## **引用与参考文献** { #citations-and-references }

如果您在科研论文中使用了上述功能生成分析结果，恳请引用所实现算法对应的相关文献：

[1] **CLS / 主动集 NNLS 算法**：Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).

[2] **PCA 算法**：Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.

[3] **NMF 算法**：Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
