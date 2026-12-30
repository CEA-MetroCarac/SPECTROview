## **多元分析 (MVA)** { #multivariate-analysis-mva }

**SPECTROview** 内置了多元分析 (MVA) 工具，可通过**光谱** (`Spectra`) 和**二维图谱** (`Maps`) 工作区中的专用**多元分析 (MVA)** (Multivariate Analysis (MVA)) 标签页轻松访问。

> **注意**：`CLS`（默认）只需 1 条或更多激活光谱（`N >= 1`）且启用至少 1 条参考光谱即可运行，而 `PCA` 与 `NMF` 至少需要 2 条激活光谱才能运行。

### **1. 支持的算法** { #1-supported-algorithms }

#### **1.1. 经典最小二乘法 (CLS)** { #11-classical-least-squares-cls }

一种有监督混合光谱拟合方法，用于定量评估已知纯组分参考光谱（载荷）在每条实测光谱中的贡献权重，并支持同步拟合多项式基线（Extended CLS / E-CLS）。

- **参考光谱（载荷）** (Reference Spectra (Loadings))：通过以下方式添加一条或多条纯组分光谱：
    - **+ 添加所选光谱** (+ Add selected spectra)：添加当前在 `Spectra Viewer` 中绘制的所选光谱；若查看器中启用了**平均所选光谱** (Average selected spectra)，则将平均光谱作为单个参考载荷添加。
    - *Load Files...* *（打开文件图标）*：通过 `m_io` 从磁盘加载外部光谱文件（TXT、CSV、WDF、SPC、L6S、NGS、DAT）。
    - 实时重叠区间与 **VIF**（方差膨胀因子）角标会在参考光谱重叠不足或高度共线时给出提示。
- **CLS 参数** (CLS Parameters，*自上而下*):

    - **光谱范围**（单选按钮 **完整重叠区** (Full overlap) / **使用缩放范围** (Use Zoom)，默认：*完整重叠区*）：
        - *完整重叠区*：自动选取目标光谱与所有启用参考光谱的最大公共区间（不做外推）。此模式下会隐藏**最小：**和**最大：**输入框，使面板更简洁。
        - *使用缩放范围*：显示**最小：**和**最大：**输入框，并自动复制 `Spectra Viewer` 当前 X 轴缩放边界。重新缩放后再次点击即可刷新范围，也可手动输入数值以隔离特定谱峰。
    - **参考归一化** (Ref. norm.，默认：**最大值 = 1**)：在求解 $y \approx \sum_k c_k L_k + b$ *之前*，在拟合区间内对每条启用参考光谱 $L_k$ 进行缩放。当未勾选**归一化得分 (%)**时，**得分 (Scores)** 散点图坐标轴直接显示这些拟合幅值 $c_k$，因此数值尺度随 **参考归一化** 模式变化，径向离散反映总信号强度、厚度或焦距的变化：
        - **最大值 = 1** (Max = 1，*默认*)：将每条参考光谱除以区间内的最大绝对强度（$\max |L_k|$），所得得分表示相对**峰高贡献**。
        - **L2 范数 = 1** (L2 Norm = 1)：将每条参考光谱缩放为单位欧几里得范数（$\|L_k\|_2 = 1$），均衡窄峰与宽带的光谱能量，在混合不同峰宽的谱带时提供最佳**数值条件数**。
        - **面积 = 1** (Area = 1)：将每条参考光谱除以其绝对积分面积（$\int |L_k(x)|\,dx$），得分反映**积分强度占比**，适合含量与峰面积成正比的体系。
        - **无（原始）** (None (Raw))：保留原始参考强度不做缩放。当参考光谱与样品光谱在完全相同的采集条件下测得时使用（得分 `1.0` 等同于纯标准品强度）。
    - **归一化得分 (%)** (Normalize scores (%)，默认：关闭)：拟合后百分比闭合（$s_k(\%) = 100 \times c_k / \sum_j c_j$），消去总强度变化，使每条光谱的显示得分总和为 `100%`；光谱重构、残差与合成数据集始终保留真实物理幅值（`raw_scores`）。需要注意：当仅有 **2 条参考光谱**（$K = 2$）时，每个光谱都满足 $A(\%) + B(\%) = 100\%$，因此二维 **得分 (Scores)** 图在数学上会严格坍缩到对角直线 $B(\%) = 100 - A(\%)$ 上；当有 **3 条及以上参考光谱**（$K \ge 3$）时，散点会分布在三角形区域 $A(\%) + B(\%) \le 100\%$ 内。观察双组分 **得分图** 中的绝对强度与组成关系时请保持取消勾选；绘制不受总强度影响的 `0–100%` **热图** 或多组分比例时再勾选。
    - **非负得分 (NNLS)** (Non-negative scores (NNLS)，默认：开启)：通过非负最小二乘强制 $c_k \ge 0$，保证加性混合的物理合理性；仅在探索性无约束 OLS 分析时关闭。
    - **单一主导组分** (Single dominant component，默认：关闭)：赢家通吃模式，将每条光谱仅分配给残差最小的单一参考光谱（其余得分置 `0`），适合纯相区域分布识别。
    - **同步基线拟合** (Simultaneous baseline) 与 **阶数** (Ord:，`0–4`，默认：开启，阶数 `1`)：为每条光谱同步拟合正交归一化勒让德多项式基线（`0` = 常数偏置，`1` = 线性倾斜，`2` = 二次弯曲，`3–4` = 高阶平滑荧光漂移）。阶数宜保持较低以免吸收宽峰特征；若数据与参考光谱已扣除基线，可关闭此项。
- **图谱与合成** (Map & Synthesis)：
    - **推送至图谱查看器** (Push to Map Viewer，*在 `Maps` 中*)：将 `CLS_<Ref>`、`CLS_RMSE`、`CLS_ErrorPct` 与 `CLS_R2` 列合并到图谱拟合结果表中，以便在 `Map Viewer` 中以二维/晶圆热图形式查看。
    - *Sum Selected Components* / *Subtract Selected Components*：以非破坏方式创建新数据集，包含所选组分的重构总和或扣除后的残差光谱。
- **可用可视化图表**：摘要仪表盘、参考载荷图、**单谱拟合** (Spectrum Fit：实测/总和/基线/单组分叠加图、残差子图与 `◀ / ▶` 切换按钮)、二维空间组分与拟合误差热图、得分图以及残差图。

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_cls_spectrum_fit.png" alt="Si 衬底上 MoS2 薄片的 CLS 单谱拟合" width="900"><br>
  <i>基于 <code>examples/fit_benchmarking_data/2_MoS2_map.txt</code> 中 MoS₂/Si 混合像素的 CLS <strong>单谱拟合</strong>（两个载荷：红色 <code>MoS2</code>、绿色 <code>Si</code>，同步线性基线，<code>R² = 0.996</code>，<code>Δ(%) = 5.27%</code>）。</i>
</div>

#### **1.2. 主成分分析 (PCA)** { #12-principal-component-analysis-pca }

一种通过正交变换对复杂光谱数据集进行降维的统计方法，能够揭示数据中最显著的方差变化模式。该实现基于奇异值分解 (SVD)。

- **参数**：
    - **主成分/组分数** (Components, 2–50，默认：`5`)：要保留的主成分数量。
    - **均值中心化** (Mean centering，开启/关闭)：是否在分析前减去平均光谱。默认：开启。
- **可用可视化图表**：摘要仪表盘、碎石图（方差解释率）、主成分载荷图、二维空间组分热图、得分图以及残差重构误差图。

#### **1.3. 非负矩阵分解 (NMF)** { #13-non-negative-matrix-factorization-nmf }

一种强大的矩阵分解算法，可将光谱数据分解为互不相同、可加的非负组分，通常对应于纯化学组分（端元，endmembers）。

- **参数**：
    - **主成分/组分数** (2–50，默认：`5`)：要提取的非负组分数量。
    - **最大迭代次数** (Max Iterations, 50–5000，默认：`500`)：最大更新迭代次数。
    - **容差** (Tolerance，默认：`1e-4`)：用于提前停止迭代的收敛阈值。
    - **随机种子** (Random Seed，默认：`42`)：用于确保结果可复现。
- **可用可视化图表**：摘要仪表盘、组分载荷图、二维空间组分热图、得分图以及残差重构误差图。

> **为什么 NMF 没有碎石图？**  
> 与严格按最大方差解释率对正交主成分进行排序的 PCA 不同，NMF 提取的是相互混合的非正交、可加组分（端元）。由于 NMF 组分既不正交，也不按方差大小顺序排列，因此无法为每个单独组分计算孤立的“方差解释率”百分比。要评估 NMF 模型，请通过**残差** (Residuals) 图评估重构质量，并通过**载荷 (Loadings)** 确认提取的组分是否对应于具有物理意义的光谱。

------

### **2. 用户界面** { #2-user-interface }

**多元分析 (MVA)** 标签页采用**左右分栏布局**：

#### **2.1. 左侧面板 — 控制区** { #21-left-panel-controls }

- **方法选择**：使用单选按钮在 `CLS`（默认）、`PCA` 与 `NMF` 之间切换。
- **参数控制**：所有可调参数均以交互式图形界面控件（数值微调框、复选框、参考光谱表）呈现，且仅显示当前所选方法对应的相关控件。
- **运行按钮**：点击 ▶ **运行分析** (Run Analysis)，使用当前参数执行分析（大型图谱会自动在后台线程运行）。点击右侧的**重置**（*Reinit*）按钮可取消正在运行的计算并显式清除当前图谱的 MVA 结果、图表、选区及 `Spectra Viewer` 叠加层（其他图谱已保存的 MVA 结果、已加载数据与 CLS 参考光谱库均保留）。
- **导出**：将结果（得分，存在空间坐标时附带 `(X, Y)`）发送至**图表** (`Graphs`) 工作区以进行进一步分析。

#### **2.2. 右侧面板 — 分页图表区** { #22-right-panel-tabbed-plots }

分析结果在多个标签页中展示，每个标签页底部均配有主题化控制栏（重置视图/Home、平移、缩放、实时坐标、复制到剪贴板 / `Ctrl + Click` 复制 TSV 数据和导出图像）：

| 标签页 | CLS | PCA | NMF | 说明 |
|--------|-----|-----|-----|------|
| **摘要** (Summary) | ✅ | ✅ | ✅ | 组合式仪表盘，同屏展示单谱拟合/误差概览 [CLS]、碎石图 [PCA]、载荷与得分 |
| **单谱拟合** (Spectrum Fit) | ✅ | - | - | 单条光谱的实测、重构总和、基线与各组分叠加图，配套残差子图及 `◀ / ▶` 切换按钮 |
| **碎石图** (Scree Plot) | - | ✅ | - | 各主成分方差解释率的柱状图及累计贡献率曲线 |
| **载荷 (Loadings)** | ✅ | ✅ | ✅ | 叠加显示在波数轴上的光谱载荷或参考光谱轮廓曲线 |
| **热图** (Heatmap) | ✅ | ✅ | ✅ | 可选组分二维空间得分图，支持单击、`Ctrl + Click` 与框选并与 `Map Viewer`、`Scores` 及 `Spectra Viewer` 双向同步，同时支持 CLS 的 `Fit Error (RMSE)`、`Fit Error (%)`、`1 - R²` 和 `Dominant Component` *(存在 `(x, y)` 坐标时)* |
| **得分 (Scores)** | ✅ | ✅ | ✅ | 支持选择 X/Y 组分轴以及单击、`Ctrl + Click` 与框选的二维散点图，并与 `Map Viewer`、`Heatmap` 及 `Spectra Viewer` 双向同步 |
| **残差** | ✅ | ✅ | ✅ | 逐条光谱的重构误差，用于评估模型质量 |

### **3. 使用技巧** { #3-tips }

- 在 **CLS** 模式下，可在**单谱拟合**中检查各条光谱的组分分解与残差，并按需开关**组分** (Components)、**总和** (Sum)、**基线** (Baseline) 与**残差** (Residual) 曲线。
- 在**热图**或**得分 (Scores)** 上单击、按住 `Ctrl + Click` 或拖拽矩形框（适用于 **CLS**、**PCA** 与 **NMF**），即可选择一个或多个光谱/像素。选区会在 `Map Viewer`（含独立弹出窗口）、`Live Maps`、MVA **热图**、MVA **得分**及 `Spectra Viewer`（CLS 下还含**单谱拟合**）之间双向实时同步。选中像素以红色矩形框高亮，选中散点突出显示并淡化未选中点。
- 当选中**单个光谱/像素**且勾选**在光谱查看器中叠加** (Overlay in Spectra Viewer，默认开启) 时，`Spectra Viewer` 会自动叠加 MVA 载荷/成分贡献曲线、重构谱（`Sum Fit` / `Reconstruction`）、可选基线 `Baseline`（CLS）或均值谱 `Mean`（PCA），以及带颜色编码的得分、`R²` 与 `Δ(%)` 读数框：
  - **CLS**：叠加各缩放参考载荷（`raw_scores[i, k] * loadings_aligned[k]`，启用基线时锚定在拟合基线上）与 `Sum Fit`。
  - **PCA**：叠加均值谱 `Mean`（启用均值中心化时）和围绕零线的有符号成分贡献（`scores[i, k] * loadings[k]`），以及完整重构曲线。
  - **NMF**：叠加非负可加成分（`W[i, k] * H[k]`）及完整重构曲线。
  - 选择多个光谱时会自动隐藏单谱叠加以免画面拥挤。MVA 结果按图谱和方法（`CLS`、`PCA`、`NMF`）独立持久化：切换图谱、切换方法或点击图谱列表空白处均不会销毁已有结果，返回时会自动恢复图表与已保存的方法参数且无需重新计算（也会随 `.maps` 工作区连同 CLS 参考光谱库一并保存和恢复，并完全兼容旧版 `.maps` 文件）。即使之后图谱的光谱维度发生变化，已保存的 CLS 得分与载荷仍可正常查看而不会崩溃。如需显式清除当前图谱的 MVA 结果，请点击**重置**。

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_cls_heatmap_overlay.png" alt="CLS 热图同步选区与 Spectra Viewer 载荷叠加" width="900"><br>
  <i>Modern Gray — 在 CLS <strong>热图</strong>中选中单个 MoS₂/Si 像素，与 <code>Map Viewer</code>（红色矩形框）同步，并在 <code>Spectra Viewer</code> 中叠加缩放后的 <code>MoS2</code>/<code>Si</code> 载荷、<code>Baseline</code>、<code>Sum Fit</code> 及彩色读数框。</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_scores_multiselect_sync.png" alt="CLS 得分图多点选区与 Map Viewer 及 Spectra Viewer 同步" width="900"><br>
  <i>Modern Gray — 在 CLS <strong>得分 (Scores)</strong> 散点图（<code>MoS2</code> vs <code>Si</code>）中多选薄片区域，<code>Map Viewer</code> 同步高亮对应像素，<code>Spectra Viewer</code> 叠加显示所有选中光谱（自动隐藏单谱载荷叠加）。</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_pca_heatmap_overlay.png" alt="PCA 热图选区与 Spectra Viewer 有符号载荷贡献叠加" width="900"><br>
  <i>Modern Gray — 对同一 MoS₂/Si 图谱执行 PCA（3 个主成分、均值中心化），展示 <code>PC1</code> 空间得分图及 <code>Spectra Viewer</code> 中的有符号 <code>PC1</code>/<code>PC2</code>/<code>PC3</code> 载荷贡献、虚线 <code>Mean</code> 与点划线 <code>Reconstruction</code>。</i>
</div>

- 添加 CLS 参考光谱时请留意实时重叠区间与 **VIF** 角标：VIF 偏高表明参考光谱存在强重叠，此时可通过**使用缩放范围**收窄 X 拟合区间、降低基线**阶数**或移除共线参考光谱来提升稳定性（也可通过 Python API / `CLSConfig` 启用 `ridge_alpha` 岭正则化）。
- 使用**推送至图谱查看器**（`Maps`）即可利用完整的晶圆图/线扫描工具分析 CLS 组分与误差图，或使用 *Subtract Selected Components* 在不修改原始数据的前提下扣除已知基底或背景信号。
- 使用**碎石图**（PCA）确定最佳主成分数量（观察累计方差解释率曲线中的“拐点”）。
- **载荷 (Loadings)** 图可展示哪些光谱特征对每个组分贡献最大。
- **热图**标签页可直观呈现所选组分得分在二维空间 `(x, y)` 分布图坐标中的富集位置。
- **得分 (Scores)** 图有助于发现数据集中的聚类分组与异常样本（离群点）。
- **残差**标签页有助于识别模型重构效果较差的光谱。
- 每个图表标签页底部均配有**主题化工具栏**，支持重置视图（Home）、平移（Pan）、框选缩放（Zoom）、查看实时坐标、打开**更多视图选项**（齿轮菜单：浅色/深色图表主题、X 轴单位、默认使用 `DEFAULT_COLORS` 的调色板、默认使用 `jet` 的热图色标、线宽、点大小、图例显示与外置、载荷曲线下面积填充、网格线、**剔除异常点**（*Remove Outlier*，热图默认勾选）、复制图像尺寸/主题以及重置）、复制到剪贴板（按住 `Ctrl + Click`，macOS 上为 `Cmd + Click`，可复制适用于 Excel 的制表符分隔数据）以及导出图像（PNG、SVG、PDF、TIFF、EPS）。

-----

### **4. 引用与参考文献** { #4-citations-and-references }

如果您使用这些 MVA 功能生成用于科研发表的结果，恳请引用以下介绍底层实现与核心算法的文献：

- **CLS / 主动集 NNLS 算法**：Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).
- **PCA 算法**：Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.
- **NMF 算法**：Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
