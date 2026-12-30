## **多元分析 (MVA)** { #multivariate-analysis-mva }

**SPECTROview** 内置了多元分析 (MVA) 工具，可通过**光谱** (`Spectra`) 和**二维图谱** (`Maps`) 工作区中的专用**多元分析 (MVA)** (Multivariate Analysis (MVA)) 标签页轻松访问。

> **注意**：`PCA` 与 `NMF` 至少需要 2 条激活光谱才能运行，而 `CLS` 只需 1 条或更多激活光谱（`N >= 1`）且启用至少 1 条参考光谱即可运行。

### **1. 支持的算法** { #1-supported-algorithms }

#### **1.1. 主成分分析 (PCA)** { #11-principal-component-analysis-pca }

一种通过正交变换对复杂光谱数据集进行降维的统计方法，能够揭示数据中最显著的方差变化模式。该实现基于奇异值分解 (SVD)。

- **参数**：
    - **主成分/组分数** (Components, 2–50，默认：`5`)：要保留的主成分数量。
    - **均值中心化** (Mean centering，开启/关闭)：是否在分析前减去平均光谱。默认：开启。
- **可用可视化图表**：摘要仪表盘、碎石图（方差解释率）、主成分载荷图、二维空间组分热图、得分图以及残差重构误差图。

#### **1.2. 非负矩阵分解 (NMF)** { #12-non-negative-matrix-factorization-nmf }

一种强大的矩阵分解算法，可将光谱数据分解为互不相同、可加的非负组分，通常对应于纯化学组分（端元，endmembers）。

- **参数**：
    - **主成分/组分数** (2–50，默认：`5`)：要提取的非负组分数量。
    - **最大迭代次数** (Max Iterations, 50–5000，默认：`500`)：最大更新迭代次数。
    - **容差** (Tolerance，默认：`1e-4`)：用于提前停止迭代的收敛阈值。
    - **随机种子** (Random Seed，默认：`42`)：用于确保结果可复现。
- **可用可视化图表**：摘要仪表盘、组分载荷图、二维空间组分热图、得分图以及残差重构误差图。

> **为什么 NMF 没有碎石图？**  
> 与严格按最大方差解释率对正交主成分进行排序的 PCA 不同，NMF 提取的是相互混合的非正交、可加组分（端元）。由于 NMF 组分既不正交，也不按方差大小顺序排列，因此无法为每个单独组分计算孤立的“方差解释率”百分比。要评估 NMF 模型，请通过**残差** (Residuals) 图评估重构质量，并通过**载荷 (Loadings)** 确认提取的组分是否对应于具有物理意义的光谱。

#### **1.3. 经典最小二乘法 (CLS)** { #13-classical-least-squares-cls }

一种有监督混合光谱拟合方法，用于定量评估已知纯组分参考光谱（载荷）在每条实测光谱中的贡献权重，并支持同步拟合多项式基线（Extended CLS / E-CLS）。

- **参考光谱（载荷）** (Reference Spectra (Loadings))：通过以下方式添加一条或多条纯组分光谱：
    - **+ 添加所选光谱** (+ Add selected spectra)：添加当前在 `Spectra Viewer` 中绘制的所选光谱；若查看器中启用了**平均所选光谱** (Average selected spectra)，则将平均光谱作为单个参考载荷添加。
    - *Load Files...* *（打开文件图标）*：通过 `m_io` 从磁盘加载外部光谱文件（TXT、CSV、WDF、SPC、L6S、NGS、DAT）。
    - 实时重叠区间与 **VIF**（方差膨胀因子）角标会在参考光谱重叠不足或高度共线时给出提示。
- **CLS 参数** (CLS Parameters)：
    - *Reference normalization*（`none`、`max`、`l2`、`area`，默认：`max`）：拟合前对每条参考光谱进行归一化。
    - **非负得分 (NNLS)** (Non-negative scores (NNLS)，默认：开启)：将组分贡献限制为非负值。
    - **归一化得分 (%)** (Normalize scores (%)，默认：关闭)：按每条光谱总和 100% 输出百分比得分。
    - *Single loading fit*（默认：关闭）：按最小残差将每条光谱唯一分配给最佳参考光谱。
    - *Add polynomial baseline* / *Baseline order*（`0–4`，默认：开启，阶数 `1`）：为每条光谱同步拟合正交归一化勒让德多项式基线。
    - *可选 X 范围*（`x_min`、`x_max`）：将拟合限制在指定光谱区间。
    - *Ridge α*（默认：`0.0`）：可选的 Tikhonov 岭正则化项，用于稳定强重叠参考光谱。
- **图谱与合成** (Map & Synthesis)：
    - **推送至图谱查看器** (Push to Map Viewer，*在 `Maps` 中*)：将 `CLS_<Ref>`、`CLS_RMSE`、`CLS_ErrorPct` 与 `CLS_R2` 列合并到图谱拟合结果表中，以便在 `Map Viewer` 中以二维/晶圆热图形式查看。
    - *Sum Selected Components* / *Subtract Selected Components*：以非破坏方式创建新数据集，包含所选组分的重构总和或扣除后的残差光谱。
- **可用可视化图表**：摘要仪表盘、参考载荷图、**单谱拟合** (Spectrum Fit：实测/总和/基线/单组分叠加图、残差子图与 `◀ / ▶` 切换按钮)、二维空间组分与拟合误差热图、得分图以及残差图。

------

### **2. 用户界面** { #2-user-interface }

**多元分析 (MVA)** 标签页采用**左右分栏布局**：

#### **2.1. 左侧面板 — 控制区** { #21-left-panel-controls }

- **方法选择**：使用单选按钮在 `PCA`、`NMF` 与 `CLS` 之间切换。
- **参数控制**：所有可调参数均以交互式图形界面控件（数值微调框、复选框、参考光谱表）呈现，且仅显示当前所选方法对应的相关控件。
- **运行按钮**：点击 ▶ **运行分析** (Run Analysis)，使用当前参数执行分析（大型图谱会自动在后台线程运行）。
- **导出**：将结果（得分，存在空间坐标时附带 `(X, Y)`）发送至**图表** (`Graphs`) 工作区以进行进一步分析。

#### **2.2. 右侧面板 — 分页图表区** { #22-right-panel-tabbed-plots }

分析结果在多个标签页中展示，每个标签页底部均配有主题化控制栏（重置视图/Home、平移、缩放、实时坐标、复制到剪贴板 / `Ctrl + Click` 复制 TSV 数据和导出图像）：

| 标签页 | PCA | NMF | CLS | 说明 |
|--------|-----|-----|-----|------|
| **摘要** (Summary) | ✅ | ✅ | ✅ | 组合式仪表盘，同屏展示碎石图 [PCA]、载荷与得分/拟合误差概览 |
| **碎石图** (Scree Plot) | ✅ | - | - | 各主成分方差解释率的柱状图及累计贡献率曲线 |
| **载荷 (Loadings)** | ✅ | ✅ | ✅ | 叠加显示在波数轴上的光谱载荷或参考光谱轮廓曲线 |
| **单谱拟合** (Spectrum Fit) | - | - | ✅ | 单条光谱的实测、重构总和、基线与各组分叠加图，配套残差子图及 `◀ / ▶` 切换按钮 |
| **热图** (Heatmap) | ✅ | ✅ | ✅ | 可选组分的二维空间得分分布图，以及 CLS 的 `Fit Error (RMSE)`、`Fit Error (%)`、`1 - R²` 和 `Dominant Component` *(存在 `(x, y)` 坐标时)* |
| **得分 (Scores)** | ✅ | ✅ | ✅ | 支持选择 X/Y 组分轴与点击定位的二维散点图 |
| **残差** | ✅ | ✅ | ✅ | 逐条光谱的重构误差，用于评估模型质量 |

### **3. 使用技巧** { #3-tips }

- 使用**碎石图**确定最佳主成分数量（观察累计方差解释率曲线中的“拐点”）。
- **载荷 (Loadings)** 图可展示哪些光谱特征对每个组分贡献最大。
- **热图**标签页可直观呈现所选组分得分在二维空间 `(x, y)` 分布图坐标中的富集位置。
- **得分 (Scores)** 图有助于发现数据集中的聚类分组与异常样本（离群点）。
- **残差**标签页有助于识别模型重构效果较差的光谱。
- 在 **CLS** 模式下，可在**单谱拟合**中检查各条光谱的组分分解与残差，并按需开关**组分** (Components)、**总和** (Sum)、**基线** (Baseline) 与**残差** (Residual) 曲线。
- 点击**得分 (Scores)** 中的任意散点或**热图**中的任意像素，即可在当前查看器（以及 CLS 的**单谱拟合**）中直接定位该光谱。
- 添加 CLS 参考光谱时请留意实时重叠区间与 **VIF** 角标：VIF 偏高表明参考光谱存在强重叠，此时启用 **Ridge α** 或收窄 X 拟合区间可提升得分稳定性。
- 使用**推送至图谱查看器**（`Maps`）即可利用完整的晶圆图/线扫描工具分析 CLS 组分与误差图，或使用 *Subtract Selected Components* 在不修改原始数据的前提下扣除已知基底或背景信号。
- 每个图表标签页底部均配有**主题化工具栏**，支持重置视图（Home）、平移（Pan）、框选缩放（Zoom）、查看实时坐标、打开**更多视图选项**（齿轮菜单：浅色/深色图表主题、X 轴单位、默认使用 `DEFAULT_COLORS` 的调色板、热图色标、线宽、点大小、图例显示与外置、填充载荷曲线下面积、网格线、复制图像尺寸/主题以及重置）、复制到剪贴板（按住 `Ctrl + Click`，macOS 上为 `Cmd + Click`，可复制适用于 Excel 的制表符分隔数据）以及导出图像（PNG、SVG、PDF、TIFF、EPS）。

-----

### **4. 引用与参考文献** { #4-citations-and-references }

如果您使用这些 MVA 功能生成用于科研发表的结果，恳请引用以下介绍底层实现与核心算法的文献：

- **PCA 算法**：Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.
- **NMF 算法**：Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
- **CLS / 主动集 NNLS 算法**：Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).
