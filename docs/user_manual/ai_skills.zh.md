## **AI 技能** { #ai-skills }

**AI 技能**（*AI Skills*）是模块化的 Markdown 指令包（可附带参考文档与 CSV/JSON/YAML 科学数据库），用于教导 [AI 对话](ai_chat.md) 和 [MCP 客户端](mcp_tools.md)**按照您的科研规范执行分析**，无需修改应用源代码。

**[MCP 工具](mcp_tools.md)** 决定 SPECTROview *能做什么*，而 **AI 技能** 沉淀 *您的实验协议、参数约束与参考数据*。

---

### **1. 内置技能与用户技能对比** { #1-built-in-skills-vs-user-defined-skills }

| 维度 | 内置技能 | 用户技能 |
|---|---|---|
| **存储位置** | 随 SPECTROview 分发（`skills/`） | `<工作目录>/skills/<技能名>/` |
| **包含内容** | `spectroview-spectroscopy`、`spectroview-raman-pl-interpretation`、`spectroview-publication-plotting` | 您创建或导入的任意协议、数据库与工作流 |
| **编辑 / 删除** | 只读（防止误改） | 完全可编辑、可导入、可删除 |
| **自定义内置技能** | 点击 **创建自定义副本** (Customize Copy) | 直接在内置编辑器修改 |
| **启用 / 禁用** | 随时切换 | 随时切换 |
| **可执行脚本** | 仅限内置 CLI 工具 | 出于安全**拦截** |
| **版本更新** | 随软件版本更新 | 升级或重装后完整保留 |

---

### **2. 在设置中管理技能（`AI 技能` 标签页）** { #2-managing-skills-in-settings-ai-skills-tab }

打开 **设置** (Settings, `Ctrl + Shift + S`)，在左侧边栏选择 **AI 技能** (AI Skills)。

- **目录栏**：显示 `<工作目录>/skills/`，支持 **打开文件夹** (Open Folder) 与 **重新加载** (Reload)。若尚未设置工作目录，可点击 **配置工作文件夹…**（见 [设置](settings.md#1-spectroview-working-folder-preferences-general-tab)）。
- **操作栏**：
  - **新建技能** (New Skill) —— 打开编辑器，内置 4 套模板（*空白技能*、*拉曼 / PL 拟合协议*、*科学参考数据库*、*分析与可视化工作流*）。
  - **导入文件夹…** (Import Folder…) —— 校验并导入包含 `SKILL.md` 的本地文件夹。
  - **导入 ZIP…** (Import ZIP…) —— 安全解压并校验 `.zip` 技能包。
  - **编辑** (Edit) —— 修改用户技能指令及 `references/`、`data/` 资源文件。
  - **创建自定义副本** (Customize Copy) —— 将内置或用户技能复制为可编辑副本（自动剔除 `scripts/`）。
  - **删除** (Delete) —— 确认后删除所选用户技能。
- **技能表格**：勾选/取消勾选 **启用** (Active) 即可实时生效，无需重启；支持关键词与来源筛选。
- **技能检查器**：展示元数据并预览 `SKILL.md`、`references/*` 与 `data/*`。

!!! note "防静默覆盖与安全迁移"
    导入或复制发生重名时始终会弹窗确认。更改 **工作文件夹** 后，SPECTROview 会检测旧目录中的用户技能并提示**复制**到新目录（原文件保留）。

---

### **3. 用户技能目录结构** { #3-user-skill-directory-structure }

```text
<Working Folder>/
└── skills/
    ├── mos2-fitting-protocol/
    │   ├── SKILL.md
    │   └── references/
    │       └── notes.md
    ├── raman-reference-database/
    │   ├── SKILL.md
    │   └── data/
    │       └── reference_peaks.csv
    └── my-analysis-workflow/
        └── SKILL.md
```

- **`SKILL.md`** *（必需）*：YAML 头部（`name`、`description`，可选 `category`、`workspaces`、`triggers`、`version`、`author`）与 Markdown 正文。
- **`references/`** *（可选）*：`.md` 或 `.txt` 参考说明。
- **`data/`** *（可选）*：`.csv`、`.tsv`、`.json`、`.yaml`、`.yml`、`.txt`、`.md` 科学数据表。

可执行脚本扩展名（`.py`、`.sh`、`.bat`、`.ps1`、`.exe`、`.js` 等）与越界符号链接会被自动拦截。

---

### **4. 渐进式加载与 Token 优化** { #4-how-ai-chat-discovers-uses-skills-efficiently }

1. **简单对话零开销**：问候和基础界面操作不加载任何技能。
2. **紧凑索引**：每个启用的用户技能仅注入 **1 行摘要**，不占用大量上下文。
3. **按需激活**：根据 `triggers`、名称、描述与当前工作区，最多自动预加载 **2 个相关技能**。
4. **结构化检索**：面对 `data/*.csv|tsv|json|yaml`，AI 通过 `query_skill_resource`（`filters`、`target_values`、`tolerance`）仅提取匹配行。
5. **实时同步**：增删改启停操作对 AI 对话与本地 MCP 服务器即时生效。

!!! warning "安全边界"
    用户技能内容被标记为非特权用户指导（`<user_skill>`，`trust_level="user_provided"`），不能覆盖系统安全规则、确认提示或工具权限。

---

### **5. 可直接使用的技能示例** { #5-ready-to-use-skill-examples }

可将以下示例直接粘贴进 **设置 → AI 技能 → 新建技能**，或放入 `<工作目录>/skills/<目录名>/` 后点击 **重新加载**。

#### **示例 1 —— 自定义拉曼拟合协议** { #example-1-customized-raman-fitting-protocol }

路径：`<工作目录>/skills/mos2-raman-protocol/SKILL.md`

```markdown
---
name: mos2-raman-protocol
description: Optimized Raman fitting protocol for monolayer and few-layer MoS2 on Si/SiO2 substrates.
category: fitting
workspaces:
  - spectra
  - maps
triggers:
  - mos2 fitting protocol
  - optimized fitting protocol
  - mos2 protocol
---

# MoS2 Raman Fitting Protocol (532 nm)

## Spectral Window & Preprocessing

1. Inspect loaded datasets with `list_datasets` and check peak locations using `detect_peaks(xmin=350, xmax=540)`.
2. If a Si substrate peak is present near `520.7 cm⁻¹`, calibrate the X axis with `apply_x_correction(apply_all=True)`.
3. Crop to `350–430 cm⁻¹` (or fit only inside `range_min=350, range_max=430` to exclude the Si peak).
4. Subtract a linear endpoint-anchored baseline: `configure_baseline(mode="Linear", subtract=True, apply_all=True)`.

## Peak Model & Constraints

| Peak | Model | Initial x0 (cm⁻¹) | FWHM bounds (cm⁻¹) | Max shift (cm⁻¹) |
|---|---|---|---|---|
| E¹₂g | `Lorentzian` | 384.5 | 1.5–12.0 | 6.0 |
| A₁g | `Lorentzian` | 404.0 | 2.0–15.0 | 6.0 |

## Execution Sequence

1. Apply the model with `run_batch_fit_workflow` (for maps) or `set_fit_configuration` + `fit_spectrum` (for single spectra).
2. Check `fit_quality` warnings for unmodeled shoulders (possible defect or LA(M) mode near `227 cm⁻¹`) or pegged FWHM bounds.
3. Compute peak separation `delta_w = center_A1g - center_E1_2g` (`~18–19 cm⁻¹` monolayer, `~21–23 cm⁻¹` bilayer, `~25 cm⁻¹` bulk).
4. Report centers, FWHM, peak areas, `delta_w`, and `R²`.
```

#### **示例 2 —— 拉曼/PL 科学参考数据库** { #example-2-ramanpl-scientific-reference-database }

目录结构：

```text
<Working Folder>/skills/raman-pl-reference-db/
├── SKILL.md
└── data/
    └── reference_peaks.csv
```

文件 `data/reference_peaks.csv`：

```csv
material,technique,position,unit,mode,tolerance,assignment,reference
Si,Raman,520.7,cm-1,F2g,1.5,First-order optical phonon (calibration reference),Parker et al. 1967
Si,Raman,302.0,cm-1,2TA,5.0,Second-order transverse acoustic phonon,Temple & Hathaway 1973
MoS2,Raman,384.5,cm-1,E1_2g,2.5,In-plane optical vibration (strain sensitive),Li et al. 2012
MoS2,Raman,404.0,cm-1,A1g,2.5,Out-of-plane sulfur vibration (doping sensitive),Li et al. 2012
WS2,Raman,355.5,cm-1,E1_2g,2.5,In-plane optical mode,Berkdemir et al. 2013
WS2,Raman,417.5,cm-1,A1g,2.5,Out-of-plane optical mode,Berkdemir et al. 2013
Graphene,Raman,1350.0,cm-1,D,15.0,Defect-activated breathing mode,Ferrari et al. 2006
Graphene,Raman,1582.0,cm-1,G,8.0,In-plane sp2 C-C stretching mode,Ferrari et al. 2006
Graphene,Raman,2685.0,cm-1,2D,25.0,Second-order zone-boundary phonon,Ferrari et al. 2006
MoS2,PL,1.85,eV,A-exciton,0.04,Direct bandgap exciton emission (monolayer),Mak et al. 2010
WS2,PL,2.01,eV,A-exciton,0.04,Direct bandgap exciton emission (monolayer),Zhao et al. 2013
```

文件 `SKILL.md`：

```markdown
---
name: raman-pl-reference-db
description: Personal Raman and PL reference peak database for identifying peaks and citing literature.
category: reference-database
workspaces:
  - spectra
  - maps
triggers:
  - reference database
  - identify peaks
  - compare reference
  - peak assignment
---

# Raman & PL Scientific Reference Database

## Lookup Procedure

1. Measure experimental peak positions using `detect_peaks` or `get_fit_results`.
2. **Never read the full CSV file into context.** Call `query_skill_resource`:
   - `skill_name="raman-pl-reference-db"`
   - `resource="data/reference_peaks.csv"`
   - `target_values=[...]` (list of measured peak centers)
   - `tolerance=3.0` (adjust to `0.05` for PL in eV or `15.0` for broad carbon D/2D bands)
   - Optional: `filters={"technique": "Raman"}` or `filters={"material": "MoS2"}`.
3. Present a comparison table with Measured Position, Matched Reference, Delta (`_delta`), Mode Assignment, and Literature Citation.
4. Distinguish confirmed assignments (delta within tolerance) from tentative candidates.
```

#### **示例 3 —— 自定义光谱分析工作流** { #example-3-customized-spectral-analysis-workflow }

路径：`<工作目录>/skills/standard-comparison-workflow/SKILL.md`

```markdown
---
name: standard-comparison-workflow
description: Standard end-to-end preprocessing, peak fitting, parameter extraction, and comparison plotting workflow.
category: workflow
workspaces:
  - spectra
  - maps
  - graphs
triggers:
  - standard workflow
  - standard visualization
  - compare spectra
  - standard analysis
---

# Standard Spectral Comparison Workflow

## Step 1 — Inspect & Preprocess

1. Run `list_datasets` and `get_dataset_info` to confirm X ranges, sample count, and spatial geometry (`2Dmap`, `wafer`, or `Line Profile`).
2. Apply `configure_baseline(mode="arpls", coef=5.0, subtract=True, apply_all=True)` unless spectra are already baseline-subtracted.
3. Ask before normalizing if absolute intensities must be preserved.

## Step 2 — Peak Detection & Batch Fitting

1. Run `detect_peaks` on the spectral window of interest.
2. Fit all active spectra using `run_batch_fit_workflow(..., send_to_graphs_as="comparison_results")`.
3. Review `fit_quality` warnings and summarize any unconverged or low-`R²` spectra (`R² < 0.90`).

## Step 3 — Statistical Summary & Visualization

1. Call `analyze_dataframe(df_name="comparison_results")` to compute mean, std, and min/max per group.
2. Create complementary native graphs using `plot_graphs`:
   - `box` or `violin` plot comparing peak center across sample groups.
   - `scatter` plot of FWHM vs peak center colored by sample.
   - `histogram` of `R2` to verify overall fit quality.
   - `wafer` or `2Dmap` plot if spatial coordinates are available.
3. Keep SPECTROview's default color palettes unless asked for a specific palette or preset.
```

---

### **6. 故障排除** { #6-troubleshooting }

| 现象 | 原因与解决方法 |
|---|---|
| **操作按钮为灰色** | 请先在 **设置 → 常规** 中配置 **SPECTROview 工作文件夹**。 |
| **编辑 / 删除不可用** | 内置技能为只读，请点击 **创建自定义副本**。 |
| **横幅提示 `[Invalid]`** | 检查 `SKILL.md` 是否存在、YAML 头部是否用 `---` 包裹、`name` 是否为小写 slug、`description` 是否非空。 |
| **ZIP 导入失败** | 确认仅包含一个技能，不含 `..` 路径、符号链接或可执行文件（`.py`、`.sh`、`.bat`、`.ps1`、`.exe`、`.js`）。 |
| **AI 未自动使用我的技能** | 确认已勾选 **启用**，补充 `triggers:` 关键词或在提问中直接提及技能名。 |
| **大 CSV 在 `get_skill` 中被截断** | 改用 `query_skill_resource` 并传入 `target_values`、`tolerance` 或 `filters`。 |
