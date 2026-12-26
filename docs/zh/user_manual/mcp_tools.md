## **MCP 工具** { #mcp-tools }

**Model Context Protocol (MCP)** 是一种开放标准，使 AI 模型能够安全、可预期地调用应用内的结构化功能。在 SPECTROview 中，统一的 MCP 服务器同时驱动：

1. **内置 [AI 对话](ai_chat.md)**（进程内自动连接，零配置）。
2. **外部 AI 宿主**（Claude Code、Claude Desktop、Cursor、VS Code、Antigravity 或自定义脚本），通过本地回环 Streamable HTTP 端点（`http://127.0.0.1:8765/mcp`）。

完整目录包含 **74 个类型化工具**、**11 个只读资源** 与 **3 个工作流提示**。

---

### **1. AI 如何在 SPECTROview 中使用 MCP 工具** { #1-how-ai-uses-mcp-tools-in-spectroview }

AI 不会生成一次性脚本或要求您手动导出 CSV，而是直接调用原生 MCP 工具：

1. **检查** —— 通过 `get_context`（`spectroview://...`）或只读工具（`list_datasets`、`get_dataset_info`、`detect_peaks`）读取实时状态。
2. **指导** —— 通过 `get_skill` 与 `query_skill_resource` 读取技能说明或查询 CSV/JSON 参考数据库（见 [AI 技能](ai_skills.md)）。
3. **执行** —— 直接在 SPECTROview 引擎中完成预处理、VBF 拟合、MVA、空间统计与绘图。
4. **验证与导出** —— 检查 `fit_quality` 警告，优化样式，并仅在明确要求时写入文件。

所有工具均返回统一的 JSON 结构：

```json
{"ok": true, "result": { ... }}
```

出错时返回：

```json
{"ok": false, "error": {"code": "ERROR_CODE", "message": "Actionable details"}}
```

---

### **2. 工具分类（74 个工具）** { #2-tool-categories-74-tools }

| 分类 | 核心工具 | 用途 |
|---|---|---|
| **工作区、数据集与持久化** | `get_application_state`, `get_active_workspace`, `set_active_workspace`, `load_files`, `list_datasets`, `get_dataset_info`, `get_active_map`, `list_spectra`, `select_spectra`, `select_map`, `select_dataframe`, `set_spectra_active`, `extract_map_spectra`, `save_workspace`, `export_spectral_data`, `convert_renishaw_map`, `remove_dataset`, `clear_workspace` | 加载文件与归档、查看元数据与空间几何（`2Dmap`、`wafer`、`Line Profile`）、筛选 ROI、管理选择、保存与导出。 |
| **光谱预处理** | `configure_baseline`, `apply_x_correction`, `reset_preprocessing`, `crop_spectrum`, `normalize_spectrum` | 裁剪、归一化、按 Si `520.7 cm⁻¹` 校准 X 轴（`apply_all=True`）、应用全部 7 种基线模式（`Linear` 自动端点锚定）。 |
| **寻峰与 VBF 拟合** | `detect_peaks`, `list_fitting_models`, `set_fit_configuration`, `run_batch_fit_workflow`, `fit_spectrum`, `delete_peaks`, `get_fit_configuration`, `get_fit_status`, `cancel_fit`, `get_fit_results`, `enrich_fit_results`, `send_results_to_graphs`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template` | 噪声自适应寻峰（含 `p95` 扫描与 `calibration_hint`）、8 种模型、JSON 模板、含 `fit_quality` 诊断的批拟合及内存直传 **图表**。 |
| **数据分析、MVA 与空间** | `query_dataframe`, `transform_dataframe`, `analyze_dataframe`, `get_statistics`, `run_pca`, `run_nmf`, `compute_spectral_parameters`, `get_map_heatmap`, `extract_map_profile`, `spectroscopy_calculator` | 筛选表格、计算衍生列、PCA/NMF、计算光谱指标、按晶圆隔离的热力图与 `Zone`/`Quadrant` 统计、提取线剖面与 4 种光谱计算器。 |
| **原生图表与导出** | `describe_graph_capabilities`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `duplicate_graph`, `delete_graph`, `show_graph`, `undo_graph_action`, `redo_graph_action`, `apply_graph_style`, `list_graph_styles_and_recipes`, `save_graph_style_template`, `save_plot_recipe`, `apply_plot_recipe`, `export_graph`, `compose_multipanel_figure` | 全部 20 种样式与 10 种预设、模板/配方、撤销/重做、导出（`PNG`/`TIFF`/`SVG`/`PDF`/`EPS`，72–1200 DPI，期刊预设）。 |
| **AI 技能与资源查询** | `get_skill`, `query_skill_resource` | 按需读取内置/用户技能指南，并对 CSV/TSV/JSON/YAML 数据库执行筛选或峰位匹配（`target_values`、`tolerance`），避免整表加载。 |

完整参数与开发指南请参阅 [开发者指南 — 本地 MCP 服务器](../developer/mcp_server.md)。

#### **11 个只读资源（`spectroview://`）** { #11-read-only-resources-spectroview }

- `application/state`、`workspace/current`、`datasets`、`dataframes/detail`
- `graphs/current`、`graphs/detail`、`styles_and_recipes`、`capabilities`
- `fit/current`、`fit/results`、`skills`

*（内置 AI 对话通过 `get_context(uri=...)` 读取。）*

#### **3 个工作流提示** { #3-workflow-prompts }

- `spectrum_fitting_workflow` —— 检查 → 预处理 → 拟合 → 报告。
- `hyperspectral_map_workflow` —— 加载图谱 → 批拟合 → 图表 → 导出。
- `publication_plotting_workflow` —— 多面板拼图与期刊级导出。

---

### **3. 连接外部 AI 宿主** { #3-connecting-external-ai-harnesses }

#### **步骤 1：启用本地 MCP 服务器** { #step-1-enable-the-local-mcp-server }

1. 打开 **设置** (Settings, `Ctrl + Shift + S`) → **AI 设置**。
2. 在 **本地 MCP 服务器** 下勾选 **Enable local Model Context Protocol (MCP) endpoint**。
3. 保持默认端口 **`8765`**（或选择 `1024–65535` 内的空闲端口）。
4. 点击 **保存** (Save)，端点 `http://127.0.0.1:8765/mcp` 即刻启动。

连接期间请保持 SPECTROview 处于打开状态。

#### **步骤 2：配置外部客户端** { #step-2-configure-your-client }

=== "Claude Code"

    ```bash
    claude mcp add --transport http spectroview http://127.0.0.1:8765/mcp
    ```

=== "Claude Desktop / Antigravity / Cursor"

    ```json
    {
      "mcpServers": {
        "spectroview": {
          "url": "http://127.0.0.1:8765/mcp"
        }
      }
    }
    ```

=== "VS Code (MCP)"

    ```json
    {
      "servers": {
        "spectroview": {
          "type": "http",
          "url": "http://127.0.0.1:8765/mcp"
        }
      }
    }
    ```

=== "Generic Streamable HTTP"

    ```text
    Transport: Streamable HTTP
    URL:       http://127.0.0.1:8765/mcp
    Host:      127.0.0.1 or localhost only
    ```

---

### **4. 实用 MCP 工作流示例** { #4-practical-mcp-workflow-examples }

#### **示例 A —— 单谱自动拟合** { #example-a-automated-single-spectrum-fit }

1. `load_files(workspace="spectra", file_paths=["/path/to/MoS2_Raman.spc"])`
2. `detect_peaks(dataset_id="spectra:MoS2_Raman", xmin=330, xmax=490)`
3. `set_fit_configuration(workspace="spectra", baseline={"mode": "Linear", "is_subtracted": True}, peaks=[{"model": "Lorentzian", "x0": 384.5}, {"model": "Lorentzian", "x0": 404.0}])`
4. `fit_spectrum(workspace="spectra", wait=True)`
5. `get_fit_results(workspace="spectra", collect=True)`

#### **示例 B —— 对用户技能数据库执行峰位匹配** { #example-b-peak-matching-against-a-user-skill-database }

1. `detect_peaks(dataset_id="spectra:unknown_sample")` → 返回 `[384.8, 403.5, 520.9]`。
2. `query_skill_resource(skill_name="my-raman-database", resource="data/reference_peaks.csv", target_values=[384.8, 403.5, 520.9], tolerance=3.0)` → 仅返回按最小 `|_delta|` 排序的匹配行。

#### **示例 C —— 批拟合、统计与多面板导出** { #example-c-batch-fit-analyze-multi-panel-export }

1. `run_batch_fit_workflow(workspace="maps", peaks=[...], baseline={"mode": "arpls", "is_subtracted": True}, send_to_graphs_as="batch_fit")`
2. `analyze_dataframe(df_name="batch_fit")`
3. `plot_graphs(plots=[...])`
4. `compose_multipanel_figure(graph_ids=[1, 2], output_path="/path/to/fig.pdf", shared_labels=True, show_panel_labels=True, overwrite=False)`

---

### **5. 安全与故障排除** { #5-security-troubleshooting }

!!! warning "本地安全边界"
    - 严格绑定 **`127.0.0.1`**，不会暴露给局域网或互联网。
    - 每个工具均带有 `ToolAnnotations` 权限标记。
    - 写入类工具不会隐式创建父目录，且未显式传入 `overwrite=true` 时拒绝覆盖已有文件。

| 现象 | 原因与解决方法 |
|---|---|
| **连接被拒绝** | 在 **设置 → AI 设置** 开启 **本地 MCP 服务器**、保存并保持程序运行。 |
| **HTTP 421 Misdirected Request** | 使用 `http://127.0.0.1:<port>/mcp` 或 `http://localhost:<port>/mcp`。 |
| **`APPLICATION_NOT_READY`** | 等待 SPECTROview 启动完成后重试。 |
| **`MAIN_THREAD_TIMEOUT`** | 关闭阻塞 Qt 事件循环的模态对话框后重试。 |
| **`OVERWRITE_REQUIRED`** | 目标文件已存在，请显式传入 `overwrite=true` 或更换路径。 |
| **`SKILL_DISABLED`** | 前往 **设置 → AI 技能** 重新启用对应技能。 |
