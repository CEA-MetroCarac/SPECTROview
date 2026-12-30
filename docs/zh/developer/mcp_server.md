# 本地 MCP 服务器 { #local-mcp-server }

SPECTROview 可以将当前运行中的桌面应用程序状态及科学工作流暴露给同一台计算机上的受信任 MCP 客户端。该服务器**默认关闭**，仅绑定到 `127.0.0.1`，并使用 MCP Streamable HTTP，默认地址为 `http://127.0.0.1:8765/mcp`。

## 架构 { #architecture }

```mermaid
flowchart TD
    GUI["PySide6 GUI"] --> VM["工作区 ViewModels"]
    CHAT["内置 AI 对话 (VMChat + MCPHub)"] --> DESK["create_desktop_mcp_server (74 个工具、11 个资源、3 个提示)"]
    CHAT --> CTX["VMChatContext -> SpectroviewApplicationAPI"]
    CTX --> API["SpectroviewApplicationAPI"]
    HTTP["本地 MCP Streamable HTTP"] --> TOOLS["共享 FastMCP 工具 (server.py)"]
    HTTP --> DESK
    TOOLS --> API
    DESK --> API
    API --> MIXINS["Mixins: datasets / fitting / analysis / graphs"]
    MIXINS --> DISPATCH["Qt 主线程调度器"]
    DISPATCH --> VM
    VM --> STORE["SpectraStore / MGraph / VBF 引擎 / MMVA"]
    MIXINS --> COMPOSE["VGraph 与 compose_multipanel_figure_from_widgets"]
```

系统中存在两套相关 API：

- `spectroview.api` 为 Python 脚本创建独立的无头工作区。
- `spectroview.application.SpectroviewApplicationAPI` 控制当前运行的桌面会话，由四个领域 Mixin（`service_datasets.py`、`service_fitting.py`、`service_analysis.py`、`service_graphs.py`）组成，是 MCP 使用的唯一实时边界。

MCP 层不包含任何拟合、预处理或渲染算法，而是直接复用现有 ViewModel、`SpectraStore`、`graph_control`、`MPlotRecipeStore`、`MStyleTemplateStore`、`MMVA`、`spectral_parameters`、`m_quick_calculators` 和向量化批量拟合（VBF）引擎。图形渲染与多面板拼图复用 `VGraph`、`export_with_theme_override` 和 `compose_multipanel_figure_from_widgets`。

### 为何采用内嵌式 Streamable HTTP { #why-embedded-streamable-http }

| 方案 | 结论 |
|---|---|
| 内嵌于桌面进程 | 已采用。直接访问实时状态，只需一道 Qt 线程调度边界。 |
| 独立 localhost 服务 + 自定义 IPC | 已放弃。增加额外协议和状态同步复杂度。 |
| 独立 stdio MCP 进程 + IPC 桥接 | 不适合实时桌面状态，因为状态所有者本身就是 GUI。 |

Streamable HTTP 取代了已弃用的 SSE 传输协议。Uvicorn 运行在守护线程中，`LocalMCPRuntime.stop()` 负责确定性关闭，ASGI 应用保留 SDK 的 localhost Host/Origin 安全校验。

## 启用与连接 { #enable-and-connect }

1. 打开 **Settings → AI Settings → Local MCP Server**。
2. 勾选 **Enable local MCP endpoint**。
3. 保留默认端口或选择 `1024`–`65535` 之间的空闲端口。
4. 点击 **Save**，端点会立即启动而无需重启。
5. 将 MCP 客户端配置为界面显示的 Streamable HTTP URL：

   ```text
   http://127.0.0.1:8765/mcp
   ```

使用期间需保持 SPECTROview 打开；关闭选项或退出应用会自动停止服务器。

## 安全与权限 { #security-and-permissions }

- 监听地址硬编码为 IPv4 回环地址，不对外网或局域网开放。
- 本地版本不包含身份认证，请勿代理或转发端口。
- 读写工具严格分离并通过 `read_only_hint`、`destructive_hint`、`idempotent_hint`、`open_world_hint` 标注。
- 所有写盘工具（`export_results`、`export_spectral_data`、`export_graph`、`compose_multipanel_figure`、`save_workspace`、`save_fit_model_template`、`convert_renishaw_map`）均要求显式路径、不会隐式创建父目录，且仅在 `overwrite=true` 时才允许覆盖已有文件。
- 不会从只读请求中隐式删除数据集或图表。
- 所有 AI/MCP 文件读写入口均通过 `spectroview/ai_features/utils/security.py` 校验路径与扩展名（阻止 UNC/设备路径、空字节、敏感系统或凭据目录以及向 `spectroview/` 包目录写入）。`WorkspaceIO.load_workspace` 实施压缩包安全限制（最多 5,000 个条目、解压上限 2 GB、拒绝路径穿越、大于 10 MB 时检查 >200× 压缩比），`LocalMCPRuntime` 为 Uvicorn 设置 `timeout_keep_alive=15` 和 `limit_concurrency=32`。

## 工具列表 { #tools }

外部桌面 MCP 配置文件共暴露 **74 个工具**，按五大领域分组。每个应用工具返回统一 JSON 封装：

```json
{"ok": true, "result": {}}
```

或稳定的错误码与信息：

```json
{"ok": false, "error": {"code": "NO_ACTIVE_GRAPH", "message": "No graph is active."}}
```

### 应用、工作区与选择 { #application-workspace-and-selection }

| 工具 | 用途 | 权限 |
|---|---|---|
| `get_application_state` | 当前工作区、选择、工作目录、对象数量、拟合进度、MCP 状态 | 只读 |
| `get_active_workspace` | 当前可见工作区标签页 | 只读 |
| `set_active_workspace` | 切换工作区（`spectra`、`maps`、`graphs`） | 写入 |
| `get_current_selection` | 当前工作区的选择项 | 只读 |
| `show_graph` | 置顶应用窗口并聚焦指定图表 | 只读 |

### 数据集、光谱、成像与持久化 { #datasets-spectra-maps-and-persistence }

| 工具 | 用途 | 权限 |
|---|---|---|
| `list_datasets` | 列出所有光谱、成像及 DataFrame 及稳定 ID | 只读 |
| `get_dataset_info` | 数据形状、X 范围、预处理/拟合状态、空间边界与几何类型（`2d_grid`/`wafer`/`line_scan`/`ambiguous`）、推断晶圆直径（仅 wafer）与元数据 | 只读 |
| `list_spectra` | 分页列出光谱（启用状态、坐标、拟合收敛状态） | 只读 |
| `get_spectrum` | 原始/处理后 X/Y 以及可选基线、拟合曲线、分峰、残差与参数 | 只读 |
| `get_current_spectrum` | 获取 Spectra/Maps 当前选中光谱 | 只读 |
| `get_active_map` | 获取当前活动成像的配置与选择元数据 | 只读 |
| `load_files` | 加载光谱、成像、DataFrame 或 `.spectra`/`.maps`/`.graphs` 工作区 | 写入 |
| `load_dataframe` | 直接加载 CSV/TSV/Excel 到 Graphs | 写入 |
| `select_spectra` | 按名称、索引、全选或空间 ROI (`region`) 选择光谱 | 写入 |
| `select_map` | 选择当前成像、`map_type`（`'2Dmap'`、`'Line Profile'`、`'Wafer_100mm'`、`'Wafer_200mm'`、`'Wafer_300mm'`、`'wafer'` 或 `'auto'`）及对比成像 | 写入 |
| `select_dataframe` | 选择 Graphs 中的当前 DataFrame | 写入 |
| `set_spectra_active` | 启用或排除参与批处理/拟合的光谱 | 写入 |
| `extract_map_spectra` | 将选中/ROI 成像光谱提取到 Spectra 工作区 | 写入 |
| `remove_dataset` | 按 `dataset_id` 移除数据集 | 破坏性写入 |
| `clear_workspace` | 清空指定工作区 | 破坏性写入 |
| `save_workspace` | 保存原生 `.spectra`、`.maps` 或 `.graphs` 归档 | 写入磁盘 |
| `export_spectral_data` | 将 X/Y 矩阵导出为 CSV、TXT 或 TSV | 写入磁盘 |
| `export_results` | 导出拟合结果（或 Graphs DataFrame）为 CSV/Excel | 写入磁盘 |
| `convert_renishaw_map` | 将 Renishaw InVia 长格式 TXT 转换为宽矩阵 TXT | 写入磁盘 |

### 预处理、拟合模型与 VBF 拟合 { #preprocessing-fit-models-and-vbf-fitting }

| 工具 | 用途 | 权限 |
|---|---|---|
| `crop_spectrum` | 裁剪光谱范围 | 破坏性写入 |
| `normalize_spectrum` | 按指定因子 `factor` 或 `mode="max"` 归一化 | 写入 |
| `configure_baseline` | 配置（并可选扣除）7 种基线模式之一（省略 `points` 时 `Linear` 自动锚定端点） | 破坏性写入 |
| `subtract_baseline` | 扣除已配置的基线 | 破坏性写入 |
| `apply_x_correction` | 将实测 Si 峰校准至 520.7 cm⁻¹（支持 `apply_all=True` 或撤销） | 写入 |
| `reset_preprocessing` | 重置 `all`、`baseline`、`intensity_correction`（别名：`normalization`）或 `x_correction` | 破坏性写入 |
| `detect_peaks` | 噪声自适应寻峰（信噪比、实测 FWHM、不对称度、基线、`calibration_hint`；省略 `spectrum` 时扫描图谱 `p95`；惰性 `scipy.signal`/`scipy.ndimage`） | 只读 |
| `list_fitting_models` | 列出 8 种 VBF 模型、参数名、7 种基线模式及默认设置 | 只读 |
| `get_fit_configuration` | 读取当前拟合模型配置 | 只读 |
| `set_fit_configuration` | 构建经校验的 VBF 拟合模型（峰、边界、约束、范围、基线、优化器） | 破坏性写入 |
| `run_batch_fit_workflow` | 编排重置、配置、批量 VBF 拟合、结果收集、衍生列与 Graphs 内存传递 | 破坏性写入 |
| `delete_peaks` | 删除已配置峰位 | 破坏性写入 |
| `list_fit_model_templates` | 列出保存的 JSON 拟合模板 | 只读 |
| `load_fit_model_template` | 加载 JSON 拟合模板（可选直接启动拟合） | 破坏性写入 |
| `save_fit_model_template` | 将当前拟合模型保存为 JSON 模板 | 写入磁盘 |
| `fit_spectrum` | 启动 VBF 拟合（`scope`：`auto`、`selected`、`active_map`、`all`；可选 `wait=true`） | 破坏性写入 |
| `get_fit_status` | 查看拟合进度%、消息、耗时及收敛数量 | 只读 |
| `cancel_fit` | 通过 `stop_fit()` 停止正在运行的拟合 | 破坏性写入 |
| `get_fit_results` | 汇总/分页读取拟合结果、筛选收敛、`r2_summary`、`fit_quality`（漏峰残差与触边警告）、发送到 Graphs | 写入 |
| `enrich_fit_results` | 通过表达式或文件名拆分新增衍生列 | 写入 |
| `send_results_to_graphs` | 将拟合结果推送到 Graphs 工作区 | 写入 |

支持的 VBF 模型：`Lorentzian`、`Gaussian`、`PseudoVoigt`、`GaussianAsym`、`LorentzianAsym`、`Fano`、`DecaySingleExp`、`DecayBiExp`。

支持的基线模式：`arpls`、`airpls`、`asls`、`modpoly`、`sonneveld_vesser`、`Linear`、`Polynomial`。

### 数据分析、MVA 与光谱计算器 { #data-analysis-mva-and-calculators }

| 工具 | 用途 | 权限 |
|---|---|---|
| `query_dataframe` | 经校验的 pandas 查询与聚合表达式 | 只读 |
| `get_statistics` | 指定列的描述性统计 | 只读 |
| `analyze_dataframe` | 统计量、分位数、`group_by` 及 Pearson/Spearman 相关性 | 只读 |
| `transform_dataframe` | 行筛选与/或计算一个或多个新列（支持 `new_columns` 字典或单个表达式） | 写入 |
| `run_pca` | 调用原生 `MMVA` 执行 PCA，可选发送到 Graphs | 写入 |
| `run_nmf` | 调用原生 `MMVA` 执行 NMF，可选发送到 Graphs | 写入 |
| `compute_spectral_parameters` | 8 种原生光谱波段参数与强度比值 | 写入 |
| `get_map_heatmap` | 返回空间极值与晶圆分区/象限统计（`2Dmap` 下省略分区统计；按 `dataset_id` 隔离，需原始 2D 网格时设 `include_grid=True`） | 只读 |
| `extract_map_profile` | 提取热图线段剖面（可选 `dataset_id`；惰性导入 `RegularGridInterpolator`） | 写入 |
| `spectroscopy_calculator` | `spot_size`、`penetration_depth`、`absolute_units`、`raman_shift` | 只读 |

### 原生 Graphs 工作区与导出 { #native-graph-workspace-and-export }

支持全部 **20 种原生绘图样式**，并通过 `plot_registry.py` 与 `MGraph` 校验：`point`、`scatter`、`box`、`bar`、`line`、`trendline`、`histogram`、`wafer`、`2Dmap`、`line_scatter`、`step`、`errorbar`、`violin`、`kde`、`ecdf`、`strip`、`hist2d`、`waterfall`、`contour`、`corr_matrix`。`MGraph` 的全部可变属性均通过类型化 `GraphPatch`（`other_properties`）暴露，且 **10 个内置样式预设** 可通过 `style_preset` 选择，或使用 `apply_graph_style(graph_id="all", ...)` 批量应用至全部已打开图表。

| 工具 | 用途 | 权限 |
|---|---|---|
| `describe_graph_capabilities` | 发现全部 20 种图表类型、坐标轴要求、10 个样式预设、调色板及自定义 schema | 只读 |
| `list_graphs` | 列出完整类型化 `MGraph` 配置 | 只读 |
| `get_active_graph` | 获取当前活动图表配置 | 只读 |
| `plot_graph` | 校验并创建原生图表（一元/矩阵样式的 `x`/`y` 可选；可选 `style_preset`；省略 `wafer_size` 时自动识别直径） | 写入 |
| `plot_graphs` | 批量创建图表（逐图自动识别 `wafer_size`），可选保存 `recipe_name` | 写入 |
| `update_graph` | 对任意可变 `MGraph` 字段执行部分更新，并可选传入 `style_preset` 与 `wafer_size` | 写入 |
| `duplicate_graph` | 复制已有图表 | 写入 |
| `delete_graph` | 关闭指定或全部图表 | 破坏性写入 |
| `undo_graph_action` | 撤销 Graphs 最近操作 | 写入 |
| `redo_graph_action` | 重做已撤销操作 | 写入 |
| `list_graph_styles_and_recipes` | 列出内置预设、样式模板、调色板、配方、期刊预设及导出格式 | 只读 |
| `apply_graph_style` | 将预设、模板、源图表样式或默认重置应用到单个图表、`'active'` 或 `'all'` | 写入 |
| `save_graph_style_template` | 将当前图表样式保存为模板 | 写入 |
| `save_plot_recipe` | 将当前图表保存为可复用绘图配方 | 写入 |
| `apply_plot_recipe` | 将已保存配方应用到指定 DataFrame | 写入 |
| `export_graph` | 导出 PNG/TIFF/SVG/PDF/EPS（DPI 72–1200、透明背景、主题覆写、尺寸、期刊预设） | 写入磁盘 |
| `compose_multipanel_figure` | 将多张图表合成为带共享坐标轴与子图编号的网格图并导出 | 写入磁盘 |
| `get_skill` | 按需加载模块化 SPECTROview 领域技能（`mode="mcp"|"full"`）或其 `references/*.md` 参考指南 | 只读 |
| `query_skill_resource` | 查询、筛选或按峰匹配技能的 CSV/TSV/JSON/YAML/MD/TXT 参考资源 | 只读 |

## 资源与提示词 { #resources-and-prompts }

### 资源 { #resources }

| URI | 内容 |
|---|---|
| `spectroview://application/state` | 应用状态摘要与拟合进度 |
| `spectroview://workspace/current` | 当前工作区与选择 |
| `spectroview://datasets` | 已加载数据集紧凑目录 |
| `spectroview://dataframes/detail` | DataFrame 列信息、样本与预览 |
| `spectroview://graphs/detail` | 全部图表配置 |
| `spectroview://graphs/current` | 当前活动图表配置或错误 |
| `spectroview://fit/current` | 当前拟合配置或错误 |
| `spectroview://fit/results` | Spectra 与 Maps 拟合结果预览 |
| `spectroview://capabilities` | 绘图样式、波段参数、拟合模型、基线与预设清单 |
| `spectroview://styles_and_recipes` | 样式模板、绘图配方、期刊预设与导出格式 |
| `spectroview://skills` | 模块化 SPECTROview 领域技能与按需参考指南目录 |

### 提示词 { #prompts }

| 提示词 | 工作流 |
|---|---|
| `spectrum_fitting_workflow` | 单光谱：加载 → 寻峰 → 基线 → 拟合 → 残差检查 |
| `hyperspectral_map_workflow` | 成像：加载 → 基线 → 批量拟合 → 分析 → PCA → 空间图 → 导出 |
| `publication_plotting_workflow` | DataFrame 检查 → 多面板绘图 → 样式 → 期刊导出 |

## 示例工作流 { #example-workflow }

```json
// 1. Configure and run a single-spectrum fit
{"tool": "configure_baseline", "arguments": {"workspace": "spectra", "mode": "arpls", "coef": 5.0, "subtract": true}}
{"tool": "set_fit_configuration", "arguments": {
  "workspace": "spectra",
  "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 20.0}]
}}
{"tool": "fit_spectrum", "arguments": {"workspace": "spectra", "wait": true, "timeout": 30.0}}
{"tool": "get_fit_results", "arguments": {"workspace": "spectra", "collect": true, "send_to_graphs_as": "si_fit"}}

// 2. Plot in native Graph workspace and export for publication
{"tool": "plot_graph", "arguments": {
  "df_name": "map_fit", "x": "X", "y": "Y", "z": "Peak1_x0", "plot_style": "2Dmap", "color_palette": "viridis"
}}
{"tool": "export_graph", "arguments": {
  "graph_id": 1, "output_path": "/tmp/si_map.pdf", "fmt": "pdf", "journal_preset": "Nature - single column (89 mm)"
}}
```

## 线程安全 { #thread-safety }

HTTP/ASGI 线程从不直接读写 Qt 状态。`QtMainThreadDispatcher` 将调用排队到 `QApplication` 主线程执行，超时时返回 `MAIN_THREAD_TIMEOUT`。

拟合运行在 `VBFthread` 上，客户端可传入 `wait=true` 或轮询 `get_fit_status`（并通过 `cancel_fit` 取消）。在 Maps 中，默认 `scope="auto"` 会拟合当前成像的所有激活像素。

## 与现有 AI 对话的兼容性 { #existing-ai-chat-compatibility }

外部 MCP 客户端（`LocalMCPRuntime`）与内置 AI 对话（`VMChat` + `VChatPanel`）共用同一个 `create_desktop_mcp_server` 工厂（`spectroview/ai_features/config/servers.yaml`）。`Main` 创建 `VChatPanel` 时注入 `self.application_api`，因此 `VMChatContext` 将全部 74 个工具、11 个资源（通过 `get_context`）及 3 个工作流提示直接委派给 `SpectroviewApplicationAPI`。`MCPHub._submit()` 在 Qt 主线程调用期间驱动 `QCoreApplication.processEvents()` 以避免与 `QtMainThreadDispatcher` 死锁，且 `MAX_APP_AGENT_TURNS = 200`（可通过 `MSettings.get_ai_max_agent_turns()` 在 `50`–`1000` 间配置）支持完整的多步骤科研工作流。精简的六工具工厂 `create_mcp_server(..., include_application_tools=False)` 仅保留供独立的 DataFrame 单元测试使用。

## 新增功能步骤 { #adding-a-capability }

1. 在 Model/ViewModel 或 `spectroview.api` 中复用或添加领域操作。
2. 在对应的 `spectroview/application/service_*.py` Mixin 中添加方法（重型依赖延迟导入）。
3. 在 `spectroview/ai_features/mcp/desktop_tools.py` 注册带 `ToolAnnotations` 的类型化工具/资源/提示。
4. 补充单元测试与端到端 MCP 工作流测试。
5. 同步更新 `main.spec` 的 `hidden_imports` 以及本文档的五种语言版本。

## 故障排除 { #troubleshooting }

- **连接被拒绝：** 在设置中启用服务器并保持 SPECTROview 运行。
- **HTTP 421：** 请使用 `127.0.0.1` 或 `localhost`。
- **`APPLICATION_NOT_READY`：** 应用正在启停或误用了内置精简配置。
- **`MAIN_THREAD_TIMEOUT`：** 模态对话框阻塞了 Qt 事件循环。
- **`OVERWRITE_REQUIRED`：** 覆盖已有文件时请显式传入 `overwrite=true`。

## 剩余限制 { #remaining-limitations }

- 尚无通用平滑工具（工作区暂无统一平滑契约）。
- 交互式宇宙射线擦除与手动拖动基线点仍仅限 GUI 操作（但可在 `configure_baseline` 中为 `Linear`/`Polynomial` 传入锚点）。
- 不支持身份认证、远程绑定、TLS、MCP sampling 或 elicitation。
- VBF 拟合暂不支持流式 MCP 进度通知，请使用 `fit_spectrum(wait=true)` 或轮询 `get_fit_status`。
- 成像查看器配色设置与直接画布截图导出未暴露；空间图通过原生 Graphs 工作区（`wafer`/`2Dmap`）导出。
