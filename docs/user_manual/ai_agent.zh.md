## **AI 智能体与 MCP 集成** { #ai-agent-mcp-integration }

SPECTROview 内置了一套完整且**可选**的 AI 能力层，让您能够通过自然语言直接驱动所有工作区 —— **光谱** (Spectra)、**二维图谱** (Maps) 与 **图表** (Graphs)，无需反复点击界面或编写脚本。

两个统一入口共享完全相同的 **73 个桌面端 MCP 工具**、**11 个只读资源** 与 **3 个工作流提示**：

1. **内置 AI 对话** —— 从 SPECTROview 启动的独立聊天窗口（`Ctrl + Shift + A`），可连接本地（Ollama）或云端大语言模型。
2. **外部 AI 宿主（本地 MCP 服务器）** —— 本地 [Model Context Protocol (MCP)](https://modelcontextprotocol.io) 端点（`http://127.0.0.1:8765/mcp`），供外部 AI 客户端与编程智能体直接操控正在运行的 SPECTROview 会话。

!!! note "可选功能"
    内置 AI 对话与本地 MCP 服务器均为完全可选功能。即使不配置任何 LLM 服务商或关闭 MCP 端点，SPECTROview 的全部核心功能仍可完整使用。

```mermaid
flowchart LR
    CHAT["内置 AI 对话<br/>(Ctrl+Shift+A · Ollama / 云端 LLM)"] --> MCP["统一桌面端 MCP 目录<br/>(73 个工具 · 11 个资源 · 3 个提示)"]
    EXT["外部 AI 宿主<br/>(Claude · Cursor · VS Code · Antigravity)"] --> MCP
    MCP --> SPEC["光谱工作区<br/>(加载、预处理、拟合)"]
    MCP --> MAPS["二维图谱工作区<br/>(晶圆/2D 成像、VBF 批拟合、热力图)"]
    MCP --> GRAPHS["图表工作区<br/>(20 种样式、定制、导出)"]
```

| 对比维度 | 内置 AI 对话 | 外部 AI 宿主 (MCP) |
|---|---|---|
| **运行位置** | SPECTROview 独立窗口（可拖移至多显示器） | 任意支持 MCP 的外部客户端或 IDE |
| **配置方式** | 选择服务商与模型（云端需 API 密钥） | 在设置中开启 **启用本地 MCP 端点** |
| **模型选择** | Ollama、OpenAI、DeepSeek、Gemini、Mistral、Anthropic、Custom | 由外部 AI 宿主自行管理 |
| **工作区权限** | 光谱、二维图谱、图表（73 个工具 + `get_context`） | 光谱、二维图谱、图表（73 个工具、11 个资源、3 个提示） |
| **适用场景** | 不离开 SPECTROview 的交互式日常分析 | 多文件自动化流程、编程智能体、外部工具链协作 |

<div align="center">
  <img src="../user_manual_images/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>在 SPECTROview 中用自然语言检查光谱、执行批量拟合、分析结果并生成或定制出版级图表。</em>
</div>

---

### **1. 覆盖全部工作区的核心能力** { #1-capabilities-across-all-workspaces }

内置 AI 对话与外部 MCP 客户端均直接调用 SPECTROview 原生引擎（不重复实现算法，也无需手动导出 CSV/Excel），能够端到端执行完整的科研工作流：

| 领域 | AI 智能体可执行的操作 |
|---|---|
| **应用、数据集与工作区** | 加载单谱、2D/晶圆成像、DataFrame 与原生归档（`TXT`、`CSV`、`WDF`、`SPC`、`L6S`/`L6M`、`NGS`/`NGC`、`.spectra`/`.maps`/`.graphs`、`.xlsx`/`.xls`）；查看数据形状、范围、元数据与当前选择；切换工作区；启用或排除光谱；从 Maps 提取空间 ROI 至 Spectra；保存工作区；导出光谱与结果表。 |
| **光谱预处理** | 裁剪光谱范围；光谱归一化；按 Si 参考峰（`520.7 cm⁻¹`）校准 X 轴；配置并扣除全部 **7 种基线模式**（`arpls`、`airpls`、`asls`、`modpoly`、`sonneveld_vesser`、支持自动端点锚定的 `Linear` 以及 `Polynomial`）；一键重置预处理。 |
| **寻峰与 VBF 批量拟合** | 支持全谱或窗口（`xmin`/`xmax`）噪声自适应寻峰，输出基线、噪声、SNR、实测 FWHM、不对称度与 Si `calibration_hint`（对图谱自动扫描 `p95` 以发现局部样品峰）；配置全部 **8 种 VBF 峰/衰减模型**（`Lorentzian`、`Gaussian`、`PseudoVoigt`、`GaussianAsym`、`LorentzianAsym`、`Fano`、`DecaySingleExp`、`DecayBiExp`）；读写 JSON 拟合模板；执行单谱或批拟合（`run_batch_fit_workflow` 默认扣除基线并返回含漏峰残差与触边警告的 `fit_quality` 诊断）；计算衍生列；将拟合结果**内存直传**至 **图表** 工作区。 |
| **数据分析、MVA 与空间工具** | 查询与筛选 DataFrame；计算描述性统计、分位数、分组对比与 Pearson/Spearman 相关性；运行原生 **PCA** 与 **NMF**；计算 8 种光谱波段指标与强度比；生成**按晶圆隔离**的 2D 热力图与 `Zone`/`Quadrant` 统计；提取空间剖面曲线；调用 4 种光谱计算器（`spot_size`、`penetration_depth`、`absolute_units`、`raman_shift`）。 |
| **原生图表工作区与导出** | 创建并编辑全部 **20 种原生图表样式**（`point`、`scatter`、`box`、`bar`、`line`、`trendline`、`histogram`、`wafer`、`2Dmap`、`line_scatter`、`step`、`errorbar`、`violin`、`kde`、`ecdf`、`strip`、`hist2d`、`waterfall`、`contour`、`corr_matrix`）；自动区分矩形 **2D 空间成像**（`2Dmap`）与圆形 **晶圆图**（`wafer`，自动识别 `100`、`200` 或 `300` mm 直径，也可通过 `wafer_size` 指定），几何不明确时主动询问用户；定制全部可变 `MGraph` 属性（`other_properties`）、坐标轴缩放/范围、标注、插图、断轴与配色；应用样式模板与绘图配方；撤销/重做；导出出版级图像（`PNG`、`TIFF`、`SVG`、`PDF`、`EPS`，72–1200 DPI、透明背景、主题覆写、期刊预设）；拼装带共享坐标轴与子图编号的多面板图。 |

!!! tip "无需提前准备 Graphs DataFrame"
    您**不需要**先手动拟合光谱或导出 CSV/Excel 再请 AI 分析。只要光谱或晶圆图谱已加载到 **光谱** 或 **二维图谱** 工作区，智能体就会直接检查数据、运行 VBF 拟合、在内存中汇总结果至 **图表** 工作区，并自动生成原生图表。

---

### **2. 内置 AI 对话** { #2-integrated-ai-chat }

**内置 AI 对话**以独立顶层窗口打开，与 **光谱**、**二维图谱** 和 **图表** 工作区相互独立，可自由缩放或移动至副屏。

#### **打开窗口** { #opening-the-window }

- 点击顶部菜单栏右侧的 **SPECTROview AI 助手** (AI Chat Agent) 按钮（位于 **检查更新** 之前）。
- 或按下快捷键 **`Ctrl + Shift + A`**。

若窗口已打开或已最小化，再次点击按钮或按下快捷键会将其还原并置于前台。请使用系统原生的窗口控制按钮进行最小化、最大化或关闭。

#### **支持的 LLM 服务商** { #supported-llm-providers }

| 服务商 | 说明 | 所需条件 |
|---|---|---|
| **Ollama (本地)** | 完全本地化、隐私离线、无需 API 密钥 | 安装并运行 [Ollama](https://ollama.com) |
| **OpenAI** | GPT-4o、GPT-4o-mini 及兼容模型 | OpenAI API 密钥 |
| **DeepSeek** | 高性价比、响应快的推理与工具调用 | DeepSeek API 密钥 |
| **Gemini** | Google Gemini 系列模型 | Gemini API 密钥 |
| **Mistral** | Mistral AI 系列模型 | Mistral API 密钥 |
| **Anthropic** | Claude 系列模型 | Anthropic API 密钥 |
| **自定义** (Custom) | 任意 OpenAI 兼容端点（内部或实验室服务） | 基础 URL + API 密钥 |

!!! note "隐私与凭据安全"
    DeepSeek、Gemini、Mistral 等云端服务商仅复用 `openai` Python 包作为通用 HTTP 客户端 —— 您的数据只会发送给您选择的服务商。API 密钥保存在操作系统当前用户配置存储中（绝不会写入项目目录或 `config.json`）。

#### **配置服务商与模型** { #configuring-a-provider-and-model }

1. 在窗口底部的对话输入工具栏中选择服务商（`Ollama (local)`、`OpenAI`、`Anthropic`、`Mistral`、`Gemini`、`DeepSeek` 或 `Custom`）。
2. 如使用云端或自定义端点，打开 **设置** (Settings，`Ctrl + Shift + S` → **AI 设置** 标签页，详见 [设置](settings.md#4-ai-settings-ai-settings-tab))：

   - **自定义** 字段（**自定义 API 密钥**、**基础 URL**、**模型名称** 与 **显示标签**）默认展开显示。
   - 其他内置云端服务商位于可折叠的 **▸ 其他云端服务商** 区域内。
   - 点击 **测试连接** (Test Connection) 可在保存前验证网络连通性、密钥与模型可用性。

3. 在服务商右侧的可编辑下拉框中选择 **模型**（也可直接输入模型 ID）。
4. 点击 **⟳ 刷新** 按钮重新获取可用模型列表。

> **自定义端点提示：** 若内部服务器不提供模型列表接口，可在 **设置 → AI 设置 → 模型名称** 中填写逗号分隔列表（例如 `model-a, model-b`），并设置友好的 **显示标签**。系统会按服务商与模型自动限制 `max_tokens`，避免触发 HTTP 400 错误。

#### **界面、历史记录与语音听写** { #interface-history-voice-dictation }

- **顶部标题栏**：紧凑的 36px 单行栏，包含可编辑的**对话标题**以及 **历史记录**、**新建对话** 和 **清空对话** 按钮；最小化、最大化与关闭使用原生窗口控制按钮。
- **全宽彩色消息卡片**：用户与 AI 消息卡片均横向铺满整个对话窗口，便于阅读宽表格与长输出：🔵 **蓝色**（用户消息）、🟢 **绿色**（AI 回复，支持 Markdown/表格/公式）、🔴 **红色**（错误提示，会写入历史记录且不清除已有进度）。每条卡片均显示时间戳（`YY-MM-DD HH:MM`）、**📋 复制** 和 **↩ 回复**（AI 消息）。
- **可点击的图表引用**：当 AI 创建、更新或引用图表时（如 `[Graph #1](spectroview://graph/1)` 或 `Graph #2`），点击链接可直接切换至 **图表** 工作区，还原（如已最小化）并前置对应的图表子窗口。重新打开历史对话后引用依然有效；若图表已关闭，会弹出简短提示而不会报错。
- **可折叠工具活动与步骤时间线**：多轮工具调用会将每一轮的中间说明和工具调用从最终回答中分离，集中显示在可折叠的步骤区域内。每条工具调用均实时显示状态（`运行中…` 及已用时间、✓ 成功及耗时、错误标记或 `已停止`）、单行参数摘要，以及点击展开的详情抽屉（格式化 JSON 参数与结果、超长输出展开按钮和复制按钮）——并完整保存在历史记录中（重新加载时默认折叠）。
- **紧凑输入卡片**：精简内外边距的自适应多行输入框（`Enter` 发送，`Shift + Enter` 换行）、服务商/模型选择器、刷新按钮、可选语音麦克风（**🎤**）以及 **发送 ▶ / 停止 ■** 按钮。
- **历史记录对话框**：实时搜索标题、**已置顶** 分组及按时间分类（**今天**、**昨天**、**本周**、**更早**），显示精确时间戳与消息数，支持置顶/重命名/复制/删除以及保留置顶项的 **全部删除**。

语音听写为可选功能，需安装：

```bash
pip install SpeechRecognition pyaudio
```

#### **自主多步执行与小模型优化** { #autonomous-execution-small-model-optimization }

- **多步科研智能体循环**：连接实时桌面应用时，单次请求最多可执行 **20 轮连续工具调用**，后续步骤立即可见前序创建的数据集、拟合结果与图表。
- **智能上下文管理**：实时工作区上下文被追加在便于前缀缓存的静态提示词末尾；紧凑 MCP 工具 Schema、按工作区动态筛选工具、单轮只读缓存以及旧工具结果自动压缩显著降低 Token 消耗，磁盘 JSON 对话日志仍保持无损。
- **Token 用量显示**：当服务商返回用量指标（OpenAI、DeepSeek、Gemini、Mistral、Anthropic、Ollama 及兼容端点）时，智能体步骤标题栏会显示紧凑的 Token 徽章（输入、输出与缓存）。
- **批量校准与多列派生**：多晶圆 X 轴校准（`apply_x_correction` 的 `apply_all=True`）和多列计算（`transform_dataframe` 的 `new_columns`）显著减少调用轮次，图表创建速度也更快。
- **科研严谨性**：当用户未指明材料时，智能体会先检查光谱与候选峰位，清晰区分观察事实与科学假设，并提出针对性的确认问题，而非盲目拟合。
- **小模型自动优化**：对于参数量低于约 10B 的本地 Ollama 模型（如 `qwen2.5-coder:7b`、`gemma3:4b`），SPECTROview 会自动切换至精简提示词层级并优化上下文预算。

---

### **3. 连接外部 AI 宿主 (MCP)** { #3-connecting-external-ai-harnesses-mcp }

启用 **本地 MCP 服务器** 后，即可通过 **Streamable HTTP** 将任意支持 MCP 的外部 AI 智能体、IDE 或自动化脚本连接到当前运行的 SPECTROview 桌面会话。

#### **步骤 1：启用本地 MCP 服务器** { #step-1-enable-the-local-mcp-server }

1. 打开 **设置**（`Ctrl + Shift + S`），进入 **AI 设置** 标签页。
2. 在 **本地 MCP 服务器** 下开启 **启用本地 MCP 端点**。
3. 保留默认端口 **`8765`**（或在 `1024–65535` 中选择空闲端口）。
4. 点击 **保存** —— 端点将立即在以下地址启动：

```text
http://127.0.0.1:8765/mcp
```

外部 AI 宿主连接期间请保持 SPECTROview 处于打开状态。

#### **步骤 2：配置外部 AI 客户端** { #step-2-configure-your-external-ai-client }

将 SPECTROview 的 Streamable HTTP 端点添加到您的客户端配置中（如修改了端口请同步调整）：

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

=== "通用 Streamable HTTP"

    ```text
    Transport: Streamable HTTP
    URL:       http://127.0.0.1:8765/mcp
    Host:      127.0.0.1 or localhost only
    ```

#### **外部 AI 宿主可获取的能力** { #what-external-ai-harnesses-receive }

- **73 个类型化工具**：统一返回可预测的 JSON 封装（`{"ok": true, "result": ...}` 或 `{"ok": false, "error": {"code": "...", "message": "..."}}`）。
- **11 个只读资源**：`spectroview://application/state`、`workspace/current`、`datasets`、`dataframes/detail`、`graphs/detail`、`graphs/current`、`fit/current`、`fit/results`、`capabilities`、`styles_and_recipes`、`skills`。
- **3 个可复用工作流提示**：`spectrum_fitting_workflow`、`hyperspectral_map_workflow`、`publication_plotting_workflow`。

完整的工具参数模式、线程安全机制与扩展开发指南请参阅 [开发者指南 — 本地 MCP 服务器](../developer/mcp_server.md)。

!!! warning "本地安全与防护机制"
    - MCP 服务器严格绑定到 **`127.0.0.1`**，绝不会暴露至局域网或互联网。
    - 每个工具都带有明确的 `ToolAnnotations`，区分只读查询、状态变更、破坏性操作与磁盘写入。
    - 写盘工具（`export_results`、`export_spectral_data`、`export_graph`、`compose_multipanel_figure`、`save_workspace`、`save_fit_model_template`、`convert_renishaw_map`）绝不隐式创建父目录，且仅在显式传入 `overwrite=true` 时才允许覆盖已有文件。

---

### **4. 端到端科研工作流示例** { #4-end-to-end-scientific-workflow-examples }

以下自然语言指令在 **内置 AI 对话** 与已连接的 **外部 AI 宿主** 中均可直接执行。

#### **多晶圆高光谱拟合、分析与绘图** { #multi-wafer-hyperspectral-fitting-analysis-graphing }

> 分析当前已加载的所有不同晶圆的 MoS₂ 拉曼高光谱数据集。识别 E¹₂g 与 A₁g 拉曼模式，配置合适的拟合模型，对全部光谱执行批量拟合，收集并对比最佳拟合参数，分析其统计与空间分布，并在 SPECTROview 原生图表工作区中生成对比图（晶圆图、箱线图、按 Zone 分组的点图、相关性散点图和 R² 直方图）。

#### **单谱拟合与质量诊断** { #single-spectrum-fitting-diagnostics }

> 在当前活动光谱的 330 至 490 cm⁻¹ 窗口内检测主要拉曼峰，配置 Linear 基线与 Lorentzian 峰并执行拟合，汇报峰位、半高宽、面积、R² 及任何拟合质量警告。

#### **未知材料的引导式检查** { #unknown-material-guided-inspection }

> 检查所有已加载的光谱，列出最强的检测峰位与光谱范围，区分观察结果与可能的材料假设，并在执行任何批量拟合前向我确认材料和拟合窗口。

#### **多元分析 (PCA / NMF) 与空间剖面** { #multivariate-analysis-pca-nmf-spatial-profiles }

> 对当前活动晶圆图谱运行 3 主成分 PCA 并将得分发送到 Graphs，随后沿 Y = 0 提取主峰位置的水平剖面曲线并绘图。

#### **图表工作区：多图绘制、样式定制与出版导出** { #graphs-workspace-multi-plot-styling-publication-export }

> 将拟合结果筛选为 R2 > 0.95，然后同时创建 center_Si 随 Zone 变化的散点图和箱线图，按晶圆着色，并开启网格线。

> 将图表 2 更新为 viridis 配色方案，Y 轴范围设为 [520, 522]，Y 轴标签设为“Raman shift (cm⁻¹)”，并将图表 1 和 2 合并导出为多面板 PDF 图。

#### **多轮对话记忆** { #multi-turn-follow-up-memory }

内置 AI 对话与 MCP 会话均在多轮交互中保留实时状态：

> **用户：** 显示 fwhm_Si > 5 且 R2 > 0.95 的行。
>
> **AI：** 共找到 42 行匹配记录...
>
> **用户：** 现在用这些数据绘制 Slot 与 center_Si 的散点图，并再加一张 fwhm_Si 的直方图。

加载新文件或切换数据集时对话历史会被保留，仅在点击 **新建对话** 时重置。

---

### **5. 使用技巧、最佳实践与故障排除** { #5-tips-best-practices-troubleshooting }

#### **最佳实践** { #best-practices }

- **已知时注明材料或光谱窗口** —— 帮助智能体直接锁定 `detect_peaks(xmin=..., xmax=...)` 窗口，避免强基底峰干扰。
- **使用准确的列名与图表 ID** —— 智能体能够看到实时数据结构，精确名称可消除歧义。
- **使用较小的本地 Ollama 模型？** —— 每次请求尽量控制在 1–2 个操作，优先选择明确支持工具调用的模型，并配置足够的 `num_ctx`。
- **针对大型工作流调整循环上限** —— 内置 AI 对话默认单次请求最多执行 **200** 轮工具调用，可在 **设置 → AI 设置 → AI 智能体行为** 中调整为 **50**–**1000**。
- **使用外部 MCP 客户端时保持 SPECTROview 运行** —— 外部宿主连接的是当前桌面会话。

#### **故障排除：内置 AI 对话（“Connection error.”）** { #troubleshooting-integrated-ai-chat-connection-error }

如果云端或自定义服务商返回 **“Connection error.”**，表示完全无法建立网络连接（密钥或模型错误会返回其他提示）。请检查：

- **基础 URL**：对于 **自定义** 端点，必须填写 OpenAI 兼容根路径（例如 `https://host/v1` 或 `https://host/openai/`），**不要**包含完整的 `.../chat/completions`。
- **企业 / 私有 CA 证书**：SPECTROview 通过 `truststore` 自动信任操作系统证书库。若内部服务器仍报 `CERTIFICATE_VERIFY_FAILED`，请在启动前将环境变量 **`SSL_CERT_FILE`** 指向您的 `.pem` 证书包。
- **网络 / VPN**：内部端点通常需要企业内网或 VPN 连接。

#### **故障排除：外部 MCP 服务器** { #troubleshooting-external-mcp-server }

| 现象 | 原因与解决方法 |
|---|---|
| **连接被拒绝** | 在 **设置 → AI 设置** 中开启 **本地 MCP 服务器 → 启用本地 MCP 端点**，点击 **保存** 并保持 SPECTROview 运行。 |
| **HTTP 421 Misdirected Request** | 请使用 `http://127.0.0.1:<port>/mcp` 或 `http://localhost:<port>/mcp` 连接（不要使用局域网 IP 或自定义主机名）。 |
| **`APPLICATION_NOT_READY`** | SPECTROview 正在启动或关闭；请等待主窗口就绪后重试。 |
| **`MAIN_THREAD_TIMEOUT`** | 模态对话框（如文件选择或确认框）阻塞了 Qt 事件循环；请先关闭该对话框后重试。 |
| **`OVERWRITE_REQUIRED`** | 目标导出文件已存在；请显式传入 `overwrite=true` 或更换路径。 |

---

### **6. 快捷键** { #6-keyboard-shortcuts }

| 快捷键 | 功能 |
|---|---|
| `Ctrl + Shift + A` | 打开或前置内置 AI 对话窗口 |
| `Ctrl + Shift + S` | 打开 **设置**（**AI 设置** 与 **本地 MCP 服务器**） |
| `Enter` | 发送消息 |
| `Shift + Enter` | 在输入框中换行 |
