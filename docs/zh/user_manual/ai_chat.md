## **AI 对话** { #ai-chat }

SPECTROview 内置一套**可选**的 AI 能力层，让您能够通过自然语言直接操作 **光谱**、**二维图谱** 与 **图表** 工作区。它由三个互补模块组成：

1. **AI 对话**（本页）—— 独立的桌面聊天窗口（`Ctrl + Shift + A`），可连接本地（Ollama）或云端大语言模型。
2. **[MCP 工具](mcp_tools.md)** —— **74 个原生工具**、**11 个只读资源**与 **3 个工作流提示**，由内置 AI 对话与外部 AI 宿主共享（`http://127.0.0.1:8765/mcp`）。
3. **[AI 技能](ai_skills.md)** —— 可复用的内置及自定义科研协议、参考数据库与分析流程，用于指导 AI 对话如何高效调用 MCP 工具。

```mermaid
flowchart LR
    USER["用户（自然语言）"] --> CHAT["AI 对话<br/>(Ctrl+Shift+A · Ollama / 云端 LLM)"]
    EXT["外部 AI 宿主<br/>(Claude · Cursor · VS Code)"] --> MCP
    CHAT --> SKILLS["AI 技能<br/>(内置 + 用户技能)"]
    SKILLS --> MCP["统一 MCP 工具<br/>(74 个工具 · 11 个资源 · 3 个提示)"]
    MCP --> SPEC["光谱工作区<br/>(加载、预处理、拟合)"]
    MCP --> MAPS["二维图谱工作区<br/>(2D/晶圆/Line Profile, VBF 批拟合)"]
    MCP --> GRAPHS["图表工作区<br/>(20 种样式、预设、导出)"]
```

!!! note "可选功能"
    AI 对话、本地 MCP 服务器与 AI 技能均为完全可选功能，不配置也不影响 SPECTROview 核心功能。

<div align="center">
  <img src="../../assets/user_manual/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>通过自然语言检查光谱、执行批量拟合、查询参考数据库并生成出版级图表。</em>
</div>

---

### **1. 打开 AI 对话** { #1-opening-ai-chat }

- 点击顶部菜单栏右侧的 **SPECTROview AI 助手** (AI Chat Agent) 按钮（位于 **检查更新** 之前）。
- 或按快捷键 **`Ctrl + Shift + A`**。

对话窗口为独立顶层窗口，可自由缩放或拖移到副屏。

---

### **2. AI 对话的核心能力** { #2-what-ai-chat-can-do }

AI 对话直接通过 MCP 工具调用 SPECTROview 原生引擎，无需重复实现算法或手动导出 CSV/Excel：

| 领域 | 能力说明 |
|---|---|
| **数据集与工作区** | 加载光谱、2D/晶圆/`Line Profile` 图谱、DataFrame 及原生归档（`.spectra`、`.maps`、`.graphs`、`.wdf`、`.spc`、`.l6s`/`.l6m`、`.ngs`/`.ngc`、`.txt`、`.csv`、`.dat`、`.xlsx`）；查看维度与元数据；切换工作区；提取 ROI；保存与导出。 |
| **预处理** | 裁剪、归一化、按 Si 参考峰（`520.7 cm⁻¹`）校准 X 轴、应用全部 **7 种基线模式**（`arpls`、`airpls`、`asls`、`modpoly`、`sonneveld_vesser`、支持自动锚定的 `Linear`、`Polynomial`）以及一键重置。 |
| **寻峰与 VBF 拟合** | 噪声自适应寻峰（含图谱 `p95` 扫描）；配置全部 **8 种 VBF 模型**（`Lorentzian`、`Gaussian`、`PseudoVoigt`、`GaussianAsym`、`LorentzianAsym`、`Fano`、`DecaySingleExp`、`DecayBiExp`）；读写 JSON 模板；单谱或批拟合并返回 `fit_quality` 警告；结果**内存直传**至 **图表**。 |
| **分析、MVA 与计算器** | 筛选与聚合 DataFrame；执行原生 **PCA** 与 **NMF**；计算 8 种光谱波段指标；生成按晶圆隔离的热力图与 `Zone`/`Quadrant` 统计；提取剖面；调用 4 种计算器（`spot_size`、`penetration_depth`、`absolute_units`、`raman_shift`）。 |
| **原生图表与导出** | 创建并定制全部 **20 种原生图表样式**（`point`、`scatter`、`box`、`bar`、`line`、`trendline`、`histogram`、`wafer`、`2Dmap`、`line_scatter`、`step`、`errorbar`、`violin`、`kde`、`ecdf`、`strip`、`hist2d`、`waterfall`、`contour`、`corr_matrix`）与 **10 种样式预设**；自动识别晶圆直径（`100`/`200`/`300` mm）；撤销/重做；导出 `PNG`/`TIFF`/`SVG`/`PDF`/`EPS`（72–1200 DPI）及多面板图。 |
| **个性化 AI 技能** | 自动激活相关的内置与用户技能（拟合协议、实验室参考数据库、分析工作流），并按需高效查询大型 CSV/JSON 数据库。 |

!!! tip "无需提前准备 Graphs DataFrame"
    您**无需**手动拟合或导出 CSV/Excel。只要光谱或图谱已加载到 **光谱** 或 **二维图谱**，AI 对话即可直接拟合、汇总并绘图。

---

### **3. 支持的模型服务商与配置** { #3-supported-providers-model-configuration }

| 服务商 | 说明 | 所需条件 |
|---|---|---|
| **Ollama (local)** | 完全本地、隐私安全、离线运行 | 安装并启动 [Ollama](https://ollama.com) |
| **OpenAI** | GPT-4o、GPT-4o-mini 等兼容模型 | OpenAI API 密钥 |
| **DeepSeek** | 高性价比推理与工具调用 | DeepSeek API 密钥 |
| **Gemini** | Google Gemini 模型 | Gemini API 密钥 |
| **Mistral** | Mistral AI 模型 | Mistral API 密钥 |
| **Anthropic** | Claude 模型 | Anthropic API 密钥 |
| **Custom** | 任意兼容 OpenAI 的内部/实验室服务 | Base URL + 可选 API 密钥 |

!!! note "隐私与密钥存储"
    DeepSeek、Gemini 与 Mistral 仅复用 `openai` 包作为 HTTP 客户端，数据只发送至您选定的服务商。对于机密数据，可将 **Custom** 配置为自托管兼容 OpenAI 的服务（例如 **vLLM** 或 **llama.cpp**；**Base URL** 必填，API 密钥可选），或启用**机密数据模式**（`SPECTROVIEW_CONFIDENTIAL_MODE=1`），将 AI 对话严格限制为 **Ollama** 与 **Custom**。内置的 **TinyASR** 语音听写完全在本地离线运行，在机密模式下依然可用。API 密钥存储在操作系统用户级私有配置中，绝不写入项目目录或 `config.json`。

#### **配置服务商** { #configuring-a-provider }

1. 在窗口底部的 **输入栏** 下拉菜单中选择服务商。
2. 如使用云端或自定义端点，打开 **设置** (Settings, `Ctrl + Shift + S` → **AI 设置**，详见 [设置](settings.md#4-ai-settings-ai-settings-tab))：

   - 填写自定义服务器的 **Custom API Key**、**Base URL**（如 `https://host/v1`）、**Model Name(s)** 与 **Display Label**。
   - 展开 **▸ Other cloud providers** 配置 OpenAI、Anthropic、Gemini、DeepSeek 或 Mistral 密钥。
   - 保存前点击 **测试连接** (Test Connection) 验证可用性。

3. 选择 **模型**（也可直接输入模型 ID），点击 **⟳** 刷新模型列表。

---

### **4. 界面、交互模式与历史记录** { #4-interface-interaction-modes-history }

- **顶部栏**：可编辑的 **对话标题**、**历史对话**、**新建对话** 与 **清空对话**。
- **彩色消息流**：蓝色（用户消息）、绿色（AI 回复，支持 Markdown、表格与公式）、红色（错误提示，保留已有进度）。点击图表引用（如 `Graph #2`）可直接跳转到 **图表** 工作区并置顶子窗口。
- **可折叠工具活动区**：实时显示状态（`Running…`、✓ 耗时、错误、`Stopped`）、展开的 JSON 参数/结果以及 Token 用量。
- **输入区**：自动扩展多行输入（`Enter` 发送，`Shift + Enter` 换行）、本地 **TinyASR** 语音听写（**EN / FR** 语言切换 + **🎤** 按钮；在 **设置 → 语音识别 (STT)** 中下载模型）及 **发送 ▶ / 停止 ■**。

#### **本地语音听写（TinyASR）** { #local-voice-dictation-tinyasr }

1. 打开 **设置 → 语音识别** (STT)，下载 **英语** (`en-ru-uk`，约 46.1 MB) 和/或 **法语** (`fr-de`，约 45.1 MB) TinyASR INT4 模型。
2. 在 AI 对话输入区选择 **EN** 或 **FR**，点击 **🎤** 开始实时流式听写。输入框内会显示紧凑的**实时音频波形**，直观反馈语音活动与静音状态。
3. 说话过程中识别文本会**实时滚动预览**；自然停顿（默认 **0.8 秒**，可在 **设置 → 语音识别** 中调整）后，TinyASR 会在后台无阻塞地确认最终片段，不会覆盖手动编辑内容。
4. 随时点击 **■**（或 **🎤**）即可停止录音。剩余未转写语音会按顺序处理完毕，且不会自动发送消息。
5. 若所选语言模型尚未安装，AI 对话会显示内联提示卡片及 **打开语音识别设置** 按钮。如遇识别失败或未检测到语音，请检查系统麦克风权限，并在 **设置 → 语音识别** 中点击 **重新加载** (Reload) 确认模型状态。
- **历史记录**：支持搜索、置顶（**PINNED**）和按时间分组，自动保存于 `<工作目录>/ai_chat_history/`。

#### **执行模式与关键设置** { #execution-modes-key-settings }

- **完整模式（默认）**：使用缓存友好的完整提示词、渐进式 **AI 技能**（最多预加载 2 个技能手册与 1 行式用户技能索引）以及按工作区筛选的工具目录。
- **自动小模型模式**：针对参数量低于约 10B 的本地 Ollama 模型（如 `qwen2.5-coder:7b`、`gemma3:4b`），自动切换至紧凑提示词与匹配的 `num_ctx`，并跳过技能正文自动注入。
- **最大代理轮次**：默认 **200** 轮工具调用，可在 **设置 → AI 设置 → AI 智能体行为** 中调整（`50–1000`）。

---

### **5. 实用提问示例** { #5-practical-prompt-examples }

#### **多晶圆拟合与可视化** { #multi-wafer-fitting-visualization }

> 分析当前加载的所有晶圆 MoS₂ 拉曼图谱。识别 E¹₂g 与 A₁g 峰，配置拟合模型并执行批拟合，统计比较参数分布，在 Graphs 中生成晶圆图、按 Zone 分组的箱线图、散点相关性图和 R² 直方图。

#### **单谱拟合诊断** { #single-spectrum-diagnostics }

> 在当前活动光谱的 330–490 cm⁻¹ 窗口内检测拉曼峰，配置 Linear 基线和 Lorentzian 峰并执行拟合，汇报峰位、FWHM、面积、R² 与质量警告。

#### **调用个性化 AI 技能** { #using-a-personalized-ai-skill }

> 使用我的优化拟合协议拟合这条 MoS₂ 拉曼光谱，然后对比我的拉曼参考数据库并指出应力或掺杂引起的峰位偏移。

#### **未知材料检查** { #unknown-material-inspection }

> 检查所有已加载的光谱，列出最强峰与范围，区分客观观测与材料假设，并在执行批拟合前向我确认材料。

#### **多元分析与空间剖面** { #multivariate-analysis-spatial-profiles }

> 对当前晶圆图运行 3 主成分 PCA 并将得分发送至图表工作区，同时提取 Y = 0 的主峰位水平剖面并绘图。

#### **多轮追问** { #multi-turn-follow-up }

> **用户：** 显示 fwhm_Si > 5 且 R2 > 0.95 的行。
>
> **AI：** 找到 42 行匹配数据……
>
> **用户：** 为这些数据绘制 Slot 与 center_Si 的散点图，并添加 fwhm_Si 直方图。

---

### **6. 快捷键与故障排除** { #6-shortcuts-troubleshooting }

| 快捷键 | 操作 |
|---|---|
| `Ctrl + Shift + A` | 打开或聚焦 AI 对话 |
| `Ctrl + Shift + S` | 打开设置（**AI 设置** 与 **AI 技能**） |
| `Enter` / `Shift + Enter` | 发送消息 / 换行 |

| 现象 | 原因与解决方法 |
|---|---|
| **“Connection error.”** | 检查 **Base URL** 是否指向 API 根路径（如 `https://host/v1`），确认 VPN/网络可用；内网自签名证书请设置 `SSL_CERT_FILE`。 |
| **Ollama 输出为空或被截断** | 增大 Ollama 的 `num_ctx`，或选择支持工具调用的模型。 |
| **流程中途停止** | 在 **设置 → AI 设置** 中调大 **Max agent turns**。 |
| **需要外部客户端操控？** | 请参阅 [MCP 工具](mcp_tools.md) 开启本地 MCP 服务器。 |
