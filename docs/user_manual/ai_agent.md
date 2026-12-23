## **AI Agent & MCP Integration**

SPECTROview includes a complete, **optional** AI layer that lets you drive every workspace — **Spectra**, **Maps**, and **Graphs** — through natural language instead of manual clicking or custom scripting.

Two unified interfaces expose the exact same **73 Desktop MCP tools**, **11 read-only resources**, and **3 workflow prompts**:

1. **Integrated AI Chat** — a standalone window launched from SPECTROview (`Ctrl + Shift + A`) connected to your choice of local (Ollama) or cloud LLM provider.
2. **External AI Harnesses (Local MCP Server)** — a localhost [Model Context Protocol (MCP)](https://modelcontextprotocol.io) endpoint (`http://127.0.0.1:8765/mcp`) that lets external AI clients and coding agents control a live SPECTROview desktop session.

!!! note "Optional Feature"
    Both the Integrated AI Chat and the Local MCP Server are completely optional. SPECTROview works identically without configuring any LLM provider or starting the MCP endpoint.

```mermaid
flowchart LR
    CHAT["Integrated AI Chat<br/>(Ctrl+Shift+A · Ollama / Cloud LLMs)"] --> MCP["Unified Desktop MCP Catalog<br/>(73 tools · 11 resources · 3 prompts)"]
    EXT["External AI Harnesses<br/>(Claude · Cursor · VS Code · Antigravity)"] --> MCP
    MCP --> SPEC["Spectra Workspace<br/>(load, preprocess, fit)"]
    MCP --> MAPS["Maps Workspace<br/>(2D/wafer maps, VBF batch fit, heatmaps)"]
    MCP --> GRAPHS["Graphs Workspace<br/>(20 plot styles, styling, export)"]
```

| Aspect | Integrated AI Chat | External AI Harnesses (MCP) |
|---|---|---|
| **Where it runs** | Separate SPECTROview window (movable across monitors) | Any external MCP-compatible client or IDE |
| **Setup** | Select provider/model (and API key for cloud) | Toggle **Enable local MCP endpoint** in Settings |
| **LLM choice** | Ollama, OpenAI, DeepSeek, Gemini, Mistral, Anthropic, Custom | Managed by your external AI harness |
| **Workspace access** | Spectra, Maps, and Graphs (73 tools + `get_context`) | Spectra, Maps, and Graphs (73 tools, 11 resources, 3 prompts) |
| **Best for** | Interactive everyday analysis without leaving SPECTROview | Automated multi-file workflows, coding agents, external tool chains |

<div align="center">
  <img src="../user_manual_images/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>Use natural language in SPECTROview to inspect spectra, run batch fits, analyze results, and build or customize publication-ready graphs.</em>
</div>

---

### **1. Capabilities Across All Workspaces**

Because both the Integrated AI Chat and external MCP clients call SPECTROview's native engines directly (no duplicated algorithms and no manual CSV/Excel round-trips), AI agents can execute complete scientific workflows end to end:

| Domain | What the AI Agent Can Do |
|---|---|
| **Application, Datasets & Workspaces** | Load spectra, 2D/wafer maps, DataFrames, and native archives (`TXT`, `CSV`, `WDF`, `SPC`, `L6S`/`L6M`, `NGS`/`NGC`, `.spectra`/`.maps`/`.graphs`, `.xlsx`/`.xls`); inspect shapes, ranges, metadata, and active selections; switch workspaces; include/exclude spectra; extract spatial ROIs from Maps to Spectra; save workspaces; export spectra and result tables. |
| **Spectral Preprocessing** | Crop spectral ranges; normalize spectra; calibrate the X axis using the Si reference peak (`520.7 cm⁻¹`); configure and subtract all **7 baseline modes** (`arpls`, `airpls`, `asls`, `modpoly`, `sonneveld_vesser`, `Linear` with automatic endpoint anchoring, and `Polynomial`); reset preprocessing cleanly. |
| **Peak Detection & VBF Fitting** | Run noise-adaptive full-range or windowed peak detection (`xmin`/`xmax`) with baseline, noise, SNR, empirical FWHM, asymmetry, and Si `calibration_hint` (including `p95` map scan so localized peaks on bare-substrate corners are discovered); configure all **8 VBF peak/decay models** (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`); load/save reusable JSON fit templates; run single-spectrum or batch fitting (`run_batch_fit_workflow` subtracts baselines by default and returns compact parameter summaries plus `fit_quality` residual and bound-pegging warnings); compute derived columns; transfer results **in-memory** directly to **Graphs**. |
| **Data Analysis, MVA & Spatial Tools** | Query and filter DataFrames; compute descriptive statistics, quantiles, group comparisons, and Pearson/Spearman correlations; run native **PCA** and **NMF**; compute 8 spectral band metrics and intensity ratios; build **per-wafer isolated** 2D heatmaps with `Zone`/`Quadrant` statistics; extract spatial line profiles; invoke all 4 spectroscopy calculators (`spot_size`, `penetration_depth`, `absolute_units`, `raman_shift`). |
| **Native Graphs Workspace & Export** | Create and edit graphs in all **20 native plot styles** (`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`); automatically distinguish rectangular **2D spatial maps** (`2Dmap`) from circular **wafer maps** (`wafer`, auto-detecting `100`, `200`, or `300` mm diameter or overriding with `wafer_size`), and ask when geometry is ambiguous; customize every mutable `MGraph` property (`other_properties`), axis scale/limit, annotation, inset, broken axis, and palette; apply style templates and plot recipes; undo/redo; export publication figures (`PNG`, `TIFF`, `SVG`, `PDF`, `EPS` with DPI 72–1200, transparency, theme override, and journal presets); compose multi-panel figures with shared axes and panel labels. |

!!! tip "No Graphs DataFrame Required to Start"
    You do **not** need to fit spectra manually or export CSV/Excel before asking the AI to analyze them. If spectra or wafer maps are loaded in **Spectra** or **Maps**, the agent inspects them directly, runs VBF fitting, collects the results in-memory into **Graphs**, analyzes them, and generates native plots automatically.

---

### **2. Integrated AI Chat**

The **Integrated AI Chat** opens as a separate top-level window alongside your **Spectra**, **Maps**, and **Graphs** workspaces, so you can resize it freely or move it onto a second monitor.

#### **Opening the Window**

- Click the **AI Chat Agent** button on the right side of the top menu bar (just before **Check for updates**).
- Or press **`Ctrl + Shift + A`**.

If the window is already open or minimized, triggering the button or shortcut restores, raises, and focuses it. Use the native window controls to minimize, maximize, or close it.

#### **Supported LLM Providers**

| Provider | Description | Requires |
|---|---|---|
| **Ollama (local)** | Fully local, private, offline, no API key | [Ollama](https://ollama.com) installed and running |
| **OpenAI** | GPT-4o, GPT-4o-mini, and compatible models | OpenAI API key |
| **DeepSeek** | Fast, cost-effective reasoning and tool calling | DeepSeek API key |
| **Gemini** | Google Gemini models | Gemini API key |
| **Mistral** | Mistral AI models | Mistral API key |
| **Anthropic** | Claude models | Anthropic API key |
| **Custom** | Any OpenAI-compatible endpoint (internal or lab server) | Base URL + API key |

!!! note "Privacy & Credential Storage"
    Cloud providers such as DeepSeek, Gemini, and Mistral reuse the `openai` Python package strictly as a generic HTTP client — your data is sent only to the provider you select. API keys are stored in your operating system's per-user settings store (never inside project folders or `config.json`).

#### **Configuring a Provider and Model**

1. In the **Chat Composer** toolbar at the bottom of the window, pick a provider from the dropdown (`Ollama (local)`, `OpenAI`, `Anthropic`, `Mistral`, `Gemini`, `DeepSeek`, or `Custom`).
2. For cloud or custom endpoints, open **Settings** (`Ctrl + Shift + S` → **AI Settings** tab, see [Settings](settings.md#4-ai-settings-ai-settings-tab)):

   - **Custom** fields (**Custom API Key**, **Base URL**, **Model Name(s)**, and **Display Label**) are shown directly.
   - Built-in cloud providers are grouped under **▸ Other cloud providers**.
   - Click **Test Connection** to verify reachability, credentials, and model access before saving.

3. Select a **Model** from the editable dropdown next to the provider (or type any model ID directly).
4. Click the **⟳ refresh** button to reload available models from the endpoint.

> **Tip for Custom Endpoints:** If an internal server does not expose a model-listing API, enter a comma-separated list under **Settings → AI Settings → Model Name(s)** (for example `model-a, model-b`) and set a friendly **Display Label** so it appears by name in the composer. Output token limits (`max_tokens`) are clamped automatically per provider/model to prevent HTTP 400 errors.

#### **Interface, History & Voice Dictation**

- **Top Header Bar**: Compact 36 px bar with an editable **Conversation Title** plus **Chat History**, **New Chat**, and **Clear Chat**. Native window controls handle minimize, maximize, and close.
- **Full-Width Color-Coded Message Thread**: Both user and AI message cards span the full width of the chat window for comfortable reading and wide tables: 🔵 **Blue** (Your messages), 🟢 **Green** (AI replies with Markdown, tables, and equations), 🔴 **Red** (Error messages, also preserved in saved logs without erasing partial progress). Each card displays its timestamp (`YY-MM-DD HH:MM`), **📋 Copy**, and **↩ Reply** (on AI messages).
- **Clickable Graph Citations**: When the AI creates, updates, or cites graphs (e.g., `[Graph #1](spectroview://graph/1)` or `Graph #2`), clicking the link switches directly to the **Graphs** workspace, restores the subwindow if minimized, and brings it to the front. Citations stay clickable after reloading saved conversations; if a graph was closed, a brief notice informs you gracefully.
- **Collapsible Tool Activity & Turn Timeline**: Multi-step tool-calling responses separate each intermediate turn's narration and tool calls into a collapsible activity section above the final answer. Tool calls display live status (`Running…` with elapsed time, ✓ success with duration, error badge, or `Stopped`), compact single-line argument summaries, and click-to-expand detail drawers with formatted JSON arguments, results, truncation controls (`Show full output`), and copy buttons — all preserved in saved conversation history (collapsed by default on reload).
- **Compact Composer Card**: Tightly padded, auto-expanding multi-line input (`Enter` to send, `Shift + Enter` for a newline) with provider/model selectors, refresh button, optional voice dictation microphone (**🎤**), and **Send ▶ / Stop ■**.
- **Conversation History Dialog**: Real-time title search, **PINNED** section plus chronological groups (**TODAY**, **YESTERDAY**, **THIS WEEK**, **OLDER**), exact timestamps and message counts, pin/rename/duplicate/delete actions, and a safe **Delete All** that keeps pinned conversations.

Voice dictation is optional and requires:

```bash
pip install SpeechRecognition pyaudio
```

#### **Autonomous Execution & Small-Model Optimization**

- **Multi-Step Scientific Agent Loop**: Runs up to **20 chained tool turns** per request when attached to the live desktop application, automatically seeing datasets, fits, and graphs created during earlier steps of the same turn.
- **Smart Context Management**: Always injects live workspace context (active workspace, active map and `map_type`, loaded spectra/maps with X ranges, spatial bounds, and fit counts, plus DataFrame column schemas and open Graph IDs) at the end of a cache-friendly static prompt. Compact MCP tool schemas, workspace-aware tool selection, per-turn read-only caching, and automatic compaction of older tool outputs cut token consumption substantially while your saved on-disk JSON conversation log stays lossless.
- **Token Usage Telemetry**: When a provider reports usage metrics (OpenAI, DeepSeek, Gemini, Mistral, Anthropic, Ollama, and compatible endpoints), the collapsible agent-steps header displays a compact token badge (input, output, and cached tokens).
- **Batch Calibration & Multi-Column Transforms**: Multi-wafer X-axis calibration (`apply_x_correction` with `apply_all=True`) and multi-column derivations (`transform_dataframe` with `new_columns`) complete in fewer turns, and graph creation skips unnecessary preview-image rendering for faster response times.
- **Scientific Discipline**: When a sample material is omitted, the agent inspects the spectrum and candidate peaks first, separates observed facts from hypotheses, and asks one targeted clarification question instead of blindly fitting an assumed model.
- **Automatic Small-Model Optimization**: For local Ollama models under roughly 10B parameters (such as `qwen2.5-coder:7b` or `gemma3:4b`), SPECTROview automatically switches to a compact prompt tier and tuned context budget.

---

### **3. Connecting External AI Harnesses (MCP)** { #3-connecting-external-ai-harnesses-mcp }

Enable the **Local MCP Server** to connect any external MCP-capable AI agent, IDE, or automation script to your currently running SPECTROview desktop session over **Streamable HTTP**.

#### **Step 1: Enable the Local MCP Server**

1. Open **Settings** (`Ctrl + Shift + S`) and select the **AI Settings** tab.
2. Under **Local MCP Server**, toggle **Enable local MCP endpoint** on.
3. Keep the default port **`8765`** (or pick another free port in `1024–65535`).
4. Click **Save** — the endpoint starts immediately at:

```text
http://127.0.0.1:8765/mcp
```

Keep SPECTROview open while your external AI harness is connected.

#### **Step 2: Configure Your External AI Client**

Add SPECTROview's Streamable HTTP endpoint to your client configuration (adjust the port if you changed it in Settings):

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

#### **What External AI Harnesses Receive**

- **73 typed tools** returning predictable JSON envelopes (`{"ok": true, "result": ...}` or `{"ok": false, "error": {"code": "...", "message": "..."}}`).
- **11 read-only resources** (`spectroview://application/state`, `workspace/current`, `datasets`, `dataframes/detail`, `graphs/detail`, `graphs/current`, `fit/current`, `fit/results`, `capabilities`, `styles_and_recipes`, `skills`).
- **3 reusable workflow prompts**: `spectrum_fitting_workflow`, `hyperspectral_map_workflow`, and `publication_plotting_workflow`.

For complete tool-by-tool schemas, envelopes, thread-safety details, and developer extension instructions, see [Developer Guide — Local MCP Server](../developer/mcp_server.md).

!!! warning "Local Security & Safety Guardrails"
    - The MCP server binds strictly to **`127.0.0.1`** — it is never exposed to your LAN or the internet.
    - Every tool carries explicit MCP `ToolAnnotations` distinguishing read-only calls, state updates, destructive operations, and filesystem writes.
    - File-writing tools (`export_results`, `export_spectral_data`, `export_graph`, `compose_multipanel_figure`, `save_workspace`, `save_fit_model_template`, `convert_renishaw_map`) never create parent folders implicitly and refuse to overwrite existing files unless `overwrite=true` is supplied explicitly.

---

### **4. End-to-End Scientific Workflow Examples**

These natural-language prompts work seamlessly in both the **Integrated AI Chat** and connected **external AI harnesses**.

#### **Multi-Wafer Hyperspectral Fitting, Analysis & Graphing**

> Analyze all currently loaded MoS₂ Raman hyperspectral datasets across the different wafers. Identify the E¹₂g and A₁g Raman modes, configure appropriate fitting models, perform batch fitting across all available spectra, collect and compare the best-fit parameters, analyze their statistical and spatial distributions, and generate comparison graphs (wafer maps, box plots, point plots grouped by Zone, correlation scatter, and R² histogram) using SPECTROview's native Graph workspace.

#### **Single-Spectrum Fitting & Diagnostics**

> Detect the main Raman peaks between 330 and 490 cm⁻¹ in the active spectrum, configure a Linear baseline and Lorentzian peaks, run the fit, and report peak centers, FWHM, areas, R², and any poor-fit warnings.

#### **Unknown-Material Guided Inspection**

> Inspect all currently loaded spectra, list the strongest detected peaks and spectral ranges, separate what you observe from possible material hypotheses, and ask me to confirm the material and fit window before running any batch fit.

#### **Multivariate Analysis (PCA / NMF) & Spatial Profiles**

> Run PCA with 3 components on the active wafer map and send the scores to Graphs, then extract a horizontal line profile across Y = 0 for the main peak position and plot it.

#### **Graphs Workspace: Multi-Plot, Styling & Publication Export**

> Filter the fit results to R2 > 0.95, then create a scatter plot and a box plot of center_Si vs Zone colored by wafer, both with grid enabled.

> Update graph 2 to use the viridis palette, set the Y-axis range to [520, 522], label the Y-axis "Raman shift (cm⁻¹)", and export graphs 1 and 2 as a combined multi-panel PDF figure.

#### **Multi-Turn Follow-Up Memory**

Both the Integrated AI Chat and MCP sessions retain live workspace state across turns:

> **You:** Show rows where fwhm_Si > 5 and R2 > 0.95.
>
> **AI:** Found 42 matching rows...
>
> **You:** Now create a scatter plot of Slot vs center_Si for those rows, and also add a histogram of fwhm_Si.

Chat history is preserved when loading new files or switching datasets — it only resets when you click **New Chat**.

---

### **5. Tips, Best Practices & Troubleshooting**

#### **Best Practices**

- **State the material or spectral window when known** — this helps the agent target the right `detect_peaks(xmin=..., xmax=...)` window immediately, avoiding interference from intense substrate peaks or spikes.
- **Use exact column names and Graph IDs** — the agent sees your live schema, and using exact names/IDs eliminates ambiguity.
- **Using a smaller local Ollama model?** — keep requests to one or two actions per prompt, prefer models documented for tool/function calling, and ensure sufficient context (`num_ctx`) for the full tool catalog.
- **Adjust the agent loop limit for large workflows** — Integrated AI Chat defaults to **200** tool-calling turns per request and can be tuned from **50** to **1000** under **Settings → AI Settings → AI Agent Behavior**.
- **Keep SPECTROview open for external MCP clients** — external harnesses connect to the live desktop session rather than launching a headless copy.

#### **Troubleshooting: Integrated AI Chat ("Connection error.")**

If a cloud or custom provider displays **"Connection error."**, SPECTROview could not reach the server at all (wrong API keys or model names report different errors). Check:

- **Base URL**: For a **Custom** endpoint, provide the OpenAI-compatible root URL (for example `https://host/v1` or `https://host/openai/`), **not** the full `.../chat/completions` path.
- **Corporate / private CA certificates**: SPECTROview automatically trusts your OS certificate store via `truststore`. If an internal server still fails with `CERTIFICATE_VERIFY_FAILED`, set the **`SSL_CERT_FILE`** environment variable to your organization's `.pem` CA bundle before launching.
- **Network / VPN**: Internal endpoints require corporate network or VPN access.

#### **Troubleshooting: External MCP Server**

| Symptom | Cause & Fix |
|---|---|
| **Connection refused** | Enable **Local MCP Server → Enable local MCP endpoint** in **Settings → AI Settings**, click **Save**, and keep SPECTROview open. |
| **HTTP 421 Misdirected Request** | Connect using `http://127.0.0.1:<port>/mcp` or `http://localhost:<port>/mcp` (not a LAN IP or custom hostname). |
| **`APPLICATION_NOT_READY`** | SPECTROview is still starting up or shutting down; retry once the main window is ready. |
| **`MAIN_THREAD_TIMEOUT`** | A modal dialog (such as a file picker or confirmation box) is blocking the Qt event loop; close it and retry. |
| **`OVERWRITE_REQUIRED`** | The target export file already exists; pass `overwrite=true` explicitly or choose a new path. |

---

### **6. Keyboard Shortcuts**

| Shortcut | Action |
|---|---|
| `Ctrl + Shift + A` | Open or focus Integrated AI Chat window |
| `Ctrl + Shift + S` | Open Settings (**AI Settings** & **Local MCP Server**) |
| `Enter` | Send message in Chat Composer |
| `Shift + Enter` | Insert newline in Chat Composer |
