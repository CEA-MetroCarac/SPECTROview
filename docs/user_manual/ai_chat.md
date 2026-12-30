## **AI Chat**

SPECTROview includes an **optional** AI layer that lets you operate **Spectra**, **Maps**, and **Graphs** in natural language instead of repetitive clicking or custom scripting. It combines three complementary building blocks:

1. **AI Chat** (this page) — a standalone desktop chat window (`Ctrl + Shift + A`) connected to a local (Ollama) or cloud LLM.
2. **[MCP Tools](mcp_tools.md)** — **74 native tools**, **11 read-only resources**, and **3 workflow prompts** shared by AI Chat and external AI harnesses (`http://127.0.0.1:8765/mcp`).
3. **[AI Skills](ai_skills.md)** — reusable built-in and personalized scientific protocols, reference databases, and workflows that guide how AI Chat uses MCP tools.

```mermaid
flowchart LR
    USER["You (Natural Language)"] --> CHAT["AI Chat<br/>(Ctrl+Shift+A · Ollama / Cloud LLMs)"]
    EXT["External AI Harnesses<br/>(Claude · Cursor · VS Code)"] --> MCP
    CHAT --> SKILLS["AI Skills<br/>(Built-in + User Skills)"]
    SKILLS --> MCP["Unified MCP Tools<br/>(74 tools · 11 resources · 3 prompts)"]
    MCP --> SPEC["Spectra<br/>(load, preprocess, fit)"]
    MCP --> MAPS["Maps<br/>(2D/wafer/Line Profile, VBF batch fit)"]
    MCP --> GRAPHS["Graphs<br/>(20 plot styles, presets, export)"]
```

!!! note "Optional Feature"
    AI Chat, the Local MCP Server, and AI Skills are completely optional. SPECTROview works identically without configuring any LLM provider or starting the MCP endpoint.

<div align="center">
  <img src="../assets/user_manual/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>Ask SPECTROview in plain language to inspect spectra, run batch fits, query reference databases, and build publication-ready graphs.</em>
</div>

---

### **1. Opening AI Chat**

- Click the **AI Chat Agent** button on the right side of the top menu bar (just before **Check for updates**).
- Or press **`Ctrl + Shift + A`**.

The chat opens as a separate top-level window that you can resize freely or move to a second monitor. If it is already open or minimized, the shortcut raises and focuses it.

---

### **2. What AI Chat Can Do**

AI Chat calls SPECTROview's native engines directly through MCP tools — no duplicated algorithms and no manual CSV/Excel round-trips:

| Domain | Capabilities |
|---|---|
| **Datasets & Workspaces** | Load spectra, 2D/wafer/Line Profile maps, DataFrames, and native archives (`.spectra`, `.maps`, `.graphs`, `.wdf`, `.spc`, `.l6s`/`.l6m`, `.ngs`/`.ngc`, `.txt`, `.csv`, `.dat`, `.xlsx`); inspect shapes, ranges, and metadata; switch workspaces; extract spatial ROIs; save workspaces and export tables. |
| **Preprocessing** | Crop ranges, normalize spectra, calibrate the X axis using the Si peak (`520.7 cm⁻¹`), configure/subtract all **7 baseline modes** (`arpls`, `airpls`, `asls`, `modpoly`, `sonneveld_vesser`, auto-anchored `Linear`, `Polynomial`), and reset preprocessing cleanly. |
| **Peak Detection & VBF Fitting** | Run noise-adaptive full-range or windowed peak detection (including `p95` map scan); configure all **8 VBF peak/decay models** (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`); load/save JSON templates; execute single or batch fits with `fit_quality` warnings; push results **in-memory** directly to **Graphs**. |
| **Analysis, MVA & Calculators** | Filter and aggregate DataFrames; run native **PCA** and **NMF**; compute 8 spectral band metrics; build per-wafer isolated 2D heatmaps with `Zone`/`Quadrant` stats; extract line profiles; call all 4 spectroscopy calculators (`spot_size`, `penetration_depth`, `absolute_units`, `raman_shift`). |
| **Native Graphs & Export** | Create and customize graphs across all **20 native plot styles** (`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`) and **10 style presets**; auto-detect wafer diameters (`100`/`200`/`300` mm); undo/redo; export `PNG`/`TIFF`/`SVG`/`PDF`/`EPS` (72–1200 DPI) and multi-panel figures. |
| **Personalized AI Skills** | Automatically activate relevant built-in and user-defined skills (fitting protocols, lab reference databases, analysis workflows) and query large CSV/JSON databases efficiently on demand. |

!!! tip "No Graphs DataFrame Required to Start"
    You do **not** need to fit spectra manually or export CSV/Excel first. Whenever spectra or maps are loaded in **Spectra** or **Maps**, AI Chat inspects them, runs VBF fitting, transfers results in-memory to **Graphs**, and creates plots directly.

---

### **3. Supported Providers & Model Configuration**

| Provider | Description | Requires |
|---|---|---|
| **Ollama (local)** | Fully local, private, offline | [Ollama](https://ollama.com) installed and running |
| **OpenAI** | GPT-4o, GPT-4o-mini, and compatible models | OpenAI API key |
| **DeepSeek** | Fast, cost-effective reasoning and tool calling | DeepSeek API key |
| **Gemini** | Google Gemini models | Gemini API key |
| **Mistral** | Mistral AI models | Mistral API key |
| **Anthropic** | Claude models | Anthropic API key |
| **Custom** | Any OpenAI-compatible lab or internal server | Base URL + optional API key |

!!! note "Privacy & Credential Storage"
    Cloud providers such as DeepSeek, Gemini, and Mistral reuse the `openai` package strictly as an HTTP client — your data is sent only to the provider you select. For confidential data, configure **Custom** with a self-hosted OpenAI-compatible server (such as **vLLM** or **llama.cpp**; **Base URL** is mandatory and API key is optional) or enable **Confidential-Data Mode** (`SPECTROVIEW_CONFIDENTIAL_MODE=1`) to restrict AI Chat strictly to **Ollama** and **Custom**. Built-in **TinyASR** voice dictation runs 100% locally offline and remains available in confidential mode. API keys are stored in your OS per-user settings store (never in project folders or `config.json`).

#### **Configuring a Provider**

1. Pick a provider in the **Chat Composer** dropdown at the bottom of the chat window.
2. For cloud or custom endpoints, open **Settings** (`Ctrl + Shift + S` → **AI Settings**, see [Settings](settings.md#4-ai-settings-ai-settings-tab)):

   - Enter **Custom API Key**, **Base URL** (e.g. `https://host/v1`), **Model Name(s)**, and **Display Label** for custom/internal servers.
   - Expand **▸ Other cloud providers** for OpenAI, Anthropic, Gemini, DeepSeek, or Mistral keys.
   - Click **Test Connection** to verify reachability and credentials before saving.

3. Choose a **Model** in the composer (or type a model ID directly) and click **⟳** to refresh the model list.

---

### **4. Interface, Interaction Modes & History**

- **Header Bar**: Editable **Conversation Title**, **Chat History**, **New Chat**, and **Clear Chat**.
- **Color-Coded Thread**: Blue (your messages), green (AI answers with Markdown, tables, and equations), and red (error cards without erasing partial progress). Clickable graph citations (e.g. `Graph #2`) switch directly to the **Graphs** workspace and raise that subwindow.
- **Collapsible Tool Activity**: Multi-step tool calls show live status (`Running…`, ✓ duration, error, or `Stopped`), expandable JSON arguments/results, and token-usage telemetry when reported by the provider.
- **Composer**: Auto-expanding input (`Enter` to send, `Shift + Enter` for newline), provider/model selectors, local **TinyASR** voice dictation (**EN / FR** language selector + **🎤** toggle; download models in **Settings → STT**), and **Send ▶ / Stop ■**.

#### **Local Voice Dictation (TinyASR)**

1. Open **Settings → STT** and download the **English** (`en-ru-uk`, ~46.1 MB) and/or **French** (`fr-de`, ~45.1 MB) TinyASR INT4 model.
2. In the AI Chat composer, pick **EN** or **FR** and click **🎤** to start live streaming dictation. A compact **live audio waveform** appears inside the composer showing active speech vs. silence.
3. Recognized text **streams live as you speak** using a rolling preview, and when you pause naturally (default **0.8 s**, configurable in **Settings → STT**) TinyASR finalizes the completed segment cleanly in the background — without blocking your UI or overwriting manual edits.
4. Click **■** (or **🎤**) at any time to stop recording. Any remaining spoken audio is flushed and finished in order before returning to the normal composer; stopping never auto-sends your message.
5. If the selected language model is missing, AI Chat shows an inline prompt with a direct **Open STT Settings** button. If transcription fails or no speech is detected, check your system microphone permission in OS Settings and verify the model status via **Reload** in **Settings → STT**.
- **Conversation History**: Searchable list with **PINNED** and chronological groups, rename/duplicate/delete, and safe **Delete All** keeping pinned chats. Saved automatically inside `<Working Folder>/ai_chat_history/`.

#### **Execution Modes & Key Settings**

- **Full Mode (default for cloud & large local models)**: Exposes the cache-friendly full prompt, progressive-disclosure **AI Skills** (up to 2 preloaded playbooks plus a 1-line index of user skills), and workspace-scoped MCP tool catalogs.
- **Automatic Small-Model Mode**: For local Ollama models under ~10B parameters (e.g. `qwen2.5-coder:7b`, `gemma3:4b`), switches automatically to a compact prompt and tuned context budget (`num_ctx`) and skips auto-injecting skill bodies to protect tight context windows.
- **Agent Loop Limit**: Defaults to **200** sequential tool-calling turns per request when attached to the live desktop app. Tune between **50** and **1000** in **Settings → AI Settings → AI Agent Behavior**.

---

### **5. Practical Prompt Examples**

#### **Multi-Wafer Fitting & Visualization**

> Analyze all currently loaded MoS₂ Raman hyperspectral datasets across the wafers. Identify the E¹₂g and A₁g modes, configure fitting models, run batch fitting, compare best-fit parameters statistically, and generate wafer maps, box plots by Zone, correlation scatter, and R² histogram in Graphs.

#### **Single-Spectrum Diagnostics**

> Detect the main Raman peaks between 330 and 490 cm⁻¹ in the active spectrum, configure a Linear baseline and Lorentzian peaks, run the fit, and report centers, FWHM, areas, R², and any quality warnings.

#### **Using a Personalized AI Skill**

> Fit the MoS₂ Raman spectrum using my optimized fitting protocol, then compare the measured peaks with my Raman reference database and highlight any strain or doping shift.

#### **Unknown-Material Inspection**

> Inspect all loaded spectra, list the strongest detected peaks and ranges, separate observed facts from possible material hypotheses, and ask me to confirm the material before running any batch fit.

#### **Multivariate Analysis & Spatial Profiles**

> Run PCA with 3 components on the active wafer map and send the scores to Graphs, then extract a horizontal line profile across Y = 0 for the main peak position and plot it.

#### **Multi-Turn Follow-Up**

> **You:** Show rows where fwhm_Si > 5 and R2 > 0.95.
>
> **AI:** Found 42 matching rows…
>
> **You:** Plot Slot vs center_Si as a scatter plot and add a histogram of fwhm_Si for those rows.

---

### **6. Shortcuts & Troubleshooting**

| Shortcut | Action |
|---|---|
| `Ctrl + Shift + A` | Open or focus AI Chat |
| `Ctrl + Shift + S` | Open Settings (**AI Settings** & **AI Skills**) |
| `Enter` / `Shift + Enter` | Send message / insert newline |

| Symptom | Cause & Fix |
|---|---|
| **"Connection error."** | Check **Base URL** ends at the API root (e.g. `https://host/v1`, not `.../chat/completions`), confirm VPN/network access, and for private corporate CAs set `SSL_CERT_FILE` to your `.pem` bundle before launching. |
| **Empty or truncated tool output on Ollama** | Increase `num_ctx` in Ollama or choose a tool-calling capable model. |
| **Agent stops mid-workflow** | Raise **Max agent turns** under **Settings → AI Settings → AI Agent Behavior**. |
| **Want external client control?** | See [MCP Tools](mcp_tools.md) to enable the Local MCP Server. |
