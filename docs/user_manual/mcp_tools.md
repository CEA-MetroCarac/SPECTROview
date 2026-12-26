## **MCP Tools**

The **Model Context Protocol (MCP)** is an open standard that lets AI models invoke structured application functions safely and predictably. In SPECTROview, a single unified MCP server powers **both**:

1. **Integrated [AI Chat](ai_chat.md)** (connected in-process automatically — zero setup required).
2. **External AI Harnesses** (Claude Code, Claude Desktop, Cursor, VS Code, Antigravity, or custom scripts) over a loopback Streamable HTTP endpoint (`http://127.0.0.1:8765/mcp`).

The catalog exposes **74 typed tools**, **11 read-only resources**, and **3 reusable workflow prompts**.

---

### **1. How AI Uses MCP Tools in SPECTROview**

Instead of generating ad-hoc Python scripts or asking you to export CSV files manually, the AI Agent selects typed MCP tools from the catalog:

1. **Inspect** — reads live state via `get_context` (`spectroview://...`) or read-only tools such as `list_datasets`, `get_dataset_info`, and `detect_peaks`.
2. **Guide** — loads domain guidance or queries user reference CSV/JSON databases via `get_skill` and `query_skill_resource` (see [AI Skills](ai_skills.md)).
3. **Execute** — runs preprocessing, VBF fitting, MVA, spatial statistics, and Graph plotting directly inside SPECTROview's live engine.
4. **Verify & Export** — inspects `fit_quality` warnings, refines styling, or writes figures/tables only when explicitly requested.

Every tool returns a predictable JSON envelope:

```json
{"ok": true, "result": { ... }}
```

or, on validation or runtime errors:

```json
{"ok": false, "error": {"code": "ERROR_CODE", "message": "Actionable details"}}
```

---

### **2. Tool Categories (74 Tools)**

| Category | Representative Tools | Purpose |
|---|---|---|
| **Workspaces, Datasets & Persistence** | `get_application_state`, `get_active_workspace`, `set_active_workspace`, `load_files`, `list_datasets`, `get_dataset_info`, `get_active_map`, `list_spectra`, `select_spectra`, `select_map`, `select_dataframe`, `set_spectra_active`, `extract_map_spectra`, `save_workspace`, `export_spectral_data`, `convert_renishaw_map`, `remove_dataset`, `clear_workspace` | Open files/archives, inspect metadata and spatial geometry (`2Dmap`, `wafer`, `Line Profile`), filter ROIs, manage active selections, save/export. |
| **Spectral Preprocessing** | `configure_baseline`, `apply_x_correction`, `reset_preprocessing`, `crop_spectrum`, `normalize_spectrum` | Crop ranges, normalize curves, align X axes to Si `520.7 cm⁻¹` (`apply_all=True` for multi-wafer calibration), apply all 7 baseline modes (`Linear` auto-anchors endpoints when points are omitted). |
| **Peak Detection & VBF Fitting** | `detect_peaks`, `list_fitting_models`, `set_fit_configuration`, `run_batch_fit_workflow`, `fit_spectrum`, `delete_peaks`, `get_fit_configuration`, `get_fit_status`, `cancel_fit`, `get_fit_results`, `enrich_fit_results`, `send_results_to_graphs`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template` | Noise-adaptive peak detection (with `p95` map scanning and `calibration_hint`), 8 peak/decay models, JSON templates, vectorized batch fitting with `fit_quality` diagnostics, and in-memory transfer to **Graphs**. |
| **Data Analysis, MVA & Spatial** | `query_dataframe`, `transform_dataframe`, `analyze_dataframe`, `get_statistics`, `run_pca`, `run_nmf`, `compute_spectral_parameters`, `get_map_heatmap`, `extract_map_profile`, `spectroscopy_calculator` | Filter/query tables, add derived columns, run PCA/NMF, compute band metrics, build per-wafer heatmaps with `Zone`/`Quadrant` stats, extract line profiles, and call all 4 quick calculators. |
| **Native Graphs & Export** | `describe_graph_capabilities`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `duplicate_graph`, `delete_graph`, `show_graph`, `undo_graph_action`, `redo_graph_action`, `apply_graph_style`, `list_graph_styles_and_recipes`, `save_graph_style_template`, `save_plot_recipe`, `apply_plot_recipe`, `export_graph`, `compose_multipanel_figure` | Create and edit graphs in all 20 plot styles and 10 presets, apply templates/recipes, undo/redo, and export publication figures (`PNG`/`TIFF`/`SVG`/`PDF`/`EPS`, 72–1200 DPI, journal presets). |
| **AI Skills & Resource Querying** | `get_skill`, `query_skill_resource` | Load built-in or user skill playbooks/references on demand and run structured filtering or peak matching (`target_values`, `tolerance`) against user CSV/TSV/JSON/YAML databases without loading whole files into context. |

For complete tool-by-tool schemas and developer extension details, see [Developer Guide — Local MCP Server](../developer/mcp_server.md).

#### **11 Read-Only Resources (`spectroview://`)**

- `application/state`, `workspace/current`, `datasets`, `dataframes/detail`
- `graphs/current`, `graphs/detail`, `styles_and_recipes`, `capabilities`
- `fit/current`, `fit/results`, `skills`

*(Integrated AI Chat accesses these via the synthetic `get_context(uri=...)` tool.)*

#### **3 Workflow Prompts**

- `spectrum_fitting_workflow` — single-spectrum inspect → preprocess → fit → report.
- `hyperspectral_map_workflow` — map load → batch fit → transfer to Graphs → spatial plot & export.
- `publication_plotting_workflow` — multi-panel publication figure composition and journal export.

---

### **3. Connecting External AI Harnesses**

#### **Step 1: Enable the Local MCP Server**

1. Open **Settings** (`Ctrl + Shift + S`) → **AI Settings**.
2. Under **Local MCP Server**, toggle **Enable local Model Context Protocol (MCP) endpoint** on.
3. Keep port **`8765`** (or select a free port in `1024–65535`).
4. Click **Save** — the server starts immediately at `http://127.0.0.1:8765/mcp`.

Keep SPECTROview open while the external client is connected.

#### **Step 2: Configure Your Client**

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

### **4. Practical MCP Workflow Examples**

#### **Example A — Automated Single-Spectrum Fit**

1. `load_files(workspace="spectra", file_paths=["/path/to/MoS2_Raman.spc"])`
2. `detect_peaks(dataset_id="spectra:MoS2_Raman", xmin=330, xmax=490)`
3. `set_fit_configuration(workspace="spectra", baseline={"mode": "Linear", "is_subtracted": True}, peaks=[{"model": "Lorentzian", "x0": 384.5}, {"model": "Lorentzian", "x0": 404.0}])`
4. `fit_spectrum(workspace="spectra", wait=True)`
5. `get_fit_results(workspace="spectra", collect=True)`

#### **Example B — Peak Matching Against a User Skill Database**

1. `detect_peaks(dataset_id="spectra:unknown_sample")` → returns measured centers `[384.8, 403.5, 520.9]`.
2. `query_skill_resource(skill_name="my-raman-database", resource="data/reference_peaks.csv", target_values=[384.8, 403.5, 520.9], tolerance=3.0)` → returns matched entries sorted by smallest `|_delta|` without sending the entire CSV to the LLM.

#### **Example C — Batch Fit, Analyze & Multi-Panel Export**

1. `run_batch_fit_workflow(workspace="maps", peaks=[...], baseline={"mode": "arpls", "is_subtracted": True}, send_to_graphs_as="batch_fit")`
2. `analyze_dataframe(df_name="batch_fit")`
3. `plot_graphs(plots=[...])`
4. `compose_multipanel_figure(graph_ids=[1, 2], output_path="/path/to/fig.pdf", shared_labels=True, show_panel_labels=True, overwrite=False)`

---

### **5. Security & Troubleshooting**

!!! warning "Local Security Guardrails"
    - Binds strictly to **`127.0.0.1`** — never exposed to your LAN or the internet.
    - Every tool carries MCP `ToolAnnotations` (read-only, state-change, destructive, filesystem write).
    - File-writing tools never silently create parent folders and refuse to overwrite existing files unless `overwrite=true` is passed explicitly.

| Symptom | Cause & Fix |
|---|---|
| **Connection refused** | Enable **Local MCP Server** in **Settings → AI Settings**, click **Save**, and keep SPECTROview running. |
| **HTTP 421 Misdirected Request** | Use `http://127.0.0.1:<port>/mcp` or `http://localhost:<port>/mcp` (not a LAN IP). |
| **`APPLICATION_NOT_READY`** | Wait until SPECTROview finishes starting up and retry. |
| **`MAIN_THREAD_TIMEOUT`** | Close any open modal dialog (e.g., file picker or confirmation box) blocking Qt, then retry. |
| **`OVERWRITE_REQUIRED`** | Target output file already exists; pass `overwrite=true` explicitly or choose a new path. |
| **`SKILL_DISABLED`** | Re-enable the requested skill in **Settings → AI Skills**. |
