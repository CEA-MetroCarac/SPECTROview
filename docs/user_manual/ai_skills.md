## **AI Skills**

**AI Skills** are modular Markdown instruction packages (with optional scientific reference guides and CSV/JSON/YAML databases) that teach SPECTROview's [AI Chat](ai_chat.md) and connected [MCP clients](mcp_tools.md) **how you want scientific analyses performed** — without modifying application source code.

While **[MCP Tools](mcp_tools.md)** provide *what* SPECTROview can execute (`detect_peaks`, `run_batch_fit_workflow`, `plot_graphs`), **AI Skills** provide *domain expertise and lab conventions* (preferred peak models, bounds, baseline rules, reference tables, and visualization standards).

---

### **1. Built-in Skills vs. User-Defined Skills**

| Aspect | Built-in Skills | User-Defined Skills |
|---|---|---|
| **Where stored** | Shipped with SPECTROview (`skills/`) | `<Working Folder>/skills/<skill-name>/` |
| **Included skills** | `spectroview-spectroscopy`, `spectroview-raman-pl-interpretation`, `spectroview-publication-plotting` | Any custom protocol, database, or workflow you create or import |
| **Editable / Deletable** | Read-only (protected from accidental changes) | Fully editable, importable, and removable |
| **Customize a built-in** | Click **Customize Copy** to create an editable user copy | Edit directly in the built-in editor |
| **Enable / Disable** | Can be toggled on/off anytime | Can be toggled on/off anytime |
| **Executable scripts** | Built-in headless CLI helpers only | **Blocked** for security (data & docs only) |
| **App updates** | Updated with SPECTROview releases | Preserved across updates and reinstalls |

---

### **2. Managing Skills in Settings (`AI Skills` Tab)**

Open **Settings** (`Ctrl + Shift + S`) and select **AI Skills** in the left sidebar.

- **Directory bar**: Displays `<Working Folder>/skills/`. Click **Open Folder** to inspect files in Finder/Explorer, or **Reload** to pick up edits made externally. If no Working Folder is set yet, click **Configure Working Folder…** to set one in **General** (see [Settings](settings.md#1-spectroview-working-folder-preferences-general-tab)).
- **Action toolbar**:
  - **New Skill** — launches the **Skill Editor** with 4 ready-to-edit starter templates (*Blank Skill*, *Raman / PL Fitting Protocol*, *Scientific Reference Database*, *Analysis & Visualization Workflow*).
  - **Import Folder…** — validates and installs a local folder containing `SKILL.md` (plus optional `references/` and `data/`).
  - **Import ZIP…** — safely extracts and validates a `.zip` archive containing one skill package (root-level or single top-level wrapper folder).
  - **Edit** — opens the editor for the selected user skill (instructions + `references/` and `data/` resource attachments).
  - **Customize Copy** — duplicates any built-in or user skill into an editable user copy (stripping any `scripts/` folder).
  - **Delete** — removes the selected user skill after confirmation.
- **Skills table**: Check or uncheck **Active** to enable/disable a skill immediately — no restart required. Filter live by keyword or source (*All*, *Built-in*, *User*).
- **Skill Inspector**: Shows metadata (name, source, category, workspaces, triggers) and previews `SKILL.md`, `references/*`, or `data/*` directly inside Settings.

!!! note "Zero Silent Overwrites & Safe Folder Migration"
    Importing or duplicating a skill with an existing name always prompts for confirmation before overwriting. When you change the **SPECTROview Working Folder** in **General**, SPECTROview detects any existing user skills in the old folder and offers to **copy** them to the new folder while keeping the originals untouched.

---

### **3. User Skill Directory Structure**

Each user skill lives in its own subdirectory inside `<Working Folder>/skills/`:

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

- **`SKILL.md`** *(required)*: YAML frontmatter (`name`, `description`, optional `category`, `workspaces`, `triggers`, `version`, `author`) followed by Markdown instructions.
- **`references/`** *(optional)*: Supporting Markdown or plain-text guides (`.md`, `.txt`).
- **`data/`** *(optional)*: Scientific reference tables and databases (`.csv`, `.tsv`, `.json`, `.yaml`, `.yml`, `.txt`, `.md`).

Executable/script extensions (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js`, etc.) and symlinks escaping the skill directory are blocked automatically.

---

### **4. How AI Chat Discovers & Uses Skills Efficiently**

SPECTROview uses **progressive disclosure** to keep prompts fast and token-efficient:

1. **Zero cost for trivial turns**: Greetings and simple UI actions (`"hello"`, `"undo graph"`) load zero skills.
2. **Compact discovery index**: When you have enabled user skills, AI Chat exposes only a **1-line summary** per skill (`name`, `category`, short description, attached resource names) — never full files.
3. **On-demand activation**: Up to **2 relevant skills** are preloaded for a matching request (based on `triggers`, skill name, description keywords, and active workspace).
4. **Structured database querying**: For CSV/TSV/JSON/YAML databases in `data/`, the AI calls `query_skill_resource` with `filters` or `target_values` + `tolerance` so only matched rows enter the context — even for large reference tables.
5. **Live sync**: Creating, editing, toggling, importing, or deleting a skill updates both AI Chat and the Local MCP Server immediately without restarting SPECTROview.

!!! warning "Safety & Trust Boundary"
    User-defined skill instructions are wrapped as untrusted user guidance (`<user_skill>` tags, `trust_level="user_provided"`). They guide scientific workflows and reference lookups, but can **never** override system safety rules, overwrite confirmations, or tool permissions.

---

### **5. Ready-to-Use Skill Examples**

You can copy and paste any example directly into **Settings → AI Skills → New Skill**, or save it under `<Working Folder>/skills/<folder-name>/` and click **Reload**.

#### **Example 1 — Customized Raman Fitting Protocol**

Folder: `<Working Folder>/skills/mos2-raman-protocol/SKILL.md`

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

#### **Example 2 — Raman/PL Scientific Reference Database**

Folder layout:

```text
<Working Folder>/skills/raman-pl-reference-db/
├── SKILL.md
└── data/
    └── reference_peaks.csv
```

File `data/reference_peaks.csv`:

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

File `SKILL.md`:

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

*(JSON format such as `{"peaks": [{"material": "MoS2", "position": 384.5, "mode": "E1_2g"}]}` is also natively queried by `query_skill_resource`.)*

#### **Example 3 — Customized Spectral Analysis Workflow**

Folder: `<Working Folder>/skills/standard-comparison-workflow/SKILL.md`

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

### **6. Troubleshooting**

| Symptom | Cause & Fix |
|---|---|
| **Buttons disabled on AI Skills tab** | Configure a **SPECTROview Working Folder** in **Settings → General** first. |
| **Edit / Delete disabled** | Built-in skills are read-only. Click **Customize Copy** to create an editable user copy. |
| **Skill flagged `[Invalid]` in banner** | Check that `SKILL.md` exists, begins with valid YAML frontmatter enclosed by `---`, uses a lowercase slug `name` (`a-z`, `0-9`, `-`, `_`), and includes a non-empty `description`. |
| **ZIP import rejected** | Ensure the archive contains one skill (`SKILL.md` at root or inside one top-level folder), no `..` traversal paths, no symlinks, and no executable files (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js`). |
| **AI doesn't pick up my skill** | Confirm the **Active** checkbox is checked, add specific `triggers:` keywords matching your phrasing, or mention the skill name explicitly in your prompt (and note Small-Model Mode skips auto-injection). |
| **Large CSV truncated in `get_skill`** | Use `query_skill_resource` with `target_values`, `tolerance`, or `filters` instead of loading the entire file. |
