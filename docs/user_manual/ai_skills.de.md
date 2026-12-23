## **KI-Fähigkeiten** { #ai-skills }

**KI-Fähigkeiten** (*AI Skills*) sind modulare Markdown-Pakete (optional mit Anleitungen und CSV-/JSON-/YAML-Datenbanken), die dem [KI-Chat](ai_chat.md) und verbundenen [MCP-Clients](mcp_tools.md) beibringen, **wie wissenschaftliche Analysen nach Ihren Vorgaben ablaufen sollen** — ganz ohne Änderungen am Quellcode.

Während **[MCP-Tools](mcp_tools.md)** festlegen, *was* SPECTROview ausführen kann, enthalten **KI-Fähigkeiten** *Ihr Fachwissen und Ihre Laborprotokolle*.

---

### **1. Integrierte vs. benutzerdefinierte Fähigkeiten** { #1-built-in-skills-vs-user-defined-skills }

| Aspekt | Integrierte Fähigkeiten | Benutzerdefinierte Fähigkeiten |
|---|---|---|
| **Speicherort** | Mitgeliefert in SPECTROview (`skills/`) | `<Arbeitsordner>/skills/<name>/` |
| **Enthalten** | `spectroview-spectroscopy`, `spectroview-raman-pl-interpretation`, `spectroview-publication-plotting` | Eigene Protokolle, Datenbanken und Workflows |
| **Bearbeitbar / Löschbar** | Schreibgeschützt | Vollständig bearbeitbar, importierbar und löschbar |
| **Integrierte anpassen** | Mit **Kopie anpassen** (Customize Copy) duplizieren | Direkt im Editor bearbeiten |
| **Aktivieren / Deaktivieren** | Jederzeit umschaltbar | Jederzeit umschaltbar |
| **Ausführbare Skripte** | Nur interne CLI-Helfer | Aus Sicherheitsgründen **blockiert** |
| **App-Updates** | Mit neuen Releases aktualisiert | Bleiben über Updates hinweg erhalten |

---

### **2. Verwaltung in den Einstellungen (Tab `KI-Fähigkeiten`)** { #2-managing-skills-in-settings-ai-skills-tab }

Öffnen Sie **Einstellungen** (Settings, `Ctrl + Shift + S`) und wählen Sie **KI-Fähigkeiten** (AI Skills).

- **Verzeichnisleiste**: Zeigt `<Arbeitsordner>/skills/`. Nutzen Sie **Ordner öffnen** (Open Folder) oder **Neu laden** (Reload). Ist noch kein Arbeitsordner gesetzt, klicken Sie auf **Arbeitsordner festlegen…** (siehe [Einstellungen](settings.md#1-spectroview-working-folder-preferences-general-tab)).
- **Werkzeugleiste**:
  - **Neuer Skill** (New Skill) — öffnet den Editor mit 4 Startvorlagen (*Leere Fähigkeit*, *Raman-/PL-Fitting-Protokoll*, *Wissenschaftliche Referenzdatenbank*, *Analyse- & Visualisierungsworkflow*).
  - **Ordner importieren…** (Import Folder…) — prüft und installiert einen lokalen Ordner mit `SKILL.md`.
  - **ZIP importieren…** (Import ZIP…) — entpackt und prüft ein `.zip`-Archiv sicher.
  - **Bearbeiten** (Edit) — öffnet den Editor für eigene Fähigkeiten samt `references/`- und `data/`-Dateien.
  - **Kopie anpassen** (Customize Copy) — erstellt eine bearbeitbare Benutzerkopie (ohne `scripts/`).
  - **Löschen** (Delete) — entfernt die gewählte Benutzerfähigkeit nach Rückfrage.
- **Tabelle**: Über **Aktiv** (Active) sofort umschalten (ohne Neustart); nach Suchbegriff oder Quelle filtern.
- **Fähigkeitsinspektor**: Zeigt Metadaten und eine Vorschau von `SKILL.md`, `references/*` oder `data/*`.

!!! note "Kein stilles Überschreiben & sichere Migration"
    Beim Import oder Duplizieren vorhandener Namen fragt SPECTROview stets vor dem Überschreiben nach. Beim Ändern des **Arbeitsordners** bietet SPECTROview an, bestehende Benutzerfähigkeiten zu **kopieren**, wobei die Originale erhalten bleiben.

---

### **3. Ordnerstruktur für Benutzerfähigkeiten** { #3-user-skill-directory-structure }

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

- **`SKILL.md`** *(Pflicht)*: YAML-Frontmatter (`name`, `description`, optional `category`, `workspaces`, `triggers`, `version`, `author`) plus Markdown-Anweisungen.
- **`references/`** *(optional)*: Leitfäden im Format `.md` oder `.txt`.
- **`data/`** *(optional)*: Wissenschaftliche Tabellen/Datenbanken (`.csv`, `.tsv`, `.json`, `.yaml`, `.yml`, `.txt`, `.md`).

Ausführbare Dateien (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js` usw.) und aus dem Ordner ausbrechende Symlinks werden automatisch blockiert.

---

### **4. Wie der KI-Chat Fähigkeiten effizient nutzt** { #4-how-ai-chat-discovers-uses-skills-efficiently }

1. **Null Zusatzkosten bei trivialen Anfragen**: Begrüßungen und einfache UI-Befehle laden keine Fähigkeiten.
2. **Kompakter Index**: Für aktive Benutzerfähigkeiten sieht der KI-Chat zunächst nur **eine kurze Zeile** pro Fähigkeit.
3. **Gezielte Aktivierung**: Bis zu **2 relevante Fähigkeiten** werden pro Anfrage vorgeladen (`triggers`, Name, Beschreibung, Arbeitsbereich).
4. **Strukturierte Datenbankabfrage**: Bei `data/*.csv|tsv|json|yaml` ruft die KI `query_skill_resource` (`filters`, `target_values`, `tolerance`) auf, statt die gesamte Datei in den Kontext zu laden.
5. **Live-Synchronisation**: Änderungen gelten sofort für KI-Chat und lokalen MCP-Server.

!!! warning "Sicherheitsgrenze"
    Eigene Fähigkeiten werden als nicht-privilegierter Benutzerkontext (`<user_skill>`, `trust_level="user_provided"`) eingebettet und können niemals Sicherheitsregeln, Bestätigungen oder Tool-Berechtigungen überschreiben.

---

### **5. Sofort nutzbare Beispiele** { #5-ready-to-use-skill-examples }

Kopieren Sie jedes Beispiel direkt in **Einstellungen → KI-Fähigkeiten → Neue Fähigkeit** oder speichern Sie es unter `<Arbeitsordner>/skills/<name>/` und klicken Sie auf **Neu laden**.

#### **Beispiel 1 — Eigenes Raman-Fitting-Protokoll** { #example-1-customized-raman-fitting-protocol }

Pfad: `<Arbeitsordner>/skills/mos2-raman-protocol/SKILL.md`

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

#### **Beispiel 2 — Wissenschaftliche Raman-/PL-Referenzdatenbank** { #example-2-ramanpl-scientific-reference-database }

Ordnerstruktur:

```text
<Working Folder>/skills/raman-pl-reference-db/
├── SKILL.md
└── data/
    └── reference_peaks.csv
```

Datei `data/reference_peaks.csv`:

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

Datei `SKILL.md`:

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

#### **Beispiel 3 — Eigener Spektralanalyse-Workflow** { #example-3-customized-spectral-analysis-workflow }

Pfad: `<Arbeitsordner>/skills/standard-comparison-workflow/SKILL.md`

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

### **6. Fehlerbehebung** { #6-troubleshooting }

| Symptom | Ursache & Lösung |
|---|---|
| **Schaltflächen deaktiviert** | Zuerst einen **SPECTROview-Arbeitsordner** unter **Einstellungen → Allgemein** festlegen. |
| **Bearbeiten / Löschen deaktiviert** | Integrierte Fähigkeiten sind schreibgeschützt. **Kopie anpassen** verwenden. |
| **`[Invalid]` im Hinweisbanner** | `SKILL.md`, YAML-Frontmatter zwischen `---`, Kleinbuchstaben-Slug `name` und nicht-leere `description` prüfen. |
| **ZIP-Import abgelehnt** | Nur eine Fähigkeit pro Archiv, keine `..`-Pfade, keine Symlinks und keine ausführbaren Dateien (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js`). |
| **KI nutzt die Fähigkeit nicht** | Prüfen, ob **Aktiv** gesetzt ist, passende `triggers:` ergänzen oder den Namen im Prompt erwähnen. |
| **Große CSV in `get_skill` abgeschnitten** | Stattdessen `query_skill_resource` mit `target_values`, `tolerance` oder `filters` aufrufen. |
