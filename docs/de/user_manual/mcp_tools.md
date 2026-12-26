## **MCP-Tools** { #mcp-tools }

Das **Model Context Protocol (MCP)** ist ein offener Standard, über den KI-Modelle strukturierte Anwendungsfunktionen sicher und nachvollziehbar aufrufen können. In SPECTROview versorgt ein einziger MCP-Server sowohl:

1. Den **integrierten [KI-Chat](ai_chat.md)** (automatisch intern verbunden — keine Einrichtung nötig).
2. **Externe KI-Harnesses** (Claude Code, Claude Desktop, Cursor, VS Code, Antigravity oder eigene Skripte) über `http://127.0.0.1:8765/mcp`.

Der Katalog umfasst **74 typisierte Tools**, **11 schreibgeschützte Ressourcen** und **3 Workflow-Prompts**.

---

### **1. Wie KI MCP-Tools in SPECTROview nutzt** { #1-how-ai-uses-mcp-tools-in-spectroview }

Statt Wegwerf-Skripte zu erzeugen oder manuelle CSV-Exporte zu verlangen, ruft der KI-Agent direkt typisierte MCP-Tools auf:

1. **Inspizieren** — liest Live-Daten über `get_context` (`spectroview://...`) oder Lese-Tools (`list_datasets`, `get_dataset_info`, `detect_peaks`).
2. **Anleiten** — lädt Fachwissen oder fragt CSV-/JSON-Datenbanken per `get_skill` und `query_skill_resource` ab (siehe [KI-Fähigkeiten](ai_skills.md)).
3. **Ausführen** — startet Vorverarbeitung, VBF-Fitting, MVA, räumliche Statistiken und Diagramme direkt in SPECTROview.
4. **Prüfen & Exportieren** — wertet `fit_quality`-Warnungen aus, verfeinert das Layout oder exportiert nur auf ausdrücklichen Wunsch.

Jedes Tool liefert eine einheitliche JSON-Antwort:

```json
{"ok": true, "result": { ... }}
```

bzw. im Fehlerfall:

```json
{"ok": false, "error": {"code": "ERROR_CODE", "message": "Actionable details"}}
```

---

### **2. Tool-Kategorien (74 Tools)** { #2-tool-categories-74-tools }

| Kategorie | Wichtige Tools | Zweck |
|---|---|---|
| **Arbeitsbereiche, Datensätze & Persistenz** | `get_application_state`, `get_active_workspace`, `set_active_workspace`, `load_files`, `list_datasets`, `get_dataset_info`, `get_active_map`, `list_spectra`, `select_spectra`, `select_map`, `select_dataframe`, `set_spectra_active`, `extract_map_spectra`, `save_workspace`, `export_spectral_data`, `convert_renishaw_map`, `remove_dataset`, `clear_workspace` | Dateien/Archive laden, Metadaten und Geometrie (`2Dmap`, `wafer`, `Line Profile`) prüfen, ROIs filtern, Auswahlen verwalten, speichern und exportieren. |
| **Spektrale Vorverarbeitung** | `configure_baseline`, `apply_x_correction`, `reset_preprocessing`, `crop_spectrum`, `normalize_spectrum` | Zuschneiden, normieren, X-Achse an Si `520,7 cm⁻¹` kalibrieren (`apply_all=True`), alle 7 Baseline-Modi (`Linear` auto-verankert ohne Punkte). |
| **Peak-Erkennung & VBF-Fitting** | `detect_peaks`, `list_fitting_models`, `set_fit_configuration`, `run_batch_fit_workflow`, `fit_spectrum`, `delete_peaks`, `get_fit_configuration`, `get_fit_status`, `cancel_fit`, `get_fit_results`, `enrich_fit_results`, `send_results_to_graphs`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template` | Rauschadaptive Erkennung (`p95`-Scan, `calibration_hint`), 8 Modelle, JSON-Vorlagen, vektorisiertes Batch-Fitting mit `fit_quality` und Transfer in den Speicher nach **Diagramme**. |
| **Analyse, MVA & Raumdaten** | `query_dataframe`, `transform_dataframe`, `analyze_dataframe`, `get_statistics`, `run_pca`, `run_nmf`, `compute_spectral_parameters`, `get_map_heatmap`, `extract_map_profile`, `spectroscopy_calculator` | Tabellen filtern, abgeleitete Spalten berechnen, PCA/NMF ausführen, Spektralkennzahlen berechnen, Heatmaps mit `Zone`/`Quadrant`-Statistiken, Linienprofile extrahieren, 4 Spektroskopie-Rechner. |
| **Native Diagramme & Export** | `describe_graph_capabilities`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `duplicate_graph`, `delete_graph`, `show_graph`, `undo_graph_action`, `redo_graph_action`, `apply_graph_style`, `list_graph_styles_and_recipes`, `save_graph_style_template`, `save_plot_recipe`, `apply_plot_recipe`, `export_graph`, `compose_multipanel_figure` | Alle 20 Plot-Stile und 10 Presets, Vorlagen/Rezepte, Rückgängig/Wiederherstellen, Export (`PNG`/`TIFF`/`SVG`/`PDF`/`EPS`, 72–1200 DPI, Journal-Presets). |
| **KI-Fähigkeiten & Ressourcenabfrage** | `get_skill`, `query_skill_resource` | Integrierte/eigene Fähigkeiten bei Bedarf laden und CSV-/TSV-/JSON-/YAML-Datenbanken gezielt filtern oder Peak-Treffer abfragen (`target_values`, `tolerance`). |

Vollständige Schemas und Erweiterungshinweise finden Sie im [Entwicklerhandbuch — Lokaler MCP-Server](../developer/mcp_server.md).

#### **11 schreibgeschützte Ressourcen (`spectroview://`)** { #11-read-only-resources-spectroview }

- `application/state`, `workspace/current`, `datasets`, `dataframes/detail`
- `graphs/current`, `graphs/detail`, `styles_and_recipes`, `capabilities`
- `fit/current`, `fit/results`, `skills`

*(Der integrierte KI-Chat greift darauf über `get_context(uri=...)` zu.)*

#### **3 Workflow-Prompts** { #3-workflow-prompts }

- `spectrum_fitting_workflow` — inspizieren → vorverarbeiten → fitten → berichten.
- `hyperspectral_map_workflow` — Karte laden → Batch-Fit → Diagramme → Export.
- `publication_plotting_workflow` — Multi-Panel-Komposition und Journal-Export.

---

### **3. Externe KI-Harnesses verbinden** { #3-connecting-external-ai-harnesses }

#### **Schritt 1: Lokalen MCP-Server aktivieren** { #step-1-enable-the-local-mcp-server }

1. Öffnen Sie **Einstellungen** (Settings, `Ctrl + Shift + S`) → **KI-Einstellungen**.
2. Aktivieren Sie unter **Lokaler MCP-Server** die Option **Enable local Model Context Protocol (MCP) endpoint**.
3. Belassen Sie Port **`8765`** (oder wählen Sie einen freien Port in `1024–65535`).
4. Klicken Sie auf **Speichern** (Save) — der Endpunkt startet sofort unter `http://127.0.0.1:8765/mcp`.

Lassen Sie SPECTROview während der Verbindung geöffnet.

#### **Schritt 2: Client konfigurieren** { #step-2-configure-your-client }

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

### **4. Praktische MCP-Workflow-Beispiele** { #4-practical-mcp-workflow-examples }

#### **Beispiel A — Automatischer Einzelspektrum-Fit** { #example-a-automated-single-spectrum-fit }

1. `load_files(workspace="spectra", file_paths=["/path/to/MoS2_Raman.spc"])`
2. `detect_peaks(dataset_id="spectra:MoS2_Raman", xmin=330, xmax=490)`
3. `set_fit_configuration(workspace="spectra", baseline={"mode": "Linear", "is_subtracted": True}, peaks=[{"model": "Lorentzian", "x0": 384.5}, {"model": "Lorentzian", "x0": 404.0}])`
4. `fit_spectrum(workspace="spectra", wait=True)`
5. `get_fit_results(workspace="spectra", collect=True)`

#### **Beispiel B — Peak-Abgleich mit einer Benutzer-Datenbank** { #example-b-peak-matching-against-a-user-skill-database }

1. `detect_peaks(dataset_id="spectra:unknown_sample")` → liefert `[384.8, 403.5, 520.9]`.
2. `query_skill_resource(skill_name="my-raman-database", resource="data/reference_peaks.csv", target_values=[384.8, 403.5, 520.9], tolerance=3.0)` → liefert nur die Treffer sortiert nach kleinstem `|_delta|`.

#### **Beispiel C — Batch-Fit, Analyse & Multi-Panel-Export** { #example-c-batch-fit-analyze-multi-panel-export }

1. `run_batch_fit_workflow(workspace="maps", peaks=[...], baseline={"mode": "arpls", "is_subtracted": True}, send_to_graphs_as="batch_fit")`
2. `analyze_dataframe(df_name="batch_fit")`
3. `plot_graphs(plots=[...])`
4. `compose_multipanel_figure(graph_ids=[1, 2], output_path="/path/to/fig.pdf", shared_labels=True, show_panel_labels=True, overwrite=False)`

---

### **5. Sicherheit & Fehlerbehebung** { #5-security-troubleshooting }

!!! warning "Lokale Sicherheitsregeln"
    - Bindet ausschließlich an **`127.0.0.1`** — niemals im LAN oder Internet sichtbar.
    - Jedes Tool trägt explizite `ToolAnnotations` (Lesezugriff, Änderung, destruktiv, Dateisystem-Schreibzugriff).
    - Schreib-Tools legen keine Elternordner ungefragt an und überschreiben bestehende Dateien nur mit explizitem `overwrite=true`.

| Symptom | Ursache & Lösung |
|---|---|
| **Verbindung abgelehnt** | **Lokaler MCP-Server** in **Einstellungen → KI-Einstellungen** aktivieren, speichern und SPECTROview geöffnet lassen. |
| **HTTP 421 Misdirected Request** | `http://127.0.0.1:<port>/mcp` oder `http://localhost:<port>/mcp` verwenden (keine LAN-IP). |
| **`APPLICATION_NOT_READY`** | Warten, bis SPECTROview fertig gestartet ist, dann erneut versuchen. |
| **`MAIN_THREAD_TIMEOUT`** | Offene modale Dialoge schließen und erneut versuchen. |
| **`OVERWRITE_REQUIRED`** | Zieldatei existiert bereits; `overwrite=true` explizit setzen oder neuen Pfad wählen. |
| **`SKILL_DISABLED`** | Die gewünschte Fähigkeit unter **Einstellungen → KI-Fähigkeiten** wieder aktivieren. |
