# Lokaler MCP-Server { #local-mcp-server }

SPECTROview kann den Zustand und die wissenschaftlichen Arbeitsabläufe der
laufenden Desktop-Anwendung für vertrauenswürdige MCP-Clients auf demselben
Rechner bereitstellen. Der Server ist **standardmäßig deaktiviert**, bindet
ausschließlich an `127.0.0.1` und verwendet MCP Streamable HTTP unter
`http://127.0.0.1:8765/mcp`, sofern kein anderer Port gewählt wurde.

## Architektur { #architecture }

```mermaid
flowchart TD
    GUI["PySide6-GUI"] --> VM["ViewModels der Arbeitsbereiche"]
    CHAT["Integrierter KI-Chat (VMChat + MCPHub)"] --> DESK["create_desktop_mcp_server (74 Tools, 11 Ressourcen, 3 Prompts)"]
    CHAT --> CTX["VMChatContext -> SpectroviewApplicationAPI"]
    CTX --> API["SpectroviewApplicationAPI"]
    HTTP["Lokales MCP Streamable HTTP"] --> TOOLS["Gemeinsame FastMCP-Tools (server.py)"]
    HTTP --> DESK
    TOOLS --> API
    DESK --> API
    API --> MIXINS["Mixins: datasets / fitting / analysis / graphs"]
    MIXINS --> DISPATCH["Dispatcher für den Qt-Hauptthread"]
    DISPATCH --> VM
    VM --> STORE["SpectraStore / MGraph / VBF-Engine / MMVA"]
    MIXINS --> COMPOSE["VGraph & compose_multipanel_figure_from_widgets"]
```

Es gibt zwei verwandte APIs:

- `spectroview.api` erstellt eigenständige headless Arbeitsbereiche für Python-Skripte.
- `spectroview.application.SpectroviewApplicationAPI` steuert die laufende
  Desktop-Sitzung. Sie setzt sich aus vier Fach-Mixins zusammen
  (`service_datasets.py`, `service_fitting.py`, `service_analysis.py`,
  `service_graphs.py`) und bildet die zentrale Live-Schnittstelle für MCP.

Die MCP-Schicht enthält keine Algorithmen für Fitting, Vorverarbeitung oder
Rendering. Sie nutzt die bestehenden ViewModels, `SpectraStore`,
`graph_control`, `MPlotRecipeStore`, `MStyleTemplateStore`, `MMVA`,
`spectral_parameters`, `m_quick_calculators` sowie die Vectorized Batch Fit
Engine. Rendering und Multi-Panel-Komposition nutzen `VGraph`,
`export_with_theme_override` und `compose_multipanel_figure_from_widgets`.

### Warum eingebettetes Streamable HTTP { #why-embedded-streamable-http }

Es wurden drei Laufzeit-Entwürfe bewertet:

| Entwurf | Ergebnis |
|---|---|
| Eingebetteter Server im Desktop-Prozess | Ausgewählt. Direkter Zugriff auf den aktuellen Zustand mit nur einer Qt-Dispatch-Grenze. |
| Separater Localhost-Dienst mit eigener IPC | Verworfen. Fügt ein weiteres Protokoll und Zustandsabgleich hinzu. |
| Separater stdio-MCP-Prozess mit IPC-Brücke | Für Live-Zustand verworfen, da die GUI bereits Eigentümer des Zustands ist. |

Streamable HTTP ersetzt das abgelöste SSE-Transportprotokoll. Uvicorn läuft in
einem Daemon-Thread; `LocalMCPRuntime.stop()` sorgt für ein deterministisches
Beenden. Die ASGI-Anwendung behält die localhost-Host/Origin-Prüfungen bei.

## Aktivieren und verbinden { #enable-and-connect }

1. Öffnen Sie **Settings → AI Settings → Local MCP Server**.
2. Aktivieren Sie **Enable local MCP endpoint**.
3. Behalten Sie den Standardport bei oder wählen Sie einen freien Port (1024–65535).
4. Klicken Sie auf **Save**. Der Endpunkt startet sofort ohne Neustart.
5. Verbinden Sie Ihren MCP-Client mit der angezeigten Streamable-HTTP-URL:

   ```text
   http://127.0.0.1:8765/mcp
   ```

SPECTROview muss geöffnet bleiben. Deaktivieren der Einstellung oder Beenden
der Anwendung stoppt den Endpunkt.

## Sicherheit und Berechtigungen { #security-and-permissions }

- Die Bind-Adresse ist fest auf IPv4-Loopback eingestellt.
- Es gibt keine Authentifizierung auf diesem rein lokalen Endpunkt. Leiten Sie
  den Port nicht weiter.
- Lese- und Schreibtools sind getrennt und über `read_only_hint`,
  `destructive_hint`, `idempotent_hint` und `open_world_hint` annotiert.
- Dateisystem-Schreibtools (`export_results`, `export_spectral_data`,
  `export_graph`, `compose_multipanel_figure`, `save_workspace`,
  `save_fit_model_template`, `convert_renishaw_map`) verlangen explizite Pfade,
  erstellen keine Elternordner implizit und überschreiben bestehende Dateien
  nur mit `overwrite=true`.
- Das Löschen von Datensätzen oder Diagrammen erfolgt niemals implizit.
- Alle KI-/MCP-Dateizugriffe validieren Pfade und Erweiterungen über `spectroview/ai_features/utils/security.py` (blockiert UNC-/Gerätepfade, Null-Bytes, sensible System-/Zugangsdatenpfade sowie Schreibzugriffe in das `spectroview/`-Paket). `WorkspaceIO.load_workspace` erzwingt Archiv-Schutzgrenzen (max. 5.000 Einträge, 2 GB entpackt, Pfad-Traversal-Schutz, Kompressionsverhältnis >200× ab 10 MB), und `LocalMCPRuntime` begrenzt Uvicorn (`timeout_keep_alive=15`, `limit_concurrency=32`).

## Tools { #tools }

Das externe Desktop-Profil stellt **74 Tools** in fünf Bereichen bereit. Jedes
Anwendungstool liefert einen stabilen JSON-Umschlag:

```json
{"ok": true, "result": {}}
```

oder einen stabilen Fehlercode:

```json
{"ok": false, "error": {"code": "NO_ACTIVE_GRAPH", "message": "No graph is active."}}
```

### Anwendung, Arbeitsbereich und Auswahl { #application-workspace-and-selection }

| Tool | Zweck | Zugriff |
|---|---|---|
| `get_application_state` | Aktiver Arbeitsbereich, Auswahl, Arbeitsordner, Anzahlen, Fit-Fortschritt, MCP-Status | Lesen |
| `get_active_workspace` | Sichtbarer Arbeitsbereich | Lesen |
| `set_active_workspace` | Registerkarte wechseln (`spectra`, `maps`, `graphs`) | Schreiben |
| `get_current_selection` | Aktuelle Auswahl im Arbeitsbereich | Lesen |
| `show_graph` | Fenster in den Vordergrund holen und Diagramm fokussieren | Lesen |

### Datensätze, Spektren, Karten und Persistenz { #datasets-spectra-maps-and-persistence }

| Tool | Zweck | Zugriff |
|---|---|---|
| `list_datasets` | Katalog aller Spektren, Karten und DataFrames mit stabilen IDs | Lesen |
| `get_dataset_info` | Form, X-Bereich, Vorverarbeitungs-/Fit-Status, Raumkoordinaten und -geometrie (`2d_grid`/`wafer`/`line_scan`/`ambiguous`), Wafer-Durchmesser (nur Wafer), Metadaten | Lesen |
| `list_spectra` | Paginierte Spektrenliste mit Aktivstatus, Koordinaten und Konvergenz | Lesen |
| `get_spectrum` | Roh- oder verarbeitete X/Y-Werte sowie Baseline, Fit, Peaks, Residuen und Parameter | Lesen |
| `get_current_spectrum` | Ausgewähltes Spektrum in Spectra/Maps | Lesen |
| `get_active_map` | Konfiguration und Auswahl-Metadaten der aktiven Karte | Lesen |
| `load_files` | Spektren, Karten, DataFrames oder `.spectra`/`.maps`/`.graphs`-Archive laden | Schreiben |
| `load_dataframe` | CSV/TSV/Excel direkt in Graphs laden | Schreiben |
| `select_spectra` | Auswahl per Name, Index, alle oder räumlicher ROI (`region`) | Schreiben |
| `select_map` | Aktive Karte, optional `map_type` (`'2Dmap'`, `'Line Profile'`, `'Wafer_100mm'`, `'Wafer_200mm'`, `'Wafer_300mm'`, `'wafer'` oder `'auto'`) und Vergleichskarten wählen | Schreiben |
| `select_dataframe` | Aktiven DataFrame in Graphs wählen | Schreiben |
| `set_spectra_active` | Spektren für Batch-Verarbeitung und Fitting ein-/ausschließen | Schreiben |
| `extract_map_spectra` | Ausgewählte/ROI-Kartenspektren nach Spectra kopieren | Schreiben |
| `remove_dataset` | Datensatz per `dataset_id` entfernen | Destruktives Schreiben |
| `clear_workspace` | Alle Datensätze (und Diagramme) eines Arbeitsbereichs leeren | Destruktives Schreiben |
| `save_workspace` | Natives `.spectra`-, `.maps`- oder `.graphs`-Archiv speichern | Dateisystem-Schreiben |
| `export_spectral_data` | X/Y-Matrix nach CSV, TXT oder TSV exportieren | Dateisystem-Schreiben |
| `export_results` | Fit-Ergebnisse (oder Graphs-DataFrame) nach CSV/Excel exportieren | Dateisystem-Schreiben |
| `convert_renishaw_map` | Renishaw-InVia-Langformat-TXT in Matrix-TXT konvertieren | Dateisystem-Schreiben |

### Vorverarbeitung, Fit-Modelle und VBF-Fitting { #preprocessing-fit-models-and-vbf-fitting }

| Tool | Zweck | Zugriff |
|---|---|---|
| `crop_spectrum` | Spektralbereich zuschneiden | Destruktives Schreiben |
| `normalize_spectrum` | Durch expliziten `factor` oder `mode="max"` teilen | Schreiben |
| `configure_baseline` | Einen der 7 Baseline-Modi konfigurieren (`Linear` verankert sich an Endpunkten ohne `points`) | Destruktives Schreiben |
| `subtract_baseline` | Konfigurierte Baseline abziehen | Destruktives Schreiben |
| `apply_x_correction` | Gemessenen Si-Peak auf 520,7 cm⁻¹ ausrichten (`apply_all=True` oder rückgängig) | Schreiben |
| `reset_preprocessing` | `all`, `baseline`, `intensity_correction` (Alias: `normalization`) oder `x_correction` zurücksetzen | Destruktives Schreiben |
| `detect_peaks` | Rauschadaptive Peak-Erkennung (SNR, empirische FWHM, Asymmetrie, Baseline, `calibration_hint`; `p95`-Scan bei weggelassenem `spectrum`; verzögertes `scipy.signal`/`scipy.ndimage`) | Lesen |
| `list_fitting_models` | Alle 8 VBF-Modelle, Parameter, 7 Baseline-Modi und Standardwerte | Lesen |
| `get_fit_configuration` | Aktuelles Fit-Modell lesen | Lesen |
| `set_fit_configuration` | Validiertes VBF-Modell erstellen (Peaks, Grenzen, Constraints, Bereich, Baseline, Optimierer) | Destruktives Schreiben |
| `run_batch_fit_workflow` | Reset, Konfiguration, Batch-VBF-Fit, Sammlung, abgeleitete Spalten und Graphs-Transfer orchestrieren | Destruktives Schreiben |
| `delete_peaks` | Konfigurierte Peaks löschen | Destruktives Schreiben |
| `list_fit_model_templates` | Gespeicherte JSON-Fit-Vorlagen auflisten | Lesen |
| `load_fit_model_template` | JSON-Fit-Vorlage laden (und optional Fitting starten) | Destruktives Schreiben |
| `save_fit_model_template` | Aktives Fit-Modell als JSON-Vorlage speichern | Dateisystem-Schreiben |
| `fit_spectrum` | VBF-Fit starten (`scope`: `auto`, `selected`, `active_map`, `all`; optional `wait=true`) | Destruktives Schreiben |
| `get_fit_status` | Fit-Fortschritt, %, Meldung, Laufzeiten und Konvergenzanzahl | Lesen |
| `cancel_fit` | Laufenden Fit über `stop_fit()` beenden | Destruktives Schreiben |
| `get_fit_results` | Ergebnisse sammeln/paginieren, Konvergenz filtern, `r2_summary`, `fit_quality` (Restpeak- & Grenzwarnungen), an Graphs senden | Schreiben |
| `enrich_fit_results` | Abgeleitete Spalte per Ausdruck oder Dateinamen-Split ergänzen | Schreiben |
| `send_results_to_graphs` | Fit-Ergebnisse an Graphs senden | Schreiben |

Unterstützte VBF-Modelle: `Lorentzian`, `Gaussian`, `PseudoVoigt`,
`GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`.

Unterstützte Baseline-Modi: `arpls`, `airpls`, `asls`, `modpoly`,
`sonneveld_vesser`, `Linear`, `Polynomial`.

### Datenanalyse, MVA und Rechner { #data-analysis-mva-and-calculators }

| Tool | Zweck | Zugriff |
|---|---|---|
| `query_dataframe` | Validierte Pandas-Abfrage / Aggregation | Lesen |
| `get_statistics` | Deskriptive Statistik für Spalten | Lesen |
| `analyze_dataframe` | Statistik, Quantile, `group_by`, Pearson-/Spearman-Korrelationen | Lesen |
| `transform_dataframe` | Zeilen filtern und/oder eine bzw. mehrere Ausdrucksspalten (`new_columns`-Dict oder Einzelausdruck) berechnen | Schreiben |
| `run_pca` | PCA über natives `MMVA`, optional an Graphs senden | Schreiben |
| `run_nmf` | NMF über natives `MMVA`, optional an Graphs senden | Schreiben |
| `compute_spectral_parameters` | 8 native Bandparameter und Intensitätsverhältnis | Schreiben |
| `get_map_heatmap` | Räumliche Extrema samt Wafer-Zonen-/Quadrantenstatistik (leer bei `2Dmap`; `include_grid=True` für das 2D-Rohraster, gefiltert nach `dataset_id`) | Lesen |
| `extract_map_profile` | Linienprofil über das Kartenraster (optional `dataset_id`; `RegularGridInterpolator` verzögert) | Schreiben |
| `spectroscopy_calculator` | `spot_size`, `penetration_depth`, `absolute_units`, `raman_shift` | Lesen |

### Nativer Graphs-Arbeitsbereich und Export { #native-graph-workspace-and-export }

Alle **20 nativen Diagrammstile** werden unterstützt und über `plot_registry.py`
gegen `MGraph` validiert: `point`, `scatter`, `box`, `bar`, `line`, `trendline`,
`histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`,
`kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`. Alle
veränderlichen `MGraph`-Eigenschaften sind über `GraphPatch` (`other_properties`)
zugänglich, und **10 integrierte Stilvoreinstellungen** können über
`style_preset` gewählt oder per `apply_graph_style(graph_id="all", ...)` auf
alle offenen Diagramme angewendet werden.

| Tool | Zweck | Zugriff |
|---|---|---|
| `describe_graph_capabilities` | Alle 20 Plot-Typen, Achsenanforderungen, 10 Stilvoreinstellungen, Paletten und Anpassungsschema abrufen | Lesen |
| `list_graphs` | Vollständige typisierte `MGraph`-Konfigurationen | Lesen |
| `get_active_graph` | Konfiguration des aktiven Diagramms | Lesen |
| `plot_graph` | Natives Diagramm erstellen (`x`/`y` optional für unäre/Matrix-Stile; optional `style_preset`; `wafer_size` automatisch erkannt, wenn weggelassen) | Schreiben |
| `plot_graphs` | Mehrere Diagramme als Batch erstellen (automatische `wafer_size`-Erkennung je Plot); optional `recipe_name` speichern | Schreiben |
| `update_graph` | Typisiertes Teil-Update aller veränderlichen `MGraph`-Felder plus optional `style_preset` und `wafer_size` | Schreiben |
| `duplicate_graph` | Offenes Diagramm duplizieren | Schreiben |
| `delete_graph` | Bestimmte oder alle Diagramme schließen | Destruktives Schreiben |
| `undo_graph_action` | Letzte Aktion in Graphs rückgängig machen | Schreiben |
| `redo_graph_action` | Rückgängig gemachte Aktion wiederherstellen | Schreiben |
| `list_graph_styles_and_recipes` | Integrierte Voreinstellungen, Stilvorlagen, Paletten, Rezepte, Journal-Presets, Exportformate | Lesen |
| `apply_graph_style` | Voreinstellung, Vorlage, Quelldiagramm-Stil oder Standard-Reset auf ein Diagramm, `'active'` oder `'all'` anwenden | Schreiben |
| `save_graph_style_template` | Stil eines offenen Diagramms als Vorlage speichern | Schreiben |
| `save_plot_recipe` | Offene Diagramme als Plot-Rezept speichern | Schreiben |
| `apply_plot_recipe` | Gespeichertes Plot-Rezept auf einen DataFrame anwenden | Schreiben |
| `export_graph` | Export nach PNG/TIFF/SVG/PDF/EPS (DPI 72–1200, Transparenz, Theme, Größe, Journal-Preset) | Dateisystem-Schreiben |
| `compose_multipanel_figure` | Mehrere Diagramme in ein Raster mit gemeinsamen/Panel-Labels kombinieren und exportieren | Dateisystem-Schreiben |
| `get_skill` | Modularen SPECTROview-Fach-Skill (`mode="mcp"|"full"`) oder Leitfaden aus `references/*.md` laden | Lesen |
| `query_skill_resource` | CSV-/TSV-/JSON-/YAML-/MD-/TXT-Referenzressource eines Skills abfragen, filtern oder nach Peaks abgleichen | Lesen |

## Ressourcen und Prompts { #resources-and-prompts }

### Ressourcen { #resources }

| URI | Inhalt |
|---|---|
| `spectroview://application/state` | Zusammenfassung und Fit-Fortschritt |
| `spectroview://workspace/current` | Aktueller Arbeitsbereich und Auswahl |
| `spectroview://datasets` | Kompakter Katalog geladener Datensätze |
| `spectroview://dataframes/detail` | DataFrame-Spalten, Beispiele, Vorschau |
| `spectroview://graphs/detail` | Alle Diagrammkonfigurationen |
| `spectroview://graphs/current` | Aktive Diagrammkonfiguration oder Fehler |
| `spectroview://fit/current` | Aktive Fit-Konfiguration oder Fehler |
| `spectroview://fit/results` | Vorschau gesammelter Fit-Ergebnisse |
| `spectroview://capabilities` | Stile, Bandparameter, Modelle, Baselines, Presets |
| `spectroview://styles_and_recipes` | Stilvorlagen, Rezepte, Journal-Presets, Exportformate |
| `spectroview://skills` | Katalog der modularen SPECTROview-Fach-Skills und abrufbaren Referenzleitfäden |

### Prompts { #prompts }

| Prompt | Arbeitsablauf |
|---|---|
| `spectrum_fitting_workflow` | Einzelspektrum: laden → erkennen → Baseline → fit → Residuen |
| `hyperspectral_map_workflow` | Karte: laden → Baseline → Batch-Fit → Analyse → PCA → Karten → Export |
| `publication_plotting_workflow` | DataFrame prüfen → Multi-Panel → Stil → Journal-Export |

## Beispiel-Workflow { #example-workflow }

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

## Thread-Sicherheit { #thread-safety }

Der HTTP/ASGI-Thread liest oder verändert Qt-Zustand niemals direkt.
`QtMainThreadDispatcher` führt Aufrufe im `QApplication`-Hauptthread aus und
meldet Hänger über `MAIN_THREAD_TIMEOUT`.

Das Fitting nutzt weiterhin `VBFthread`. Clients können
`fit_spectrum(..., wait=true)` verwenden oder `get_fit_status` abfragen (sowie
mit `cancel_fit` abbrechen). In Maps passt `scope="auto"` alle aktiven Pixel
der aktiven Karte an.

## Kompatibilität mit dem bestehenden KI-Chat { #existing-ai-chat-compatibility }

Sowohl externe MCP-Clients (`LocalMCPRuntime`) als auch der integrierte KI-Chat
(`VMChat` + `VChatPanel`) nutzen exakt dieselbe Factory
`create_desktop_mcp_server` (`spectroview/ai_features/config/servers.yaml`).
`Main` übergibt `self.application_api` an `VChatPanel`, sodass `VMChatContext`
alle 74 Tools, 11 Ressourcen (über `get_context`) und 3 Workflow-Prompts direkt
an `SpectroviewApplicationAPI` delegiert. `MCPHub._submit()` pumpt
`QCoreApplication.processEvents()` auf dem Qt-Hauptthread, damit In-Process-Aufrufe
`QtMainThreadDispatcher` nicht blockieren, und `MAX_APP_AGENT_TURNS = 200`
(konfigurierbar von `50` bis `1000` über `MSettings.get_ai_max_agent_turns()`)
ermöglicht mehrstufige Workflows. Die kompakte Factory
`create_mcp_server(..., include_application_tools=False)` bleibt für isolierte
DataFrame-Unit-Tests erhalten.

## Eine Fähigkeit hinzufügen { #adding-a-capability }

1. Domänenlogik in Model/ViewModel oder `spectroview.api` wiederverwenden oder ergänzen.
2. Methode im passenden Mixin unter `spectroview/application/service_*.py` ergänzen (schwere Imports verzögert).
3. Typisiertes Tool/Ressource/Prompt in `spectroview/ai_features/mcp/desktop_tools.py` mit `ToolAnnotations` registrieren.
4. Unit- und End-to-End-MCP-Tests ergänzen.
5. Neue Module in `main.spec` (`hidden_imports`) und alle fünf Sprachversionen dieser Seite aktualisieren.

## Fehlerbehebung { #troubleshooting }

- **Verbindung abgelehnt:** Server in Settings aktivieren und SPECTROview geöffnet lassen.
- **HTTP 421:** `127.0.0.1` oder `localhost` verwenden.
- **`APPLICATION_NOT_READY`:** Anwendung startet/stoppt oder internes Profil aktiv.
- **`MAIN_THREAD_TIMEOUT`:** Ein modaler Dialog blockiert die Qt-Ereignisschleife.
- **`OVERWRITE_REQUIRED`:** Explizit `overwrite=true` übergeben.

## Verbleibende Einschränkungen { #remaining-limitations }

- Kein allgemeines Glättungstool mangels einheitlichen Arbeitsbereichsvertrags.
- Interaktives Entfernen kosmischer Strahlung und manuelles Ziehen von Baseline-Punkten bleiben GUI-only (Ankerpunkte können für `Linear`/`Polynomial` übergeben werden).
- Keine Authentifizierung, keine Remote-Bindung, kein TLS, kein Sampling, keine Elicitation.
- Keine laufenden MCP-Fortschrittsbenachrichtigungen während VBF; stattdessen `fit_spectrum(wait=true)` oder `get_fit_status`.
- Viewer-Einstellungen und direkter Canvas-Export des Maps Viewers sind nicht exponiert; räumliche Exporte erfolgen über Graphs (`wafer`/`2Dmap`).
