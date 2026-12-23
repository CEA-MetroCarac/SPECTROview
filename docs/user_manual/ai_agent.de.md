## **KI-Agent & MCP-Integration** { #ai-agent-mcp-integration }

SPECTROview bietet eine vollständige, **optionale** KI-Schicht, mit der Sie jeden Arbeitsbereich — **Spektren** (Spectra), **Karten** (Maps) und **Diagramme** (Graphs) — in natürlicher Sprache steuern können, ohne manuelles Klicken oder eigene Skripte.

Zwei einheitliche Schnittstellen bieten exakt dieselben **73 Desktop-MCP-Tools**, **11 schreibgeschützten Ressourcen** und **3 Workflow-Prompts**:

1. **Integrierter KI-Chat** — ein eigenständiges Fenster aus SPECTROview (`Ctrl + Shift + A`) mit freier Wahl zwischen lokalem (Ollama) und Cloud-LLM.
2. **Externe KI-Harnesses (lokaler MCP-Server)** — ein lokaler [Model-Context-Protocol-(MCP)](https://modelcontextprotocol.io)-Endpunkt (`http://127.0.0.1:8765/mcp`), über den externe KI-Clients und Coding-Agenten eine laufende SPECTROview-Sitzung steuern.

!!! note "Optionale Funktion"
    Sowohl der integrierte KI-Chat als auch der lokale MCP-Server sind vollständig optional. SPECTROview funktioniert ohne LLM-Konfiguration und ohne aktivierten MCP-Server uneingeschränkt.

```mermaid
flowchart LR
    CHAT["Integrierter KI-Chat<br/>(Ctrl+Shift+A · Ollama / Cloud-LLMs)"] --> MCP["Einheitlicher Desktop-MCP-Katalog<br/>(73 Tools · 11 Ressourcen · 3 Prompts)"]
    EXT["Externe KI-Harnesses<br/>(Claude · Cursor · VS Code · Antigravity)"] --> MCP
    MCP --> SPEC["Arbeitsbereich Spektren<br/>(Laden, Vorverarbeitung, Fit)"]
    MCP --> MAPS["Arbeitsbereich Karten<br/>(2D-/Wafer-Karten, VBF-Batch-Fit, Heatmaps)"]
    MCP --> GRAPHS["Arbeitsbereich Diagramme<br/>(20 Plot-Stile, Styling, Export)"]
```

| Merkmal | Integrierter KI-Chat | Externe KI-Harnesses (MCP) |
|---|---|---|
| **Ausführungsort** | Eigenständiges SPECTROview-Fenster (auf mehreren Monitoren verschiebbar) | Jeder externe MCP-kompatible Client oder jede IDE |
| **Einrichtung** | Anbieter/Modell wählen (und API-Key für Cloud) | **Lokalen MCP-Endpunkt aktivieren** in den Einstellungen |
| **LLM-Auswahl** | Ollama, OpenAI, DeepSeek, Gemini, Mistral, Anthropic, Custom | Durch Ihr externes KI-Harness verwaltet |
| **Arbeitsbereichszugriff** | Spektren, Karten & Diagramme (73 Tools + `get_context`) | Spektren, Karten & Diagramme (73 Tools, 11 Ressourcen, 3 Prompts) |
| **Ideal für** | Interaktive Alltagsanalyse direkt in SPECTROview | Automatisierte Multi-Datei-Workflows, Coding-Agenten, externe Tool-Ketten |

<div align="center">
  <img src="../user_manual_images/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>Nutzen Sie natürliche Sprache in SPECTROview, um Spektren zu prüfen, Batch-Fits auszuführen, Ergebnisse auszuwerten und publikationsreife Diagramme zu erstellen oder anzupassen.</em>
</div>

---

### **1. Funktionen über alle Arbeitsbereiche** { #1-capabilities-across-all-workspaces }

Da sowohl der integrierte KI-Chat als auch externe MCP-Clients direkt die nativen SPECTROview-Engines aufrufen (ohne doppelte Algorithmen oder manuelle CSV/Excel-Zwischenschritte), können KI-Agenten vollständige wissenschaftliche Workflows durchgängig ausführen:

| Bereich | Was der KI-Agent tun kann |
|---|---|
| **Anwendung, Datensätze & Arbeitsbereiche** | Spektren, 2D-/Wafer-Karten, DataFrames und native Archive laden (`TXT`, `CSV`, `WDF`, `SPC`, `L6S`/`L6M`, `NGS`/`NGC`, `.spectra`/`.maps`/`.graphs`, `.xlsx`/`.xls`); Dimensionen, X-Bereiche, Metadaten und Auswahlen prüfen; Arbeitsbereiche wechseln; Spektren aktivieren/ausschließen; räumliche ROIs von Maps nach Spectra übernehmen; Arbeitsbereiche speichern; Spektren und Ergebnistabellen exportieren. |
| **Spektrale Vorverarbeitung** | Spektralbereiche zuschneiden; Spektren normieren; X-Achse am Si-Referenzpeak (`520,7 cm⁻¹`) kalibrieren; alle **7 Baseline-Modi** (`arpls`, `airpls`, `asls`, `modpoly`, `sonneveld_vesser`, `Linear` mit automatischer Endpunkt-Verankerung und `Polynomial`) konfigurieren und abziehen; Vorverarbeitung sauber zurücksetzen. |
| **Peak-Erkennung & VBF-Fitting** | Rauschadaptive Peak-Erkennung über den gesamten Bereich oder per Fenster (`xmin`/`xmax`) samt Baseline, Rauschen, SNR, empirischer FWHM, Asymmetrie und Si-`calibration_hint` (inkl. `p95`-Karten-Scan für lokalisierte Peaks); alle **8 VBF-Peak-/Abklingmodelle** (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`) konfigurieren; JSON-Fit-Vorlagen laden/speichern; Einzel- oder Batch-Fits starten (`run_batch_fit_workflow` zieht Baselines standardmäßig ab und liefert kompakte Zusammenfassungen samt `fit_quality`-Warnungen zu fehlenden Restpeaks und erreichten Grenzen); abgeleitete Spalten berechnen; Ergebnisse **im Speicher** direkt an **Diagramme** übergeben. |
| **Datenanalyse, MVA & räumliche Werkzeuge** | DataFrames abfragen und filtern; deskriptive Statistiken, Quantile, Gruppenvergleiche und Pearson-/Spearman-Korrelationen berechnen; natives **PCA** und **NMF** ausführen; 8 spektrale Bandmetriken und Intensitätsverhältnisse berechnen; **pro Wafer isolierte** 2D-Heatmaps mit `Zone`/`Quadrant`-Statistiken erzeugen; Linienprofile extrahieren; alle 4 Spektroskopie-Rechner aufrufen (`spot_size`, `penetration_depth`, `absolute_units`, `raman_shift`). |
| **Nativer Graphs-Arbeitsbereich & Export** | Diagramme in allen **20 nativen Plot-Stilen** (`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`) erstellen und bearbeiten; rechteckige **2D-Karten** (`2Dmap`) automatisch von kreisförmigen **Wafer-Karten** (`wafer`, Durchmesser `100`, `200` oder `300` mm automatisch erkannt oder per `wafer_size` vorgegeben) unterscheiden und bei Mehrdeutigkeit nachfragen; alle veränderlichen `MGraph`-Eigenschaften (`other_properties`), Skalen/Grenzen, Annotationen, Insets, Achsenbrüche und Farbpaletten anpassen; Stilvorlagen und Plot-Rezepte anwenden; rückgängig/wiederherstellen; publikationsreif exportieren (`PNG`, `TIFF`, `SVG`, `PDF`, `EPS`, 72–1200 DPI, Transparenz, Theme-Override, Journal-Presets); Multi-Panel-Abbildungen mit gemeinsamen Achsen und Panel-Labels zusammensetzen. |

!!! tip "Kein Graphs-DataFrame zum Start erforderlich"
    Sie müssen Spektren **nicht** manuell fitten oder als CSV/Excel exportieren, bevor die KI sie analysieren kann. Sobald Spektren oder Wafer-Karten in **Spektren** oder **Karten** geladen sind, inspiziert der Agent sie direkt, führt den VBF-Fit aus, sammelt die Ergebnisse im Speicher in **Diagramme**, wertet sie aus und erzeugt automatisch native Plots.

---

### **2. Integrierter KI-Chat** { #2-integrated-ai-chat }

Der **integrierte KI-Chat** öffnet sich als eigenständiges Top-Level-Fenster neben den Arbeitsbereichen **Spektren**, **Karten** und **Diagramme**, sodass Sie ihn frei skalieren oder auf einen zweiten Monitor verschieben können.

#### **Fenster öffnen** { #opening-the-window }

- Klicken Sie auf die Schaltfläche **SPECTROview KI-Assistent** (AI Chat Agent) rechts in der oberen Menüleiste (direkt vor **Nach Updates suchen**).
- Oder drücken Sie **`Ctrl + Shift + A`**.

Ist das Fenster bereits geöffnet oder minimiert, wird es durch Schaltfläche oder Tastenkürzel wiederhergestellt und in den Vordergrund geholt. Verwenden Sie die nativen Fenstersteuerungen zum Minimieren, Maximieren oder Schließen.

#### **Unterstützte LLM-Anbieter** { #supported-llm-providers }

| Anbieter | Beschreibung | Voraussetzung |
|---|---|---|
| **Ollama (lokal)** | Vollständig lokal, privat, offline, ohne API-Schlüssel | Installiertes und laufendes [Ollama](https://ollama.com) |
| **OpenAI** | GPT-4o, GPT-4o-mini und kompatible Modelle | OpenAI-API-Schlüssel |
| **DeepSeek** | Schnelles, kosteneffizientes Reasoning und Tool-Calling | DeepSeek-API-Schlüssel |
| **Gemini** | Google-Gemini-Modelle | Gemini-API-Schlüssel |
| **Mistral** | Mistral-AI-Modelle | Mistral-API-Schlüssel |
| **Anthropic** | Claude-Modelle | Anthropic-API-Schlüssel |
| **Benutzerdefiniert** (Custom) | Beliebiger OpenAI-kompatibler Endpunkt (intern/Labor) | Basis-URL + API-Schlüssel |

!!! note "Datenschutz & Speicherung von Zugangsdaten"
    Cloud-Anbieter wie DeepSeek, Gemini und Mistral nutzen das Python-Paket `openai` lediglich als generischen HTTP-Client — Ihre Daten gehen ausschließlich an den gewählten Anbieter. API-Schlüssel liegen im benutzerspezifischen Einstellungsspeicher Ihres Betriebssystems (niemals in Projektordnern oder in `config.json`).

#### **Anbieter und Modell konfigurieren** { #configuring-a-provider-and-model }

1. Wählen Sie unten in der **Chat-Eingabeleiste** einen Anbieter aus (`Ollama (local)`, `OpenAI`, `Anthropic`, `Mistral`, `Gemini`, `DeepSeek` oder `Custom`).
2. Öffnen Sie für Cloud- oder benutzerdefinierte Endpunkte die **Einstellungen** (Settings, `Ctrl + Shift + S` → Tab **KI-Einstellungen**, siehe [Einstellungen](settings.md#4-ai-settings-ai-settings-tab)):

   - Die **Custom**-Felder (**Benutzerdefinierter API-Schlüssel**, **Basis-URL**, **Modellname(n)** und **Anzeigename**) sind direkt sichtbar.
   - Integrierte Cloud-Anbieter befinden sich unter **▸ Weitere Cloud-Anbieter**.
   - Klicken Sie auf **Verbindung testen** (Test Connection), um Erreichbarkeit, Zugangsdaten und Modellzugriff vor dem Speichern zu prüfen.

3. Wählen Sie ein **Modell** aus dem editierbaren Dropdown (oder tippen Sie die Modell-ID direkt ein).
4. Klicken Sie auf **⟳ Aktualisieren**, um die verfügbaren Modelle neu zu laden.

> **Tipp für eigene Endpunkte:** Falls ein interner Server keine Modellauflistungs-API bereitstellt, tragen Sie eine kommagetrennte Liste unter **Einstellungen → KI-Einstellungen → Modellname(n)** ein (z. B. `model-a, model-b`) und vergeben Sie einen **Anzeigenamen**. Ausgabetoken-Limits (`max_tokens`) werden je Anbieter/Modell automatisch begrenzt, um HTTP-400-Fehler zu vermeiden.

#### **Oberfläche, Verlauf & Spracheingabe** { #interface-history-voice-dictation }

- **Obere Kopfzeile**: Kompakte 36-px-Leiste mit editierbarem **Gesprächstitel** sowie **Chat-Verlauf**, **Neuer Chat** und **Chat leeren**. Minimieren, Maximieren und Schließen erfolgen über die nativen Fenstersteuerungen.
- **Farbcodierter Nachrichtenverlauf über die volle Breite**: Sowohl Benutzer- als auch KI-Nachrichtenkarten erstrecken sich über die gesamte Fensterbreite für optimale Lesbarkeit und breite Tabellen: 🔵 **Blau** (Ihre Nachrichten), 🟢 **Grün** (KI-Antworten mit Markdown, Tabellen und Gleichungen), 🔴 **Rot** (Fehlermeldungen, die im Verlauf gespeichert werden, ohne bisherigen Fortschritt zu löschen). Jede Karte zeigt Zeitstempel (`YY-MM-DD HH:MM`), **📋 Kopieren** und **↩ Antworten** (bei KI-Nachrichten).
- **Klickbare Diagramm-Verweise**: Wenn die KI Diagramme erstellt, aktualisiert oder zitiert (z. B. `[Graph #1](spectroview://graph/1)` oder `Graph #2`), wechselt ein Klick auf den Link direkt in den Arbeitsbereich **Diagramme**, stellt das Unterfenster bei Bedarf wieder her und holt es nach vorne. Die Links bleiben auch beim erneuten Öffnen gespeicherter Gespräche aktiv; wurde ein Diagramm inzwischen geschlossen, erscheint ein kurzer Hinweis.
- **Einklappbare Tool-Aktivität & Schritt-Zeitleiste**: Mehrstufige Antworten trennen Zwischentexte und Tool-Aufrufe jedes Durchgangs in einem einklappbaren Aktivitätsbereich über der finalen Antwort. Jeder Tool-Aufruf zeigt den Live-Status (`Läuft…` mit Laufzeit, ✓ Erfolg mit Dauer, Fehler-Badge oder `Gestoppt`), eine kompakte einzeilige Argument-Zusammenfassung sowie aufklappbare Detailansichten (formatierte JSON-Argumente, Ergebnisse, vollständige Ausgabe bei Kürzung und Kopier-Schaltflächen) — vollständig im Verlauf gespeichert (beim Neuladen standardmäßig eingeklappt).
- **Kompakte Eingabekarte**: Reduzierte Abstände und automatisch wachsendes mehrzeiliges Textfeld (`Enter` zum Senden, `Shift + Enter` für Zeilenumbruch), Anbieter-/Modellauswahl, Aktualisieren, optionales Mikrofon (**🎤**) und **Senden ▶ / Stopp ■**.
- **Verlaufsdialog**: Echtzeit-Titelsuche, Bereich **ANGEHEFTET** sowie chronologische Gruppen (**HEUTE**, **GESTERN**, **DIESE WOCHE**, **ÄLTER**), exakte Zeitstempel, Nachrichtenanzahl, Anheften/Umbenennen/Duplizieren/Löschen und sicheres **Alle löschen** unter Beibehaltung angehefteter Unterhaltungen.

Die Spracheingabe ist optional und benötigt:

```bash
pip install SpeechRecognition pyaudio
```

#### **Autonome Ausführung & Optimierung für kleine Modelle** { #autonomous-execution-small-model-optimization }

- **Mehrstufige wissenschaftliche Agentenschleife**: Bis zu **20 verkettete Tool-Züge** pro Anfrage in der Live-Anwendung; Datensätze, Fits und Diagramme aus früheren Schritten sind sofort verfügbar.
- **Intelligentes Kontextmanagement**: Live-Kontext wird am Ende eines cache-freundlichen statischen Prompts angehängt. Kompakte MCP-Tool-Schemas, arbeitsbereichsbewusste Tool-Auswahl, ein Lese-Cache pro Zug und die automatische Komprimierung älterer Tool-Ausgaben senken den Token-Verbrauch deutlich, während die JSON-Verlaufsdatei auf dem Datenträger verlustfrei bleibt.
- **Token-Verbrauchsanzeige**: Meldet der Anbieter Nutzungsmetriken (OpenAI, DeepSeek, Gemini, Mistral, Anthropic, Ollama und kompatible Endpunkte), zeigt die Kopfzeile der Agentenschritte ein kompaktes Token-Badge (Eingabe, Ausgabe, Cache).
- **Batch-Kalibrierung & Mehrfachspalten**: Multi-Wafer-X-Kalibrierung (`apply_x_correction` mit `apply_all=True`) und Mehrfachspalten-Berechnungen (`transform_dataframe` mit `new_columns`) benötigen weniger Schritte, und die Diagrammerstellung reagiert schneller.
- **Wissenschaftliche Sorgfalt**: Ist das Material nicht angegeben, prüft der Agent zuerst Spektrum und Kandidaten-Peaks, trennt beobachtete Fakten von Hypothesen und stellt eine gezielte Rückfrage statt blind ein Modell anzupassen.
- **Automatische Optimierung kleiner Modelle**: Für lokale Ollama-Modelle unter ca. 10 Mrd. Parametern (z. B. `qwen2.5-coder:7b`, `gemma3:4b`) aktiviert SPECTROview automatisch eine kompakte Prompt-Stufe und ein angepasstes Kontextbudget.

---

### **3. Externe KI-Harnesses verbinden (MCP)** { #3-connecting-external-ai-harnesses-mcp }

Aktivieren Sie den **Lokalen MCP-Server**, um beliebige externe MCP-fähige KI-Agenten, IDEs oder Automatisierungsskripte per **Streamable HTTP** mit Ihrer laufenden SPECTROview-Sitzung zu verbinden.

#### **Schritt 1: Lokalen MCP-Server aktivieren** { #step-1-enable-the-local-mcp-server }

1. Öffnen Sie **Einstellungen** (`Ctrl + Shift + S`) und wählen Sie den Tab **KI-Einstellungen**.
2. Aktivieren Sie unter **Lokaler MCP-Server** die Option **Lokalen Model-Context-Protocol-(MCP)-Endpunkt aktivieren**.
3. Behalten Sie den Standardport **`8765`** bei (oder wählen Sie einen freien Port in `1024–65535`).
4. Klicken Sie auf **Speichern** — der Endpunkt startet sofort unter:

```text
http://127.0.0.1:8765/mcp
```

Lassen Sie SPECTROview geöffnet, solange Ihr externes KI-Harness verbunden ist.

#### **Schritt 2: Externen KI-Client konfigurieren** { #step-2-configure-your-external-ai-client }

Fügen Sie den Streamable-HTTP-Endpunkt von SPECTROview in Ihre Client-Konfiguration ein (passen Sie den Port bei Bedarf an):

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

=== "Generisches Streamable HTTP"

    ```text
    Transport: Streamable HTTP
    URL:       http://127.0.0.1:8765/mcp
    Host:      127.0.0.1 or localhost only
    ```

#### **Was externe KI-Harnesses erhalten** { #what-external-ai-harnesses-receive }

- **73 typisierte Tools** mit einheitlichen JSON-Umschlägen (`{"ok": true, "result": ...}` oder `{"ok": false, "error": {"code": "...", "message": "..."}}`).
- **11 schreibgeschützte Ressourcen** (`spectroview://application/state`, `workspace/current`, `datasets`, `dataframes/detail`, `graphs/detail`, `graphs/current`, `fit/current`, `fit/results`, `capabilities`, `styles_and_recipes`, `skills`).
- **3 wiederverwendbare Workflow-Prompts**: `spectrum_fitting_workflow`, `hyperspectral_map_workflow` und `publication_plotting_workflow`.

Vollständige Tool-Schemata, Thread-Sicherheit und Erweiterungshinweise finden Sie im [Entwicklerhandbuch — Lokaler MCP-Server](../developer/mcp_server.md).

!!! warning "Lokale Sicherheit & Schutzmechanismen"
    - Der MCP-Server bindet strikt an **`127.0.0.1`** — er ist niemals im LAN oder Internet erreichbar.
    - Jedes Tool trägt explizite `ToolAnnotations` zur Unterscheidung von Lese-, Schreib-, destruktiven und Dateisystem-Operationen.
    - Dateischreibende Tools (`export_results`, `export_spectral_data`, `export_graph`, `compose_multipanel_figure`, `save_workspace`, `save_fit_model_template`, `convert_renishaw_map`) legen niemals implizit Elternordner an und überschreiben vorhandene Dateien nur bei `overwrite=true`.

---

### **4. Beispiele für wissenschaftliche End-to-End-Workflows** { #4-end-to-end-scientific-workflow-examples }

Diese natürlichsprachigen Anweisungen funktionieren gleichermaßen im **integrierten KI-Chat** wie in verbundenen **externen KI-Harnesses**.

#### **Multi-Wafer-Hyperspektral-Fitting, Analyse & Diagramme** { #multi-wafer-hyperspectral-fitting-analysis-graphing }

> Analysiere alle aktuell geladenen MoS₂-Raman-Hyperspektraldatensätze über die verschiedenen Wafer hinweg. Identifiziere die E¹₂g- und A₁g-Moden, konfiguriere passende Fit-Modelle, führe ein Batch-Fitting über alle Spektren durch, sammle und vergleiche die Fit-Parameter, analysiere statistische sowie räumliche Verteilungen und erstelle Vergleichsdiagramme (Wafer-Karten, Box-Plots, Point-Plots gruppiert nach Zone, Korrelations-Scatter und R²-Histogramm) im nativen Graphs-Arbeitsbereich.

#### **Einzelspektrum-Fitting & Diagnose** { #single-spectrum-fitting-diagnostics }

> Erkenne die wichtigsten Raman-Peaks zwischen 330 und 490 cm⁻¹ im aktiven Spektrum, konfiguriere eine Linear-Baseline und Lorentzian-Peaks, führe den Fit aus und berichte Peak-Zentren, FWHM, Flächen, R² sowie etwaige Warnungen.

#### **Geführte Inspektion bei unbekanntem Material** { #unknown-material-guided-inspection }

> Prüfe alle geladenen Spektren, liste die stärksten erkannten Peaks und Spektralbereiche auf, trenne Beobachtungen von möglichen Materialhypothesen und frage mich vor einem Batch-Fit nach Bestätigung von Material und Fit-Fenster.

#### **Multivariate Analyse (PCA / NMF) & räumliche Profile** { #multivariate-analysis-pca-nmf-spatial-profiles }

> Führe eine PCA mit 3 Komponenten auf der aktiven Wafer-Karte aus, sende die Scores an Graphs, extrahiere anschließend ein horizontales Linienprofil bei Y = 0 für die Haupt-Peakposition und plotte es.

#### **Diagramme: Multi-Plot, Styling & Publikationsexport** { #graphs-workspace-multi-plot-styling-publication-export }

> Filtere die Fit-Ergebnisse auf R2 > 0.95 und erstelle dann einen Scatter-Plot sowie einen Box-Plot von center_Si vs. Zone, eingefärbt nach Wafer, beide mit aktiviertem Gitter.

> Aktualisiere Diagramm 2 auf die Palette viridis, setze den Y-Bereich auf [520, 522], beschrifte die Y-Achse mit „Raman shift (cm⁻¹)“ und exportiere Diagramm 1 und 2 gemeinsam als Multi-Panel-PDF.

#### **Mehrstufiges Gesprächsgedächtnis** { #multi-turn-follow-up-memory }

Sowohl der integrierte KI-Chat als auch MCP-Sitzungen behalten den aktiven Zustand über mehrere Runden bei:

> **Sie:** Zeige Zeilen mit fwhm_Si > 5 und R2 > 0.95.
>
> **KI:** 42 passende Zeilen gefunden...
>
> **Sie:** Erstelle nun einen Scatter-Plot von Slot vs. center_Si für diese Zeilen und ergänze ein Histogramm von fwhm_Si.

Der Chat-Verlauf bleibt beim Laden neuer Dateien oder Wechseln von Datensätzen erhalten und wird erst durch **Neuer Chat** zurückgesetzt.

---

### **5. Tipps, Best Practices & Fehlerbehebung** { #5-tips-best-practices-troubleshooting }

#### **Best Practices** { #best-practices }

- **Material oder Spektralfenster angeben, wenn bekannt** — so zielt der Agent sofort auf das richtige `detect_peaks(xmin=..., xmax=...)`-Fenster, ohne dass starke Substrat-Peaks stören.
- **Exakte Spaltennamen und Diagramm-IDs nutzen** — der Agent kennt Ihr Live-Schema; exakte Namen verhindern Verwechslungen.
- **Kleines lokales Ollama-Modell?** — beschränken Sie Anfragen auf ein bis zwei Aktionen, wählen Sie ein Tool-Calling-fähiges Modell und achten Sie auf ein ausreichend großes `num_ctx`.
- **Schleifenlimit für große Workflows anpassen** — der integrierte KI-Chat erlaubt standardmäßig **200** Tool-Aufruf-Schritte pro Anfrage und lässt sich unter **Einstellungen → KI-Einstellungen → Verhalten des KI-Agenten** zwischen **50** und **1000** einstellen.
- **SPECTROview für externe MCP-Clients geöffnet lassen** — externe Harnesses verbinden sich mit der laufenden Desktop-Sitzung.

#### **Fehlerbehebung: Integrierter KI-Chat („Connection error.“)** { #troubleshooting-integrated-ai-chat-connection-error }

Meldet ein Cloud- oder Custom-Anbieter **„Connection error.“**, konnte gar keine Netzwerkverbindung aufgebaut werden (falsche Schlüssel oder Modellnamen erzeugen andere Fehlermeldungen). Prüfen Sie:

- **Basis-URL**: Für einen **Custom**-Endpunkt muss die OpenAI-kompatible Stamm-URL angegeben werden (z. B. `https://host/v1` oder `https://host/openai/`), **nicht** der vollständige Pfad `.../chat/completions`.
- **Firmen-Zertifikate / private CA**: SPECTROview vertraut automatisch dem OS-Zertifikatsspeicher über `truststore`. Tritt dennoch `CERTIFICATE_VERIFY_FAILED` auf, setzen Sie vor dem Start **`SSL_CERT_FILE`** auf Ihr `.pem`-CA-Bündel.
- **Netzwerk / VPN**: Interne Endpunkte sind nur im Firmennetz oder über VPN erreichbar.

#### **Fehlerbehebung: Externer MCP-Server** { #troubleshooting-external-mcp-server }

| Symptom | Ursache & Lösung |
|---|---|
| **Verbindung abgelehnt** | Aktivieren Sie **Lokaler MCP-Server → Lokalen MCP-Endpunkt aktivieren** in **Einstellungen → KI-Einstellungen**, klicken Sie auf **Speichern** und lassen Sie SPECTROview geöffnet. |
| **HTTP 421 Misdirected Request** | Verbinden Sie sich über `http://127.0.0.1:<port>/mcp` oder `http://localhost:<port>/mcp` (keine LAN-IP oder fremder Hostname). |
| **`APPLICATION_NOT_READY`** | SPECTROview startet oder beendet sich gerade; erneut versuchen, sobald das Hauptfenster bereit ist. |
| **`MAIN_THREAD_TIMEOUT`** | Ein modaler Dialog blockiert die Qt-Ereignisschleife; Dialog schließen und erneut versuchen. |
| **`OVERWRITE_REQUIRED`** | Die Zieldatei existiert bereits; `overwrite=true` explizit übergeben oder einen anderen Pfad wählen. |

---

### **6. Tastenkürzel** { #6-keyboard-shortcuts }

| Tastenkürzel | Aktion |
|---|---|
| `Ctrl + Shift + A` | Integriertes KI-Chat-Fenster öffnen oder fokussieren |
| `Ctrl + Shift + S` | **Einstellungen** öffnen (**KI-Einstellungen** & **Lokaler MCP-Server**) |
| `Enter` | Nachricht senden |
| `Shift + Enter` | Zeilenumbruch einfügen |
