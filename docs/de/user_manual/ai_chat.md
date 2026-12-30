## **KI-Chat** { #ai-chat }

SPECTROview enthält eine **optionale** KI-Schicht, mit der Sie **Spektren**, **Karten** und **Diagramme** in natürlicher Sprache statt durch wiederholtes Klicken oder eigene Skripte steuern können. Sie besteht aus drei Bausteinen:

1. **KI-Chat** (diese Seite) — ein eigenständiges Desktop-Fenster (`Ctrl + Shift + A`) mit lokalem (Ollama) oder Cloud-LLM.
2. **[MCP-Tools](mcp_tools.md)** — **74 native Tools**, **11 schreibgeschützte Ressourcen** und **3 Workflow-Prompts**, gemeinsam genutzt von KI-Chat und externen KI-Harnesses (`http://127.0.0.1:8765/mcp`).
3. **[KI-Fähigkeiten](ai_skills.md)** — wiederverwendbare integrierte und benutzerdefinierte Protokolle, Referenzdatenbanken und Workflows zur Steuerung der MCP-Tools.

```mermaid
flowchart LR
    USER["Sie (natürliche Sprache)"] --> CHAT["KI-Chat<br/>(Ctrl+Shift+A · Ollama / Cloud-LLMs)"]
    EXT["Externe KI-Harnesses<br/>(Claude · Cursor · VS Code)"] --> MCP
    CHAT --> SKILLS["KI-Fähigkeiten<br/>(Integriert + Benutzer)"]
    SKILLS --> MCP["Einheitliche MCP-Tools<br/>(74 Tools · 11 Ressourcen · 3 Prompts)"]
    MCP --> SPEC["Spektren<br/>(Laden, Vorverarbeitung, Fit)"]
    MCP --> MAPS["Karten<br/>(2D/Wafer/Line Profile, VBF-Batch-Fit)"]
    MCP --> GRAPHS["Diagramme<br/>(20 Plot-Stile, Presets, Export)"]
```

!!! note "Optionale Funktion"
    KI-Chat, lokaler MCP-Server und KI-Fähigkeiten sind vollständig optional. SPECTROview funktioniert ohne LLM-Anbieter oder aktiven MCP-Endpunkt uneingeschränkt.

<div align="center">
  <img src="../../assets/user_manual/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>Prüfen Sie Spektren, starten Sie Batch-Fits, durchsuchen Sie Referenzdatenbanken und erstellen Sie publikationsreife Diagramme in natürlicher Sprache.</em>
</div>

---

### **1. KI-Chat öffnen** { #1-opening-ai-chat }

- Klicken Sie auf die Schaltfläche **SPECTROview KI-Assistent** (AI Chat Agent) rechts in der oberen Menüleiste (direkt vor **Nach Updates suchen**).
- Oder drücken Sie **`Ctrl + Shift + A`**.

Der Chat öffnet sich als eigenständiges Fenster, das Sie frei skalieren oder auf einen zweiten Monitor verschieben können.

---

### **2. Was der KI-Chat kann** { #2-what-ai-chat-can-do }

Der KI-Chat ruft die nativen SPECTROview-Engines direkt über MCP-Tools auf — ohne doppelte Algorithmen oder manuelle CSV-/Excel-Exporte:

| Bereich | Funktionen |
|---|---|
| **Datensätze & Arbeitsbereiche** | Spektren, 2D-/Wafer-/`Line Profile`-Karten, DataFrames und Archive (`.spectra`, `.maps`, `.graphs`, `.wdf`, `.spc`, `.l6s`/`.l6m`, `.ngs`/`.ngc`, `.txt`, `.csv`, `.dat`, `.xlsx`) laden; Bereiche und Metadaten prüfen; Arbeitsbereiche wechseln; ROIs extrahieren; speichern und exportieren. |
| **Vorverarbeitung** | Bereiche zuschneiden, normieren, X-Achse am Si-Peak (`520,7 cm⁻¹`) kalibrieren, alle **7 Baseline-Modi** (`arpls`, `airpls`, `asls`, `modpoly`, `sonneveld_vesser`, automatisch verankertes `Linear`, `Polynomial`) anwenden und sauber zurücksetzen. |
| **Peak-Erkennung & VBF-Fitting** | Rauschadaptive Peak-Erkennung (inkl. `p95`-Karten-Scan); alle **8 VBF-Modelle** (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`); JSON-Vorlagen; Einzel-/Batch-Fits mit `fit_quality`-Warnungen; Übertragung **im Speicher** direkt an **Diagramme**. |
| **Analyse, MVA & Rechner** | DataFrames filtern und aggregieren; natives **PCA** und **NMF**; 8 spektrale Bandmetriken; pro Wafer isolierte Heatmaps mit `Zone`/`Quadrant`-Statistiken; Linienprofile; alle 4 Rechner (`spot_size`, `penetration_depth`, `absolute_units`, `raman_shift`). |
| **Native Diagramme & Export** | Diagramme in allen **20 nativen Plot-Stilen** (`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`) und **10 Stil-Presets**; automatische Wafer-Erkennung (`100`/`200`/`300` mm); Rückgängig/Wiederherstellen; Export als `PNG`/`TIFF`/`SVG`/`PDF`/`EPS` (72–1200 DPI) und Multi-Panel-Abbildungen. |
| **Personalisierte KI-Fähigkeiten** | Aktiviert automatisch passende integrierte und eigene Fähigkeiten (Fitting-Protokolle, Referenzdatenbanken, Workflows) und fragt große CSV-/JSON-Dateien gezielt ab. |

!!! tip "Kein Graphs-DataFrame zum Start erforderlich"
    Sie müssen Spektren **nicht** vorher manuell fitten oder exportieren. Sobald Daten in **Spektren** oder **Karten** geladen sind, inspiziert der KI-Chat sie, führt das VBF-Fitting aus und erstellt Diagramme direkt.

---

### **3. Unterstützte Anbieter & Modellkonfiguration** { #3-supported-providers-model-configuration }

| Anbieter | Beschreibung | Voraussetzung |
|---|---|---|
| **Ollama (local)** | Vollständig lokal, privat, offline | [Ollama](https://ollama.com) installiert und aktiv |
| **OpenAI** | GPT-4o, GPT-4o-mini und kompatible Modelle | OpenAI-API-Key |
| **DeepSeek** | Schnelles, kostengünstiges Reasoning und Tool-Calling | DeepSeek-API-Key |
| **Gemini** | Google Gemini-Modelle | Gemini-API-Key |
| **Mistral** | Mistral AI-Modelle | Mistral-API-Key |
| **Anthropic** | Claude-Modelle | Anthropic-API-Key |
| **Custom** | Jeder OpenAI-kompatible Endpunkt (Labor/intern) | Base URL + optionaler API-Key |

!!! note "Datenschutz & Schlüsselablage"
    Cloud-Anbieter wie DeepSeek, Gemini und Mistral nutzen das Paket `openai` ausschließlich als HTTP-Client — Daten gehen nur an den gewählten Anbieter. Für vertrauliche Daten konfigurieren Sie **Custom** mit einem selbst gehosteten OpenAI-kompatiblen Server (z. B. **vLLM** oder **llama.cpp**; **Base URL** ist Pflicht, API-Key optional) oder aktivieren den **Vertraulichkeitsmodus** (`SPECTROVIEW_CONFIDENTIAL_MODE=1`), der KI-Chat strikt auf **Ollama** und **Custom** beschränkt. Die integrierte **TinyASR**-Spracheingabe läuft zu 100 % lokal offline und bleibt auch im Vertraulichkeitsmodus verfügbar. API-Keys liegen im benutzerbezogenen OS-Speicher (niemals in Projektordnern oder `config.json`).

#### **Anbieter einrichten** { #configuring-a-provider }

1. Wählen Sie unten im **Chat-Composer** einen Anbieter aus.
2. Öffnen Sie für Cloud- oder Custom-Endpunkte **Einstellungen** (Settings, `Ctrl + Shift + S` → **KI-Einstellungen**, siehe [Einstellungen](settings.md#4-ai-settings-ai-settings-tab)):

   - Geben Sie **Custom API Key**, **Base URL** (z. B. `https://host/v1`), **Model Name(s)** und **Display Label** für interne Server ein.
   - Klappen Sie **▸ Other cloud providers** für OpenAI, Anthropic, Gemini, DeepSeek oder Mistral auf.
   - Klicken Sie auf **Verbindung testen** (Test Connection), um Erreichbarkeit und Zugangsdaten zu prüfen.

3. Wählen Sie ein **Modell** im Composer und aktualisieren Sie bei Bedarf über **⟳**.

---

### **4. Oberfläche, Ausführungsmodi & Verlauf** { #4-interface-interaction-modes-history }

- **Kopfbereich**: Bearbeitbarer **Unterhaltungstitel**, **Chat-Verlauf** (Chat History), **Neuer Chat** (New Chat) und **Chat leeren** (Clear Chat).
- **Farbcodierter Verlauf**: Blau (Ihre Nachrichten), Grün (KI-Antworten mit Markdown, Tabellen und Gleichungen), Rot (Fehler ohne Verlust des bisherigen Fortschritts). Klickbare Diagramm-Verweise (z. B. `Graph #2`) springen direkt in **Diagramme**.
- **Einklappbare Tool-Aktivität**: Live-Status (`Running…`, ✓ Laufzeit, Fehler oder `Stopped`), ausklappbare JSON-Ein-/Ausgaben und Token-Telemetrie.
- **Composer**: Mehrzeiliges Eingabefeld (`Enter` senden, `Shift + Enter` Zeilenumbruch), Anbieter-/Modellauswahl, lokales **TinyASR**-Sprachdiktat (Auswahl **EN / FR** + **🎤**-Schaltfläche; Modelle unter **Einstellungen → STT**) und **Senden ▶ / Stopp ■**.

#### **Lokales Sprachdiktat (TinyASR)** { #local-voice-dictation-tinyasr }

1. Öffnen Sie **Einstellungen → STT** und laden Sie das TinyASR-INT4-Modell für **Englisch** (`en-ru-uk`, ~46,1 MB) und/oder **Französisch** (`fr-de`, ~45,1 MB) herunter.
2. Wählen Sie im KI-Chat **EN** oder **FR** und klicken Sie auf **🎤**, um das Live-Diktat zu starten. Eine kompakte **Live-Audiowellenform** zeigt aktive Sprache und Stille direkt im Eingabebereich an.
3. Der erkannte Text **erscheint bereits während des Sprechens** als fortlaufende Live-Vorschau; nach einer kurzen Pause (Standard **0,8 s**, einstellbar unter **Einstellungen → STT**) finalisiert TinyASR das Segment im Hintergrund, ohne die Oberfläche zu blockieren oder manuelle Eingaben zu überschreiben.
4. Klicken Sie jederzeit auf **■** (oder **🎤**), um die Aufnahme zu beenden. Verbleibendes Audio wird der Reihe nach fertiggestellt, ohne die Nachricht automatisch zu senden.
5. Fehlt das gewählte Modell, erscheint eine Hinweiskarte mit **STT-Einstellungen öffnen**. Prüfen Sie bei Fehlern die Mikrofonberechtigungen Ihres Systems und aktualisieren Sie den Modellstatus in **Einstellungen → STT** mit **Neu laden** (Reload).
- **Gesprächsverlauf**: Durchsuchbar, mit **PINNED** und chronologischen Gruppen, gespeichert in `<Arbeitsordner>/ai_chat_history/`.

#### **Ausführungsmodi & wichtige Einstellungen** { #execution-modes-key-settings }

- **Vollmodus (Standard für Cloud & große lokale Modelle)**: Cache-freundlicher Prompt, progressives Laden der **KI-Fähigkeiten** (bis zu 2 vorgeladene Guides plus 1-Zeilen-Index eigener Fähigkeiten) und arbeitsbereichsabhängige Tool-Auswahl.
- **Automatischer Small-Model-Modus**: Für lokale Ollama-Modelle unter ca. 10B Parametern (z. B. `qwen2.5-coder:7b`, `gemma3:4b`) wird ein kompakter Prompt mit angepasstem `num_ctx` verwendet und auf automatisches Einbetten von Fähigkeiten verzichtet.
- **Max. Agent-Schritte**: Standardmäßig **200** sequenzielle Tool-Aufrufe pro Anfrage (einstellbar von **50** bis **1000** unter **Einstellungen → KI-Einstellungen → Verhalten des KI-Agenten**).

---

### **5. Praktische Prompt-Beispiele** { #5-practical-prompt-examples }

#### **Multi-Wafer-Fitting & Visualisierung** { #multi-wafer-fitting-visualization }

> Analysiere alle geladenen MoS₂-Raman-Datensätze über die Wafer hinweg. Identifiziere die E¹₂g- und A₁g-Moden, konfiguriere die Fit-Modelle, führe das Batch-Fitting aus, vergleiche die Parameter statistisch und erstelle Wafer-Karten, Box-Plots nach Zone, Korrelations-Scatter und R²-Histogramm.

#### **Einzelspektrum-Diagnose** { #single-spectrum-diagnostics }

> Erkenne die wichtigsten Raman-Peaks zwischen 330 und 490 cm⁻¹ im aktiven Spektrum, setze eine Linear-Baseline und Lorentzian-Peaks, führe den Fit aus und nenne Zentren, FWHM, Flächen, R² und Warnungen.

#### **Personalisierte KI-Fähigkeit nutzen** { #using-a-personalized-ai-skill }

> Fitte das MoS₂-Raman-Spektrum mit meinem optimierten Fitting-Protokoll und vergleiche die gemessenen Peaks mit meiner Raman-Referenzdatenbank im Hinblick auf Dehnung oder Dotierung.

#### **Inspektion unbekannter Materialien** { #unknown-material-inspection }

> Prüfe alle geladenen Spektren, liste die stärksten Peaks und X-Bereiche auf, trenne Beobachtungen von Hypothesen und bitte mich vor dem Batch-Fit um Bestätigung des Materials.

#### **Multivariate Analyse & Linienprofile** { #multivariate-analysis-spatial-profiles }

> Führe eine PCA mit 3 Komponenten auf der aktiven Wafer-Karte aus, sende die Scores an Diagramme und extrahiere ein horizontales Linienprofil bei Y = 0 für die Hauptpeak-Position.

#### **Mehrstufige Folgefragen** { #multi-turn-follow-up }

> **Sie:** Zeige Zeilen mit fwhm_Si > 5 und R2 > 0.95.
>
> **KI:** 42 passende Zeilen gefunden…
>
> **Sie:** Erstelle dafür ein Scatter-Plot Slot vs. center_Si und ein Histogramm von fwhm_Si.

---

### **6. Tastenkürzel & Fehlerbehebung** { #6-shortcuts-troubleshooting }

| Tastenkürzel | Aktion |
|---|---|
| `Ctrl + Shift + A` | KI-Chat öffnen oder fokussieren |
| `Ctrl + Shift + S` | Einstellungen öffnen (**KI-Einstellungen** & **KI-Fähigkeiten**) |
| `Enter` / `Shift + Enter` | Senden / Zeilenumbruch |

| Symptom | Ursache & Lösung |
|---|---|
| **„Connection error.“** | Prüfen Sie, ob **Base URL** auf die API-Wurzel endet (z. B. `https://host/v1`), prüfen Sie VPN/Netzwerk und setzen Sie ggf. `SSL_CERT_FILE` auf Ihre `.pem`-Zertifikatsdatei. |
| **Leere/abgeschnittene Tool-Ausgabe bei Ollama** | Erhöhen Sie `num_ctx` in Ollama oder nutzen Sie ein Tool-Calling-fähiges Modell. |
| **Agent stoppt vorzeitig** | Erhöhen Sie **Max agent turns** unter **Einstellungen → KI-Einstellungen**. |
| **Steuerung über externe Clients?** | Siehe [MCP-Tools](mcp_tools.md) zum Aktivieren des lokalen MCP-Servers. |
