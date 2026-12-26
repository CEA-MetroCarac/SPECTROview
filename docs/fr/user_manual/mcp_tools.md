## **Outils MCP**

Le **Model Context Protocol (MCP)** est un standard ouvert permettant aux modèles d'IA d'appeler des fonctions applicatives structurées de manière sûre et prévisible. Dans SPECTROview, un seul serveur MCP unifié alimente à la fois :

1. Le **[Chat IA](ai_chat.md) intégré** (connecté en interne automatiquement, sans configuration).
2. Les **harnais IA externes** (Claude Code, Claude Desktop, Cursor, VS Code, Antigravity ou scripts personnalisés) via un point d'accès Streamable HTTP local (`http://127.0.0.1:8765/mcp`).

Le catalogue expose **74 outils typés**, **11 ressources en lecture seule** et **3 invites de flux de travail**.

---

### **1. Comment l'IA utilise les outils MCP dans SPECTROview**

Plutôt que d'écrire des scripts Python jetables ou de demander des exports CSV manuels, l'agent IA sélectionne directement les outils MCP typés :

1. **Inspecter** — lit l'état courant via `get_context` (`spectroview://...`) ou des outils en lecture seule (`list_datasets`, `get_dataset_info`, `detect_peaks`).
2. **Guider** — charge les consignes métier ou interroge les bases de référence CSV/JSON utilisateur via `get_skill` et `query_skill_resource` (voir [Compétences IA](ai_skills.md)).
3. **Exécuter** — lance prétraitement, ajustement VBF, MVA, statistiques spatiales et création de graphiques directement dans SPECTROview.
4. **Vérifier et exporter** — contrôle les avertissements `fit_quality`, ajuste la mise en forme ou exporte uniquement sur demande explicite.

Chaque outil renvoie une enveloppe JSON prévisible :

```json
{"ok": true, "result": { ... }}
```

ou en cas d'erreur de validation ou d'exécution :

```json
{"ok": false, "error": {"code": "ERROR_CODE", "message": "Actionable details"}}
```

---

### **2. Catégories d'outils (74 outils)**

| Catégorie | Outils principaux | Rôle |
|---|---|---|
| **Espaces, jeux de données et persistance** | `get_application_state`, `get_active_workspace`, `set_active_workspace`, `load_files`, `list_datasets`, `get_dataset_info`, `get_active_map`, `list_spectra`, `select_spectra`, `select_map`, `select_dataframe`, `set_spectra_active`, `extract_map_spectra`, `save_workspace`, `export_spectral_data`, `convert_renishaw_map`, `remove_dataset`, `clear_workspace` | Charger fichiers/archives, inspecter métadonnées et géométrie spatiale (`2Dmap`, `wafer`, `Line Profile`), filtrer les ROI, gérer les sélections, sauvegarder et exporter. |
| **Prétraitement spectral** | `configure_baseline`, `apply_x_correction`, `reset_preprocessing`, `crop_spectrum`, `normalize_spectrum` | Recadrer, normaliser, calibrer l'axe X sur Si `520,7 cm⁻¹` (`apply_all=True` pour plusieurs wafers), appliquer les 7 modes de ligne de base (`Linear` auto-ancré sans points). |
| **Détection de pics et ajustement VBF** | `detect_peaks`, `list_fitting_models`, `set_fit_configuration`, `run_batch_fit_workflow`, `fit_spectrum`, `delete_peaks`, `get_fit_configuration`, `get_fit_status`, `cancel_fit`, `get_fit_results`, `enrich_fit_results`, `send_results_to_graphs`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template` | Détection adaptative au bruit (avec scan `p95` et `calibration_hint`), 8 modèles de pics/décroissances, modèles JSON, fit vectorisé par lots avec diagnostics `fit_quality` et transfert en mémoire vers **Graphs**. |
| **Analyse, MVA et outils spatiaux** | `query_dataframe`, `transform_dataframe`, `analyze_dataframe`, `get_statistics`, `run_pca`, `run_nmf`, `compute_spectral_parameters`, `get_map_heatmap`, `extract_map_profile`, `spectroscopy_calculator` | Filtrer les tables, créer des colonnes dérivées, exécuter PCA/NMF, calculer des paramètres spectraux, générer des cartes thermiques avec stats `Zone`/`Quadrant`, extraire des profils et appeler les 4 calculateurs. |
| **Espace Graphs natif et export** | `describe_graph_capabilities`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `duplicate_graph`, `delete_graph`, `show_graph`, `undo_graph_action`, `redo_graph_action`, `apply_graph_style`, `list_graph_styles_and_recipes`, `save_graph_style_template`, `save_plot_recipe`, `apply_plot_recipe`, `export_graph`, `compose_multipanel_figure` | Créer et modifier des graphiques dans les 20 styles et 10 préréglages, appliquer modèles/recettes, annuler/rétablir, exporter (`PNG`/`TIFF`/`SVG`/`PDF`/`EPS`, 72–1200 DPI, préréglages de revues). |
| **Compétences IA et requêtes de ressources** | `get_skill`, `query_skill_resource` | Charger à la demande les guides de compétences intégrées/utilisateur et filtrer ou apparier les pics (`target_values`, `tolerance`) dans des bases CSV/TSV/JSON/YAML sans saturer le contexte. |

Pour le détail complet des schémas et l'extension développeur, voir [Guide développeur — Serveur MCP local](../developer/mcp_server.md).

#### **11 ressources en lecture seule (`spectroview://`)**

- `application/state`, `workspace/current`, `datasets`, `dataframes/detail`
- `graphs/current`, `graphs/detail`, `styles_and_recipes`, `capabilities`
- `fit/current`, `fit/results`, `skills`

*(Le Chat IA intégré y accède via l'outil synthétique `get_context(uri=...)`.)*

#### **3 invites de flux de travail**

- `spectrum_fitting_workflow` — inspecter → prétraiter → ajuster → rapporter un spectre.
- `hyperspectral_map_workflow` — charger une carte → fit par lots → transfert Graphs → carte et export.
- `publication_plotting_workflow` — composition multi-panneaux et export revue.

---

### **3. Connecter des harnais IA externes**

#### **Étape 1 : Activer le serveur MCP local**

1. Ouvrez **Settings** (`Ctrl + Shift + S`) → **AI Settings**.
2. Sous **Local MCP Server**, activez **Enable local Model Context Protocol (MCP) endpoint**.
3. Conservez le port **`8765`** (ou choisissez un port libre dans `1024–65535`).
4. Cliquez sur **Save** — le serveur démarre immédiatement sur `http://127.0.0.1:8765/mcp`.

Gardez SPECTROview ouvert pendant la connexion du client externe.

#### **Étape 2 : Configurer votre client**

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

### **4. Exemples de flux MCP**

#### **Exemple A — Ajustement automatisé d'un spectre**

1. `load_files(workspace="spectra", file_paths=["/path/to/MoS2_Raman.spc"])`
2. `detect_peaks(dataset_id="spectra:MoS2_Raman", xmin=330, xmax=490)`
3. `set_fit_configuration(workspace="spectra", baseline={"mode": "Linear", "is_subtracted": True}, peaks=[{"model": "Lorentzian", "x0": 384.5}, {"model": "Lorentzian", "x0": 404.0}])`
4. `fit_spectrum(workspace="spectra", wait=True)`
5. `get_fit_results(workspace="spectra", collect=True)`

#### **Exemple B — Appariement de pics avec une base utilisateur**

1. `detect_peaks(dataset_id="spectra:unknown_sample")` → renvoie `[384.8, 403.5, 520.9]`.
2. `query_skill_resource(skill_name="my-raman-database", resource="data/reference_peaks.csv", target_values=[384.8, 403.5, 520.9], tolerance=3.0)` → renvoie uniquement les entrées appariées triées par plus petit `|_delta|`.

#### **Exemple C — Ajustement par lots, analyse et export multi-panneaux**

1. `run_batch_fit_workflow(workspace="maps", peaks=[...], baseline={"mode": "arpls", "is_subtracted": True}, send_to_graphs_as="batch_fit")`
2. `analyze_dataframe(df_name="batch_fit")`
3. `plot_graphs(plots=[...])`
4. `compose_multipanel_figure(graph_ids=[1, 2], output_path="/path/to/fig.pdf", shared_labels=True, show_panel_labels=True, overwrite=False)`

---

### **5. Sécurité et dépannage**

!!! warning "Garde-fous locaux"
    - Écoute strictement sur **`127.0.0.1`** — jamais exposé au réseau local ni à Internet.
    - Chaque outil porte des `ToolAnnotations` explicites (lecture seule, modification, destructif, écriture disque).
    - Les outils d'écriture ne créent jamais de dossiers parents implicitement et refusent d'écraser un fichier existant sans `overwrite=true`.

| Symptôme | Cause et solution |
|---|---|
| **Connexion refusée** | Activez **Local MCP Server** dans **Settings → AI Settings**, cliquez sur **Save** et laissez SPECTROview ouvert. |
| **HTTP 421 Misdirected Request** | Utilisez `http://127.0.0.1:<port>/mcp` ou `http://localhost:<port>/mcp` (jamais une IP LAN). |
| **`APPLICATION_NOT_READY`** | Patientez la fin du démarrage de SPECTROview puis réessayez. |
| **`MAIN_THREAD_TIMEOUT`** | Fermez toute boîte de dialogue modale bloquant Qt puis réessayez. |
| **`OVERWRITE_REQUIRED`** | Le fichier cible existe déjà ; passez `overwrite=true` explicitement ou choisissez un autre chemin. |
| **`SKILL_DISABLED`** | Réactivez la compétence concernée dans **Settings → AI Skills**. |
