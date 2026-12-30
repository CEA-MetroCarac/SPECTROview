# Serveur MCP local

SPECTROview peut exposer l'état et les flux scientifiques de l'application de
bureau en cours d'exécution à des clients MCP de confiance sur la même machine.
Le serveur est **désactivé par défaut**, écoute uniquement sur `127.0.0.1` et
utilise MCP Streamable HTTP à l'adresse `http://127.0.0.1:8765/mcp` sauf si un
autre port est sélectionné.

## Architecture

```mermaid
flowchart TD
    GUI["Interface PySide6"] --> VM["ViewModels d'espaces de travail"]
    CHAT["Chat IA intégré (VMChat + MCPHub)"] --> DESK["create_desktop_mcp_server (74 outils, 11 ressources, 3 invites)"]
    CHAT --> CTX["VMChatContext -> SpectroviewApplicationAPI"]
    CTX --> API["SpectroviewApplicationAPI"]
    HTTP["MCP Streamable HTTP local"] --> TOOLS["Outils FastMCP partagés (server.py)"]
    HTTP --> DESK
    TOOLS --> API
    DESK --> API
    API --> MIXINS["Mixins : datasets / fitting / analysis / graphs"]
    MIXINS --> DISPATCH["Répartiteur sur thread principal Qt"]
    DISPATCH --> VM
    VM --> STORE["SpectraStore / MGraph / moteur VBF / MMVA"]
    MIXINS --> COMPOSE["VGraph & compose_multipanel_figure_from_widgets"]
```

Deux API complémentaires coexistent :

- `spectroview.api` crée des espaces de travail indépendants sans interface graphique pour les scripts Python.
- `spectroview.application.SpectroviewApplicationAPI` pilote la session de bureau
  en cours. Elle est composée de quatre mixins métier (`service_datasets.py`,
  `service_fitting.py`, `service_analysis.py`, `service_graphs.py`) et forme
  l'unique frontière temps réel utilisée par MCP.

La couche MCP ne contient aucun algorithme d'ajustement, de prétraitement ou de
rendu. Elle réutilise les ViewModels existants, `SpectraStore`, `graph_control`,
`MPlotRecipeStore`, `MStyleTemplateStore`, `MMVA`, `spectral_parameters`,
`m_quick_calculators` et le moteur Vectorized Batch Fit. Le rendu et la
composition multi-panneaux réutilisent `VGraph`, `export_with_theme_override` et
`compose_multipanel_figure_from_widgets`.

### Pourquoi un serveur HTTP Streamable embarqué

Trois architectures d'exécution ont été évaluées :

| Architecture | Décision |
|---|---|
| Serveur embarqué dans le processus de bureau | Retenue. Accède directement à l'état courant et ne nécessite qu'une seule frontière de répartition Qt. |
| Service localhost séparé avec IPC personnalisé | Écartée. Ajouterait un protocole, une synchronisation d'état et un mode de panne supplémentaires. |
| Processus MCP stdio séparé avec pont IPC | Écartée pour l'état live. Stdio convient lorsque le client possède le serveur, mais l'interface SPECTROview est déjà propriétaire de l'état. |

Streamable HTTP remplace l'ancien transport SSE obsolète. Uvicorn tourne dans
un thread démon ; `LocalMCPRuntime.stop()` assure un arrêt déterministe.
L'application ASGI FastMCP conserve les vérifications localhost Host/Origin du SDK.

## Activer et se connecter

1. Ouvrez **Settings → AI Settings → Local MCP Server**.
2. Cochez **Enable local MCP endpoint**.
3. Conservez le port par défaut ou choisissez un port libre entre 1024 et 65535.
4. Validez par **Save**. Le serveur démarre immédiatement sans redémarrage.
5. Configurez un client MCP avec l'URL Streamable HTTP affichée, normalement :

   ```text
   http://127.0.0.1:8765/mcp
   ```

L'application SPECTROview doit rester ouverte. Désactiver le réglage ou fermer
l'application arrête le serveur.

## Sécurité et permissions

- L'adresse d'écoute est figée sur la boucle locale IPv4. SPECTROview n'écoute
  jamais sur une interface réseau publique.
- Aucune authentification n'est active dans cette version strictement locale. Ne
  relayez et ne redirigez jamais le port.
- Les outils de lecture et d'écriture sont séparés et annotés
  (`read_only_hint`, `destructive_hint`, `idempotent_hint`, `open_world_hint`).
- Les outils d'écriture disque (`export_results`, `export_spectral_data`,
  `export_graph`, `compose_multipanel_figure`, `save_workspace`,
  `save_fit_model_template`, `convert_renishaw_map`) exigent un chemin explicite,
  ne créent jamais de dossier parent implicitement et refusent d'écraser un
  fichier existant sans `overwrite=true`.
- La suppression de jeux de données ou de graphiques n'est jamais implicite.
- Tous les points d'entrée fichier IA/MCP valident les chemins et extensions via `spectroview/ai_features/utils/security.py` (blocage des chemins UNC/périphériques, octets nuls, répertoires système ou d'identifiants sensibles et écritures dans le paquet `spectroview/`). `WorkspaceIO.load_workspace` applique des limites anti-bombe ZIP et anti-traversée (5 000 entrées max, 2 Go décompressés, ratio >200× au-delà de 10 Mo), et `LocalMCPRuntime` borne Uvicorn (`timeout_keep_alive=15`, `limit_concurrency=32`).

## Outils

Le profil bureau externe expose **74 outils** répartis en cinq domaines. Chaque
outil applicatif retourne une enveloppe JSON prévisible :

```json
{"ok": true, "result": {}}
```

ou un code d'erreur stable et son message :

```json
{"ok": false, "error": {"code": "NO_ACTIVE_GRAPH", "message": "No graph is active."}}
```

### Application, espace de travail et sélection

| Outil | Objectif | Accès |
|---|---|---|
| `get_application_state` | Espace actif, sélection, dossier de travail, compteurs, avancement du fit, état MCP | Lecture |
| `get_active_workspace` | Onglet d'espace de travail visible | Lecture |
| `set_active_workspace` | Basculer vers `spectra`, `maps` ou `graphs` | Écriture |
| `get_current_selection` | Sélection courante de l'espace actif | Lecture |
| `show_graph` | Mettre la fenêtre au premier plan sur un graphique | Lecture |

### Jeux de données, spectres, cartes et persistance

| Outil | Objectif | Accès |
|---|---|---|
| `list_datasets` | Catalogue des spectres, cartes et DataFrames avec identifiants stables | Lecture |
| `get_dataset_info` | Forme, plage X, état prétraitement/fit, bornes et géométrie spatiale (`2d_grid`/`wafer`/`line_scan`/`ambiguous`), diamètre wafer inféré (wafer uniquement), métadonnées | Lecture |
| `list_spectra` | Liste paginée des spectres (état actif, coordonnées, convergence) | Lecture |
| `get_spectrum` | X/Y bruts ou traités plus baseline, meilleur ajustement, pics, résidus, paramètres | Lecture |
| `get_current_spectrum` | Spectre sélectionné dans Spectra/Maps | Lecture |
| `get_active_map` | Configuration et métadonnées de sélection de la carte active | Lecture |
| `load_files` | Charger spectres, cartes, DataFrames ou archives `.spectra`/`.maps`/`.graphs` | Écriture |
| `load_dataframe` | Charger un CSV/TSV/Excel directement dans Graphs | Écriture |
| `select_spectra` | Sélectionner par nom, indice, tout, ou région spatiale (`region`) | Écriture |
| `select_map` | Choisir la carte active, `map_type` (`'2Dmap'`, `'Line Profile'`, `'Wafer_100mm'`, `'Wafer_200mm'`, `'Wafer_300mm'`, `'wafer'` ou `'auto'`) et les cartes de comparaison | Écriture |
| `select_dataframe` | Choisir le DataFrame actif dans Graphs | Écriture |
| `set_spectra_active` | Inclure/exclure des spectres du traitement et de l'ajustement par lots | Écriture |
| `extract_map_spectra` | Copier des spectres sélectionnés/ROI de la carte vers Spectra | Écriture |
| `remove_dataset` | Supprimer un jeu de données par `dataset_id` | Écriture destructive |
| `clear_workspace` | Vider un espace de travail | Écriture destructive |
| `save_workspace` | Sauvegarder une archive native `.spectra`, `.maps` ou `.graphs` | Écriture disque |
| `export_spectral_data` | Exporter la matrice X/Y en CSV, TXT ou TSV | Écriture disque |
| `export_results` | Exporter les résultats de fit (ou DataFrame Graphs) en CSV/Excel | Écriture disque |
| `convert_renishaw_map` | Convertir un export TXT long Renishaw InVia en matrice large | Écriture disque |

### Prétraitement, modèles et ajustement VBF

| Outil | Objectif | Accès |
|---|---|---|
| `crop_spectrum` | Recadrer la plage spectrale | Écriture destructive |
| `normalize_spectrum` | Diviser par un `factor` explicite ou `mode="max"` | Écriture |
| `configure_baseline` | Configurer (et soustraire) l'un des 7 modes (`Linear` s'ancre aux extrémités si `points` est omis) | Écriture destructive |
| `subtract_baseline` | Soustraire une ligne de base déjà configurée | Écriture destructive |
| `apply_x_correction` | Aligner un pic Si mesuré sur 520,7 cm⁻¹ (`apply_all=True` ou annuler) | Écriture |
| `reset_preprocessing` | Réinitialiser `all`, `baseline`, `intensity_correction` (alias : `normalization`) ou `x_correction` | Écriture destructive |
| `detect_peaks` | Détection adaptative au bruit (SNR, FWHM empirique, asymétrie, baseline, `calibration_hint` ; scan `p95` si `spectrum` omis ; `scipy.signal`/`scipy.ndimage` différés) | Lecture |
| `list_fitting_models` | Lister les 8 modèles VBF, leurs paramètres, 7 baselines et options par défaut | Lecture |
| `get_fit_configuration` | Lire le modèle d'ajustement courant | Lecture |
| `set_fit_configuration` | Construire un modèle VBF validé (pics, bornes, contraintes, plage, baseline, optimiseur) | Écriture destructive |
| `run_batch_fit_workflow` | Orchestrer réinitialisation, config, fit VBF batch, collecte, colonnes dérivées et transfert Graphs | Écriture destructive |
| `delete_peaks` | Supprimer les pics configurés | Écriture destructive |
| `list_fit_model_templates` | Lister les modèles JSON enregistrés | Lecture |
| `load_fit_model_template` | Charger un modèle JSON (et lancer le fit en option) | Écriture destructive |
| `save_fit_model_template` | Sauvegarder le modèle actif en JSON | Écriture disque |
| `fit_spectrum` | Démarrer VBF (`scope`: `auto`, `selected`, `active_map`, `all`; `wait=true` optionnel) | Écriture destructive |
| `get_fit_status` | État d'avancement, %, message, temps, nombre de spectres convergés | Lecture |
| `cancel_fit` | Arrêter un ajustement en cours via `stop_fit()` | Écriture destructive |
| `get_fit_results` | Collecter/paginer, filtrer par convergence, `r2_summary`, `fit_quality` (pics résiduels manquants & bornes atteintes), envoi vers Graphs | Écriture |
| `enrich_fit_results` | Ajouter une colonne par expression ou découpage du nom de fichier | Écriture |
| `send_results_to_graphs` | Envoyer les résultats de fit vers Graphs | Écriture |

Modèles VBF pris en charge : `Lorentzian`, `Gaussian`, `PseudoVoigt`,
`GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`.

Modes de ligne de base pris en charge : `arpls`, `airpls`, `asls`, `modpoly`,
`sonneveld_vesser`, `Linear`, `Polynomial`.

### Analyse de données, MVA et calculateurs

| Outil | Objectif | Accès |
|---|---|---|
| `query_dataframe` | Requête/agrégation pandas validée | Lecture |
| `get_statistics` | Statistiques descriptives sur des colonnes | Lecture |
| `analyze_dataframe` | Statistiques, quantiles, `group_by`, corrélations Pearson/Spearman | Lecture |
| `transform_dataframe` | Filtrer et/ou créer une ou plusieurs colonnes calculées (`new_columns` ou expression unique) | Écriture |
| `run_pca` | ACP via `MMVA` natif, envoi optionnel vers Graphs | Écriture |
| `run_nmf` | NMF via `MMVA` natif, envoi optionnel vers Graphs | Écriture |
| `compute_spectral_parameters` | 8 métriques de bande natives et ratio d'intensité | Écriture |
| `get_map_heatmap` | Extrema spatiaux et stats zones/quadrants wafer (vides pour `2Dmap` ; `include_grid=True` pour la grille 2D brute, filtrée par `dataset_id`) | Lecture |
| `extract_map_profile` | Profil le long d'un segment sur la carte (`dataset_id` optionnel ; `RegularGridInterpolator` différé) | Écriture |
| `spectroscopy_calculator` | `spot_size`, `penetration_depth`, `absolute_units`, `raman_shift` | Lecture |

### Espace Graphs natif et export

Les **20 styles natifs** sont pris en charge et validés via `MGraph` et `plot_registry.py` :
`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`,
`2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`,
`hist2d`, `waterfall`, `contour`, `corr_matrix`. Chaque propriété mutable de
`MGraph` est exposée via le patch typé `GraphPatch` (`other_properties`), et
**10 préréglages de style intégrés** peuvent être sélectionnés via `style_preset`
ou appliqués à tous les graphiques ouverts via `apply_graph_style(graph_id="all", ...)`.

| Outil | Objectif | Accès |
|---|---|---|
| `describe_graph_capabilities` | Découvrir les 20 types de tracés, exigences d'axes, 10 préréglages, palettes et schéma de personnalisation | Lecture |
| `list_graphs` | Configurations complètes `MGraph` | Lecture |
| `get_active_graph` | Configuration du graphique actif | Lecture |
| `plot_graph` | Valider et créer un graphique natif (`x`/`y` optionnels pour styles unaires/matriciels ; `style_preset` optionnel ; `wafer_size` auto-détecté si omis) | Écriture |
| `plot_graphs` | Créer un lot de graphiques (détection auto `wafer_size` par tracé) et sauvegarder `recipe_name` en option | Écriture |
| `update_graph` | Mise à jour partielle typée de tout champ mutable `MGraph` plus `style_preset` et `wafer_size` optionnels | Écriture |
| `duplicate_graph` | Dupliquer un graphique ouvert | Écriture |
| `delete_graph` | Fermer les graphiques sélectionnés ou tous | Écriture destructive |
| `undo_graph_action` | Annuler la dernière action dans Graphs | Écriture |
| `redo_graph_action` | Rétablir la dernière action annulée | Écriture |
| `list_graph_styles_and_recipes` | Préréglages intégrés, modèles de style, palettes, recettes, préréglages revues, formats d'export | Lecture |
| `apply_graph_style` | Appliquer un préréglage, modèle, style source ou réinitialisation à un graphique, `'active'` ou `'all'` | Écriture |
| `save_graph_style_template` | Sauvegarder le style d'un graphique | Écriture |
| `save_plot_recipe` | Sauvegarder les graphiques ouverts comme recette | Écriture |
| `apply_plot_recipe` | Appliquer une recette à un DataFrame | Écriture |
| `export_graph` | Exporter PNG/TIFF/SVG/PDF/EPS (DPI 72–1200, transparence, thème, taille, préréglage revue) | Écriture disque |
| `compose_multipanel_figure` | Composer plusieurs graphiques en grille avec étiquettes partagées/panneaux et exporter | Écriture disque |
| `get_skill` | Charger à la demande une compétence métier SPECTROview (`mode="mcp"|"full"`) ou un guide `references/*.md` | Lecture |
| `query_skill_resource` | Interroger, filtrer ou apparier par pics une ressource CSV/TSV/JSON/YAML/MD/TXT d'une compétence | Lecture |

## Ressources et invites

### Ressources

| URI | Contenu |
|---|---|
| `spectroview://application/state` | Résumé application/espace et avancement du fit |
| `spectroview://workspace/current` | Espace courant et sélection |
| `spectroview://datasets` | Catalogue compact des jeux chargés |
| `spectroview://dataframes/detail` | Colonnes, échantillons et aperçu des DataFrames |
| `spectroview://graphs/detail` | Configurations de tous les graphiques |
| `spectroview://graphs/current` | Configuration du graphique actif ou erreur typée |
| `spectroview://fit/current` | Configuration d'ajustement active ou erreur typée |
| `spectroview://fit/results` | Aperçu des résultats collectés Spectra et Maps |
| `spectroview://capabilities` | Styles, paramètres spectraux, modèles de fit, baselines, préréglages |
| `spectroview://styles_and_recipes` | Modèles de style, recettes, préréglages revues, formats d'export |
| `spectroview://skills` | Catalogue des compétences métier SPECTROview et guides de référence à la demande |

### Invites

| Invite | Flux |
|---|---|
| `spectrum_fitting_workflow` | Spectre unique : chargement → détection → baseline → fit → résidus |
| `hyperspectral_map_workflow` | Carte : chargement → baseline → fit batch → analyse → ACP → cartes → export |
| `publication_plotting_workflow` | Inspection DataFrame → multi-panneaux → style → export revue |

## Exemple de flux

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

## Sûreté multi-thread

Le thread HTTP/ASGI ne lit ni ne modifie jamais l'état Qt directement.
`QtMainThreadDispatcher` exécute chaque appel sur le thread principal
`QApplication` et échoue avec `MAIN_THREAD_TIMEOUT` en cas de blocage.

L'ajustement s'exécute sur `VBFthread`. Les clients peuvent utiliser
`fit_spectrum(..., wait=true)` ou interroger `get_fit_status` (et annuler avec
`cancel_fit`). Dans Maps, `scope="auto"` ajuste tous les pixels actifs de la
carte active plutôt qu'un seul pixel sélectionné.

## Compatibilité avec le chat IA existant

Les clients MCP externes (`LocalMCPRuntime`) et le chat IA intégré (`VMChat` +
`VChatPanel`) partagent exactement la même fabrique `create_desktop_mcp_server`
(`spectroview/ai_features/config/servers.yaml`). Lorsque `Main` crée
`VChatPanel`, il lui attache `self.application_api`, ce qui permet à
`VMChatContext` de déléguer directement les 74 outils, 11 ressources (via
`get_context`) et 3 invites à `SpectroviewApplicationAPI`. `MCPHub._submit()`
alimente `QCoreApplication.processEvents()` lorsqu'il est appelé depuis le
thread principal Qt afin d'éviter tout interblocage avec
`QtMainThreadDispatcher`, et `MAX_APP_AGENT_TURNS = 200` (configurable de `50` à
`1000` via `MSettings.get_ai_max_agent_turns()`) autorise les flux
multi-étapes complets. La fabrique compacte à six outils
`create_mcp_server(..., include_application_tools=False)` reste disponible pour
les tests unitaires isolés.

## Ajouter une capacité

1. Réutiliser ou ajouter l'opération métier dans un Model/ViewModel ou `spectroview.api`.
2. Ajouter la méthode correspondante dans le mixin approprié de
   `spectroview/application/service_*.py` (imports lourds différés).
3. Enregistrer l'outil/ressource/invite typé dans `spectroview/ai_features/mcp/desktop_tools.py`
   (ou `server.py` pour les outils partagés) avec ses `ToolAnnotations`.
4. Ajouter les tests unitaires et les tests de flux MCP bout-en-bout.
5. Mettre à jour `hidden_imports` dans `main.spec` et les cinq langues de cette page.

## Dépannage

- **Connexion refusée :** activez le serveur dans Settings et laissez SPECTROview ouvert.
- **HTTP 421 :** utilisez `127.0.0.1` ou `localhost`.
- **`APPLICATION_NOT_READY` :** l'application démarre/s'arrête ou le profil interne compact a été utilisé.
- **`MAIN_THREAD_TIMEOUT` :** une boîte de dialogue modale bloque la boucle d'événements Qt.
- **`OVERWRITE_REQUIRED` :** passez explicitement `overwrite=true` pour remplacer un fichier existant.

## Limites restantes

- Aucun outil générique de lissage n'est exposé faute de contrat unique dans l'espace de travail.
- L'effacement interactif des rayons cosmiques et le glissement manuel des points de baseline restent propres à l'interface (les points manuels peuvent être passés à `configure_baseline` pour `Linear`/`Polynomial`).
- Aucune authentification, écoute réseau distante, TLS, échantillonnage MCP ni élicitation.
- Aucune notification MCP de progression en continu pendant VBF ; utilisez `fit_spectrum(wait=true)` ou interrogez `get_fit_status`.
- Les réglages visuels du visualiseur Maps et l'export direct de son canevas ne sont pas exposés ; les cartes sont exportées via l'espace Graphs natif (`wafer`/`2Dmap`).
