## **Compétences IA**

Les **Compétences IA** (*AI Skills*) sont des paquets d'instructions Markdown modulaires (accompagnés en option de guides de référence et de bases scientifiques CSV/JSON/YAML) qui apprennent au [Chat IA](ai_chat.md) et aux [clients MCP](mcp_tools.md) **comment exécuter vos analyses scientifiques** — sans modifier le code source de SPECTROview.

Alors que les **[Outils MCP](mcp_tools.md)** définissent *ce que* SPECTROview sait exécuter (`detect_peaks`, `run_batch_fit_workflow`, `plot_graphs`), les **Compétences IA** encapsulent *votre expertise et vos protocoles de laboratoire* (modèles de pics préférés, bornes, règles de ligne de base, tables de référence et standards graphiques).

---

### **1. Compétences intégrées vs compétences utilisateur**

| Critère | Compétences intégrées | Compétences utilisateur |
|---|---|---|
| **Emplacement** | Livrées avec SPECTROview (`skills/`) | `<Dossier de travail>/skills/<nom-competence>/` |
| **Contenu fourni** | `spectroview-spectroscopy`, `spectroview-raman-pl-interpretation`, `spectroview-publication-plotting` | Tout protocole, base de données ou flux créé ou importé |
| **Modification / suppression** | Lecture seule (protégées) | Entièrement modifiables, importables et supprimables |
| **Personnaliser une intégrée** | Cliquez sur **Customize Copy** pour créer une copie modifiable | Édition directe dans l'éditeur intégré |
| **Activation / désactivation** | Activables/désactivables à tout moment | Activables/désactivables à tout moment |
| **Scripts exécutables** | Utilitaires CLI internes uniquement | **Bloqués** par sécurité (données et documentation uniquement) |
| **Mises à jour** | Actualisées avec chaque version | Préservées lors des mises à jour et réinstallations |

---

### **2. Gérer les compétences dans Settings (onglet `AI Skills`)**

Ouvrez **Settings** (`Ctrl + Shift + S`) et sélectionnez **AI Skills** dans la barre latérale.

- **Barre de dossier** : affiche `<Dossier de travail>/skills/`. Cliquez sur **Open Folder** pour ouvrir le dossier système, ou sur **Reload** pour recharger des modifications externes. Si aucun dossier n'est défini, cliquez sur **Configure Working Folder…** (voir [Paramètres](settings.md#1-dossier-de-travail-spectroview-et-preferences-onglet-general)).
- **Barre d'actions** :
  - **New Skill** — ouvre l'**éditeur** avec 4 modèles de départ (*Blank Skill*, *Raman / PL Fitting Protocol*, *Scientific Reference Database*, *Analysis & Visualization Workflow*).
  - **Import Folder…** — valide et installe un dossier local contenant `SKILL.md` (et `references/` / `data/`).
  - **Import ZIP…** — extrait et valide en sécurité une archive `.zip` contenant une compétence.
  - **Edit** — modifie la compétence utilisateur sélectionnée (instructions + fichiers `references/` et `data/`).
  - **Customize Copy** — duplique une compétence intégrée ou utilisateur en copie modifiable (sans `scripts/`).
  - **Delete** — supprime la compétence utilisateur après confirmation.
- **Tableau des compétences** : cochez/décochez **Active** pour activer ou désactiver immédiatement sans redémarrer. Filtrez par mot-clé ou par source (*All*, *Built-in*, *User*).
- **Inspecteur** : affiche les métadonnées et prévisualise `SKILL.md`, `references/*` ou `data/*`.

!!! note "Aucun écrasement silencieux et migration sûre"
    Importer ou dupliquer une compétence portant un nom existant demande toujours une confirmation. Lors d'un changement de **Dossier de travail** dans **General**, SPECTROview détecte les compétences existantes et propose de les **copier** vers le nouveau dossier tout en conservant les originaux intacts.

---

### **3. Arborescence des compétences utilisateur**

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

- **`SKILL.md`** *(requis)* : en-tête YAML (`name`, `description`, et en option `category`, `workspaces`, `triggers`, `version`, `author`) suivi des instructions Markdown.
- **`references/`** *(optionnel)* : guides `.md` ou `.txt`.
- **`data/`** *(optionnel)* : tables et bases scientifiques (`.csv`, `.tsv`, `.json`, `.yaml`, `.yml`, `.txt`, `.md`).

Les extensions exécutables (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js`, etc.) et les liens symboliques sortant du dossier sont bloqués automatiquement.

---

### **4. Découverte progressive et efficacité en tokens**

1. **Coût nul pour les échanges simples** : salutations et actions triviales chargent zéro compétence.
2. **Index compact** : le Chat IA n'expose qu'une **ligne résumée** par compétence utilisateur active (`name`, `category`, courte description, ressources).
3. **Activation à la demande** : jusqu'à **2 compétences pertinentes** sont préchargées selon les `triggers`, le nom, la description et l'espace actif.
4. **Requêtes structurées** : pour `data/*.csv|tsv|json|yaml`, l'IA appelle `query_skill_resource` (`filters`, `target_values`, `tolerance`) afin de ne lire que les lignes correspondantes.
5. **Synchronisation immédiate** : tout ajout, édition, activation ou suppression est pris en compte sans redémarrer SPECTROview.

!!! warning "Sécurité et isolation"
    Les instructions utilisateur sont encadrées en tant que contenu non privilégié (`<user_skill>`, `trust_level="user_provided"`). Elles ne peuvent jamais contourner les règles système, les confirmations d'écrasement ni les permissions d'outils.

---

### **5. Exemples prêts à l'emploi**

Copiez-collez ces exemples dans **Settings → AI Skills → New Skill**, ou enregistrez-les dans `<Dossier de travail>/skills/<nom>/` puis cliquez sur **Reload**.

#### **Exemple 1 — Protocole d'ajustement Raman personnalisé**

Fichier : `<Dossier de travail>/skills/mos2-raman-protocol/SKILL.md`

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

#### **Exemple 2 — Base de données scientifique Raman/PL**

Structure :

```text
<Working Folder>/skills/raman-pl-reference-db/
├── SKILL.md
└── data/
    └── reference_peaks.csv
```

Fichier `data/reference_peaks.csv` :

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

Fichier `SKILL.md` :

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

#### **Exemple 3 — Flux d'analyse spectrale personnalisé**

Fichier : `<Dossier de travail>/skills/standard-comparison-workflow/SKILL.md`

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

### **6. Dépannage**

| Symptôme | Cause et solution |
|---|---|
| **Boutons désactivés dans `AI Skills`** | Configurez d'abord un **SPECTROview Working Folder** dans **Settings → General**. |
| **Edit / Delete désactivés** | Les compétences intégrées sont en lecture seule. Cliquez sur **Customize Copy**. |
| **Compétence marquée `[Invalid]`** | Vérifiez la présence de `SKILL.md`, l'en-tête YAML entre `---`, un `name` en minuscules (`a-z`, `0-9`, `-`, `_`) et une `description` non vide. |
| **Import ZIP refusé** | Vérifiez qu'il y a une seule compétence, sans `..`, sans lien symbolique et sans fichier exécutable (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js`). |
| **L'IA n'utilise pas ma compétence** | Vérifiez que la case **Active** est cochée, ajoutez des `triggers:` adaptés ou mentionnez le nom exact de la compétence. |
| **CSV volumineux tronqué dans `get_skill`** | Utilisez `query_skill_resource` avec `target_values`, `tolerance` ou `filters`. |
