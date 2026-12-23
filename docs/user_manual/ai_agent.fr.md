## **Agent IA et intégration MCP**

SPECTROview intègre une couche d'IA complète et **optionnelle** qui vous permet de piloter tous les espaces de travail — **Spectra**, **Maps** et **Graphs** — en langage naturel, sans clic répétitif ni écriture de script.

Deux interfaces unifiées exposent exactement les mêmes **73 outils MCP de bureau**, **11 ressources en lecture seule** et **3 invites de flux de travail** :

1. **Chat IA intégré** — une fenêtre autonome lancée depuis SPECTROview (`Ctrl + Shift + A`), connectée au fournisseur LLM de votre choix, en local (Ollama) ou dans le cloud.
2. **Harnais IA externes (serveur MCP local)** — un point d'accès local [Model Context Protocol (MCP)](https://modelcontextprotocol.io) (`http://127.0.0.1:8765/mcp`) qui permet à des clients IA et agents externes de piloter une session SPECTROview ouverte.

!!! note "Fonctionnalité optionnelle"
    Le chat IA intégré et le serveur MCP local sont entièrement optionnels. SPECTROview fonctionne exactement de la même manière sans configurer de fournisseur LLM ni démarrer le serveur MCP.

```mermaid
flowchart LR
    CHAT["Chat IA intégré<br/>(Ctrl+Shift+A · Ollama / LLM cloud)"] --> MCP["Catalogue MCP de bureau unifié<br/>(73 outils · 11 ressources · 3 invites)"]
    EXT["Harnais IA externes<br/>(Claude · Cursor · VS Code · Antigravity)"] --> MCP
    MCP --> SPEC["Espace Spectra<br/>(chargement, prétraitement, fit)"]
    MCP --> MAPS["Espace Maps<br/>(cartes 2D/wafer, fit VBF batch, cartes thermiques)"]
    MCP --> GRAPHS["Espace Graphs<br/>(20 styles, personnalisation, export)"]
```

| Critère | Chat IA intégré | Harnais IA externes (MCP) |
|---|---|---|
| **Emplacement** | Fenêtre séparée de SPECTROview (déplaçable sur plusieurs écrans) | Tout client ou IDE compatible MCP |
| **Mise en route** | Choisir un fournisseur/modèle (et clé API si cloud) | Activer **Enable local MCP endpoint** dans les paramètres |
| **Choix du LLM** | Ollama, OpenAI, DeepSeek, Gemini, Mistral, Anthropic, Custom | Géré par votre harnais IA externe |
| **Accès aux espaces** | Spectra, Maps et Graphs (73 outils + `get_context`) | Spectra, Maps et Graphs (73 outils, 11 ressources, 3 invites) |
| **Idéal pour** | Analyse interactive quotidienne sans quitter SPECTROview | Flux multi-fichiers automatisés, agents de code, chaînes d'outils externes |

<div align="center">
  <img src="../user_manual_images/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>Utilisez le langage naturel dans SPECTROview pour inspecter vos spectres, lancer des ajustements par lots, analyser les résultats et créer ou personnaliser des graphiques prêts pour la publication.</em>
</div>

---

### **1. Capacités sur l'ensemble des espaces**

Comme le chat IA intégré et les clients MCP externes appellent directement les moteurs natifs de SPECTROview (sans duplication d'algorithmes ni aller-retour manuel CSV/Excel), les agents IA peuvent enchaîner des flux scientifiques complets de bout en bout :

| Domaine | Actions disponibles pour l'agent IA |
|---|---|
| **Application, jeux de données et espaces** | Charger des spectres, cartes 2D/wafer, DataFrames et archives natives (`TXT`, `CSV`, `WDF`, `SPC`, `L6S`/`L6M`, `NGS`/`NGC`, `.spectra`/`.maps`/`.graphs`, `.xlsx`/`.xls`) ; inspecter dimensions, plages, métadonnées et sélections ; changer d'espace ; activer/exclure des spectres ; extraire des ROI de Maps vers Spectra ; sauvegarder les espaces ; exporter spectres et tableaux de résultats. |
| **Prétraitement spectral** | Recadrer la plage spectrale ; normaliser les spectres ; calibrer l'axe X sur le pic de référence Si (`520,7 cm⁻¹`) ; configurer et soustraire les **7 modes de ligne de base** (`arpls`, `airpls`, `asls`, `modpoly`, `sonneveld_vesser`, `Linear` avec ancrage automatique aux extrémités, et `Polynomial`) ; réinitialiser proprement le prétraitement. |
| **Détection de pics et ajustement VBF** | Détecter les pics de façon adaptative au bruit sur toute la plage ou par fenêtre (`xmin`/`xmax`) avec baseline, bruit, SNR, FWHM empirique, asymétrie et `calibration_hint` Si (incluant un scan `p95` des cartes pour repérer les pics localisés) ; configurer les **8 modèles VBF** (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`) ; charger/sauvegarder des modèles JSON ; lancer des ajustements simples ou par lots (`run_batch_fit_workflow` soustrait la baseline par défaut et fournit des avertissements `fit_quality` sur les pics résiduels manquants et bornes atteintes) ; créer des colonnes dérivées ; transférer les résultats **en mémoire** directement vers **Graphs**. |
| **Analyse de données, MVA et outils spatiaux** | Interroger et filtrer les DataFrames ; calculer statistiques descriptives, quantiles, comparaisons par groupes et corrélations de Pearson/Spearman ; exécuter **PCA** et **NMF** natifs ; calculer les 8 métriques spectrales et rapports d'intensité ; construire des cartes thermiques 2D **isolées par wafer** avec statistiques `Zone`/`Quadrant` ; extraire des profils spatiaux ; utiliser les 4 calculateurs (`spot_size`, `penetration_depth`, `absolute_units`, `raman_shift`). |
| **Espace Graphs natif et export** | Créer et modifier des graphiques dans les **20 styles natifs** (`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`) ; distinguer automatiquement les **cartes spatiales 2D** rectangulaires (`2Dmap`) des **cartes wafer** circulaires (`wafer`, diamètre `100`, `200` ou `300` mm auto-détecté ou forcé via `wafer_size`), et demander clarification en cas d'ambiguïté ; personnaliser chaque propriété mutable `MGraph` (`other_properties`), échelles/limites, annotations, inserts, axes brisés et palettes ; appliquer modèles de style et recettes ; annuler/rétablir ; exporter en qualité publication (`PNG`, `TIFF`, `SVG`, `PDF`, `EPS`, DPI 72–1200, transparence, thème forcé, préréglages de revues) ; composer des figures multi-panneaux avec axes partagés et labels de panneaux. |

!!! tip "Aucun DataFrame Graphs requis pour démarrer"
    Vous n'avez **pas** besoin d'ajuster vos spectres manuellement ni d'exporter en CSV/Excel avant de demander à l'IA de les analyser. Dès que des spectres ou cartes sont chargés dans **Spectra** ou **Maps**, l'agent les inspecte directement, exécute l'ajustement VBF, collecte les résultats en mémoire dans **Graphs**, les analyse et crée automatiquement les graphiques natifs.

---

### **2. Chat IA intégré**

Le **Chat IA intégré** s'ouvre dans une fenêtre indépendante à côté des espaces **Spectra**, **Maps** et **Graphs**, afin de pouvoir la redimensionner librement ou la déplacer sur un second écran.

#### **Ouvrir la fenêtre**

- Cliquez sur le bouton **AI Chat Agent** à droite de la barre de menus supérieure (juste avant **Check for updates**).
- Ou utilisez le raccourci **`Ctrl + Shift + A`**.

Si la fenêtre est déjà ouverte ou réduite, cliquer à nouveau sur le bouton ou le raccourci la restaure et la place au premier plan. Utilisez les boutons natifs de la fenêtre pour la réduire, l'agrandir ou la fermer.

#### **Fournisseurs LLM pris en charge**

| Fournisseur | Description | Requis |
|---|---|---|
| **Ollama (local)** | 100 % local, privé, hors ligne, sans clé API | [Ollama](https://ollama.com) installé et démarré |
| **OpenAI** | GPT-4o, GPT-4o-mini et modèles compatibles | Clé API OpenAI |
| **DeepSeek** | Raisonnement et appels d'outils rapides et économiques | Clé API DeepSeek |
| **Gemini** | Modèles Google Gemini | Clé API Gemini |
| **Mistral** | Modèles Mistral AI | Clé API Mistral |
| **Anthropic** | Modèles Claude | Clé API Anthropic |
| **Custom** | Tout serveur compatible OpenAI (interne ou laboratoire) | Base URL + clé API |

!!! note "Confidentialité et stockage des clés"
    Les fournisseurs cloud tels que DeepSeek, Gemini et Mistral réutilisent le paquet Python `openai` uniquement comme client HTTP générique : vos données sont envoyées exclusivement au fournisseur choisi. Les clés API sont stockées dans le magasin de paramètres utilisateur de votre OS (jamais dans vos dossiers de projet ni dans `config.json`).

#### **Configurer un fournisseur et un modèle**

1. Dans la barre d'outils du **Chat Composer** en bas de la fenêtre, choisissez un fournisseur (`Ollama (local)`, `OpenAI`, `Anthropic`, `Mistral`, `Gemini`, `DeepSeek` ou `Custom`).
2. Pour un fournisseur cloud ou personnalisé, ouvrez **Settings** (`Ctrl + Shift + S` → onglet **AI Settings**, voir [Paramètres](settings.md#4-parametres-ia-onglet-ai-settings)) :

   - Les champs **Custom** (**Custom API Key**, **Base URL**, **Model Name(s)** et **Display Label**) sont affichés directement.
   - Les clés des autres fournisseurs cloud sont regroupées sous **▸ Other cloud providers**.
   - Cliquez sur **Test Connection** pour vérifier l'accessibilité, les identifiants et l'accès au modèle avant d'enregistrer.

3. Choisissez un **Model** dans la liste déroulante éditable (ou saisissez directement son identifiant).
4. Cliquez sur **⟳ refresh** pour actualiser la liste des modèles.

> **Astuce pour les serveurs personnalisés :** si un serveur interne n'expose pas d'API de listage de modèles, renseignez une liste séparée par des virgules dans **Settings → AI Settings → Model Name(s)** (par exemple `model-a, model-b`) ainsi qu'un **Display Label** personnalisé. Les limites `max_tokens` sont ajustées automatiquement par fournisseur et par modèle pour éviter les erreurs HTTP 400.

#### **Interface, historique et dictée vocale**

- **En-tête supérieur** : barre compacte de 36 px avec **Conversation Title** éditable et boutons **Chat History**, **New Chat** et **Clear Chat**. Les boutons natifs de la fenêtre gèrent la réduction, l'agrandissement et la fermeture.
- **Fil de messages pleine largeur codé par couleur** : les cartes utilisateur et IA occupent toute la largeur de la fenêtre de chat pour une lecture confortable et de larges tableaux : 🔵 **Bleu** (vos messages), 🟢 **Vert** (réponses IA en Markdown, tableaux et équations), 🔴 **Rouge** (erreurs, conservées dans l'historique sans effacer les messages de progression précédents). Chaque carte affiche son horodatage (`YY-MM-DD HH:MM`), **📋 Copy** et **↩ Reply** (messages IA).
- **Citations de graphiques cliquables** : lorsque l'IA crée, modifie ou cite des graphiques (par ex. `[Graph #1](spectroview://graph/1)` ou `Graph #2`), un clic sur le lien bascule directement vers l'espace **Graphs**, restaure la sous-fenêtre si elle était réduite et la place au premier plan. Les liens restent actifs après rechargement d'une conversation ; si un graphique a été fermé, un discret bandeau vous en informe.
- **Chronologie d'activité et appels d'outils repliables** : Les réponses multi-étapes séparent la narration et les appels d'outils de chaque tour intermédiaire dans une section repliable placée au-dessus de la réponse finale. Chaque appel affiche son état en direct (`En cours…` avec temps écoulé, ✓ réussite avec durée, badge d'erreur ou `Arrêté`), un résumé compact des arguments sur une ligne, et un tiroir dépliable (arguments et résultats JSON formatés, bouton pour afficher la sortie complète et copie) — intégralement conservé dans l'historique (replié par défaut au rechargement).
- **Zone de saisie compacte** : marges réduites et champ multi-lignes auto-extensible (`Enter` pour envoyer, `Shift + Enter` pour un retour à la ligne), sélecteurs fournisseur/modèle, rafraîchissement, microphone de dictée (**🎤**) et **Send ▶ / Stop ■**.
- **Historique des conversations** : recherche par titre en temps réel, section **PINNED** puis groupes chronologiques (**TODAY**, **YESTERDAY**, **THIS WEEK**, **OLDER**), horodatages précis, nombre de messages, actions épingler/renommer/dupliquer/supprimer et **Delete All** sécurisé préservant les discussions épinglées.

La dictée vocale est optionnelle et nécessite :

```bash
pip install SpeechRecognition pyaudio
```

#### **Exécution autonome et optimisation petits modèles**

- **Boucle agentique multi-étapes** : jusqu'à **20 tours d'outils enchaînés** par requête sur l'application en direct, chaque étape voyant immédiatement les jeux de données, fits et graphiques créés précédemment.
- **Gestion intelligente du contexte** : le contexte en direct est ajouté en fin de prompt statique (compatible avec le cache de préfixe). La compaction des schémas MCP, la sélection d'outils adaptée à l'espace actif, le cache lecture seule par tour et le compactage des anciens retours d'outils réduisent fortement la consommation de jetons tout en préservant le journal JSON intégral sur disque.
- **Télémétrie d'utilisation des jetons** : lorsque le fournisseur expose ses métriques (OpenAI, DeepSeek, Gemini, Mistral, Anthropic, Ollama et endpoints compatibles), l'en-tête des étapes de l'agent affiche un badge compact (entrée, sortie, cache).
- **Calibration par lot et transformations multi-colonnes** : la calibration en X multi-wafers (`apply_x_correction` avec `apply_all=True`) et le calcul de plusieurs colonnes dérivées (`transform_dataframe` avec `new_columns`) réduisent le nombre d'étapes, et la création de graphiques est accélérée.
- **Rigueur scientifique** : lorsque le matériau n'est pas précisé, l'agent inspecte d'abord le spectre et les pics détectés, distingue les faits observés des hypothèses et pose une question de clarification ciblée avant de lancer un ajustement.
- **Optimisation automatique des petits modèles** : pour les modèles Ollama locaux de moins d'environ 10 milliards de paramètres (comme `qwen2.5-coder:7b` ou `gemma3:4b`), SPECTROview active automatiquement un prompt compact et un budget de contexte adapté.

---

### **3. Connecter des harnais IA externes (MCP)** { #3-connecting-external-ai-harnesses-mcp }

Activez le **Serveur MCP local** pour connecter n'importe quel agent IA externe, IDE ou script d'automatisation compatible MCP à votre session SPECTROview active via **Streamable HTTP**.

#### **Étape 1 : Activer le serveur MCP local**

1. Ouvrez **Settings** (`Ctrl + Shift + S`) puis l'onglet **AI Settings**.
2. Sous **Local MCP Server**, activez **Enable local MCP endpoint**.
3. Conservez le port par défaut **`8765`** (ou choisissez un autre port libre entre `1024–65535`).
4. Cliquez sur **Save** — le point d'accès démarre aussitôt à l'adresse :

```text
http://127.0.0.1:8765/mcp
```

Laissez SPECTROview ouvert pendant que votre client externe est connecté.

#### **Étape 2 : Configurer votre client IA externe**

Ajoutez le point d'accès Streamable HTTP de SPECTROview à la configuration de votre client (adaptez le port si vous l'avez modifié) :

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

=== "Streamable HTTP générique"

    ```text
    Transport: Streamable HTTP
    URL:       http://127.0.0.1:8765/mcp
    Host:      127.0.0.1 or localhost only
    ```

#### **Ce que reçoivent les harnais IA externes**

- **73 outils typés** renvoyant des enveloppes JSON prévisibles (`{"ok": true, "result": ...}` ou `{"ok": false, "error": {"code": "...", "message": "..."}}`).
- **11 ressources en lecture seule** (`spectroview://application/state`, `workspace/current`, `datasets`, `dataframes/detail`, `graphs/detail`, `graphs/current`, `fit/current`, `fit/results`, `capabilities`, `styles_and_recipes`, `skills`).
- **3 invites de flux réutilisables** : `spectrum_fitting_workflow`, `hyperspectral_map_workflow` et `publication_plotting_workflow`.

Pour les schémas complets, la sûreté multi-thread et l'extension de nouveaux outils, consultez le [Guide développeur — Serveur MCP local](../developer/mcp_server.md).

!!! warning "Sécurité locale et garde-fous"
    - Le serveur MCP écoute strictement sur **`127.0.0.1`** — il n'est jamais exposé au réseau local ni à Internet.
    - Chaque outil porte des `ToolAnnotations` explicites distinguant lecture seule, modification d'état, opération destructive et écriture disque.
    - Les outils d'écriture disque (`export_results`, `export_spectral_data`, `export_graph`, `compose_multipanel_figure`, `save_workspace`, `save_fit_model_template`, `convert_renishaw_map`) ne créent jamais de dossier parent implicitement et refusent d'écraser un fichier existant sans `overwrite=true`.

---

### **4. Exemples de flux scientifiques complets**

Ces requêtes en langage naturel fonctionnent aussi bien dans le **Chat IA intégré** que depuis un **harnais IA externe** connecté en MCP.

#### **Ajustement hyperspectral multi-wafer, analyse et graphiques**

> Analyse tous les jeux hyperspectraux Raman MoS₂ actuellement chargés sur les différents wafers. Identifie les modes E¹₂g et A₁g, configure des modèles adaptés, exécute l'ajustement par lots sur tous les spectres, collecte et compare les meilleurs paramètres, analyse leurs distributions statistiques et spatiales, puis crée les graphiques de comparaison (cartes wafer, boîtes à moustaches, point plots groupés par Zone, nuage de corrélation et histogramme de R²) dans l'espace Graphs natif de SPECTROview.

#### **Ajustement d'un spectre unique et diagnostic**

> Détecte les principaux pics Raman entre 330 et 490 cm⁻¹ dans le spectre actif, configure une baseline Linear et des pics Lorentzian, lance l'ajustement et indique les positions, FWHM, aires, R² et éventuels avertissements de qualité.

#### **Inspection guidée d'un matériau inconnu**

> Inspecte tous les spectres chargés, liste les pics les plus intenses et les plages spectrales, sépare ce que tu observes des hypothèses de matériaux possibles, et demande-moi de confirmer le matériau et la fenêtre avant tout ajustement par lots.

#### **Analyse multivariée (PCA / NMF) et profils spatiaux**

> Lance une PCA à 3 composantes sur la carte wafer active et envoie les scores vers Graphs, puis extrais un profil horizontal à Y = 0 pour la position du pic principal et trace-le.

#### **Espace Graphs : multi-graphiques, styles et export publication**

> Filtre les résultats sur R2 > 0.95, puis crée un scatter plot et un box plot de center_Si vs Zone colorés par wafer, tous deux avec la grille activée.

> Mets à jour le graphique 2 avec la palette viridis, l'axe Y entre [520, 522] et le libellé « Raman shift (cm⁻¹) », puis exporte les graphiques 1 et 2 en une figure PDF multi-panneaux.

#### **Mémoire multi-tours**

Le Chat IA intégré comme les sessions MCP conservent l'état actif d'un tour à l'autre :

> **Vous :** Affiche les lignes où fwhm_Si > 5 et R2 > 0.95.
>
> **IA :** 42 lignes correspondantes trouvées...
>
> **Vous :** Crée maintenant un scatter plot de Slot vs center_Si pour ces lignes, puis ajoute un histogramme de fwhm_Si.

L'historique est conservé lors du chargement de nouveaux fichiers ou du changement de jeu de données — il ne se réinitialise qu'au clic sur **New Chat**.

---

### **5. Conseils, bonnes pratiques et dépannage**

#### **Bonnes pratiques**

- **Indiquez le matériau ou la fenêtre spectrale si vous les connaissez** : l'agent ciblera immédiatement la bonne fenêtre `detect_peaks(xmin=..., xmax=...)` sans être perturbé par des pics substrat intenses.
- **Utilisez les noms exacts de colonnes et les IDs de graphiques** : l'agent voit vos schémas en direct et les noms exacts éliminent toute ambiguïté.
- **Petit modèle Ollama local ?** : limitez chaque demande à une ou deux actions, privilégiez des modèles compatibles *tool calling* et prévoyez une fenêtre `num_ctx` suffisante pour tout le catalogue d'outils.
- **Ajustez la limite de boucle pour les grands flux** : le Chat IA intégré autorise par défaut **200** tours d'appel d'outils par requête, réglables de **50** à **1000** dans **Settings → AI Settings → Comportement de l'agent IA**.
- **Laissez SPECTROview ouvert pour les clients MCP externes** : les harnais se connectent à la session de bureau active.

#### **Dépannage : Chat IA intégré (« Connection error. »)**

Si un fournisseur cloud ou personnalisé renvoie **« Connection error. »**, l'application n'a pas pu établir la connexion réseau (une mauvaise clé ou un nom de modèle invalide produit un autre message). Vérifiez :

- **Base URL** : pour un point d'accès **Custom**, indiquez l'URL racine compatible OpenAI (ex. `https://host/v1` ou `https://host/openai/`), **pas** le chemin complet `.../chat/completions`.
- **Certificats d'entreprise / CA privée** : SPECTROview fait automatiquement confiance au magasin de certificats du système via `truststore`. Si un serveur interne renvoie encore `CERTIFICATE_VERIFY_FAILED`, définissez la variable d'environnement **`SSL_CERT_FILE`** vers votre fichier `.pem` avant le lancement.
- **Réseau / VPN** : les serveurs internes nécessitent le réseau d'entreprise ou le VPN.

#### **Dépannage : serveur MCP externe**

| Symptôme | Cause et solution |
|---|---|
| **Connection refused** | Activez **Local MCP Server → Enable local MCP endpoint** dans **Settings → AI Settings**, cliquez sur **Save** et laissez SPECTROview ouvert. |
| **HTTP 421 Misdirected Request** | Utilisez `http://127.0.0.1:<port>/mcp` ou `http://localhost:<port>/mcp` (et non une IP LAN ou un nom d'hôte personnalisé). |
| **`APPLICATION_NOT_READY`** | SPECTROview est encore en cours de démarrage ou d'arrêt ; réessayez une fois la fenêtre principale prête. |
| **`MAIN_THREAD_TIMEOUT`** | Une boîte de dialogue modale bloque la boucle d'événements Qt ; fermez-la et réessayez. |
| **`OVERWRITE_REQUIRED`** | Le fichier d'export existe déjà ; passez explicitement `overwrite=true` ou choisissez un autre chemin. |

---

### **6. Raccourcis clavier**

| Raccourci | Action |
|---|---|
| `Ctrl + Shift + A` | Ouvrir ou mettre au premier plan la fenêtre du Chat IA intégré |
| `Ctrl + Shift + S` | Ouvrir **Settings** (**AI Settings** & **Local MCP Server**) |
| `Enter` | Envoyer le message |
| `Shift + Enter` | Insérer un saut de ligne |
