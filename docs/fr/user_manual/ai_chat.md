## **Chat IA**

SPECTROview intègre une couche d'IA **optionnelle** qui vous permet de piloter **Spectra**, **Maps** et **Graphs** en langage naturel plutôt que par des clics répétitifs ou des scripts personnalisés. Elle repose sur trois briques complémentaires :

1. **Chat IA** (cette page) — une fenêtre autonome (`Ctrl + Shift + A`) connectée à un LLM local (Ollama) ou cloud.
2. **[Outils MCP](mcp_tools.md)** — **74 outils natifs**, **11 ressources en lecture seule** et **3 invites de flux de travail** partagés par le Chat IA et les harnais IA externes (`http://127.0.0.1:8765/mcp`).
3. **[Compétences IA](ai_skills.md)** — des protocoles scientifiques, bases de données de référence et flux de travail réutilisables (intégrés ou personnalisés) qui guident l'usage des outils MCP.

```mermaid
flowchart LR
    USER["Vous (langage naturel)"] --> CHAT["Chat IA<br/>(Ctrl+Shift+A · Ollama / LLM cloud)"]
    EXT["Harnais IA externes<br/>(Claude · Cursor · VS Code)"] --> MCP
    CHAT --> SKILLS["Compétences IA<br/>(Intégrées + Utilisateur)"]
    SKILLS --> MCP["Outils MCP unifiés<br/>(74 outils · 11 ressources · 3 invites)"]
    MCP --> SPEC["Spectra<br/>(chargement, prétraitement, fit)"]
    MCP --> MAPS["Maps<br/>(2D/wafer/Line Profile, fit VBF batch)"]
    MCP --> GRAPHS["Graphs<br/>(20 styles, préréglages, export)"]
```

!!! note "Fonctionnalité optionnelle"
    Le Chat IA, le serveur MCP local et les compétences IA sont entièrement optionnels. SPECTROview fonctionne exactement de la même manière sans fournisseur LLM ni serveur MCP actif.

<div align="center">
  <img src="../../assets/user_manual/AI-agent/demo_ai_agent.gif" alt="AI Chat Agent demo" width="900"><br>
  <em>Interrogez SPECTROview en langage naturel pour inspecter des spectres, lancer des ajustements par lots, consulter vos bases de référence et produire des graphiques prêts pour la publication.</em>
</div>

---

### **1. Ouvrir le Chat IA**

- Cliquez sur le bouton **AI Chat Agent** à droite de la barre de menus supérieure (juste avant **Check for updates**).
- Ou appuyez sur **`Ctrl + Shift + A`**.

Le chat s'ouvre dans une fenêtre indépendante que vous pouvez redimensionner librement ou déplacer sur un second écran. S'il est déjà ouvert ou réduit, le raccourci le ramène au premier plan.

---

### **2. Ce que le Chat IA peut faire**

Le Chat IA appelle directement les moteurs natifs de SPECTROview via les outils MCP — sans duplication d'algorithmes ni aller-retour manuel CSV/Excel :

| Domaine | Capacités |
|---|---|
| **Jeux de données et espaces** | Charger des spectres, cartes 2D/wafer/`Line Profile`, DataFrames et archives natives (`.spectra`, `.maps`, `.graphs`, `.wdf`, `.spc`, `.l6s`/`.l6m`, `.ngs`/`.ngc`, `.txt`, `.csv`, `.dat`, `.xlsx`) ; inspecter formes, plages et métadonnées ; changer d'espace ; extraire des ROI ; enregistrer et exporter. |
| **Prétraitement** | Recadrer, normaliser, calibrer l'axe X sur le pic Si (`520,7 cm⁻¹`), configurer et soustraire les **7 modes de ligne de base** (`arpls`, `airpls`, `asls`, `modpoly`, `sonneveld_vesser`, `Linear` auto-ancré, `Polynomial`), puis réinitialiser proprement. |
| **Détection de pics et ajustement VBF** | Détection adaptative au bruit sur toute la plage ou par fenêtre (avec scan `p95` sur les cartes) ; configuration des **8 modèles VBF** (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`) ; modèles JSON ; fits simples ou par lots avec avertissements `fit_quality` ; transfert **en mémoire** vers **Graphs**. |
| **Analyse, MVA et calculateurs** | Filtrer et agréger les DataFrames ; exécuter **PCA** et **NMF** natifs ; calculer 8 métriques spectrales ; générer des cartes thermiques isolées par wafer avec statistiques `Zone`/`Quadrant` ; extraire des profils spatiaux ; utiliser les 4 calculateurs (`spot_size`, `penetration_depth`, `absolute_units`, `raman_shift`). |
| **Espace Graphs natif et export** | Créer et personnaliser des graphiques dans les **20 styles natifs** (`point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`) et **10 préréglages de style** ; détecter automatiquement les diamètres wafer (`100`/`200`/`300` mm) ; annuler/rétablir ; exporter en `PNG`/`TIFF`/`SVG`/`PDF`/`EPS` (72–1200 DPI) et composer des figures multi-panneaux. |
| **Compétences IA personnalisées** | Activer automatiquement les compétences intégrées et utilisateur pertinentes (protocoles de fit, bases de référence, flux d'analyse) et interroger efficacement des bases CSV/JSON volumineuses à la demande. |

!!! tip "Aucun DataFrame Graphs requis pour démarrer"
    Vous n'avez **pas** besoin d'ajuster vos spectres manuellement ni d'exporter en CSV/Excel au préalable. Dès que des données sont chargées dans **Spectra** ou **Maps**, le Chat IA les inspecte, lance l'ajustement VBF, transfère les résultats en mémoire vers **Graphs** et génère les graphiques directement.

---

### **3. Fournisseurs pris en charge et configuration**

| Fournisseur | Description | Requis |
|---|---|---|
| **Ollama (local)** | 100 % local, privé, hors ligne | [Ollama](https://ollama.com) installé et démarré |
| **OpenAI** | GPT-4o, GPT-4o-mini et modèles compatibles | Clé API OpenAI |
| **DeepSeek** | Raisonnement et appels d'outils rapides et économiques | Clé API DeepSeek |
| **Gemini** | Modèles Google Gemini | Clé API Gemini |
| **Mistral** | Modèles Mistral AI | Clé API Mistral |
| **Anthropic** | Modèles Claude | Clé API Anthropic |
| **Custom** | Tout point d'accès compatible OpenAI (serveur interne/labo) | Base URL + clé API optionnelle |

!!! note "Confidentialité et stockage des clés"
    Les fournisseurs cloud comme DeepSeek, Gemini et Mistral réutilisent le paquet `openai` uniquement comme client HTTP — vos données sont envoyées exclusivement au fournisseur choisi. Pour les données confidentielles, configurez **Custom** avec un serveur auto-hébergé compatible OpenAI (tel que **vLLM** ou **llama.cpp** ; l'**URL de base** est obligatoire et la clé API est optionnelle) ou activez le **mode données confidentielles** (`SPECTROVIEW_CONFIDENTIAL_MODE=1`) pour restreindre le Chat IA à **Ollama** et **Custom**. La dictée vocale **TinyASR** intégrée fonctionne 100 % localement hors ligne et reste disponible en mode confidentiel. Les clés API sont stockées dans le magasin privé de votre OS (jamais dans les dossiers de projet ni dans `config.json`).

#### **Configurer un fournisseur**

1. Choisissez un fournisseur dans la liste déroulante de la **barre de saisie** en bas de la fenêtre.
2. Pour les fournisseurs cloud ou personnalisés, ouvrez **Settings** (`Ctrl + Shift + S` → **AI Settings**, voir [Paramètres](settings.md#4-parametres-ia-onglet-ai-settings)) :

   - Saisissez **Custom API Key**, **Base URL** (ex. `https://host/v1`), **Model Name(s)** et **Display Label** pour un serveur personnalisé.
   - Développez **▸ Other cloud providers** pour OpenAI, Anthropic, Gemini, DeepSeek ou Mistral.
   - Cliquez sur **Test Connection** pour vérifier l'accès et les identifiants avant d'enregistrer.

3. Sélectionnez un **Modèle** dans la liste (ou saisissez son identifiant) et cliquez sur **⟳** pour actualiser la liste.

---

### **4. Interface, modes d'exécution et historique**

- **Barre d'en-tête** : **Titre de conversation** modifiable, **Chat History**, **New Chat** et **Clear Chat**.
- **Fil coloré** : bleu (vos messages), vert (réponses IA avec Markdown, tableaux et équations), rouge (erreurs conservées sans effacer la progression). Les citations cliquables (ex. `Graph #2`) ouvrent directement l'espace **Graphs** et mettent la fenêtre au premier plan.
- **Activité d'outils repliable** : statut en direct (`Running…`, ✓ durée, erreur ou `Stopped`), tiroirs JSON extensibles et compteur de tokens lorsque le fournisseur le renvoie.
- **Zone de saisie** : champ multi-lignes auto-extensible (`Enter` pour envoyer, `Shift + Enter` pour un retour à la ligne), sélecteurs fournisseur/modèle, dictée vocale locale **TinyASR** (sélecteur **EN / FR** + bouton **🎤** ; modèles gérés dans **Paramètres → STT**) et **Send ▶ / Stop ■**.

#### **Dictée vocale locale (TinyASR)**

1. Ouvrez **Paramètres → STT** et téléchargez le modèle TinyASR INT4 **Anglais** (`en-ru-uk`, ~46,1 Mo) et/ou **Français** (`fr-de`, ~45,1 Mo).
2. Dans la zone de saisie du Chat IA, choisissez **EN** ou **FR** puis cliquez sur **🎤** pour démarrer la dictée en direct. Une **forme d'onde audio en temps réel** apparaît dans la zone de saisie pour visualiser la parole et les silences.
3. Le texte reconnu **s'affiche progressivement pendant que vous parlez** (aperçu glissant), puis à chaque courte pause (par défaut **0,8 s**, réglable dans **Paramètres → STT**) TinyASR finalise le segment en arrière-plan sans bloquer l'interface ni écraser vos modifications manuelles.
4. Cliquez sur **■** (ou **🎤**) à tout moment pour arrêter l'enregistrement. Le dernier segment est traité dans l'ordre avant de revenir au mode normal, sans envoyer le message automatiquement.
5. Si le modèle sélectionné est absent, le Chat IA affiche une carte intégrée avec un bouton **Ouvrir les paramètres STT**. En cas d'échec ou d'absence de parole détectée, vérifiez l'autorisation microphone dans votre système et actualisez l'état via **Reload** dans **Paramètres → STT**.
- **Historique** : recherche instantanée, section **PINNED** et groupes chronologiques, renommage/duplication/suppression, sauvegardé dans `<Dossier de travail>/ai_chat_history/`.

#### **Modes d'exécution et réglages clés**

- **Mode complet (par défaut pour le cloud et les grands modèles locaux)** : expose le prompt complet optimisé pour le cache, les **Compétences IA** à chargement progressif (jusqu'à 2 guides préchargés plus un index compact sur une ligne pour les compétences utilisateur) et la sélection d'outils adaptée à l'espace actif.
- **Mode petit modèle automatique** : pour les modèles Ollama locaux de moins d'environ 10B paramètres (ex. `qwen2.5-coder:7b`, `gemma3:4b`), bascule automatiquement vers un prompt compact et un `num_ctx` ajusté, sans auto-injection des compétences.
- **Limite de tours d'agent** : **200** tours séquentiels par défaut (réglable de **50** à **1000** dans **Settings → AI Settings → AI Agent Behavior**).

---

### **5. Exemples pratiques**

#### **Ajustement multi-wafer et visualisation**

> Analyse tous les jeux hyperspectraux Raman MoS₂ chargés sur les différents wafers. Identifie les modes E¹₂g et A₁g, configure les modèles d'ajustement, lance le fit par lots, compare statistiquement les paramètres et génère cartes wafer, box plots par Zone, nuage de corrélation et histogramme R² dans Graphs.

#### **Diagnostic d'un spectre unique**

> Détecte les principaux pics Raman entre 330 et 490 cm⁻¹ dans le spectre actif, configure une baseline Linear et des pics Lorentzian, lance le fit et rapporte centres, FWHM, aires, R² et avertissements de qualité.

#### **Utiliser une compétence IA personnalisée**

> Ajuste le spectre Raman MoS₂ avec mon protocole d'ajustement optimisé, puis compare les pics mesurés avec ma base de référence Raman en mettant en évidence tout décalage de contrainte ou de dopage.

#### **Inspection d'un matériau inconnu**

> Inspecte tous les spectres chargés, liste les pics les plus intenses et plages spectrales, sépare les observations des hypothèses et demande-moi confirmation du matériau avant tout ajustement par lots.

#### **Analyse multivariée et profils spatiaux**

> Lance une PCA à 3 composantes sur la carte wafer active, envoie les scores vers Graphs, puis extrais un profil horizontal à Y = 0 pour la position du pic principal et trace-le.

#### **Suivi multi-tours**

> **Vous :** Affiche les lignes où fwhm_Si > 5 et R2 > 0.95.
>
> **IA :** 42 lignes correspondantes trouvées…
>
> **Vous :** Trace Slot en fonction de center_Si en nuage de points et ajoute un histogramme de fwhm_Si pour ces lignes.

---

### **6. Raccourcis et dépannage**

| Raccourci | Action |
|---|---|
| `Ctrl + Shift + A` | Ouvrir ou focaliser le Chat IA |
| `Ctrl + Shift + S` | Ouvrir les paramètres (**AI Settings** & **AI Skills**) |
| `Enter` / `Shift + Enter` | Envoyer le message / insérer un saut de ligne |

| Symptôme | Cause et solution |
|---|---|
| **« Connection error. »** | Vérifiez que **Base URL** pointe vers la racine de l'API (ex. `https://host/v1` et non `.../chat/completions`), vérifiez le VPN/réseau, et définissez `SSL_CERT_FILE` vers votre certificat `.pem` pour une autorité privée. |
| **Sortie d'outil vide ou tronquée sous Ollama** | Augmentez `num_ctx` dans Ollama ou choisissez un modèle compatible tool-calling. |
| **L'agent s'arrête en cours de flux** | Augmentez **Max agent turns** dans **Settings → AI Settings → AI Agent Behavior**. |
| **Piloter depuis un client externe ?** | Consultez [Outils MCP](mcp_tools.md) pour activer le serveur MCP local. |
