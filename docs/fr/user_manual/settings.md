## **Paramètres et préférences (`Settings`)**

Ouvrez le menu **Settings** via l'icône d'engrenage dans la barre d'outils principale (ou appuyez sur `Ctrl + Shift + S`). Vous pouvez également cliquer sur **About SPECTROview** dans la barre de menu supérieure pour accéder directement à la section **About**.

<div align="center">
  <img src="../../assets/user_manual/Settings/settings.png" alt="Panneau Settings" width="820"><br>
</div>

<br>

Le panneau `Settings Panel` propose une interface moderne à deux volets avec filtrage instantané par recherche :

- **Barre latérale gauche** :
  - **Barre de recherche** : Saisissez n'importe quel mot-clé (par exemple `working folder`, `theme`, `language`, `langue`, `tolerance`, `loss`, `mcp`, `python`, `citation`) pour filtrer instantanément la liste de navigation et surligner les options correspondantes sur la page avec défilement automatique.
  - **Onglets de navigation** :
    1. **General** — Dossier de travail SPECTROview (`Working Folder`), thème de l'interface, langue de l'interface, sauvegarde/restauration portable de la configuration et préférences de mise à jour.
    2. **Fit Settings** — Paramètres de convergence de l'optimiseur, fonction de perte robuste, polarité des pics et limites globales des pics (avec icône dédiée à l'ajustement de courbes).
    3. **AI Settings** — Identifiants des fournisseurs LLM, test de connexion et serveur MCP local.
    4. **AI Skills** — Consulter, créer, importer (dossier/ZIP), modifier, activer/désactiver et supprimer vos compétences IA et bases de référence.
    5. **STT** — Gérer les modèles locaux de reconnaissance vocale **TinyASR** (`Anglais`, `Français`), le dossier de stockage (`stt_model/`) et la langue de dictée par défaut.
    6. **About** — Version de l'application, numéro de build, environnement Python, versions des dépendances d'exécution, documentation et citation.
- **Zone de contenu droite** : Affiche toutes les options de l'onglet sélectionné. Tous les textes informatifs, détails d'environnement et citations peuvent être sélectionnés à la souris pour être copiés facilement.
- **Pied de page** : Affiche la version de l'application ainsi que les boutons standard **Save** et **Cancel**.

> **Synchronisation du thème** : Le **thème de l'interface** peut être sélectionné soit dans l'onglet **General** (`Modern Dark`, `Modern Gray`, `Modern Light`, `Classic Dark` ou `Classic Light`), soit directement via le bouton **Theme** de la barre de menus supérieure. Les deux sélecteurs sont synchronisés en temps réel.

---

### **1. Dossier de travail SPECTROview et préférences** *(onglet General)*

Définissez un dossier racine unique pour l'ensemble des modèles, profils de pics, recettes, styles, historiques de discussion IA, modèles STT locaux et sauvegardes de configuration de SPECTROview. Lors de sa définition, huit sous-dossiers et un fichier de configuration portable y sont créés automatiquement :

| Sous-dossier / Fichier | Contenu |
|------------------|----------|
| `fit_model/` | Modèles d'ajustement personnalisés (JSON). `Fit Model Builder` scanne ce dossier et liste chaque modèle pour une réutilisation en un clic. |
| `peak_profile/` | Profils personnalisés de limites globales des pics (JSON) enregistrant `maxshift`, `minfwhm` et `maxfwhm` par technique. |
| `plot_recipe/` | Recettes de tracé (*Plot Recipes*) — ensembles sauvegardés de configurations complètes (liaisons de données + style) pour l'espace `Graphs`. |
| `plot_style/` | Modèles de style (*Style Templates*) — styles d'apparence uniquement applicables à n'importe quel graphique existant. |
| `ai_chat_history/` | Journaux de conversations IA (JSON). Les échanges y sont enregistrés automatiquement. |
| `skills/` | Compétences IA personnalisées (`SKILL.md`, `references/`, `data/`). Préservées lors des mises à jour. |
| `stt_model/` | Modèles locaux **TinyASR** INT4 ONNX de reconnaissance vocale (non inclus dans les installateurs). |
| `template/` | Modèles généraux de tracés et d'espaces de travail. |
| `config.json` | Sauvegarde portable de la configuration. Les paramètres non confidentiels de l'application y sont reflétés. |

- Cliquez sur **Browse** pour sélectionner un dossier, ou saisissez directement le chemin.
- Cliquez sur **Open** pour ouvrir directement le dossier configuré dans l'**Explorateur Windows** ou le **Finder macOS** en un clic.

> **Sécurité des identifiants** : Les clés API des fournisseurs d'IA saisies dans Settings sont stockées dans le magasin privé de configuration par utilisateur de votre système d'exploitation (`QSettings` sous un espace de noms interne obfusqué) sous Windows, macOS et Linux, et sont strictement exclues des sauvegardes `config.json`. Cela évite les fenêtres répétées du Trousseau / KWallet tout en empêchant la fuite accidentelle d'identifiants sensibles si vous partagez ou versionnez votre dossier de travail.
>
> **Sauvegarde et migration vers un autre PC** : Si vous changez d'ordinateur ou souhaitez effectuer une sauvegarde, copiez simplement ce seul dossier de travail sur le nouvel appareil. Dans le panneau Settings de SPECTROview sur la nouvelle machine, faites pointer **SPECTROview Working Folder** vers ce dossier : tous vos modèles d'ajustement, recettes, styles, historiques IA et la configuration (`config.json`) seront restaurés automatiquement !
>
> Vous pouvez également utiliser les boutons **Export Config...** et **Restore Config...** à tout moment pour exporter ou restaurer les réglages via un fichier JSON autonome.

#### **Thème de l'interface**

- **Theme** : Choisissez entre **Modern Dark**, **Modern Gray** (par défaut), **Modern Light**, **Classic Dark** ou **Classic Light**. Le choix met immédiatement à jour le thème actif et reste synchronisé avec le bouton de la barre de menus supérieure. L'arrière-plan du canevas des graphiques est indépendant du thème de l'interface et utilise par défaut **Light** ; vous pouvez le basculer entre **Light**, **Gray** et **Dark** à tout moment via le sélecteur **Plot background** dans la barre `View Options` sous le canevas des spectres (votre choix est conservé entre les sessions).

#### **Langue de l'interface**

- **Language** : Choisissez entre **English** (par défaut), **Français**, **简体中文** (chinois simplifié), **Deutsch** (allemand) et **Русский** (russe). Le changement s'applique **instantanément à toute l'application** — menus, espaces de travail, visionneuses, boîtes de dialogue, libellés de graphiques scientifiques et panneau de discussion IA — sans redémarrage. Cliquer sur **Cancel** (*Annuler*) rétablit automatiquement la langue précédemment enregistrée. Le choix est persisté entre les sessions via `QSettings` et `config.json`, et le bouton **Open User Manual** (*Ouvrir le manuel utilisateur*) ouvre la version correspondante de la documentation (`/user_manual/` en anglais, `/fr/user_manual/` en français, `/de/user_manual/` en allemand, `/ru/user_manual/` en russe et `/zh/user_manual/` en chinois simplifié).

#### **Mises à jour de l'application**

- **Check for updates automatically on application startup** : Lorsqu'elle est cochée (par défaut), SPECTROview interroge périodiquement GitHub Releases en arrière-plan au démarrage (avec mise en cache HTTP `ETag`) en tenant compte de votre type d'installation (`pip`, installateur Windows, ZIP portable, DMG macOS, AppImage Linux ou `.deb`).
- **Include pre-release / release candidate builds** : Lorsqu'elle est cochée, les vérifications incluent également les préversions (telles que `-rc.1` ou `-beta`). Désactivée par défaut afin que la majorité des utilisateurs ne reçoivent que les versions stables.
- **Show What's New highlights after updates** : Lorsqu'elle est cochée (par défaut), SPECTROview affiche une seule fois la fenêtre des **Nouveautés** (*What's New*) après une mise à jour vers une version plus récente.

---

### **2. Paramètres de convergence d'ajustement** *(onglet Fit Settings)*

Ces paramètres contrôlent le comportement du **moteur Vectorized Batch Fit (`VBF`)** — l'optimiseur mathématique qui ajuste vos spectres. Les modifier influe directement sur la vitesse de calcul, la précision et la convergence.

- **Reset to Default** : Cliquez sur le bouton **Reset all fit settings to default** en haut de l'onglet pour restaurer instantanément tous les paramètres de convergence et limites globales de pics à leurs valeurs d'usine.

| Paramètre | Clé | Défaut | Plage | Description et comportement |
|-----------|-----|--------|-------|------------------------------|
| **Maximum Iterations** | `max_ite` | 200 | 10 – 10 000 | Nombre maximal d'itérations de Levenberg-Marquardt par spectre.<br>• **Faible (50–100)** : Ajustement plus rapide pour les aperçus.<br>• **Élevé (200+)** : Meilleure convergence pour les spectres complexes. |
| **x-tolerance** | `xtol` | $1 \times 10^{-4}$ | $1 \times 10^{-10}$ – $1.0$ | Tolérance relative sur le pas des paramètres. La convergence requiert :<br> $\operatorname{mean}(\lvert \delta p \rvert / \lvert p \rvert) < \mathrm{xtol}$ |
| **f-tolerance** | `ftol` | $1 \times 10^{-4}$ | $1 \times 10^{-10}$ – $1.0$ | Tolérance relative sur la fonction de coût. La convergence requiert :<br> $\lvert \mathrm{cost}_n - \mathrm{cost}_{n-1} \rvert / \lvert \mathrm{cost}_n \rvert < \mathrm{ftol}$ |
| **Noise Threshold Coefficient** | `coef_noise` | 0.0 | 0.0 – 10.0 | Multiplicateur du niveau de bruit estimé automatiquement (`coef_noise` × amplitude de bruit estimée). Masque les données bruitées et supprime les pics fantômes.<br>• **0.0** : Désactivé (par défaut)<br>• **0.5–1.0** : Conservateur<br>• **1.0–2.0** : Modéré<br>• **3.0+** : Agressif<br><br>*Remarque : Vous pouvez consulter le niveau de bruit affiché dans la barre d'outils ou activer la case « Show noise level » dans les `View Options` de `SpectraViewer` pour visualiser ce seuil directement sur le tracé.* |
| **Loss Function** | `loss` | `linear` | `linear`, `soft_l1`, `huber` | Fonction de perte robuste pour résister aux points aberrants (rayons cosmiques, artefacts aigus).<br>• **linear** : Moindres carrés standard $\rho(z) = z$ (par défaut).<br>• **soft_l1** : Approximation $L_1$ lisse $\rho(z) = 2(\sqrt{1+z}-1)$, robuste aux pics parasites intenses sans masquage manuel.<br>• **huber** : Perte de Huber ($\rho(z) = z$ pour $z \le 1$, $2\sqrt{z}-1$ sinon), quadratique pour les points valides et linéaire au-delà de `f_scale`. |
| **Loss Scale** | `f_scale` | 1.0 | 0.01 – 100.0 | Échelle de marge séparant les points valides des points aberrants pour les fonctions robustes. Les résidus sont mis à l'échelle comme $(r / f_{\text{scale}})$ avant d'évaluer $\rho'(z)$. |
| **Fit Negative Values** | `fit_negative` | Décochée | - | Lorsqu'elle est cochée, les intensités négatives (pics d'absorption ou inversés) participent à l'ajustement. Lorsqu'elle est décochée, un poids nul leur est attribué. |

> **Remarque** : Un spectre n'est considéré comme convergé que lorsque les deux critères `xtol` et `ftol` sont satisfaits **simultanément**.
>
> **Ordre de composition des poids** : Les exclusions strictes (`fit_negative` et le plancher de bruit `coef_noise`) sont évaluées en premier pour affecter un poids nul aux points exclus. Pour les points actifs, la pondération robuste (`soft_l1` ou `huber`) est appliquée en second afin d'atténuer progressivement les résidus aberrants par moindres carrés itérativement repondérés (IRLS).

---

### **3. Limites globales des pics** *(onglet Fit Settings)*

Ces paramètres définissent des **conditions aux limites absolues** appliquées globalement à tous les pics dans l'application. Lorsque vous ajoutez un pic à un modèle d'ajustement, ces limites initialisent automatiquement ses bornes de paramètres. Vous pouvez ouvrir directement cette section depuis le groupe `Peaks` de `Fit Model Builder` via le bouton engrenage.

- **Peak Profile** : Basculez entre les préréglages intégrés (**Raman (cm⁻¹)**, **PL (eV)**, **PL (nm)**, **XRD (°)**) ou vos propres profils personnalisés. Changer de profil met également à jour automatiquement le libellé de l'axe X de `SpectraViewer` pour correspondre à l'unité du profil (avec aperçu en direct dans les paramètres et restauration automatique en cas d'annulation).
- **Enregistrer / Supprimer un profil** : Cliquez sur l'icône d'enregistrement à côté du sélecteur **Peak profile** pour sauvegarder les valeurs actuelles (`Max peak shift`, `Min peak FWHM`, `Max peak FWHM`, `Default peak FWHM`) sous un nom personnalisé dans `<Dossier de travail>/peak_profile/`. Sélectionnez un profil personnalisé et cliquez sur la corbeille pour le supprimer. Modifier manuellement une limite bascule le sélecteur sur **Custom**.

> **Remarque** : Vous pouvez cocher l'option « Limits » sous `PeakTable` pour afficher les bornes effectives de chaque pic.

| Limite | Défaut | Plage | Description et contrainte |
|-------|---------|-------|--------------------------|
| **Max Peak Shift** | 20 | 0 – 10 000 | Déplacement maximal autorisé pour le centre d'un pic (`x0`) par rapport à sa valeur initiale.<br>$x_0 - \mathrm{maxshift} \le x_0^{\mathrm{fitted}} \le x_0 + \mathrm{maxshift}$ |
| **Min Peak FWHM** | 0.1 | 0.0001 – 10 000 | Largeur à mi-hauteur minimale autorisée (`FWHM`). Empêche les pics de s'effondrer en fonctions de Dirac. |
| **Max Peak FWHM** | 200 | 0.001 – 10 000 | Largeur à mi-hauteur maximale autorisée (`FWHM`). Empêche les pics de s'étaler en lignes de base plates. |
| **Default Peak FWHM** | 5.0 | 0.0001 – 10 000 | `FWHM` initiale attribuée lors de l'ajout d'un pic par clic dans `SpectraViewer` (ex. `5.0` pour Raman, `0.05` pour PL (eV)). |

---

### **4. Paramètres IA** *(onglet AI Settings)*

L'onglet **AI Settings** configure à la fois le **Chat IA intégré** et le **Serveur MCP local** pour les harnais IA externes (voir [Chat IA](ai_chat.md) et [Outils MCP](mcp_tools.md)). Rien n'y est obligatoire pour utiliser le reste de SPECTROview.

#### **Clés API**

Les champs correspondant à un point d'accès **Custom** (compatible OpenAI) sont affichés par défaut :

| Champ | Description |
|-------|-------------|
| **Custom API Key** | Clé API de votre serveur personnalisé ou interne. |
| **Base URL** | URL racine compatible OpenAI du serveur (par exemple `https://host/v1`). |
| **Model Name** | Liste de noms de modèles séparés par des virgules (par exemple `model-a, model-b`). Ces noms alimentent la liste déroulante du panneau de chat — pratique pour les serveurs qui ne proposent pas d'API de listage des modèles. |
| **Display Label** | Libellé affiché dans l'éditeur de discussion IA pour ce point d'accès personnalisé. |

Les clés des fournisseurs cloud intégrés sont regroupées dans la section repliable **▸ Other cloud providers** (cliquez pour déplier) : **OpenAI**, **Anthropic**, **Gemini**, **DeepSeek** et **Mistral**. Toutes les clés sont stockées de manière masquée et conservées entre les sessions.

- **Test Connection** : Sélectionnez n'importe quel fournisseur dans la liste et cliquez sur **Test Connection** pour vérifier la disponibilité du point d'accès, les identifiants et la connectivité réseau sans enregistrer.

> **Où vos clés sont stockées** : Les clés API sont enregistrées dans le magasin de paramètres par utilisateur de votre système d'exploitation (obfusqué sous `_credentials/`) — le Registre
> (`HKEY_CURRENT_USER\Software\CEA-Leti\SPECTROview`) sous Windows,
> `~/Library/Preferences` sous macOS, ou `~/.config/CEA-Leti/SPECTROview.conf` sous Linux.
> Elles ne sont **jamais** écrites dans un fichier du dossier de projet SPECTROview,
> ne sont pas incluses dans les exports d'espace de travail ou sauvegardes de configuration, et ne peuvent pas être
> ajoutées par erreur à un dépôt Git.

#### **Comportement de l'agent IA**

Contrôlez le nombre maximal d'étapes séquentielles d'appel d'outils que le **Chat IA intégré** peut exécuter par requête utilisateur. Les modifications prennent effet immédiatement après avoir cliqué sur **Save**.

| Champ | Défaut | Description |
|---|---|---|
| **Max agent turns** | 200 | Nombre maximal d'itérations d'appel d'outils par requête (50–1000). Augmentez cette valeur pour les flux multi-plaquettes ou multi-étapes complexes d'ajustement et de tracé. |

#### **Serveur MCP local**

N'activez cette option que lorsqu'un client MCP de confiance exécuté sur la même machine doit accéder à la session SPECTROview en cours. Le point d'accès par défaut est `http://127.0.0.1:8765/mcp` et démarre dès que vous cliquez sur **Save**.

| Champ | Défaut | Description |
|---|---|---|
| **Enable local MCP endpoint** | Désactivé | Démarre ou arrête le serveur MCP intégré. |
| **Port** | 8765 | Port HTTP Streamable local (1024–65535). Choisissez-en un autre si ce port est occupé. |

L'adresse d'écoute est strictement fixée sur localhost (`127.0.0.1`) ; le serveur n'est pas exposé sur le réseau local ni sur Internet. Laissez SPECTROview ouvert pendant que le client est connecté. Voir [Connecter des harnais IA externes (MCP)](mcp_tools.md#3-connecter-des-harnais-ia-externes) pour des exemples de configuration prêts à l'emploi.

---

### **5. Compétences IA** *(onglet AI Skills)*

L'onglet **AI Skills** gère les protocoles scientifiques modulaires, les conventions de laboratoire et les bases de référence utilisés par le **Chat IA** et les clients **MCP** connectés (voir [Compétences IA](ai_skills.md) pour les guides et exemples) :

- **Barre de dossier** : affiche `<Dossier de travail>/skills/` avec les boutons **Open Folder** et **Reload** (ou **Configure Working Folder…** si aucun dossier n'est encore défini).
- **Barre d'actions** : créez une compétence à partir de 4 modèles (**New Skill**), installez des paquets locaux validés (**Import Folder…**, **Import ZIP…**), modifiez (**Edit**) vos compétences, dupliquez une compétence intégrée ou utilisateur en copie modifiable (**Customize Copy**) ou supprimez (**Delete**) une compétence utilisateur.
- **Tableau et inspecteur** : activez ou désactivez chaque compétence via la case **Active** sans redémarrer, filtrez par mot-clé ou source (*All*, *Built-in*, *User*), et prévisualisez `SKILL.md`, `references/*` et `data/*` directement dans **Settings**.

---

### **6. Reconnaissance vocale (STT)** *(onglet STT)*

L'onglet **STT** gère la dictée vocale entièrement locale et hors ligne pour le **Chat IA**, propulsée exclusivement par **TinyASR** (modèles ONNX quantifiés INT4 exécutés sur CPU via `onnxruntime`) :

- **Dossier des modèles STT** : affiche `<Dossier de travail>/stt_model/` avec les boutons **Open Folder** (crée le dossier s'il n'existe pas) et **Reload**. Les modèles ne sont jamais inclus dans les installateurs SPECTROview.
- **Préférences de dictée** : choisissez la langue par défaut (**Anglais** ou **Français**, synchronisée avec **EN / FR** dans le Chat IA) et réglez la **Pause de silence** (`0,3–3,0 s`, défaut `0,8 s`) déclenchant la transcription incrémentale automatique.
- **Modèles TinyASR disponibles** : téléchargez, suivez la progression, annulez, réparez ou supprimez les packs officiels TinyASR INT4 ONNX depuis Hugging Face (`istupakov/tinyasr-onnx`, convertis depuis `TelegramMessenger/TinyASR`). Cliquez sur **Copy HF Link** sur une carte modèle pour copier son URL Hugging Face dans le presse-papiers et vérifier les fichiers avant le téléchargement :

  | Langue | Pack | Taille approx. | Fichiers téléchargés |
  |---|---|---|---|
  | **Anglais** | `en-ru-uk` | ~46,1 Mo | `config.json`, `tokens.json`, `encoder.int4.onnx`, `decoder.int4.onnx`, `joiner.int4.onnx` |
  | **Français** | `fr-de` | ~45,1 Mo | `config.json`, `tokens.json`, `encoder.int4.onnx`, `decoder.int4.onnx`, `joiner.int4.onnx` |

- **Hors ligne et privé** : une fois installé et validé, le modèle fonctionne 100 % localement sur CPU sans appel réseau ni GPU.

---

### **7. À propos et environnement** *(onglet About)*

L'onglet **About** fournit des informations complètes d'exécution et de référence :

- **Détails de l'application** : Logo officiel SPECTROview, titre, numéro de version actuel (ex. `Version 27.1.1`) et numéro de build (ex. `Dev` ou l'identifiant de build).
- **Environnement et dépendances** : Détecte automatiquement le mode d'exécution et de packaging (`Python Package (.whl / local)`, `Windows Installer (Velopack)`, `Windows Portable`, `macOS Application (.app)`, `Linux AppImage` ou `Linux Debian Package (.deb)`) et affiche les versions des dépendances :

  - **Versions autonomes (*Standalone*)** : Affichent l'instantané figé des dépendances enregistré lors du packaging, ainsi que les informations sur Python intégré et le système hôte/de build.
  - **Paquet installé (`.whl` / `pip` / Dev)** : Inspecte dynamiquement les versions actives dans l'environnement Python local.
  - Répertorie `PySide6` (avec la version du runtime Qt), la pile TLS et sécurité (`certifi`, `truststore`), la pile scientifique (`numpy`, `scipy`, `matplotlib`, `pandas`, `pybaselines`), les moteurs d'export (`openpyxl`, `pyarrow`), les extensions UI (`superqt`) et les SDK IA.
- **Check for Updates** : Action directe pour vérifier la disponibilité de nouvelles versions sur GitHub Releases.
- **What's New & Setup Guide** : Permet de rouvrir à tout moment les **Nouveautés** de la version actuelle ou le **Guide d'installation** en 5 étapes.
- **Citation de l'article** : La référence officielle de l'article évalué par les pairs dans *SoftwareX* avec son DOI, accompagnée d'un bouton **Copy** pour la copier instantanément dans le presse-papiers.
- **Licence** : Affiche la mention de droits d'auteur avec des liens en ligne vers la licence `GPL-3.0-or-later` et **Third-Party Notices** (`THIRD_PARTY_LICENSES.txt` sur GitHub et inclus dans les installateurs).

#### **Licence et FAQ industrielle / académique**

SPECTROview est distribué sous licence **`GPL-3.0-or-later`**. Le texte intégral de la licence et les attributions de tiers sont inclus dans chaque paquet Python et installateur bureautique (`LICENSE` et `THIRD_PARTY_LICENSES.txt`) :

- **Usage industriel interne** : L'utilisation interne de SPECTROview au sein d'une entreprise, d'une salle blanche ou d'un laboratoire — y compris les modifications privées non distribuées à l'extérieur — est totalement libre selon la section 2 de la GPL-3.0 et n'impose **aucune** divulgation de code source.
- **Données confidentielles et résultats** : Vos spectres, cartographies wafer, tableaux d'ajustement, exports CSV/Excel et figures sont des sorties du programme et ne sont **jamais** soumis à la GPL-3.0.
- **Recherche académique et enseignement** : Libre d'utilisation pour la recherche, les publications et la formation. La citation de l'article *SoftwareX* est encouragée en tant qu'usage scientifique, sans être une condition de licence.
- **Redistribution et intégration propriétaire** : La redistribution de versions modifiées ou l'intégration dans un produit commercial fermé doit respecter la GPL-3.0 (ou faire l'objet d'un accord commercial distinct auprès de CEA-MetroCarac).
