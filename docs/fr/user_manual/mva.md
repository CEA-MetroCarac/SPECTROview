## **Analyse multivariée (MVA)**

**SPECTROview** intègre des outils d'Analyse Multivariée (MVA), facilement accessibles depuis l'onglet dédié **Multivariate Analysis (MVA)** disponible aussi bien dans l'espace `Spectra` que dans l'espace `Maps`.

> **Remarque** : `CLS` (par défaut) fonctionne dès 1 spectre actif (`N >= 1`) avec au moins un spectre de référence activé, tandis que les algorithmes `PCA` et `NMF` nécessitent au minimum 2 spectres actifs pour s'exécuter.

### **1. Algorithmes pris en charge**

#### **1.1. Moindres carrés classiques (`CLS`)**

Méthode supervisée d'ajustement de mélange quantifiant la contribution de spectres de référence purs connus (*loadings*) dans chaque spectre mesuré, avec ligne de base polynomiale ajustée simultanément en option (Extended CLS / E-CLS).

- **Spectres de référence (`Loadings`)** : Ajoutez un ou plusieurs spectres purs via :
  - **+ Add selected spectra** : ajoute le ou les spectres actuellement sélectionnés et affichés dans `Spectra Viewer`. Lorsque **Average selected spectra** est activé dans le visualiseur, le spectre moyen est ajouté comme une référence unique.
  - **Load Files...** *(icône d'ouverture de fichier)* : charge des fichiers spectraux externes depuis le disque via `m_io` (TXT, CSV, WDF, SPC, L6S, NGS, DAT).
  - Un badge en direct de recouvrement et de **VIF** (*Variance Inflation Factor*) avertit si les références ne se recouvrent pas suffisamment ou présentent une forte colinéarité.
- **Paramètres CLS** *(de haut en bas)* :

  - **Plage spectrale** (boutons radio `Full overlap` / `Use Zoom`, par défaut : `Full overlap`) :
    - *Full overlap* : ajuste automatiquement sur l'intervalle spectral maximal partagé par les spectres cibles et toutes les références activées (sans extrapolation). Les champs `Min` et `Max` restent masqués pour garder le panneau compact.
    - *Use Zoom* : affiche les champs numériques `Min` et `Max` et copie les bornes actives de l'axe X du `Spectra Viewer`. Cliquez de nouveau sur **Use Zoom** après un nouveau zoom, ou ajustez `Min` et `Max` manuellement, pour isoler une bande précise ou exclure des zones bruitées.
  - **Ref. norm.** (normalisation des références, par défaut : `Max = 1`) : met à l'échelle chaque spectre de référence activé $L_k$ dans la plage d'ajustement *avant* la résolution de $y \approx \sum_k c_k L_k + b$ afin de rendre les scores comparables. Lorsque **Normalize scores (%)** est désactivé, les axes du graphique **Scores** affichent directement ces amplitudes $c_k$ : leur échelle numérique dépend donc directement de **Ref. norm.** et la dispersion radiale reflète les variations d'intensité globale, d'épaisseur ou de focalisation :
    - *Max = 1* *(par défaut)* : divise chaque référence par son intensité absolue maximale ($\max |L_k|$) dans la plage d'ajustement. Les scores expriment des contributions relatives en **hauteur de pic**.
    - *L2 Norm = 1* : normalise chaque référence à une norme euclidienne unitaire ($\|L_k\|_2 = 1$). Égalise l'énergie spectrale entre pics fins et bandes larges, offrant le meilleur **conditionnement numérique**.
    - *Area = 1* : divise chaque référence par son aire absolue intégrée ($\int |L_k(x)|\,dx$) sur la plage d'ajustement. Les scores reflètent des fractions en **intensité intégrée**, souvent préférables lorsque la quantité dépend de la surface des bandes.
    - *None (Raw)* : conserve les intensités brutes sans mise à l'échelle. À utiliser lorsque références et échantillons sont acquis dans des conditions identiques : un score de `1.0` correspond alors à l'intensité exacte du standard pur.
  - **Normalize scores (%)** (désactivé par défaut) : fermeture post-ajustement ($s_k(\%) = 100 \times c_k / \sum_j c_j$) qui élimine les variations d'intensité totale afin que les scores affichés somment à `100 %` par spectre (fractions de composition). La reconstruction spectrale, les résidus et la synthèse conservent toujours les amplitudes physiques réelles (`raw_scores`). Avec **2 références** ($K = 2$), chaque spectre vérifie $A(\%) + B(\%) = 100\%$, si bien que le nuage **Scores** 2D se projette mathématiquement sur la diagonale $B(\%) = 100 - A(\%)$ ; avec **3 références ou plus** ($K \ge 3$), les points occupent le triangle $A(\%) + B(\%) \le 100\%$. Laissez cette option désactivée pour inspecter intensité absolue et composition dans un nuage **Scores** à 2 composantes, et activez-la pour des cartes **Heatmap** `0–100 %` invariantes en intensité ou des fractions à 3 composantes ou plus.
  - **Non-negative scores (NNLS)** (activé par défaut) : contraint chaque contribution à rester non négative ($c_k \ge 0$) via les moindres carrés non négatifs afin de garantir des mélanges additifs physiquement valides. Désactivez cette option uniquement pour un ajustement OLS non contraint exploratoire.
  - **Single dominant component** (désactivé par défaut) : mode exclusif affectant chaque spectre à l'unique référence minimisant le résidu (tous les autres scores sont mis à `0`), utile pour cartographier les domaines purs.
  - **Simultaneous baseline** et **Ord** (`0–4`, activé par défaut, ordre `1`) : ajuste simultanément un fond polynomial de Legendre orthonormé pour chaque spectre (`0` = décalage constant, `1` = pente linéaire, `2` = courbure quadratique, `3–4` = dérive lisse d'ordre supérieur). Gardez **Ord** faible pour éviter d'absorber des bandes larges et désactivez cette option lorsque les spectres et références sont déjà corrigés de leur ligne de base.
- **Carte et synthèse** :
  - **Push to Map Viewer** *(dans `Maps`)* : fusionne les colonnes `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct` et `CLS_R2` dans le tableau des résultats de la carte afin de les afficher en cartes thermiques 2D/wafer dans `Map Viewer`.
  - **Sum Selected Components** / **Subtract Selected Components** : crée de façon non destructive un nouveau jeu de données dérivé contenant la somme reconstruite des composantes sélectionnées ou le résidu après leur soustraction.
- **Visualisations disponibles** : Tableau de bord récapitulatif (`Summary`), spectres de référence (`Loadings`), **Spectrum Fit** (superposition observé / somme / ligne de base / composantes avec résidu et navigation `◀ / ▶`), cartes thermiques spatiales 2D des composantes et erreurs d'ajustement, scores (`Scores`) et résidus (`Residuals`).

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_cls_spectrum_fit.png" alt="Spectrum Fit CLS d'un flocon MoS2 sur substrat Si" width="900"><br>
  <i><strong>Spectrum Fit</strong> CLS d'un pixel mixte MoS₂ sur Si issu de <code>examples/fit_benchmarking_data/2_MoS2_map.txt</code> avec deux références (<code>MoS2</code> en rouge, <code>Si</code> en vert) et ligne de base linéaire simultanée (<code>R² = 0.996</code>, <code>Δ(%) = 5.27%</code>).</i>
</div>

#### **1.2. Analyse en Composantes Principales — ACP (`PCA`)**

Procédure statistique qui transforme orthogonalement et réduit la dimensionnalité de jeux de données spectraux complexes, révélant les principaux axes de variance. L'implémentation repose sur la décomposition en valeurs singulières (SVD).

  - **Paramètres** :
    - *Components* (2–50, par défaut : `5`) : Nombre de composantes principales à conserver.
    - *Mean centering* (activé/désactivé) : Indique s'il faut soustraire le spectre moyen avant l'analyse. Activé par défaut.
  - **Visualisations disponibles** : Tableau de bord récapitulatif (`Summary`), diagramme d'éboulis (`Scree Plot` — variance expliquée), poids spectraux des composantes principales (`Loadings`), carte thermique spatiale 2D d'une composante (`Heatmap`), nuages de points des scores (`Scores`) et erreur de reconstruction résiduelle (`Residuals`).

#### **1.3. Factorisation par Matrices Non Négatives (`NMF`)**

Algorithme de décomposition puissant qui factorise les données spectrales en composantes additives distinctes et strictement positives, correspondant souvent à des espèces chimiques pures (*endmembers*).

  - **Paramètres** :
    - *Components* (2–50, par défaut : `5`) : Nombre de composantes non négatives à extraire.
    - *Max Iterations* (50–5000, par défaut : `500`) : Nombre maximal d'itérations de mise à jour.
    - *Tolerance* (par défaut : `1e-4`) : Seuil de convergence pour l'arrêt anticipé.
    - *Random Seed* (par défaut : `42`) : Graine aléatoire garantissant des résultats reproductibles.
  - **Visualisations disponibles** : Tableau de bord récapitulatif (`Summary`), poids spectraux des composantes (`Loadings`), carte thermique spatiale 2D (`Heatmap`), nuages de points des scores (`Scores`) et erreur de reconstruction résiduelle (`Residuals`).

> **Pourquoi la NMF n'a-t-elle pas de Scree Plot ?**  
> Contrairement à l'ACP (`PCA`), qui ordonne strictement des composantes orthogonales selon le maximum de variance qu'elles expliquent, la NMF recherche des composantes additives non orthogonales (*endmembers*) qui se combinent entre elles. Comme les composantes NMF ne sont ni orthogonales ni ordonnées séquentiellement par variance, il est impossible d'attribuer un pourcentage isolé de « variance expliquée » à chaque composante individuelle. Pour évaluer un modèle NMF, appuyez-vous sur le graphique **Residuals** afin de juger de la qualité de reconstruction et sur **Loadings** pour vérifier que les composantes correspondent à des spectres physiquement cohérents.

------

### **2. Interface utilisateur**

L'onglet **Multivariate Analysis (MVA)** repose sur une **disposition à deux panneaux** :

#### **2.1. Panneau gauche — Contrôles**

- **Sélection de la méthode** : Choisissez entre `CLS` (par défaut), `PCA` et `NMF` à l'aide des boutons radio.
- **Contrôles des paramètres** : Tous les paramètres réglables sont accessibles sous forme d'éléments graphiques interactifs (sélecteurs numériques, cases à cocher, table de références). Seuls les contrôles propres à la méthode sélectionnée sont affichés.
- **Bouton d'exécution** : Cliquez sur « ▶ Run Analysis » pour lancer l'analyse avec les paramètres courants (les grandes cartes s'exécutent automatiquement en arrière-plan). Cliquez sur le bouton adjacent **Réinit.** (**Reinit**) pour interrompre un calcul en cours et effacer explicitement les résultats MVA, graphiques, sélections et superpositions dans `Spectra Viewer` pour la carte active (les résultats MVA des autres cartes, les données chargées et vos références CLS sont conservés).
- **Export** : Envoyez les résultats (scores, avec coordonnées spatiales `(X, Y)` lorsqu'elles existent) vers l'espace `Graphs` pour une analyse plus poussée.

#### **2.2. Panneau droit — Onglets de graphiques**

Les résultats sont présentés dans plusieurs onglets, chacun disposant d'une barre de contrôle inférieure thématisée (réinitialisation/Home, Pan, Zoom, coordonnées en direct, copie dans le presse-papiers / `Ctrl + Click` données TSV et export de figure) :

| Onglet | CLS | PCA | NMF | Description |
|--------|-----|-----|-----|-------------|
| **Summary** | ✅ | ✅ | ✅ | Tableau de bord combiné affichant Spectrum Fit / erreurs d'ajustement [CLS], Scree [PCA], Loadings et Scores |
| **Spectrum Fit** | ✅ | - | - | Superposition spectre observé, somme reconstituée, ligne de base et composantes avec sous-graphe de résidu et navigation `◀ / ▶` |
| **Scree Plot** | - | ✅ | - | Histogramme de la variance expliquée par composante avec courbe cumulée |
| **Loadings** | ✅ | ✅ | ✅ | Profils spectraux des composantes ou références superposés sur l'axe des nombres d'onde |
| **Heatmap** | ✅ | ✅ | ✅ | Carte spatiale 2D des scores avec sélection par clic, `Ctrl + Click` et rectangle synchronisée avec `Map Viewer`, `Scores` et `Spectra Viewer`, plus `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²` et `Dominant Component` en CLS *(si `(x, y)` est présent)* |
| **Scores** | ✅ | ✅ | ✅ | Nuage de points 2D avec choix des axes X/Y et sélection par clic, `Ctrl + Click` et rectangle synchronisée avec `Map Viewer`, `Heatmap` et `Spectra Viewer` |
| **Residuals** | ✅ | ✅ | ✅ | Erreur de reconstruction par spectre pour évaluer la qualité du modèle |

### **3. Conseils**

- En mode **CLS**, examinez chaque spectre dans **Spectrum Fit** pour valider la décomposition et le résidu ; activez/masquez librement **Components**, **Sum**, **Baseline** et **Residual**.
- Cliquez, utilisez `Ctrl + Click` ou tracez un rectangle de sélection sur **Heatmap** ou **Scores** (en **CLS**, **PCA** ou **NMF**) pour sélectionner un ou plusieurs spectres/pixels. La sélection reste synchronisée dans les deux sens entre `Map Viewer` (y compris les fenêtres détachées), `Live Maps`, la **Heatmap** MVA, les **Scores** MVA et `Spectra Viewer` (ainsi que **Spectrum Fit** en CLS). Les pixels sélectionnés sont encadrés en rouge ; les points sélectionnés sont mis en évidence tandis que les autres s'estompent.
- Lorsqu'un **seul spectre/pixel** est sélectionné et que **Superposer dans Spectra Viewer** est coché (activé par défaut dans le panneau gauche MVA), `Spectra Viewer` superpose automatiquement les contributions des loadings/composantes MVA, le spectre reconstruit (`Sum Fit` / `Reconstruction`), la ligne de base `Baseline` (CLS) ou la moyenne `Mean` (PCA), ainsi qu'un encadré coloré affichant les scores, `R²` et `Δ(%)` :
  - **CLS** : superpose chaque référence mise à l'échelle (`raw_scores[i, k] * loadings_aligned[k]`, ancrée sur la ligne de base ajustée lorsqu'elle est activée) ainsi que `Sum Fit`.
  - **PCA** : superpose le spectre moyen `Mean` (lorsque le centrage est activé) et les contributions signées (`scores[i, k] * loadings[k]`) autour de zéro, ainsi que `Reconstruction`.
  - **NMF** : superpose les composantes additives non négatives (`W[i, k] * H[k]`) et la courbe `Reconstruction`.
  - La sélection multiple masque automatiquement la superposition mono-spectre pour préserver la lisibilité. Les résultats MVA sont conservés indépendamment pour chaque carte et chaque méthode (`CLS`, `PCA`, `NMF`) : changer de carte, basculer entre méthodes ou cliquer dans une zone vide de la liste des cartes ne détruit pas les résultats existants, et y revenir restaure automatiquement les graphiques ainsi que les paramètres enregistrés sans recalcul (également sauvegardés et rouverts avec les espaces `.maps` avec vos références CLS, tout en restant compatibles avec les anciens fichiers `.maps`). Même si la dimension spectrale d'une carte change ultérieurement, les scores et loadings CLS enregistrés restent consultables sans erreur. Cliquez sur **Réinit.** pour effacer explicitement les résultats MVA de la carte active.

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_cls_heatmap_overlay.png" alt="Sélection Heatmap CLS synchronisée et superposition dans Spectra Viewer" width="900"><br>
  <i>Modern Gray — Pixel MoS₂ sur Si sélectionné sur la <strong>Heatmap</strong> CLS, synchronisé avec <code>Map Viewer</code> (contour rouge), et superposé dans <code>Spectra Viewer</code> avec les loadings <code>MoS2</code> / <code>Si</code>, <code>Baseline</code>, <code>Sum Fit</code> et l'encadré coloré.</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_scores_multiselect_sync.png" alt="Sélection multiple sur Scores CLS synchronisée avec Map Viewer et Spectra Viewer" width="900"><br>
  <i>Modern Gray — Sélection multiple sur le nuage <strong>Scores</strong> CLS (<code>MoS2</code> vs <code>Si</code>) surlignant le flocon dans <code>Map Viewer</code> et affichant les spectres correspondants dans <code>Spectra Viewer</code> (superposition mono-spectre masquée automatiquement).</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_pca_heatmap_overlay.png" alt="Heatmap PCA et superposition des contributions signées dans Spectra Viewer" width="900"><br>
  <i>Modern Gray — PCA (3 composantes, centrée) sur la même carte MoS₂ sur Si affichant la carte <code>PC1</code>, les contributions signées <code>PC1</code>/<code>PC2</code>/<code>PC3</code>, la moyenne <code>Mean</code> en pointillés et la courbe <code>Reconstruction</code> dans <code>Spectra Viewer</code>.</i>
</div>

- Surveillez le badge de recouvrement et de **VIF** lors de l'ajout de références CLS : une valeur élevée signale des références fortement corrélées ; resserrer la plage X via **Use Zoom**, abaisser **Ord** ou retirer des références colinéaires stabilise alors les scores (la régularisation `ridge_alpha` reste accessible via l'API Python / `CLSConfig`).
- Utilisez **Push to Map Viewer** (`Maps`) pour explorer les cartes de composantes et d'erreur avec les outils wafer/profil complets, ou **Subtract Selected Components** pour soustraire un substrat ou un fond connu sans altérer le jeu de données d'origine.
- Utilisez le **Scree Plot** (PCA) pour déterminer le nombre optimal de composantes (repérez le « coude » sur la courbe de variance cumulée).
- Le graphique **Loadings** révèle quelles signatures spectrales contribuent le plus à chaque composante.
- L'onglet **Heatmap** visualise les zones spatiales où le score d'une composante donnée se concentre selon les coordonnées `(x, y)` de la carte.
- Le graphique **Scores** met en évidence les regroupements et les spectres atypiques de votre jeu de données.
- L'onglet **Residuals** permet d'identifier les spectres mal reconstruits par le modèle.
- Chaque onglet graphique intègre une **barre d'outils inférieure thématisée** pour réinitialiser la vue (Home), se déplacer (Pan), zoomer, lire les coordonnées en direct, ouvrir **More view options** (bouton engrenage : thème Clair/Sombre, unité d'axe X, palette de couleurs avec `DEFAULT_COLORS` par défaut, colormap de la carte thermique avec `jet` par défaut, épaisseur de ligne, taille des points, affichage/placement externe de la légende, remplissage des loadings, grille, **Remove Outlier** *(coché par défaut pour les cartes thermiques)*, taille/thème de copie et réinitialisation), copier la figure dans le presse-papiers (maintenez `Ctrl + Click`, ou `Cmd + Click` sous macOS, pour copier les données tabulées prêtes pour Excel) et l'exporter (PNG, SVG, PDF, TIFF, EPS).

-----

### **4. Citations et références**

Si vous utilisez ces fonctionnalités MVA pour obtenir des résultats publiés, nous vous remercions de bien vouloir citer les articles de référence décrivant les algorithmes sous-jacents :

- **Algorithme CLS / NNLS actif** : Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).
- **Algorithme PCA** : Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.
- **Algorithme NMF** : Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
