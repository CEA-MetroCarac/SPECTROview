## **Analyse multivariée (MVA)**

**SPECTROview** intègre des outils d'Analyse Multivariée (MVA), facilement accessibles depuis l'onglet dédié **Multivariate Analysis (MVA)** disponible aussi bien dans l'espace `Spectra` que dans l'espace `Maps`.

> **Remarque** : Les algorithmes `PCA` et `NMF` nécessitent au minimum 2 spectres actifs pour s'exécuter, tandis que `CLS` fonctionne dès 1 spectre actif (`N >= 1`) avec au moins un spectre de référence activé.

### **1. Algorithmes pris en charge**

#### **1.1. Analyse en Composantes Principales — ACP (`PCA`)**

Procédure statistique qui transforme orthogonalement et réduit la dimensionnalité de jeux de données spectraux complexes, révélant les principaux axes de variance. L'implémentation repose sur la décomposition en valeurs singulières (SVD).

  - **Paramètres** :
    - *Components* (2–50, par défaut : `5`) : Nombre de composantes principales à conserver.
    - *Mean centering* (activé/désactivé) : Indique s'il faut soustraire le spectre moyen avant l'analyse. Activé par défaut.
  - **Visualisations disponibles** : Tableau de bord récapitulatif (`Summary`), diagramme d'éboulis (`Scree Plot` — variance expliquée), poids spectraux des composantes principales (`Loadings`), carte thermique spatiale 2D d'une composante (`Heatmap`), nuages de points des scores (`Scores`) et erreur de reconstruction résiduelle (`Residuals`).

#### **1.2. Factorisation par Matrices Non Négatives (`NMF`)**

Algorithme de décomposition puissant qui factorise les données spectrales en composantes additives distinctes et strictement positives, correspondant souvent à des espèces chimiques pures (*endmembers*).

  - **Paramètres** :
    - *Components* (2–50, par défaut : `5`) : Nombre de composantes non négatives à extraire.
    - *Max Iterations* (50–5000, par défaut : `500`) : Nombre maximal d'itérations de mise à jour.
    - *Tolerance* (par défaut : `1e-4`) : Seuil de convergence pour l'arrêt anticipé.
    - *Random Seed* (par défaut : `42`) : Graine aléatoire garantissant des résultats reproductibles.
  - **Visualisations disponibles** : Tableau de bord récapitulatif (`Summary`), poids spectraux des composantes (`Loadings`), carte thermique spatiale 2D (`Heatmap`), nuages de points des scores (`Scores`) et erreur de reconstruction résiduelle (`Residuals`).

> **Pourquoi la NMF n'a-t-elle pas de Scree Plot ?**  
> Contrairement à l'ACP (`PCA`), qui ordonne strictement des composantes orthogonales selon le maximum de variance qu'elles expliquent, la NMF recherche des composantes additives non orthogonales (*endmembers*) qui se combinent entre elles. Comme les composantes NMF ne sont ni orthogonales ni ordonnées séquentiellement par variance, il est impossible d'attribuer un pourcentage isolé de « variance expliquée » à chaque composante individuelle. Pour évaluer un modèle NMF, appuyez-vous sur le graphique **Residuals** afin de juger de la qualité de reconstruction et sur **Loadings** pour vérifier que les composantes correspondent à des spectres physiquement cohérents.

#### **1.3. Moindres carrés classiques (`CLS`)**

Méthode supervisée d'ajustement de mélange quantifiant la contribution de spectres de référence purs connus (*loadings*) dans chaque spectre mesuré, avec ligne de base polynomiale ajustée simultanément en option (Extended CLS / E-CLS).

- **Spectres de référence (`Loadings`)** : Ajoutez un ou plusieurs spectres purs via :
  - **Add Active Selection** : importe les spectres actuellement cochés dans l'espace actif.
  - **From Spectra Tab** *(dans `Maps`)* : récupère directement les spectres de référence cochés dans l'espace `Spectra`.
  - **Load Files...** : charge des fichiers spectraux externes depuis le disque (TXT, CSV, WDF, SPC, L6S, NGS, DAT).
  - **Add ROI Average** : calcule et ajoute le spectre moyen de la région d'intérêt (ROI) courante.
  - Un badge en direct de recouvrement et de **VIF** (*Variance Inflation Factor*) avertit si les références ne se recouvrent pas suffisamment ou présentent une forte colinéarité.
- **Paramètres CLS** :
  - *Reference normalization* (`none`, `max`, `l2`, `area`, par défaut : `max`) : normalise chaque spectre de référence avant l'ajustement.
  - *Non-negative scores (NNLS)* (activé par défaut) : contraint les contributions des composantes à rester non négatives.
  - *Normalize scores (%)* (désactivé par défaut) : exprime les composantes en pourcentages sommant à 100 % pour chaque spectre.
  - *Single loading fit* (désactivé par défaut) : affecte chaque spectre à l'unique spectre de référence minimisant le résidu.
  - *Add polynomial baseline* / *Baseline order* (`0–4`, activé par défaut, ordre `1`) : ajuste simultanément une ligne de base polynomiale de Legendre orthonormée.
  - *Plage X optionnelle* (`x_min`, `x_max`) : restreint l'ajustement à une fenêtre spectrale choisie.
  - *Ridge α* (par défaut : `0.0`) : régularisation de Tikhonov optionnelle stabilisant les références fortement recouvrantes.
- **Carte et synthèse** :
  - **Push to Map Viewer** *(dans `Maps`)* : fusionne les colonnes `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct` et `CLS_R2` dans le tableau des résultats de la carte afin de les afficher en cartes thermiques 2D/wafer dans `Map Viewer`.
  - **Sum Selected Components** / **Subtract Selected Components** : crée de façon non destructive un nouveau jeu de données dérivé contenant la somme reconstruite des composantes sélectionnées ou le résidu après leur soustraction.
- **Visualisations disponibles** : Tableau de bord récapitulatif (`Summary`), spectres de référence (`Loadings`), **Spectrum Fit** (superposition observé / somme / ligne de base / composantes avec résidu et navigation `◀ / ▶`), cartes thermiques spatiales 2D des composantes et erreurs d'ajustement, scores (`Scores`) et résidus (`Residuals`).

------

### **2. Interface utilisateur**

L'onglet **Multivariate Analysis (MVA)** repose sur une **disposition à deux panneaux** :

#### **2.1. Panneau gauche — Contrôles**

- **Sélection de la méthode** : Choisissez entre `PCA`, `NMF` et `CLS` à l'aide des boutons radio.
- **Contrôles des paramètres** : Tous les paramètres réglables sont accessibles sous forme d'éléments graphiques interactifs (sélecteurs numériques, cases à cocher, table de références). Seuls les contrôles propres à la méthode sélectionnée sont affichés.
- **Bouton d'exécution** : Cliquez sur « ▶ Run Analysis » pour lancer l'analyse avec les paramètres courants (les grandes cartes s'exécutent automatiquement en arrière-plan).
- **Export** : Envoyez les résultats (scores, avec coordonnées spatiales `(X, Y)` lorsqu'elles existent) vers l'espace `Graphs` pour une analyse plus poussée.

#### **2.2. Panneau droit — Onglets de graphiques**

Les résultats sont présentés dans plusieurs onglets, chacun disposant d'une barre de contrôle inférieure thématisée (réinitialisation/Home, Pan, Zoom, coordonnées en direct, copie dans le presse-papiers / `Ctrl + Click` données TSV et export de figure) :

| Onglet | PCA | NMF | CLS | Description |
|--------|-----|-----|-----|-------------|
| **Summary** | ✅ | ✅ | ✅ | Tableau de bord combiné affichant Scree [PCA], Loadings et Scores / erreurs d'ajustement |
| **Scree Plot** | ✅ | - | - | Histogramme de la variance expliquée par composante avec courbe cumulée |
| **Loadings** | ✅ | ✅ | ✅ | Profils spectraux des composantes ou références superposés sur l'axe des nombres d'onde |
| **Spectrum Fit** | - | - | ✅ | Superposition spectre observé, somme reconstituée, ligne de base et composantes avec sous-graphe de résidu et navigation `◀ / ▶` |
| **Heatmap** | ✅ | ✅ | ✅ | Carte spatiale 2D des scores, plus `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²` et `Dominant Component` en CLS *(si `(x, y)` est présent)* |
| **Scores** | ✅ | ✅ | ✅ | Nuage de points 2D avec choix des axes X/Y et navigation clic-pour-inspecter |
| **Residuals** | ✅ | ✅ | ✅ | Erreur de reconstruction par spectre pour évaluer la qualité du modèle |

### **3. Conseils**

- Utilisez le **Scree Plot** pour déterminer le nombre optimal de composantes (repérez le « coude » sur la courbe de variance cumulée).
- Le graphique **Loadings** révèle quelles signatures spectrales contribuent le plus à chaque composante.
- L'onglet **Heatmap** visualise les zones spatiales où le score d'une composante donnée se concentre selon les coordonnées `(x, y)` de la carte.
- Le graphique **Scores** met en évidence les regroupements et les spectres atypiques de votre jeu de données.
- L'onglet **Residuals** permet d'identifier les spectres mal reconstruits par le modèle.
- En mode **CLS**, examinez chaque spectre dans **Spectrum Fit** pour valider la décomposition et le résidu ; activez/masquez librement **Components**, **Sum**, **Baseline** et **Residual**.
- Cliquez sur un point de **Scores** ou un pixel de **Heatmap** pour afficher directement ce spectre dans le visualiseur actif (et dans **Spectrum Fit** en CLS).
- Surveillez le badge de recouvrement et de **VIF** lors de l'ajout de références CLS : une valeur élevée signale des références fortement corrélées ; activer **Ridge α** ou resserrer la plage X aide alors à stabiliser les scores.
- Utilisez **Push to Map Viewer** (`Maps`) pour explorer les cartes de composantes et d'erreur avec les outils wafer/profil complets, ou **Subtract Selected Components** pour soustraire un substrat ou un fond connu sans altérer le jeu de données d'origine.
- Chaque onglet graphique intègre une **barre d'outils inférieure thématisée** pour réinitialiser la vue (Home), se déplacer (Pan), zoomer, lire les coordonnées en direct, ouvrir **More view options** (bouton engrenage : thème Clair/Sombre, unité d'axe X, palette de couleurs avec `DEFAULT_COLORS` par défaut, colormap de la carte thermique, épaisseur de ligne, taille des points, affichage/placement externe de la légende, remplissage des loadings, grille, taille/thème de copie et réinitialisation), copier la figure dans le presse-papiers (maintenez `Ctrl + Click`, ou `Cmd + Click` sous macOS, pour copier les données tabulées prêtes pour Excel) et l'exporter (PNG, SVG, PDF, TIFF, EPS).


-----

### **4. Citations et références**

Si vous utilisez ces fonctionnalités MVA pour obtenir des résultats publiés, nous vous remercions de bien vouloir citer les articles de référence décrivant les algorithmes sous-jacents :

- **Algorithme PCA** : Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.
- **Algorithme NMF** : Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
- **Algorithme CLS / NNLS actif** : Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).
