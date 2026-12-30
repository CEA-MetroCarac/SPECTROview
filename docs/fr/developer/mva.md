# **Analyse multivariée (MVA) de données spectroscopiques Raman**

Ce document présente une vue technique des fonctionnalités d'Analyse Multivariée (MVA) implémentées dans `SPECTROview`.

## **Architecture**

La fonctionnalité MVA suit le patron architectural MVVM (Model-View-ViewModel) :

- **Model** (`spectroview/model/analysis/m_mva.py`, `spectroview/model/analysis/m_cls.py`) : Contient les mathématiques fondamentales des techniques MVA — moindres carrés classiques (CLS / E-CLS), Analyse en Composantes Principales (PCA) et Factorisation par Matrices Non Négatives (NMF). `m_cls.py` fournit un moteur vectorisé en pur NumPy d'E-CLS par complément de Schur avec projection sur base polynomiale de Legendre orthonormée, solveur hybride de descente de coordonnées sur matrice de Gram (HALS) avec repli actif différé `scipy.optimize.nnls`, métriques résidu/$R^2$/$\Delta\%$ en $O(K^2)$ par trace et diagnostics de colinéarité VIF. `m_mva.py` définit également les conteneurs de persistance (`MVAResultEntry`, `MapMVAState`) et les assistants de sérialisation NumPy/JSON (`allow_pickle=False` : `serialize_map_mva_state`, `deserialize_map_mva_state`, `serialize_cls_references`, `deserialize_cls_references`) stockés sur `MapData.mva_state` et `SpectraStore.mva_cls_references`. Utilise exclusivement les bibliothèques numériques standard (`numpy`, `scipy`) sans dépendance supplémentaire telle que `scikit-learn`.
- **ViewModel** (`spectroview/viewmodel/analysis/vm_mva.py`, `spectroview/viewmodel/analysis/vm_mva_thread.py`) : Orchestre le flux de données. Extrait les données prétraitées des spectres actifs, appelle le Model pour calculer les décompositions (en déportant les calculs dépassant `ASYNC_ELEMENTS_THRESHOLD = 250_000` éléments vers le worker `QThread` `MVAThread`), met les résultats en cache, gère les spectres de référence CLS issus de la sélection active affichée dans `Spectra Viewer` (ou de son spectre moyen lorsque **Average selected spectra** est activé) ainsi que de fichiers externes chargés via `m_io`, pousse les métriques CLS dans `Map Viewer`, synthétise des jeux de données additionnés/soustraits de manière non destructive et calcule les erreurs de reconstruction par spectre.
- **View** (`spectroview/view/components/lower_tabs/mva/` : `v_mva.py`, `v_cls_controls.py`, `v_mva_plots.py`, `v_mva_options.py`) : Fournit l'interface utilisateur avec un panneau de 7 onglets graphiques (`Summary`, `Spectrum Fit`, `Scree Plot`, `Loadings`, `Heatmap`, `Scores`, `Residuals`), des contrôles de paramètres et de références CLS (`VCLSControls`), ainsi qu'une barre de contrôle inférieure thématisée (réinitialisation/Home, Pan, Zoom, coordonnées en direct, copie dans le presse-papiers / `Ctrl + Click` données TSV et export de figure) sur chaque tracé.

## **Implémentation algorithmique**

Le moteur CLS repose sur la projection de Legendre par complément de Schur et la descente de coordonnées par lots sur matrice de Gram (HALS/NNLS), tandis que l'ACP (PCA) utilise la décomposition en valeurs singulières (SVD) de données centrées sur la moyenne.

### **Enrichissements de visualisation**

`SPECTROview` propose une interface complète à onglets graphiques pour explorer les résultats :

- **Summary** : Tableau de bord 2×2 affichant la vue d'ensemble Spectrum Fit / erreurs (CLS), Scree Plot (PCA uniquement), les Loadings et les projections principales de Scores / diagnostics
- **Spectrum Fit** (CLS uniquement) : Superposition empilée spectre observé / somme reconstituée / ligne de base / composantes individuelles avec panneau de résidu synchronisé, badge $R^2$ / $\Delta\%$ et navigation `◀ / ▶`
- **Scree Plot** (PCA uniquement) : Histogramme de variance par composante + courbe cumulée
- **Loadings** : Superposition des profils spectraux avec remplissage sous courbe pour plus de lisibilité
- **Heatmap** : Carte spatiale 2D des scores (et cartes CLS `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²`, `Dominant Component`) rendue via `pcolormesh` (grilles régulières), `PatchCollection` (grilles irrégulières ≤ 2 000 points) ou `scatter` (grandes grilles irrégulières), réutilisant `map_selection.MapCanvasSelector` pour le clic, `Ctrl + Click` et la sélection rectangulaire synchronisés dans les deux sens avec `Map Viewer`, `Live Maps`, `Scores` et `Spectra Viewer`
- **Scores** : Nuage 2D avec sélection d'axes réutilisant `MapCanvasSelector` et `resolve_index_selection` pour le clic, `Ctrl + Click` et la sélection rectangulaire avec synchronisation bidirectionnelle et estompage des points non sélectionnés pour CLS, PCA et NMF
- **Superposition dans Spectra Viewer** : Lorsqu'un seul spectre est sélectionné et que **Superposer dans Spectra Viewer** est actif, `VMMVA.build_spectrum_overlay()` construit un payload fidèle à la méthode (`MMVA.reconstruct_pca_spectrum`, `MMVA.reconstruct_nmf_spectrum` ou `MCLS.reconstruct_spectrum`) tracé dans `VSpectraViewer` (`v_plot_1d.py`) avec un encadré `AnchoredOffsetbox` coloré de style LabSpec6
- **Residuals** : Erreur de reconstruction par spectre pour évaluer la qualité du modèle

## **Méthodes implémentées**

### **1. Moindres carrés classiques (CLS)**

La CLS modélise chaque spectre mesuré comme une combinaison linéaire de spectres de référence purs connus (*loadings*), augmentée optionnellement d'une ligne de base polynomiale lisse (Extended CLS / E-CLS) :

$$Y \approx C L + B P^T$$

- **Détails d'implémentation** (`m_cls.py`) : Projette orthogonalement la matrice de données $Y$ et les références normalisées $L$ hors d'une base polynomiale de Legendre orthonormée discrète $P$ (ordres `0..4`) via un complément de Schur, ce qui découple la ligne de base de la matrice de Gram des composantes. En mode non négatif (`non_negative=True`), un solveur vectorisé par descente de coordonnées sur matrice de Gram (HALS) traite le lot complet, avec repli actif différé de Lawson–Hanson (`scipy.optimize.nnls`) pour les rares spectres non convergés. Les petits lots (`N <= 16`) évaluent le résidu directement pour éviter l'annulation numérique sur fond élevé, tandis que les grandes cartes hyperspectrales exploitent l'identité de trace en $O(K^2)$.
- **Sources de chargement des références** :
  - **Add selected spectra** (`+ Add selected spectra`) : capture le ou les spectres actuellement sélectionnés et affichés dans `VSpectraViewer` via `get_plotted_spectra_snapshot()`. Lorsque **Average selected spectra** est activé, le spectre moyen est ajouté comme une référence unique.
  - Fichiers spectraux externes chargés via `m_io` (bouton d'ouverture de fichier).
- **Paramètres** :
  - *Plage spectrale* (boutons radio `Full overlap` / `Use Zoom`) : `Full overlap` (par défaut) intersecte automatiquement les références et les données tout en masquant `Min`/`Max` ; `Use Zoom` affiche `Min`/`Max` et récupère les bornes X actives de `Spectra Viewer`.
  - *Reference normalization* (`Ref. norm.`) : `Max = 1` (`"max"`, par défaut), `L2 Norm = 1` (`"l2"`), `Area = 1` (`"area"`) ou `None (Raw)` (`"none"`).
  - *Normalize scores (%)* : Renormalise les scores post-ajustement en pourcentages sommant à 100 % (tout en conservant `raw_scores` pour reconstruction/synthèse).
  - *Non-negative scores (NNLS)* : Impose des pondérations physiquement non négatives.
  - *Single dominant component* : Attribution exclusive au spectre de référence minimisant le résidu.
  - *Simultaneous baseline* / *Ord* : Ligne de base de Legendre orthonormée simultanée (`0..4`, par défaut : activé, ordre `1`).
  - *Ridge α* (API / `CLSConfig.ridge_alpha` uniquement) : Régularisation de Tikhonov optionnelle sur la matrice de Gram projetée pour stabiliser les références fortement corrélées.
- **Intégration cartographique et synthèse non destructive** :
  - *Push to Map Viewer* (espace `Maps`) : Fusionne les colonnes `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct` et `CLS_R2` dans `df_fit_results` sur la clé arrondie `(Filename, X, Y)` sans écraser les résultats VBF existants.
  - *Sum / Subtract Selected Components* : Crée un nouveau jeu de données dérivé (ajouté sans modifier les spectres source) contenant la somme des composantes choisies ou le résidu après soustraction.
- **Visualisations** :
  - *Summary* : Vue d'ensemble des références, de la distribution des scores et des erreurs d'ajustement.
  - *Spectrum Fit* : Superposition empilée observé / somme / ligne de base / composantes + sous-graphe de résidu avec badge `R²` et `Δ%`.
  - *Loadings* : Spectres de référence normalisés avec couleurs et libellés personnalisés.
  - *Heatmap* : Scores des composantes ainsi que `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²` et `Dominant Component`.
  - *Heatmap* et *Scores* : Le clic sur un point ou pixel synchronise le spectre correspondant dans `Spectra Viewer` (et dans `Map Viewer` dans `Maps`) et bascule sur *Spectrum Fit*.

### **2. Analyse en Composantes Principales (PCA)**

L'ACP est une méthode de réduction de dimensionnalité transformant les spectres dans un nouveau repère orthogonal de sorte que la plus grande variance de projection se situe sur le premier axe (première composante principale).

- **Détails d'implémentation** : Basée sur la décomposition en valeurs singulières (`numpy.linalg.svd`) sur données optionnellement centrées sur la moyenne.
- **Paramètres** :
  - *Components* : Nombre de composantes principales à retenir (2–50).
  - *Mean centering* : Indique s'il faut soustraire le spectre moyen avant la SVD (activé par défaut, pratique standard en ACP spectrale).
- **Visualisations** :
  - *Summary* : Tableau de bord synthétique 2×2 combinant Scree, Loadings et Scores.
  - *Scree Plot* : Pourcentage de variance expliquée par chaque composante principale et variance cumulée.
  - *Loadings* : Contribution spectrale de chaque composante avec le pourcentage de variance expliquée en légende.
  - *Heatmap* : Carte spatiale 2D des scores pour une composante choisie lorsque `(x, y)` figurent dans les noms de spectres.
  - *Scores* : Nuage 2D des spectres projetés sur les composantes principales avec choix interactif des axes.
  - *Residuals* : Erreur de reconstruction $L_2$ par spectre pour juger de la fidélité du modèle.

### **3. Factorisation par Matrices Non Négatives (NMF)**

La NMF factorise la matrice de données en deux matrices à termes positifs ou nuls (classiquement $W$ et $H$), particulièrement adaptée à la spectroscopie car elle produit des composantes additives positives correspondant souvent aux spectres purs des espèces présentes (*endmembers*).

- **Détails d'implémentation** : Règles de mise à jour multiplicatives de Lee & Seung, minimisant itérativement la norme de Frobenius de l'erreur de reconstruction.
- **Paramètres** :
  - *Components* : Nombre de composantes positives à extraire.
  - *Max Iterations* : Nombre maximal d'itérations de mise à jour multiplicatives avant arrêt.
  - *Tolerance* : Seuil de convergence déclenchant l'arrêt anticipé si la variation relative d'erreur de reconstruction passe en dessous.
  - *Random Seed* : Graine du générateur pseudo-aléatoire initialisant les matrices afin d'assurer la reproductibilité (42 par défaut).
- **Visualisations** :
  - *Summary* : Vue d'ensemble des Loadings et projections principales NMF.
  - *Loadings* : Composantes spectrales non négatives (*endmembers*).
  - *Heatmap* : Carte d'abondance spatiale 2D pour une composante NMF choisie lorsque les noms portent `(x, y)`.
  - *Scores* : Nuage 2D des abondances/concentrations des composantes.
  - *Residuals* : Erreur de reconstruction $L_2$ par spectre.

> **Pourquoi la NMF n'a-t-elle pas de Scree Plot ?**  
> Contrairement à la PCA, qui ordonne strictement des composantes orthogonales par variance maximale expliquée, la NMF identifie des composantes additives non orthogonales (*endmembers*) qui se combinent. Comme les composantes NMF ne sont ni orthogonales ni ordonnées séquentiellement par variance, aucun pourcentage isolé de « variance expliquée » ne peut être attribué individuellement à chaque composante. Pour évaluer un modèle NMF, appuyez-vous sur **Residuals** pour la qualité de reconstruction et sur **Loadings** pour valider le sens physique des spectres extraits.

## **Interface utilisateur**

La vue MVA adopte une disposition à deux panneaux :

### **Panneau gauche (Contrôles)**

- **Sélection de méthode** : Boutons radio basculant entre `CLS` (par défaut), `PCA` et `NMF`.
- **Groupes de paramètres** : Boîtes distinctes pour CLS (`VCLSControls` : table des références avec diagnostic recouvrement/VIF, paramètres solveur et actions carte/synthèse), PCA et NMF n'affichant que les réglages pertinents.
- **Boutons Run et Réinit.** : Exécute l'analyse (avec exécution asynchrone via `MVAThread` pour les grands jeux de données), ou réinitialise explicitement les résultats MVA de la carte active via **Réinit.** (`btn_reinit` / `reinit_requested`, actif même pendant un calcul) pour annuler le worker et appeler `vm_mva.clear_results()` (qui émet `results_cleared` pour effacer `v_mva` et actualiser la superposition) tout en préservant les résultats des autres cartes, la carte active et les références CLS.
- **Section Export** : Transfère les scores (avec coordonnées spatiales `(X, Y)` lorsqu'elles sont disponibles) vers l'espace `Graphs`.

### **Panneau droit (Onglets de tracés)**

Chaque tracé occupe son propre onglet dans un `QTabWidget` :

- **Summary** : Grille combinée (vue d'ensemble Spectrum Fit / erreurs [CLS], Scree Plot [PCA], Loadings et projections de Scores / diagnostics).
- **Spectrum Fit** (CLS uniquement) : Décomposition spectre par spectre avec résidu et navigation `◀ / ▶`.
- **Scree Plot** (PCA uniquement) : Variance expliquée par composante.
- **Loadings** : Profils spectraux des composantes ou références.
- **Heatmap** : Carte spatiale 2D des scores ou métriques d'erreur/dominance CLS avec sélection synchronisée par clic, `Ctrl + Click` et rectangle pour CLS, PCA et NMF (nécessite `(x, y)`).
- **Scores** : Nuage 2D interactif avec choix d'axes et sélection synchronisée par clic, `Ctrl + Click` et rectangle pour CLS, PCA et NMF.
- **Residuals** : Qualité de reconstruction par spectre.

Chaque onglet inclut une barre de contrôle inférieure thématisée (adossée à une `NavigationToolbar2QT` `matplotlib` masquée) pour réinitialiser la vue (Home), déplacer (Pan), zoomer, afficher les coordonnées en direct, ouvrir le menu d'options d'affichage (**More view options**, `MVAOptionsMenuMixin` dans `lower_tabs/mva/v_mva_options.py`), copier la figure dans le presse-papiers (`Ctrl + Click` copie les données TSV prêtes pour Excel) et l'exporter. Les tracés utilisent `DEFAULT_COLORS` par défaut et les cartes thermiques utilisent `jet` par défaut ; l'utilisateur peut choisir la palette (`get_colors_for_palette`), la colormap de la carte thermique, le thème Clair/Sombre, l'unité d'axe X, l'épaisseur de ligne, la taille des points, l'affichage/placement externe de la légende, le remplissage des loadings, la grille, **Remove Outlier** (`remove_outlier`, activé par défaut pour les cartes thermiques continues via `map_selection.remove_map_outliers`, ignoré pour les identifiants discrets `Dominant Component`, avec aspect `adjustable="box"` aligné sur `VMapViewer` sans avertissement Matplotlib de limites fixes) ainsi que la taille et le thème des figures copiées.

## **Pipeline de données**

1. **Sélection** : La MVA opère exclusivement sur les spectres *actifs* (cochés) dans l'espace `SPECTROview`. `CLS` fonctionne dès 1 spectre actif (`N >= 1`) avec au moins une référence activée, tandis que `PCA` et `NMF` exigent au moins 2 spectres actifs (`N >= 2`).
2. **Prétraitement** : `VMMVA` lit directement `SpectraStore` (`md.Y` si prétraité, sinon `md.Y0`), exploitant ainsi les données ayant déjà reçu les prétraitements utilisateur (`baseline`, recadrage, correction X).
3. **Interpolation** : Si les spectres actifs (ou les spectres de référence CLS) possèdent des axes de nombres d'onde distincts, leur recouvrement commun est calculé automatiquement et interpolé sur une grille unifiée (celle du jeu de données actif).
4. **Persistance, synchronisation et superposition** : En mode `Maps`, chaque `MapData.mva_state` (`MapMVAState`, exclu de `_VERSIONED_FIELDS`) conserve les résultats indépendamment par méthode (`cls`, `pca`, `nmf`), et les références CLS de l'espace de travail sont reflétées sur `SpectraStore.mva_cls_references`. En mode `Spectra`, les résultats par méthode persistent dans `VMMVA._spectra_mva_state`. Changer de carte, basculer entre méthodes (`VMVA.method_changed` → `VMMVA.set_active_method()`) ou cliquer dans une zone vide de `VMapsList` ne détruit jamais les résultats enregistrés : `VMMVA` restaure les entrées correspondantes sans recalcul (via `status_updated` sans notification) pendant que `VMVA` synchronise les paramètres affichés (`_set_method_checked_silently()`, `_apply_payload_params()`, `VCLSControls.apply_config()`), ou émet `results_cleared` pour afficher les emplacements vides. L'enregistrement d'un espace `.maps` (`SpectraPersistenceMixin.save_work()` et `service_datasets.save_workspace()`) sérialise `mva_state` et `mva_cls_references` avec `allow_pickle=False` et reconstruit `data_matrix` au rechargement sans dupliquer les spectres bruts sur disque (avec gestion dégradée propre lorsque `data_matrix` vaut `None` dans Spectrum Fit, Summary et la copie TSV CLS). `VMMVA.set_store()` ne reflète les références CLS que sur la même instance de magasin afin de ne jamais écraser les `mva_cls_references` d'une archive nouvellement ouverte avant `sync_from_store(..., load_cls_refs=True)`. Les anciens fichiers `.maps` sans données MVA et les entrées `mva_state` corrompues restent pris en charge. Les espaces de travail conservent `selected_fnames` comme source unique de vérité. Les méthodes de synchronisation externe (`VMVA.set_selected_fnames`, `VMapViewer.set_selected_points`, `VLiveMaps.set_selected_points`, `VSpectraList.set_selected_fnames`) sont strictement silencieuses pour éviter les boucles de signaux, protégées par `_syncing_mva_selection`.
5. **Export** : Les résultats (pondérations et métriques de qualité pour CLS, `scores` pour PCA ou matrice `W` pour NMF) peuvent être exportés directement vers l'espace `Graphs` avec attachement des coordonnées spatiales `(X, Y)` lorsqu'elles existent.

## **Citations et références**

Si ces fonctionnalités contribuent à une publication, merci de citer les articles décrivant les algorithmes implémentés :

[1] **Algorithme CLS / NNLS actif** : Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).

[2] **Algorithme PCA** : Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.

[3] **Algorithme NMF** : Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
