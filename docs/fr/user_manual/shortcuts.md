## **Raccourcis clavier et astuces**

### **1. Des infobulles partout**

Si vous avez un doute sur le rôle d'un bouton ou d'un paramètre, survolez simplement l'élément d'interface avec le curseur pendant un bref instant pour afficher une infobulle descriptive.

<div align="center">
  <img src="../../assets/user_manual/UI_Overview/Tooltips.gif" alt="Démonstration des infobulles" width="600"><br>
</div>

<br>

________

### **2. Astuces avec `SpectraViewer`**

Dans `SpectraViewer`, vous pouvez **interagir** directement avec le tracé des spectres à la souris :

<div align="center">
  <img src="../../assets/user_manual/Spectra_Maps/spectraviewer_interactive.gif" alt="Contrôles interactifs de SpectraViewer" width="650">
</div>
<br>

- Utilisez le raccourci `Ctrl + R` (ou `Cmd + R` sous macOS) pour recadrer le graphique sur les données visibles.
- Vous pouvez également utiliser la molette de la souris pour ajuster le zoom sur l'axe Y.

- Réglez les curseurs verticaux X et Y situés à droite du tracé pour décaler les spectres selon X ou Y et gagner en lisibilité.
- Vous pouvez cliquer et faire glisser directement le point central ou la largeur d'un pic dans `SpectraViewer` afin de régler ses paramètres dynamiquement. C'est la méthode la plus rapide pour préparer les valeurs initiales de votre ajustement.
- Survolez un pic avec la souris pour afficher ses paramètres (position, largeur, amplitude).
- Survolez un pic et faites un clic droit pour le supprimer.

- Lors de la définition d'une ligne de base (`Linear` ou `Polynomial`), une fois les points d'ancrage ajoutés, survolez un point d'ancrage et faites un clic droit pour le supprimer instantanément.


<div align="center">
  <img src="../../assets/user_manual/Tips_Shortcuts/tip_spectraviewer_2.gif" alt="Contrôles interactifs de SpectraViewer" width="650">
</div>
<br>

- Quel que soit le thème global actif (sombre, gris ou clair), vous pouvez changer l'arrière-plan **Plot background** (Light, Gray ou Dark) du graphique spectral dans le menu `View Options`. De même, lorsque vous copiez la figure dans le presse-papiers, vous pouvez choisir **Copied figure background** (Light, Gray ou Dark) pour l'image copiée.
- Vous pouvez afficher ou masquer à tout moment les courbes d'ajustement optimal ou la boîte de légende à l'aide des boutons correspondants de la barre d'outils de `SpectraViewer`.
- Lorsque la légende est affichée, double-cliquez n'importe où à l'intérieur pour ouvrir l'éditeur de légende par lots. Dans une seule fenêtre, vous pouvez modifier la palette, le nombre maximal d'entrées ainsi que les libellés et couleurs d'un lot allant jusqu'à 100 spectres sélectionnés. Les couleurs **Automatic** suivent la palette active ; les couleurs choisies manuellement restent figées. Cliquez sur **OK** pour tout appliquer ou sur **Cancel** pour annuler.


- Sous chaque canevas graphique se trouve un bouton **Copy**. Un clic simple copie le graphique sous forme d'image PNG. Maintenez `Ctrl` (ou `Cmd` sous macOS) en cliquant sur **Copy** pour copier directement dans le presse-papiers les données numériques brutes du graphique affiché (au lieu d'une image).

________

### **3. Astuces avec `MapViewer`**

**Extraire un profil depuis une carte 2D** : Dès que deux points distincts sont sélectionnés sur la carte 2D, le profil d'intensité entre ces deux coordonnées est automatiquement calculé et tracé directement sur la carte thermique :

<div align="center">
  <img src="../../assets/user_manual/Tips_Shortcuts/profil.gif" alt="Extraction de profil sur une carte" width="350"><br>
  <i>Le profil s'affiche sur la carte lorsque deux points sont sélectionnés, et disparaît automatiquement dès que plus de deux points sont sélectionnés.</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/Tips_Shortcuts/extract_profil.gif" alt="Export du profil" width="350"><br>
  <i>Vous pouvez définir un nom de profil dans le menu <code>View Options</code>, puis cliquer sur <b>Extract</b> pour l'envoyer directement vers l'espace <code>Graphs</code> pour le tracer.</i>
</div>

<br>


________

**Réajustement rapide (*Warm Starting*)** : Si un ajustement ne converge pas parfaitement, ajustez manuellement les bornes des pics puis cliquez simplement de nouveau sur **Fit**. Le moteur repart des résultats de l'optimisation précédente (« warm-start »), rendant les ajustements suivants nettement plus rapides.

<br>

________

**Gérer les noms de colonnes complexes** : Lorsque vous utilisez les fonctionnalités `Data Filter` ou `Computed Columns` et que le nom d'une colonne cible contient des espaces ou des caractères spéciaux, encadrez-le par des accents graves (`` ` ``) (par exemple `` `Laser Power` <= 5 ``).

________

### **4. Raccourcis clavier dans l'espace `Graphs`**

Sous macOS, utilisez `Cmd` à la place de `Ctrl`.

#### **Raccourcis globaux de l'application**

| Raccourci | Action |
|-----------|--------|
| `Ctrl + Shift + A` | Ouvrir ou mettre au premier plan le **Chat IA** |
| `Ctrl + Shift + S` | Ouvrir les **Paramètres** |
| `Ctrl + Shift + M` | Ouvrir le **Manuel utilisateur** en ligne |
| `Ctrl + Shift + C` | Ouvrir les **Calculateurs rapides** |

#### **Raccourcis Spectra et Maps**

| Raccourci / Action | Action |
|--------------------|--------|
| `Ctrl + R` | Recadrer le graphique spectral sur les données visibles |
| `Ctrl + Z` | Annuler le dernier coup non validé de la **gomme à rayons cosmiques** |
| `Esc` | Annuler les retouches non validées de la **gomme à rayons cosmiques** |
| `Ctrl + Click` (boutons de lot) | Appliquer l'action (ligne de base, ajustement, réinitialisation, modèle) à tous les spectres/cartes |
| `Ctrl + Click` (**Copy**) | Copier les données brutes du graphique au format TSV (prêt pour Excel) au lieu d'une image |
| `Left` / `Right` (`Shift + Left` / `Shift + Right`) | Naviguer ou étendre la plage sélectionnée en mode **Line Profile** |

#### **Raccourcis de l'espace Graphs**

| Raccourci | Action |
|-----------|--------|
| `Ctrl + Z` | Annuler la dernière modification apportée au graphique actif |
| `Ctrl + Shift + Z` | Rétablir la dernière modification annulée |
| `Ctrl + C` | Copier la figure du graphique actif dans le presse-papiers (en tant qu'image) |
| `Ctrl + V` | Coller un style précédemment copié sur le graphique actif |
| `Ctrl + E` | Ouvrir la fenêtre **Customize Graph** pour le graphique actif |
| `Ctrl + R` | Recadrer le graphique actif sur l'étendue de ses données |
| `Ctrl + Click` (**Export**) | Exporter par lots tous les graphiques ouverts en une fois |

#### **Raccourcis du Chat IA**

| Raccourci | Action |
|-----------|--------|
| `Enter` | Envoyer le message |
| `Shift + Enter` | Insérer un saut de ligne |

#### **Raccourcis de la visionneuse / éditeur DataFrame**

| Raccourci | Action |
|-----------|--------|
| `Ctrl + C` | Copier la sélection (TSV) |
| `Ctrl + Shift + C` | Copier la sélection avec les en-têtes |
| `Ctrl + V` | Coller des données TSV (plage rectangulaire ou diffusion) |
| `Ctrl + Z` | Annuler la dernière modification du tableau |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Rétablir la modification annulée |
| `Ctrl + F` | Rechercher une valeur dans le tableau (texte ou regex) |
| `Ctrl + G` | Aller à une ligne, colonne ou nombre d'onde le plus proche |
| `F2` | Modifier la cellule active |
| `Delete` / `Backspace` | Effacer les cellules sélectionnées modifiables |
| `Enter` / `Shift + Enter` | Descendre / monter d'une ligne |
| `Ctrl + Arrow` | Sauter à la prochaine limite de données / NaN |
| `Ctrl + Home` / `Ctrl + End` | Aller à la première / dernière cellule |
