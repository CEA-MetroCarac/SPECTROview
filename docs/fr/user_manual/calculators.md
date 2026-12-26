## **Calculateurs rapides**

Cliquez sur l'icône **Calculator** dans la barre de menus (`Menu Bar`) pour ouvrir une suite de calculateurs utilitaires :

![Outil de calculs rapides](../../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. Taille de spot laser, profondeur de champ et densité de puissance**

Cet outil estime la résolution spatiale théorique limitée par la diffraction et l'irradiance optique de votre montage :

- **Entrées** : Longueur d'onde laser (`λ`, nm), ouverture numérique (`NA`), distance de travail (`WD`, mm), indice de réfraction (`n`) et puissance laser (mW).
- **Sorties** :
  - **Taille du spot focalisé** : `1.22 × λ / NA` (μm)
  - **Profondeur de foyer (DOF)** : `4 × n × λ / NA²` (μm)
  - **Angle d'ouverture (`2θ`)** : `2 × arcsin(NA)` (°)
  - **Diamètre de lentille** : `2 × WD × tan(arcsin(NA))` (mm)
  - **Densité de puissance** : affichée en `kW/cm²`, `mW/μm²` et `W/m²`

### **2. Profondeur de pénétration**

Cet outil calcule le coefficient d'absorption optique et la profondeur de pénétration théorique d'un laser dans un matériau donné à partir de son coefficient d'extinction (`k`) :

- **Entrées** : Longueur d'onde laser (`λ`, nm) et coefficient d'extinction (`k`).
- **Sorties** :
  - **Coefficient d'absorption (`α`)** : `4πk / (λ × 10⁻⁷)` (cm⁻¹)
  - **Profondeur de pénétration (`d`)** : `λ / (4πk)` (nm)
- Inclut un lien direct vers `refractiveindex.info` pour rechercher les constantes optiques (`n`, `k`).

### **3. Convertisseur d'unités**

Un utilitaire rapide pour convertir les principales unités spectroscopiques entre elles lors des analyses :

- **Conversion absolue** : conversion bidirectionnelle entre **longueur d'onde absolue** (`nm`), **énergie** (`eV`) et **nombre d'onde absolu** (`cm⁻¹`).
- **Conversion relative (déplacement Raman)** : conversion bidirectionnelle entre **longueur d'onde laser (`λ₀`, nm)**, **déplacement Raman (`Δw`, cm⁻¹)** et **longueur d'onde diffusée (`λ`, nm)**.

Pour une utilisation en script Python, consultez [Référence API — Calculateurs rapides](../api/calculators.md).
