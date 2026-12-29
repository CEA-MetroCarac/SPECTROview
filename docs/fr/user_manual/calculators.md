## **Calculateurs rapides**

Cliquez sur l'icône **Calculator** dans la barre de menus (`Menu Bar`) pour ouvrir une suite de calculateurs utilitaires :

![Outil de calculs rapides](../../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. Taille de spot laser, profondeur de champ et densité de puissance**

Cet outil estime la résolution spatiale théorique limitée par la diffraction et l'irradiance optique de votre montage :

- **Entrées** : Longueur d'onde laser ($\lambda$, nm), ouverture numérique ($\mathrm{NA}$), distance de travail ($\mathrm{WD}$, mm), indice de réfraction ($n$) et puissance laser (mW).
- **Sorties** :
  - **Taille du spot focalisé** : $\frac{1.22\,\lambda}{\mathrm{NA}}$ (μm)
  - **Profondeur de foyer (DOF)** : $\frac{4 n \lambda}{\mathrm{NA}^2}$ (μm)
  - **Angle d'ouverture ($2\theta$)** : $2 \arcsin(\mathrm{NA})$ (°)
  - **Diamètre de lentille** : $2 \cdot \mathrm{WD} \cdot \tan(\arcsin(\mathrm{NA}))$ (mm)
  - **Densité de puissance** : affichée en `kW/cm²`, `mW/μm²` et `W/m²`

### **2. Profondeur de pénétration**

Cet outil calcule le coefficient d'absorption optique et la profondeur de pénétration théorique d'un laser dans un matériau donné à partir de son coefficient d'extinction ($k$) :

- **Entrées** : Longueur d'onde laser ($\lambda$, nm) et coefficient d'extinction ($k$).
- **Sorties** :
  - **Coefficient d'absorption ($\alpha$)** : $\frac{4\pi k}{\lambda \times 10^{-7}}$ (cm⁻¹)
  - **Profondeur de pénétration ($d$)** : $\frac{\lambda}{4\pi k}$ (nm)
- Inclut un lien direct vers `refractiveindex.info` pour rechercher les constantes optiques ($n$, $k$).

### **3. Convertisseur d'unités**

Un utilitaire rapide pour convertir les principales unités spectroscopiques entre elles lors des analyses :

- **Conversion absolue** : conversion bidirectionnelle entre **longueur d'onde absolue** (`nm`), **énergie** (`eV`) et **nombre d'onde absolu** (`cm⁻¹`).
- **Conversion relative (déplacement Raman)** : conversion bidirectionnelle entre **longueur d'onde laser ($\lambda_0$, nm)**, **déplacement Raman ($\Delta w$, cm⁻¹)** et **longueur d'onde diffusée ($\lambda$, nm)**.

Pour une utilisation en script Python, consultez [Référence API — Calculateurs rapides](../api/calculators.md).
