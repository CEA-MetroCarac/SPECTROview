## **Schnellrechner** { #quick-calculation-tool }

Klicken Sie auf das Symbol **Calculator** in der Menüleiste (`Menu Bar`), um eine Sammlung praktischer Hilfsrechner zu öffnen:

![Werkzeug für Schnellberechnungen](../../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. Laserspotgröße, Schärfentiefe und Laserleistungsdichte** { #1-laser-spot-size-depth-of-field-and-laser-power-density }

Dieses Werkzeug schätzt die theoretische, beugungsbegrenzte räumliche Auflösung und Leistungsdichte Ihres optischen Aufbaus ab:

- **Eingaben**: Laserwellenlänge ($\lambda$, nm), Objektiv-$\mathrm{NA}$, Arbeitsabstand ($\mathrm{WD}$, mm), Brechungsindex ($n$) und Laserleistung (mW).
- **Ausgaben**:
  - **Fokussierte Spotgröße**: $\frac{1.22\,\lambda}{\mathrm{NA}}$ (μm)
  - **Schärfentiefe (DOF)**: $\frac{4 n \lambda}{\mathrm{NA}^2}$ (μm)
  - **Öffnungswinkel ($2\theta$)**: $2 \arcsin(\mathrm{NA})$ (°)
  - **Linsendurchmesser**: $2 \cdot \mathrm{WD} \cdot \tan(\arcsin(\mathrm{NA}))$ (mm)
  - **Leistungsdichte**: Ausgabe in `kW/cm²`, `mW/μm²` und `W/m²`

### **2. Eindringtiefe** { #2-penetration-depth }

Dieses Werkzeug berechnet den theoretischen optischen Absorptionskoeffizienten und die Eindringtiefe eines Lasers in ein bestimmtes Material aus dessen Extinktionskoeffizienten ($k$):

- **Eingaben**: Laserwellenlänge ($\lambda$, nm) und Extinktionskoeffizient ($k$).
- **Ausgaben**:
  - **Absorptionskoeffizient ($\alpha$)**: $\frac{4\pi k}{\lambda \times 10^{-7}}$ (cm⁻¹)
  - **Eindringtiefe ($d$)**: $\frac{\lambda}{4\pi k}$ (nm)
- Enthält einen direkten Link zu `refractiveindex.info` zum Nachschlagen optischer Konstanten ($n$, $k$).

### **3. Einheitenumrechner** { #3-unit-converter }

Ein schnelles Werkzeug zur Umrechnung zwischen gängigen spektroskopischen Einheiten während der Datenanalyse:

- **Absolute Umrechnung**: Bidirektionale Umrechnung zwischen **absoluter Wellenlänge** (`nm`), **Energie** (`eV`) und **absoluter Wellenzahl** (`cm⁻¹`).
- **Relative Umrechnung (Raman-Verschiebung)**: Bidirektionale Umrechnung zwischen **Laserwellenlänge ($\lambda_0$, nm)**, **Raman-Verschiebung ($\Delta w$, cm⁻¹)** und **gestreuter Wellenlänge ($\lambda$, nm)**.

Für Headless-Skripting siehe [API-Referenz — Schnellrechner](../api/calculators.md).
