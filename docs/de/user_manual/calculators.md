## **Schnellrechner** { #quick-calculation-tool }

Klicken Sie auf das Symbol **Calculator** in der Menüleiste (`Menu Bar`), um eine Sammlung praktischer Hilfsrechner zu öffnen:

![Werkzeug für Schnellberechnungen](../../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. Laserspotgröße, Schärfentiefe und Laserleistungsdichte** { #1-laser-spot-size-depth-of-field-and-laser-power-density }

Dieses Werkzeug schätzt die theoretische, beugungsbegrenzte räumliche Auflösung und Leistungsdichte Ihres optischen Aufbaus ab:

- **Eingaben**: Laserwellenlänge (`λ`, nm), Objektiv-NA, Arbeitsabstand (`WD`, mm), Brechungsindex (`n`) und Laserleistung (mW).
- **Ausgaben**:
  - **Fokussierte Spotgröße**: `1.22 × λ / NA` (μm)
  - **Schärfentiefe (DOF)**: `4 × n × λ / NA²` (μm)
  - **Öffnungswinkel (`2θ`)**: `2 × arcsin(NA)` (°)
  - **Linsendurchmesser**: `2 × WD × tan(arcsin(NA))` (mm)
  - **Leistungsdichte**: Ausgabe in `kW/cm²`, `mW/μm²` und `W/m²`

### **2. Eindringtiefe** { #2-penetration-depth }

Dieses Werkzeug berechnet den theoretischen optischen Absorptionskoeffizienten und die Eindringtiefe eines Lasers in ein bestimmtes Material aus dessen Extinktionskoeffizienten (`k`):

- **Eingaben**: Laserwellenlänge (`λ`, nm) und Extinktionskoeffizient (`k`).
- **Ausgaben**:
  - **Absorptionskoeffizient (`α`)**: `4πk / (λ × 10⁻⁷)` (cm⁻¹)
  - **Eindringtiefe (`d`)**: `λ / (4πk)` (nm)
- Enthält einen direkten Link zu `refractiveindex.info` zum Nachschlagen optischer Konstanten (`n`, `k`).

### **3. Einheitenumrechner** { #3-unit-converter }

Ein schnelles Werkzeug zur Umrechnung zwischen gängigen spektroskopischen Einheiten während der Datenanalyse:

- **Absolute Umrechnung**: Bidirektionale Umrechnung zwischen **absoluter Wellenlänge** (`nm`), **Energie** (`eV`) und **absoluter Wellenzahl** (`cm⁻¹`).
- **Relative Umrechnung (Raman-Verschiebung)**: Bidirektionale Umrechnung zwischen **Laserwellenlänge (`λ₀`, nm)**, **Raman-Verschiebung (`Δw`, cm⁻¹)** und **gestreuter Wellenlänge (`λ`, nm)**.

Für Headless-Skripting siehe [API-Referenz — Schnellrechner](../api/calculators.md).
