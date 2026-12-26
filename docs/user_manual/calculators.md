## **Quick Calculation Tool**

Click the **Calculator** icon in the `Menu Bar` to open a suite of utility calculators:

![Quick Calculation Tool](../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. Laser Spot Size, Depth of Field, and Laser Power Density**
This tool estimates the theoretical, diffraction-limited spatial resolution and optical irradiance of your setup:

- **Inputs**: Laser Wavelength (`λ`, nm), Objective NA, Working Distance (`WD`, mm), Refractive Index (`n`), and Laser Power (mW).
- **Outputs**:
  - **Focused Spot Size**: `1.22 × λ / NA` (μm)
  - **Depth of Focus (DOF)**: `4 × n × λ / NA²` (μm)
  - **Angle of View (`2θ`)**: `2 × arcsin(NA)` (°)
  - **Lens Diameter**: `2 × WD × tan(arcsin(NA))` (mm)
  - **Power Density**: Reported in `kW/cm²`, `mW/μm²`, and `W/m²`

### **2. Penetration Depth**
This tool calculates the theoretical optical absorption coefficient and penetration depth of a laser into a specific material from its extinction coefficient (`k`):

- **Inputs**: Laser Wavelength (`λ`, nm) and Extinction Coefficient (`k`).
- **Outputs**:
  - **Absorption Coefficient (`α`)**: `4πk / (λ × 10⁻⁷)` (cm⁻¹)
  - **Penetration Depth (`d`)**: `λ / (4πk)` (nm)
- Includes a direct lookup link to `refractiveindex.info` for material optical constants (`n`, `k`).

### **3. Unit Converter**
A rapid utility to convert between standard spectroscopic units during data analysis:

- **Absolute Conversion**: Bidirectional conversion between **Absolute Wavelength** (`nm`), **Energy** (`eV`), and **Absolute Wavenumber** (`cm⁻¹`).
- **Relative Conversion (Raman Shift)**: Bidirectional conversion between **Laser Wavelength (`λ₀`, nm)**, **Raman Shift (`Δw`, cm⁻¹)**, and **Scattered Wavelength (`λ`, nm)**.

For headless scripting, see [API Reference — Quick Calculators](../api/calculators.md).
