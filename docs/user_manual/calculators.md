## **Quick Calculation Tool**

Click the **Calculator** icon in the `Menu Bar` to open a suite of utility calculators:

![Quick Calculation Tool](../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. Laser Spot Size, Depth of Field, and Laser Power Density**
This tool estimates the theoretical, diffraction-limited spatial resolution and optical irradiance of your setup:

- **Inputs**: Laser Wavelength ($\lambda$, nm), Objective $\mathrm{NA}$, Working Distance ($\mathrm{WD}$, mm), Refractive Index ($n$), and Laser Power (mW).
- **Outputs**:
  - **Focused Spot Size**: $\frac{1.22\,\lambda}{\mathrm{NA}}$ (μm)
  - **Depth of Focus (DOF)**: $\frac{4 n \lambda}{\mathrm{NA}^2}$ (μm)
  - **Angle of View ($2\theta$)**: $2 \arcsin(\mathrm{NA})$ (°)
  - **Lens Diameter**: $2 \cdot \mathrm{WD} \cdot \tan(\arcsin(\mathrm{NA}))$ (mm)
  - **Power Density**: Reported in `kW/cm²`, `mW/μm²`, and `W/m²`

### **2. Penetration Depth**
This tool calculates the theoretical optical absorption coefficient and penetration depth of a laser into a specific material from its extinction coefficient ($k$):

- **Inputs**: Laser Wavelength ($\lambda$, nm) and Extinction Coefficient ($k$).
- **Outputs**:
  - **Absorption Coefficient ($\alpha$)**: $\frac{4\pi k}{\lambda \times 10^{-7}}$ (cm⁻¹)
  - **Penetration Depth ($d$)**: $\frac{\lambda}{4\pi k}$ (nm)
- Includes a direct lookup link to `refractiveindex.info` for material optical constants ($n$, $k$).

### **3. Unit Converter**
A rapid utility to convert between standard spectroscopic units during data analysis:

- **Absolute Conversion**: Bidirectional conversion between **Absolute Wavelength** (`nm`), **Energy** (`eV`), and **Absolute Wavenumber** (`cm⁻¹`).
- **Relative Conversion (Raman Shift)**: Bidirectional conversion between **Laser Wavelength ($\lambda_0$, nm)**, **Raman Shift ($\Delta w$, cm⁻¹)**, and **Scattered Wavelength ($\lambda$, nm)**.

For headless scripting, see [API Reference — Quick Calculators](../api/calculators.md).
