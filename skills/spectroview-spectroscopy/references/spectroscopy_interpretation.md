# Spectroscopic Interpretation & Grounding Guidelines

## 1. Strict Evidence-Grounding Rules

1. **Never fabricate numerical outputs**: Every peak position, FWHM, amplitude, area, $R^2$, ratio, map statistic, PCA variance, or metadata field cited in your response **must** appear verbatim in the JSON output returned by the skill scripts or MCP tools.
2. **Separate Observation from Hypothesis**:
   - **Quantitative Observations**: Report measured values with units and uncertainties/quantiles (e.g., `x0_A1g = 405.08 cm^-1`, `x0_E2g = 383.84 cm^-1`, $\Delta\omega = 21.24\text{ cm}^{-1}$, `R² = 0.968`).
   - **Processing & Model Limitations**: State the spectral window, baseline method, lineshape (`Lorentzian`, `Gaussian`, `PseudoVoigt`, `Fano`, etc.), convergence rate, and any bound-pinning warnings or low-$R^2$ regions.
   - **Physical Hypotheses**: Frame physical mechanisms as hypotheses consistent with the data — never assert unmeasured sample properties (e.g., exact strain %, carrier density, or defect concentration without a calibration model or reference sample) as established fact.
3. **Check Units Before Interpreting**:
   - Inspect `x_axis.unit_hint` and `metadata`: Raman spectra are normally in Raman shift ($\text{cm}^{-1}$); PL spectra may be in $\text{eV}$, $\text{nm}$, or relative shift ($\text{cm}^{-1}$ from laser line — use `spectroscopy_calc.py convert-rel` and `convert-abs` to convert between $\text{cm}^{-1}$, $\text{nm}$, and $\text{eV}$!).
   - TRPL decays are in $\text{ns}$ (check `Bin Resolution (ns)`).

---

## 2. Raman Spectroscopy Interpretation Guide

| Observable | Typical Physical Drivers | Caveats / Confounders |
|---|---|---|
| **Peak center shift ($\Delta x_0$)** | Lattice strain (tensile $\to$ redshift / lower $\text{cm}^{-1}$; compressive $\to$ blueshift), carrier doping / Fermi-level shift, laser heating (local temperature rise $\to$ redshift + broadening), alloy stoichiometry | Laser heating can mimic tensile strain — check `Laser Power (%)`, `Objective Used`, and whether FWHM also broadened. Verify X-axis calibration (e.g., Si reference at $520.7\text{ cm}^{-1}$). |
| **Linewidth (FWHM)** | Phonon lifetime / crystal quality, structural disorder, defect density, inhomogeneous broadening across laser spot, temperature | Instrument slit/grating resolution (e.g. `150` vs `1800` gr/mm) sets minimum observable FWHM. |
| **Asymmetry (`Fano` $q$ or `LorentzianAsym`)** | Electron-phonon coupling / Fano interference in heavily doped semiconductors or metallic phases; phonon confinement in nanocrystals | Residual asymmetric baseline or unresolved overlapping shoulder peak can mimic asymmetry — inspect residuals. |
| **Relative peak spacing & ratios** | Layer number in 2D TMDs (e.g. $\text{MoS}_2$ $\Delta\omega = \omega(A_{1g}) - \omega(E^1_{2g})$ increases from $\sim 18\text{–}20\text{ cm}^{-1}$ in 1L toward $\sim 25\text{ cm}^{-1}$ in bulk); disorder in $sp^2$ carbon ($I_D/I_G$, $I_{2D}/I_G$) | Substrate interaction, strain, and doping can independently shift $A_{1g}$ and $E^1_{2g}$; compare area/amplitude ratios alongside $\Delta\omega$. |

---

## 3. Photoluminescence (PL) & TRPL Interpretation Guide

| Observable | Typical Physical Drivers | Caveats / Confounders |
|---|---|---|
| **PL peak energy ($E_{\text{peak}}$)** | Optical bandgap, neutral exciton ($X^0$) vs trion ($X^\pm$) / biexciton / defect-bound emission, alloy composition, quantum confinement, strain | Laser power density (`calc_spot_size`) drives heating and trion/biexciton population; check whether low-energy shoulder grows superlinearly or shifts with power. |
| **PL FWHM** | Alloy disorder, dielectric/interface inhomogeneity, thermal broadening ($k_B T$), overlapping exciton/trion peaks | Check if a single symmetric `Gaussian` leaves structured residuals indicating a second component (e.g. trion). |
| **Integrated PL intensity / yield** | Competition between radiative ($\tau_r^{-1}$) and non-radiative ($\tau_{nr}^{-1}$) recombination; defect passivation or quenching; layer thickness / indirect-to-direct transition | Depends strongly on excitation power, focus (`StageZ`), absorption/thickness, and integration time (`Exposure Time (s)`). |
| **TRPL lifetimes ($\tau_1, \tau_2$)** | Fast decay $\tau_1$ often reflects carrier trapping / Auger / surface recombination; slower $\tau_2$ reflects radiative or bulk recombination | Instrument response function (IRF) limits resolution of ultra-fast $\tau_1$ comparable to `Bin Resolution (ns)`. |

---

## 4. Hyperspectral Maps & Multivariate Analysis (PCA / NMF)

- **Map Spatial Patterns**:
  - Distinguish global monotonic gradients (e.g. thickness or precursor gradient), radial center-to-edge wafer variations (`Zone` = `Center` / `Mid-Radius` / `Edge`, `Quadrant` = `Q1`–`Q4`), and localized defects/cracks/edges (`line_profile`, `extract_spectra --roi`).
  - Report spatial statistics (`median`, `p5`, `p95`, `std`) rather than relying only on min/max, which are sensitive to edge/cosmic-ray outliers.
- **PCA Interpretation**:
  - PC loadings are orthogonal mathematical variance directions (can have **negative weights**); they indicate *which spectral bands co-vary* across the map.
  - Report `explained_variance_ratio` and `cumulative_variance` per PC, and inspect both `positive_peaks` and `negative_peaks` of each loading.
  - High L2 `reconstruction_error` flags pixels whose spectral shape deviates from the dominant low-rank subspace (contamination, phase inclusions, cosmic rays, edge artifacts).
- **NMF Interpretation**:
  - NMF enforces non-negativity ($X \approx W \cdot H$), yielding physically interpretable **endmember spectra** ($H$) and **spatial abundance/weight maps** ($W$).
  - Remind the user that NMF components are scale-ambiguous and depend on the chosen `n_components` and non-negative baseline quality.
