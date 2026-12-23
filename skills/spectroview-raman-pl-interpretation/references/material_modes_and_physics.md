# Characteristic Spectroscopic Modes & Interpretation Physics

> Always treat reference positions below as **nominal literature guides** (ambient 300 K, unstrained bulk/reference). Actual peak positions depend on excitation wavelength, temperature, substrate, strain, doping, and instrument calibration.

## 1. Silicon (Si) — Raman Calibration & Diagnostics

| Mode / Feature | Nominal Position (cm⁻¹) | Diagnostic Meaning |
|---|---|---|
| 1st-order optical phonon (LO/TO) | `520.7` | Calibration reference; tensile strain redshifts, compressive blueshifts; FWHM ~3–4 cm⁻¹ (unstrained c-Si). |
| Amorphous Si (a-Si) TO band | `~470–480` (broad) | Disorder/amorphization; FWHM tens of cm⁻¹. |
| 2nd-order acoustic (2TA) | `~303` | Weak overtone reference. |
| 2nd-order optical (2TO) | `~940–980` | Multi-phonon plateau useful for baseline/window checks. |

- **Fano asymmetry**: Heavily p- or n-doped c-Si distorts the 520.7 cm⁻¹ peak toward lower/higher wavenumbers (`Fano` model).

## 2. 2D Transition Metal Dichalcogenides (MoS₂, WS₂, WSe₂)

### MoS₂ (Raman, 532 nm typical)

| Mode | Nominal Position (cm⁻¹) | Key Observable |
|---|---|---|
| $E^1_{2g}$ (in-plane) | `~383–385` | Primarily sensitive to **biaxial/uniaxial strain** (redshift under tensile strain). |
| $A_{1g}$ (out-of-plane) | `~403–408` | Primarily sensitive to **electron doping / charge transfer** (softens & broadens under n-doping) and interlayer coupling. |
| Separation $\Delta\omega = \omega(A_{1g}) - \omega(E^1_{2g})$ | `~18–20` (1L) → `~25` (bulk) | Layer-number trend (verify with PL yield/position because strain and doping also shift $\Delta\omega$). |
| 2LA(M) | `~450–460` | Strong under resonant (633 nm) excitation. |

### MoS₂ (PL, 300 K)

- **A exciton ($X^0$)**: `~1.85–1.90 eV` (~653–670 nm), strong direct-gap emission in 1L; redshifted and strongly quenched in 2L+.
- **Trion ($X^-$)**: `~20–40 meV` below $X^0$ (requires multi-peak fit when low-energy tail produces structured residuals).
- **B exciton**: `~2.00–2.05 eV` (spin-orbit split valence band).

## 3. $sp^2$ Carbon / Graphene / CNTs

| Mode | Nominal Position (cm⁻¹) | Interpretation |
|---|---|---|
| **D band** | `~1350` (532 nm, dispersive) | Defect/edge-activated breathing mode; $I_D/I_G$ tracks disorder density. |
| **G band** | `~1580–1585` | In-plane $E_{2g}$ C–C stretching; stiffens with doping and shifts with strain. |
| **D' band** | `~1620` | Intra-valley defect shoulder; $I_D/I_{D'}$ distinguishes vacancy vs boundary defects. |
| **2D (G') band** | `~2680–2700` (532 nm, dispersive) | Single sharp `Lorentzian` (~25–35 cm⁻¹) in 1L graphene; multi-component in 2L+. |

## 4. Wide-Bandgap & Semiconductor Substrates

- **GaN (wurtzite)**: $E_2\text{(high)} \approx 567\text{–}568\text{ cm}^{-1}$ (strain-sensitive), $A_1\text{(LO)} \approx 734\text{ cm}^{-1}$ (coupled with free carriers as LPP⁺/LPP⁻).
- **Sapphire ($\alpha$-Al₂O₃) substrate**: Sharp peak near `~417 cm⁻¹` (often overlaps thin-film spectra in 350–450 cm⁻¹ — check substrate reference before attributing to sample!).
- **4H-SiC**: FTO `~776 cm⁻¹`, FLO `~964 cm⁻¹`.

## 5. TRPL Decay Physics

- **`DecaySingleExp`**: $I(t) = A e^{-t/\tau} + B$ — single recombination channel ($B$ = dark count / background offset).
- **`DecayBiExp`**: $I(t) = A_1 e^{-t/\tau_1} + A_2 e^{-t/\tau_2} + B$ — intensity-weighted average lifetime:
  $$\langle\tau\rangle = \frac{A_1\tau_1^2 + A_2\tau_2^2}{A_1\tau_1 + A_2\tau_2}$$
  Report amplitude fractions alongside $\tau_1$ (often fast trapping/Auger/surface) and $\tau_2$ (radiative/bulk). Flag any $\tau_1$ approaching `Bin Resolution (ns)` as IRF-limited.

## 6. PCA vs NMF Interpretation

- **PCA**: Orthogonal variance directions; loadings may be **negative**. Interpret PC loadings as co-varying spectral bands (`positive_peaks` vs `negative_peaks`), always citing `explained_variance_ratio` and `cumulative_variance`. High L2 reconstruction error highlights localized anomalies, contamination, cosmic rays, or phase inclusions.
- **NMF**: Non-negative decomposition ($X \approx W \cdot H$); yields interpretable **endmember spectra** ($H$) and **abundance maps** ($W$). Scale-ambiguous and sensitive to negative baseline residuals (`n_clipped_negatives`).
