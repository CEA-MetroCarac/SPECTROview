---
name: spectroview-raman-pl-interpretation
category: interpretation
description: >-
  Interpret Raman, photoluminescence (PL), time-resolved PL (TRPL), and
  multivariate (PCA/NMF) spectroscopic results, assign characteristic phonon
  and excitonic bands (Si, MoS2/WS2/TMDs, graphene/carbon, GaN, oxides), and
  choose physically appropriate multi-peak fit models with strict evidence
  grounding. Use when explaining peak shifts, FWHM broadening, Fano asymmetry,
  strain vs doping, layer thickness, exciton/trion emission, lifetimes, or
  unknown spectra.
triggers:
  - interpret
  - interpretation
  - assign
  - assignment
  - strain
  - doping
  - redshift
  - blueshift
  - bandgap
  - exciton
  - trion
  - biexciton
  - defect
  - crystallinity
  - disorder
  - mos2
  - ws2
  - tmd
  - graphene
  - gan
  - sic
  - monolayer
  - bilayer
  - layer thickness
  - fano
  - quenching
  - lifetime
  - unknown material
  - unknown spectrum
  - explain peak
  - what peak
  - physical meaning
workspaces:
  - spectra
  - maps
---

# Raman, PL & TRPL Scientific Interpretation

Use this skill alongside `detect_peaks`, `get_fit_results`, `run_pca`/`run_nmf`, and `spectroscopy_calculator` to convert raw fitted numbers into rigorous, evidence-grounded material physics.

## Strict Evidence-Grounding Protocol

1. **Zero fabrication**: Quote only exact peak positions (`x0`), `fwhm`, `ampli`, `area`, `R2`, ratios, quantiles, and metadata returned by SPECTROview tools.
2. **Verify calibration & units first**: Check `x_axis.unit_hint`, `metadata` (`Laser Wavelength (nm)`, `Grating`, `Objective Used`, `Exposure Time (s)`, `Laser Power (%)`, `Bin Resolution (ns)`), and any `calibration_hint` (~520.7 cm⁻¹ Si reference). Convert between `cm-1`, `nm`, and `eV` via `spectroscopy_calculator` (`absolute_units`, `raman_shift`) before comparing PL vs Raman bands.
3. **Structure every interpretation into three explicit sections**:
   - **Quantitative Observations** — verbatim fitted values, shifts ($\Delta x_0$), peak separations ($\Delta\omega$), area/intensity ratios, spatial quantiles (`median`, `p5`, `p95`, `std`), and metadata.
   - **Processing & Model Limitations** — fit window, baseline method, lineshape assumptions, convergence rate, `bound_warnings`, `residual_warnings`, and instrument confounders (grating resolution, laser heating, IRF bin width).
   - **Physical Hypotheses** — framed explicitly as hypotheses consistent with the observations (never state uncalibrated strain %, carrier density, or defect density as measured fact).

## Model-Selection Cheat Sheet

- **Crystalline Raman phonon modes** (Si, TMDs, GaN): `Lorentzian` (or `PseudoVoigt` when instrumental broadening is significant).
- **Heavily doped / metallic Raman modes** (p+/n+ Si, metallic SWCNTs): `Fano` (inspect `q` sign and magnitude).
- **Strain-gradient / phonon-confined asymmetric Raman peaks**: `LorentzianAsym`.
- **PL excitonic / defect bands**: `Gaussian` or `PseudoVoigt`; asymmetric band-tail emission: `GaussianAsym`.
- **TRPL decay curves**: `DecaySingleExp` (single dominant lifetime) or `DecayBiExp` (fast trapping $\tau_1$ + slower radiative $\tau_2$).
- **Unknown material workflow**: Never guess and blindly fit one assumed model — inspect full-range + windowed `detect_peaks`, summarize observations vs candidate material hypotheses, and ask one concise confirmation question when ambiguous.

## Confounder Checklist

- **Laser heating vs tensile strain**: Both redshift peaks; check if FWHM also broadened and inspect `Laser Power (%)` + objective NA (`spectroscopy_calculator("spot_size", ...)`).
- **Overlap vs intrinsic asymmetry**: Structured residual peaks (`fit_quality.warnings`) indicate a missing shoulder/trion component rather than pure Fano/asymmetric broadening.
- **Map outliers**: Prefer robust spatial statistics (`median`, `p5`, `p95`, `IQR`) over raw `min`/`max` when summarizing wafer or 2D maps.

For material-specific mode positions, strain/doping vector rules, and PCA/NMF interpretation, fetch [material_modes_and_physics.md](./references/material_modes_and_physics.md) via `get_skill(skill_name="spectroview-raman-pl-interpretation", reference="material_modes_and_physics.md")`.
