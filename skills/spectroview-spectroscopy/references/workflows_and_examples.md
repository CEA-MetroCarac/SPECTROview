# End-to-End Workflows & Command Examples

> Replace `<SKILL_DIR>` with the directory containing `SKILL.md` (e.g., `skills/spectroview-spectroscopy` inside the repo, or `~/.gemini/config/skills/spectroview-spectroscopy` when installed globally).

---

## Workflow 1 — Inspect & Fit a Single Raman Spectrum (`MoS2_Raman.spc`)

**User request**: *"Inspect `MoS2_Raman.spc`, remove the baseline between 340 and 450 cm⁻¹, fit the $E^1_{2g}$ and $A_{1g}$ peaks, and interpret the result."*

1. **Inspect raw file, metadata, noise, and peaks**:
   ```powershell
   python "<SKILL_DIR>/scripts/inspect_data.py" "examples/spectroscopic_data/MoS2_Raman.spc"
   ```
2. **Auto-detect peaks in the ROI and generate a GUI-compatible template**:
   ```powershell
   python "<SKILL_DIR>/scripts/detect_peaks.py" "examples/spectroscopic_data/MoS2_Raman.spc" `
     --range-min 340 --range-max 450 --baseline-mode arpls --baseline-coef 5.0 `
     --model Lorentzian --labels E2g,A1g --max-peaks 2 `
     --save-template "scratch/mos2_template.json"
   ```
3. **Fit, validate, save workspace & plot**:
   ```powershell
   python "<SKILL_DIR>/scripts/fit_spectra.py" "examples/spectroscopic_data/MoS2_Raman.spc" `
     --template "scratch/mos2_template.json" `
     --save-workspace "scratch/mos2_fitted.spectra" `
     --export-results "scratch/mos2_fit.csv" `
     --plot-out "scratch/mos2_fit.png"
   ```
4. **Report**: Check `validation.convergence_rate == 1.0`, `validation.r_squared`, and `validation.bound_warnings`, then report `x0_E2g`, `x0_A1g`, $\Delta\omega = x_{0,A1g} - x_{0,E2g}$, `fwhm_*`, `area_*`, and `R2`.

---

## Workflow 2 — Batch Compare Multiple Discrete Spectra (`1ML` vs `3ML`)

**User request**: *"Compare the Si peak across `spectrum1_1ML.txt`, `spectrum2_1ML.txt`, and `spectrum3_3ML.txt`."*

1. **Inspect all files together**:
   ```powershell
   python "<SKILL_DIR>/scripts/inspect_data.py" `
     "examples/spectroscopic_data/spectrum1_1ML.txt" `
     "examples/spectroscopic_data/spectrum2_1ML.txt" `
     "examples/spectroscopic_data/spectrum3_3ML.txt"
   ```
2. **Run VBF batch fit across all three spectra**:
   ```powershell
   python "<SKILL_DIR>/scripts/fit_spectra.py" `
     "examples/spectroscopic_data/spectrum1_1ML.txt" `
     "examples/spectroscopic_data/spectrum2_1ML.txt" `
     "examples/spectroscopic_data/spectrum3_3ML.txt" `
     --range-min 490 --range-max 550 --baseline-mode arpls --baseline-coef 5.0 `
     --labels Si --peaks-json '[{"model":"Lorentzian","x0":{"value":520.5,"min":515,"max":526},"ampli":{"value":3000,"min":0,"max":1e7},"fwhm":{"value":4.0,"min":0.5,"max":15}}]' `
     --export-results "scratch/batch_si.csv" --plot-out "scratch/batch_si.png"
   ```

---

## Workflow 3 — Vectorized Hyperspectral Map Fitting, Heatmap & Line Profile (`2Dmap_Si.txt`)

**User request**: *"Fit all 1,681 pixels of `2Dmap_Si.txt`, map the Si peak position, and extract a line profile across the center."*

1. **Inspect the map**:
   ```powershell
   python "<SKILL_DIR>/scripts/inspect_data.py" "examples/spectroscopic_data/2Dmap_Si.txt" --plot-out "scratch/si_overview.png"
   ```
2. **Batch fit all 1,681 spectra with VBF and save `.maps` workspace**:
   ```powershell
   python "<SKILL_DIR>/scripts/fit_spectra.py" "examples/spectroscopic_data/2Dmap_Si.txt" `
     --template "examples/fit_benchmarking_data/predefined_fit_models/fit_model_Si_.json" `
     --loss soft_l1 --f-scale 1.0 `
     --save-workspace "scratch/si_fitted.maps" `
     --export-results "scratch/si_fitted.csv" `
     --plot-out "scratch/si_rep_fit.png"
   ```
3. **Generate `x0_Si` heatmap and extract a line profile**:
   ```powershell
   python "<SKILL_DIR>/scripts/analyze_map.py" "scratch/si_fitted.maps" `
     --action fit_map --column x0_Si --plot-out "scratch/si_x0_map.png"
   python "<SKILL_DIR>/scripts/analyze_map.py" "scratch/si_fitted.maps" `
     --action line_profile --column x0_Si --p1 -10 0 --p2 10 0 --n-samples 80 `
     --export-csv "scratch/si_profile.csv" --plot-out "scratch/si_profile.png"
   ```

---

## Workflow 4 — Photoluminescence Map Analysis & PCA/NMF (`mapls6.l6m`)

**User request**: *"Inspect the PL map `mapls6.l6m`, map the 1.88 eV peak vs 2.33 eV band ratio, extract a spectrum at (0, 0), and run PCA to find outliers."*

1. **Inspect**:
   ```powershell
   python "<SKILL_DIR>/scripts/inspect_data.py" "examples/spectroscopic_data/mapls6.l6m" --plot-out "scratch/pl_overview.png"
   ```
2. **Band intensity & band-ratio mapping (no fitting required)**:
   ```powershell
   python "<SKILL_DIR>/scripts/analyze_map.py" "examples/spectroscopic_data/mapls6.l6m" `
     --action band_map --x-min 1.80 --x-max 1.98 --ratio-min 2.20 --ratio-max 2.40 `
     --plot-out "scratch/pl_ratio_map.png"
   ```
3. **Extract nearest pixel or ROI spectrum**:
   ```powershell
   python "<SKILL_DIR>/scripts/analyze_map.py" "examples/spectroscopic_data/mapls6.l6m" `
     --action extract_spectra --xy 0.0 0.0 --export-csv "scratch/pl_center.csv"
   ```
4. **Run PCA + anomaly detection**:
   ```powershell
   python "<SKILL_DIR>/scripts/run_mva.py" "examples/spectroscopic_data/mapls6.l6m" `
     --method pca --n-components 3 --range-min 1.6 --range-max 2.1 `
     --export-scores "scratch/pl_pca_scores.csv" --plot-out "scratch/pl_pca.png"
   ```

---

## Workflow 5 — Semiconductor Wafer Zone & Quadrant Analysis (`wafer1_process1.csv`)

```powershell
python "<SKILL_DIR>/scripts/analyze_map.py" "examples/spectroscopic_data/wafer1_process1.csv" `
  --map-type wafer_300 --action band_map --x-min 500 --x-max 540 `
  --wafer-size 300 --plot-out "scratch/wafer_band.png"

python "<SKILL_DIR>/scripts/analyze_map.py" "examples/spectroscopic_data/wafer1_process1.csv" `
  --map-type wafer_300 --action zone_stats --x-min 500 --x-max 540
```

---

## Workflow 6 — TRPL Exponential Decay Fitting (`specturm_TRPL.dat`)

```powershell
python "<SKILL_DIR>/scripts/inspect_data.py" "examples/spectroscopic_data/specturm_TRPL.dat"
python "<SKILL_DIR>/scripts/fit_spectra.py" "examples/spectroscopic_data/specturm_TRPL.dat" `
  --labels TRPL --peaks-json '[{"model":"DecaySingleExp","A":{"value":1100,"min":0,"max":1e6},"tau":{"value":10.0,"min":0.05,"max":500},"B":{"value":60,"min":0,"max":1000}}]' `
  --plot-out "scratch/trpl_fit.png"
```

---

## Workflow 7 — Spectroscopic Quick Calculators

```powershell
python "<SKILL_DIR>/scripts/spectroscopy_calc.py" convert-abs --value 532 --from-unit nm
python "<SKILL_DIR>/scripts/spectroscopy_calc.py" convert-rel --laser-wavelength-nm 532.43 --shift-cm1 3666.18
python "<SKILL_DIR>/scripts/spectroscopy_calc.py" spot-size --wavelength-nm 532 --na 0.9 --working-distance-mm 1.0 --laser-power-mw 1.5
```
