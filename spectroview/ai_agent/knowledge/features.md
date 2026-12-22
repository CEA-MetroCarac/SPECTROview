# SPECTROview Capabilities Reference

## Supported File Formats

- **Spectra / Maps**: `.txt`, `.csv`, Renishaw `.wdf`, HORIBA LabSpec 6 (`.l6s`, `.l6m`), LabSpec 5 (`.ngs`, `.ngc`), Galactic `.spc`, TRPL `.txt`/`.dat`.
- **Graphs DataFrames**: `.xlsx`, `.xls` (one DataFrame per sheet), `.csv`.
- **Workspace Saves**: `.spectra`, `.maps`, `.graphs` (native workspace files).

## VBF Peak Models

`Gaussian`, `Lorentzian`, `PseudoVoigt`, `GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`.

## Style Presets & Color Palettes

- **Presets**: `spectroview_light`, `spectroview_dark`, `publication`, `minimal`, `classic_scientific`, `presentation`, `high_contrast`, `grayscale`, `colorblind_safe`, `dark_presentation`.
- **Continuous palettes**: `jet`, `viridis`, `plasma`, `inferno`, `magma`, `cividis`, `turbo`, `cool`, `hot`, `YlGnBu`, `YlOrRd`, `seismic`, `bwr`, `coolwarm`, `RdBu_r`, `PiYG`, `Spectral`.
- **Discrete palettes**: `default`, `okabe_ito`, `tol_bright`, `tol_muted`, `tab10`, `Set2`, `Dark2`, `high_contrast`, `grayscale`, `publication_nature`.

## Export & Composition

- Single/batch graph export (`PNG`, `TIFF`, `SVG`, `PDF`, `EPS`) with DPI, transparency, physical size (mm/in), and theme override.
- Multi-panel figure composer (`compose_multipanel_figure`) with shared axes and panel labels.
- VBF fit results export as CSV or Excel (`export_results`).
- Advanced `MGraph` options (broken axes `axis_breaks`, inset zoom axes, annotations, `colormap_norm`: `linear`/`log`/`centered`) are set via `other_properties`.
