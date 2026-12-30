## **Multivariate Analysis (MVA)**

**SPECTROview** features built-in Multivariate Analysis (MVA) tools, easily accessible from the dedicated **Multivariate Analysis (MVA)** tab located within both the `Spectra` and `Maps` workspaces.

> **Note**: `CLS` (default) works on 1 or more active spectra (`N >= 1`) with at least one enabled reference spectrum, whereas `PCA` and `NMF` require a minimum of 2 active spectra to run.

### **1. Supported Algorithms**

#### **1.1. Classical Least Squares (CLS)**

A supervised mixture-fitting method that quantifies how strongly known pure-component reference spectra (loadings) contribute to each measured spectrum, with an optional simultaneous polynomial baseline (Extended CLS / E-CLS).

- **Reference Spectra (Loadings)**: Add one or more pure-component spectra using:
  - **+ Add selected spectra**: Add the currently selected spectrum or spectra plotted in `Spectra Viewer`. When **Average selected spectra** is active in the viewer, the averaged spectrum is added as a single loading.
  - **Load Files...** *(open-file icon)*: Load external spectrum files from disk via `m_io` (TXT, CSV, WDF, SPC, L6S, NGS, DAT).
  - A live overlap and **VIF** (Variance Inflation Factor) badge warns when reference spectra share insufficient wavenumber overlap or are strongly collinear.
- **CLS Parameters** *(listed from top to bottom)*:

  - **Spectral range** (`Full overlap` / `Use Zoom` radio buttons, default: `Full overlap`):
    - *Full overlap*: Automatically restricts the fit to the maximum spectral interval shared by the target spectra and all enabled reference spectra (no extrapolation). The `Min` and `Max` spinboxes remain hidden in this mode to keep the panel compact.
    - *Use Zoom*: Reveals the `Min` and `Max` spinboxes and copies the active X-axis zoom limits from `Spectra Viewer`. Click **Use Zoom** again after zooming to a new spectral region, or edit `Min` and `Max` manually, to isolate specific bands or exclude noisy/artifact regions.
  - **Ref. norm.** (`Reference normalization`, default: `Max = 1`): Rescales each enabled reference spectrum $L_k$ inside the active fitting range *before* solving $y \approx \sum_k c_k L_k + b$ so scores remain comparable across references. When **Normalize scores (%)** is off, the **Scores** plot axes show these fitted amplitudes $c_k$ directly, so their numeric scale depends on **Ref. norm.** and radial spread reflects total signal-strength, thickness, or focus variations:
    - *Max = 1* *(default)*: Divides each reference by its maximum absolute intensity ($\max |L_k|$) inside the fitting range. Fitted scores express relative **peak-height contributions** (easy to interpret visually when peaks have distinct intensities).
    - *L2 Norm = 1*: Scales each reference to unit Euclidean vector length ($\|L_k\|_2 = 1$). Equalizes total spectral energy across narrow sharp peaks and broad bands, giving the best **numerical conditioning** when mixing bands of different widths.
    - *Area = 1*: Divides each reference by its integrated absolute area ($\int |L_k(x)|\,dx$) across the fitting range. Fitted scores represent **integrated-intensity contributions**, which is often preferable when chemical abundance scales with band area rather than peak height.
    - *None (Raw)*: Keeps raw reference intensities unscaled. Use this when pure-component references and sample spectra were acquired under identical conditions (laser power, integration time, optics) so a score of `1.0` equals the intensity of the pure standard.
  - **Normalize scores (%)** (default: off): Post-fit percentage closure ($s_k(\%) = 100 \times c_k / \sum_j c_j$) that divides out total intensity variations so displayed component scores sum to `100%` per spectrum (e.g., compositional fractions). Spectral reconstruction, residuals, and dataset synthesis always retain the true physical amplitudes (`raw_scores`). Note that with **2 references** ($K = 2$), every spectrum obeys $A(\%) + B(\%) = 100\%$, so the 2D **Scores** plot mathematically collapses onto the diagonal line $B(\%) = 100 - A(\%)$; with **3 or more references** ($K \ge 3$), points span the triangle $A(\%) + B(\%) \le 100\%$. Keep this unchecked when inspecting absolute intensity vs. composition in 2-component **Scores** plots, and enable it for intensity-invariant `0–100%` **Heatmaps** or multi-component fractions.
  - **Non-negative scores (NNLS)** (default: on): Constrains every component score to be non-negative ($c_k \ge 0$) using Non-Negative Least Squares, enforcing physically valid additive mixtures. Disable only for exploratory unconstrained OLS fitting (e.g., to inspect negative mismatch artifacts).
  - **Single dominant component** (default: off): Winner-take-all classification mode that assigns each spectrum exclusively to the single reference spectrum producing the lowest residual (all other component scores are set to `0`). Useful for identifying pure-phase domains across a map.
  - **Simultaneous baseline** & **Ord** (`0–4`, default: on, order `1`): Jointly fits a per-spectrum orthonormal Legendre polynomial background alongside the CLS references (`0` = constant offset, `1` = linear tilt, `2` = quadratic curvature, `3–4` = higher-order smooth fluorescence drift). Keep **Ord** low so the baseline does not absorb broad spectral bands, and disable this option when both target data and reference spectra are already baseline-subtracted.
- **Map & Synthesis**:
  - **Push to Map Viewer** *(in `Maps`)*: Merges `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct`, and `CLS_R2` columns into the map fit results table so they can be viewed as 2D/wafer heatmaps in `Map Viewer`.
  - **Sum Selected Components** / **Subtract Selected Components**: Non-destructively creates a new derived dataset containing either the reconstructed sum of the selected components or the residual after subtracting them.
- **Available Visualizations**: Summary dashboard, Reference Loadings, **Spectrum Fit** (stacked observed/sum/baseline/component overlay with residual panel and `◀ / ▶` navigator), 2D spatial component and fit-error Heatmaps, Scores, and Residuals.

<div align="center">
  <img src="../assets/user_manual/MVA/mva_cls_spectrum_fit.png" alt="CLS Spectrum Fit for MoS2 flake on Si substrate" width="900"><br>
  <i>CLS Spectrum Fit of a mixed MoS₂-on-Si pixel from <code>examples/fit_benchmarking_data/2_MoS2_map.txt</code> using two loadings (<code>MoS2</code> in red, <code>Si</code> in green) with simultaneous linear baseline (<code>R² = 0.996</code>, <code>Δ(%) = 5.27%</code>).</i>
</div>

#### **1.2. Principal Component Analysis (PCA)**

A statistical procedure that orthogonally transforms and reduces the dimensionality of complex spectral datasets, revealing the most significant patterns of variance. The implementation uses Singular Value Decomposition (SVD).

  - **Parameters**:
    - *Components* (2–50, default: `5`): Number of principal components to retain.
    - *Mean centering* (on/off): Whether to subtract the mean spectrum before analysis. Default: on.
  - **Available Visualizations**: Summary dashboard, Scree plots (variance explained), Principal Component Loadings, 2D spatial component Heatmap, Score plots, and Residual reconstruction error plots.

#### **1.3. Non-negative Matrix Factorization (NMF)**

A powerful decomposition algorithm that factors the spectral data into distinct, additive, non-negative components, often representing pure chemical endmembers.

  - **Parameters**:
    - *Components* (2–50, default: `5`): Number of non-negative components to extract.
    - *Max Iterations* (50–5000, default: `500`): Maximum number of update iterations.
    - *Tolerance* (default: `1e-4`): Convergence threshold for early stopping.
    - *Random Seed* (default: `42`): For reproducible results.
  - **Available Visualizations**: Summary dashboard, Component Loadings, 2D spatial component Heatmap, Score plots, and Residual reconstruction error plots.

> **Why doesn't NMF have a Scree Plot?**  
> Unlike PCA, which strictly orders orthogonal components by the maximum variance they explain, NMF finds non-orthogonal, additive components (endmembers) that mix together. Because NMF components are not orthogonal and are not sequentially ordered by variance, an isolated percentage of "variance explained" cannot be calculated for each individual component. To evaluate an NMF model, rely on the **Residuals** plot to assess reconstruction quality, and the **Loadings** to ensure components correspond to physically meaningful spectra.

------

### **2. User Interface**

The **Multivariate Analysis (MVA)** tab features a **split-panel layout**:

#### **2.1. Left Panel - Controls**

- **Method Selection**: Choose between `CLS` (default), `PCA`, and `NMF` using radio buttons.
- **Parameter Controls**: All adjustable parameters are available as interactive GUI elements (spinboxes, checkboxes, reference table). Only the controls relevant to the selected method are displayed.
- **Run Button**: Click "▶ Run Analysis" to execute the analysis with the current parameters (large maps automatically run on a background worker thread). Click the adjacent **Reinit** button to cancel any running MVA job and explicitly clear MVA results, plots, selections, and `Spectra Viewer` overlays for the current map (other maps' saved MVA results, loaded data, and your CLS reference library are preserved).
- **Export**: Send results (scores, with spatial `(X, Y)` coordinates when available) to the `Graphs` workspace for further analysis.

#### **2.2. Right Panel - Tabbed Plots**

Results are displayed across multiple tabs, each with a themed bottom control bar (Rescale/Home, Pan, Zoom, live coordinates, Copy to clipboard / `Ctrl + Click` TSV data copy, and Export figure):

| Tab | CLS | PCA | NMF | Description |
|-----|-----|-----|-----|-------------|
| **Summary** | ✅ | ✅ | ✅ | A combined dashboard plot showing Spectrum Fit / fit-error overview [CLS], Scree [PCA], Loadings, and Scores |
| **Spectrum Fit** | ✅ | - | - | Per-spectrum observed, reconstructed sum, baseline, and component overlay with residual subplot and `◀ / ▶` navigator |
| **Scree Plot** | - | ✅ | - | Bar chart of explained variance per component with cumulative line |
| **Loadings** | ✅ | ✅ | ✅ | Spectral loading or reference profiles overlaid on the wavenumber axis |
| **Heatmap** | ✅ | ✅ | ✅ | 2D spatial score map for a selectable component with click, `Ctrl + Click`, and drag-box selection synchronized with `Map Viewer`, `Scores`, and `Spectra Viewer`, plus CLS `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²`, and `Dominant Component` *(when `(x, y)` coordinates exist)* |
| **Scores** | ✅ | ✅ | ✅ | 2D scatter plot with selectable X/Y component axes and click, `Ctrl + Click`, and drag-box selection synchronized with `Map Viewer`, `Heatmap`, and `Spectra Viewer` |
| **Residuals** | ✅ | ✅ | ✅ | Per-spectrum reconstruction error for assessing model quality |

### **3. Tips**

- In **CLS**, inspect individual spectra in **Spectrum Fit** to verify component decomposition and residuals; toggle **Components**, **Sum**, **Baseline**, and **Residual** overlays as needed.
- Click, `Ctrl + Click`, or drag a selection rectangle on **Heatmap** or **Scores** (in **CLS**, **PCA**, or **NMF**) to select one or multiple spectra/pixels. Selections stay bidirectionally synchronized across `Map Viewer` (including detached map viewer windows), `Live Maps`, MVA **Heatmap**, MVA **Scores**, and `Spectra Viewer` (and **Spectrum Fit** in CLS). Selected pixels are outlined in red; selected score points are highlighted while unselected points dim for clarity.
- When a **single spectrum/pixel** is selected and **Overlay in Spectra Viewer** is checked (enabled by default in the MVA left panel), `Spectra Viewer` automatically overlays the MVA loading/component contributions, the reconstructed spectrum (`Sum Fit` / `Reconstruction`), optional `Baseline` (CLS) or `Mean` (PCA), and a compact color-coded readout box showing component scores, `R²`, and `Δ(%)`:
  - **CLS**: overlays each scaled reference loading (`raw_scores[i, k] * loadings_aligned[k]`, anchored on the fitted baseline when enabled) plus `Sum Fit`.
  - **PCA**: overlays the `Mean` spectrum (when mean centering is enabled) and signed loading contributions (`scores[i, k] * loadings[k]`) around zero, plus the full `Reconstruction`.
  - **NMF**: overlays non-negative additive components (`W[i, k] * H[k]`) and the full `Reconstruction`.
  - Selecting multiple spectra automatically hides the single-spectrum MVA overlay to avoid clutter. MVA results are persisted independently for each map and method (`CLS`, `PCA`, `NMF`): switching maps, toggling between methods, or clicking empty space in the Maps list does not destroy existing results, and returning restores both the plots and the saved method parameters automatically without recomputation (also saved and reopened with `.maps` workspaces alongside your CLS references, while keeping older `.maps` files fully compatible). Even if a map's spectral dimensions later change, saved CLS scores and loadings remain viewable without crashing. Click **Reinit** whenever you want to explicitly clear the current map's MVA results.

<div align="center">
  <img src="../assets/user_manual/MVA/mva_cls_heatmap_overlay.png" alt="Synchronized CLS Heatmap selection and Spectra Viewer loading overlay" width="900"><br>
  <i>Modern Gray — Single MoS₂-on-Si pixel selected on the CLS <strong>Heatmap</strong>, synchronized with <code>Map Viewer</code> (red outlines), and overlaid in <code>Spectra Viewer</code> with scaled <code>MoS2</code> / <code>Si</code> loadings, <code>Baseline</code>, <code>Sum Fit</code>, and color-coded readout box.</i>
</div>

<div align="center">
  <img src="../assets/user_manual/MVA/mva_scores_multiselect_sync.png" alt="Multi-point CLS Scores selection synchronized with Map Viewer and Spectra Viewer" width="900"><br>
  <i>Modern Gray — Multi-point selection on the CLS <strong>Scores</strong> plot (<code>MoS2</code> vs <code>Si</code>) highlighting the flake cluster in <code>Map Viewer</code> and displaying all corresponding spectra in <code>Spectra Viewer</code> (single-spectrum overlay automatically hidden).</i>
</div>

<div align="center">
  <img src="../assets/user_manual/MVA/mva_pca_heatmap_overlay.png" alt="PCA Heatmap selection and signed loading contributions overlay in Spectra Viewer" width="900"><br>
  <i>Modern Gray — PCA (3 components, mean-centered) on the same MoS₂-on-Si map showing the <code>PC1</code> spatial score map and the signed <code>PC1</code>/<code>PC2</code>/<code>PC3</code> loading contributions, dotted <code>Mean</code>, and dash-dot <code>Reconstruction</code> in <code>Spectra Viewer</code>.</i>
</div>

- Monitor the live overlap and **VIF** badge when adding CLS references: high VIF values indicate strongly overlapping references where narrowing the X range via **Use Zoom**, lowering the baseline **Ord**, or removing collinear references can stabilize scores (Tikhonov `ridge_alpha` regularization is also available through the Python API / `CLSConfig`).
- Use **Push to Map Viewer** (`Maps`) to inspect CLS component and error maps with full wafer/profile tools, or **Subtract Selected Components** to remove a known substrate or background phase without altering your original dataset.
- Use the **Scree Plot** (PCA) to determine the optimal number of components (look for the "elbow" in the cumulative variance curve).
- The **Loadings** plot shows which spectral features contribute most to each component.
- The **Heatmap** tab visualizes where a chosen component score concentrates across spatial `(x, y)` map coordinates.
- The **Scores** plot reveals groupings and outliers in your dataset.
- The **Residuals** tab helps identify spectra that are poorly reconstructed by the model.
- Each plot tab includes a **themed bottom toolbar** for resetting the view (Home), panning, zooming, reading live cursor coordinates, opening **More view options** (gear menu: Light/Dark plot theme, X-axis unit, color palette defaulting to `DEFAULT_COLORS`, heatmap colormap defaulting to `jet`, line width, dot size, legend show/outside, fill loading area, grid, Remove Outlier *(checked by default for heatmaps)*, copied figure size/theme, and reset), copying figures to the clipboard (hold `Ctrl + Click`, or `Cmd + Click` on macOS, to copy Excel-ready tab-separated plot data), and exporting images (PNG, SVG, PDF, TIFF, EPS).

-----

### **4. Citations and References**

If you use these MVA features to generate results for a publication, we kindly ask that you cite the following papers describing the underlying implementations and core algorithms:

- **CLS / active-set NNLS algorithm**: Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).
- **PCA algorithm**: Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.
- **NMF algorithm**: Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
