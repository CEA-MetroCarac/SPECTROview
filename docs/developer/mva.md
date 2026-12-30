# **Multivariate Analysis (MVA) of Raman Spectroscopic Data**

This document provides a technical overview of the Multivariate Analysis (MVA) features implemented in `SPECTROview`.

## **Architecture**

The MVA feature follows the MVVM (Model-View-ViewModel) architectural pattern:

- **Model** (`spectroview/model/analysis/m_mva.py`, `spectroview/model/analysis/m_cls.py`): Contains the core mathematics for MVA techniques — Classical Least Squares (CLS / E-CLS), Principal Component Analysis (PCA), and Non-negative Matrix Factorization (NMF). `m_cls.py` provides a pure-NumPy vectorized Schur-complement Extended CLS engine with orthonormal Legendre baseline projection, hybrid Gram-matrix Coordinate Descent (HALS) + deferred `scipy.optimize.nnls` active-set fallback, $O(K^2)$ trace-based residual/$R^2$/$\Delta\%$ metrics, and Variance Inflation Factor (VIF) collinearity diagnostics. `m_mva.py` also defines the pure-NumPy/JSON-serializable persistence containers (`MVAResultEntry`, `MapMVAState`) and `allow_pickle=False` helpers (`serialize_map_mva_state`, `deserialize_map_mva_state`, `serialize_cls_references`, `deserialize_cls_references`) stored on `MapData.mva_state` and `SpectraStore.mva_cls_references`. Uses standard numerical libraries (`numpy`, `scipy`) without requiring extra dependencies like `scikit-learn`.
- **ViewModel** (`spectroview/viewmodel/analysis/vm_mva.py`, `spectroview/viewmodel/analysis/vm_mva_thread.py`): Orchestrates the data flow. It extracts preprocessed data from active spectra, invokes the Model to perform calculations (dispatching runs above `ASYNC_ELEMENTS_THRESHOLD = 250_000` elements to the background `MVAThread` `QThread` worker), caches results, manages CLS reference spectra from the active `Spectra Viewer` selection (or its averaged spectrum when **Average selected spectra** is enabled) and external files loaded via `m_io`, pushes CLS map metrics into `Map Viewer`, synthesizes non-destructive summed/subtracted datasets, and computes per-spectrum reconstruction errors.
- **View** (`spectroview/view/components/lower_tabs/mva/`: `v_mva.py`, `v_cls_controls.py`, `v_mva_plots.py`, `v_mva_options.py`): Provides the user interface with a 7-tab plot panel (Summary, Spectrum Fit, Scree Plot, Loadings, Heatmap, Scores, Residuals), interactive parameter and CLS reference controls (`VCLSControls`), and a themed bottom plot control bar (Rescale/Home, Pan, Zoom, live coordinates, Copy to clipboard / `Ctrl + Click` TSV data copy, and Export figure) for each plot.

## **Algorithm Implementation**

The CLS engine uses Schur-complement Legendre projection and batched Gram-matrix HALS/NNLS, while PCA uses Singular Value Decomposition (SVD) on mean-centered data.

### **Visualization Enhancements**

`SPECTROview` features a comprehensive tabbed plot interface for visualizing results:

- **Summary**: 2×2 dashboard showing Spectrum Fit / fit-error overview (CLS), Scree Plot (PCA only), Loadings, and primary Score/diagnostic projections
- **Spectrum Fit** (CLS only): Stacked observed/reconstructed/baseline/individual-component overlay with a synchronized residual panel, per-spectrum $R^2$ and $\Delta\%$ badge, and `◀ / ▶` spectrum navigator
- **Scree Plot** (PCA only): Bar chart of individual variance + cumulative line
- **Loadings**: Spectral loading overlays with fill-between for visual clarity
- **Heatmap**: 2D spatial map of selected component scores (and CLS `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²`, and `Dominant Component` maps) rendered via `pcolormesh` (regular grids), `PatchCollection` (irregular grids ≤ 2,000 sites), or `scatter` (large irregular grids), reusing `map_selection.MapCanvasSelector` for single-click, `Ctrl + Click`, and drag-box selection synchronized bidirectionally across CLS, PCA, and NMF with `Map Viewer`, `Live Maps`, `Scores`, and `Spectra Viewer`
- **Scores**: 2D scatter with interactive axis selection reusing `MapCanvasSelector` and `resolve_index_selection` for single-click, `Ctrl + Click`, and drag-box selection with bidirectional synchronization and dimmed unselected points across CLS, PCA, and NMF
- **Spectra Viewer Loading Overlay**: When a single spectrum is selected and **Overlay in Spectra Viewer** is enabled, `VMMVA.build_spectrum_overlay()` constructs a method-faithful contribution payload (`MMVA.reconstruct_pca_spectrum`, `MMVA.reconstruct_nmf_spectrum`, or `MCLS.reconstruct_spectrum`) rendered inside `VSpectraViewer` (`v_plot_1d.py`) alongside a LabSpec6-style color-coded `AnchoredOffsetbox` readout
- **Residuals**: Per-spectrum reconstruction error for model quality assessment

## **Implemented Methods**

### **1. Classical Least Squares (CLS)**

CLS models each measured spectrum as a linear combination of known pure-component reference spectra (loadings) plus an optional smooth polynomial background (Extended CLS / E-CLS):

$$Y \approx C L + B P^T$$

- **Implementation Details** (`m_cls.py`): Projects both the data matrix $Y$ and normalized reference loadings $L$ orthogonally away from a discrete orthonormal Legendre polynomial basis $P$ (orders `0..4`) via a Schur complement, eliminating baseline coupling from the component Gram matrix. For non-negative fits (`non_negative=True`), it uses a fast vectorized batched Gram-matrix Coordinate Descent (HALS) solver with a deferred Lawson–Hanson active-set fallback (`scipy.optimize.nnls`) for any rare unconverged rows. Tiny batches (`N <= 16`) compute exact direct residuals to avoid floating-point cancellation on high-offset backgrounds, while large hyperspectral maps use the $O(K^2)$ trace identity for speed.
- **Reference Loading Sources**:
  - **Add selected spectra** (`+ Add selected spectra`): Snapshots the currently selected spectrum or spectra plotted in `VSpectraViewer` via `get_plotted_spectra_snapshot()`. When **Average selected spectra** is active in the viewer, it computes and adds the averaged spectrum as a single loading.
  - External spectrum files loaded via `m_io` (open-file button).
- **Parameters**:
  - *Spectral range* (`Full overlap` / `Use Zoom` radio buttons): `Full overlap` (default) auto-intersects references and data while hiding `Min`/`Max`; `Use Zoom` reveals `Min`/`Max` and pulls current `Spectra Viewer` X-axis bounds.
  - *Reference normalization* (`Ref. norm.`): `Max = 1` (`"max"`, default), `L2 Norm = 1` (`"l2"`), `Area = 1` (`"area"`), or `None (Raw)` (`"none"`).
  - *Normalize scores (%)*: Rescale post-fit scores per spectrum to percentages summing to 100% (preserving `raw_scores` for reconstruction/synthesis).
  - *Non-negative scores (NNLS)*: Enforce physically non-negative component weights.
  - *Single dominant component*: Winner-take-all assignment selecting the single best-fitting reference spectrum by minimum residual.
  - *Simultaneous baseline* / *Ord*: Orthonormal Legendre baseline (`0..4`, default: on, order `1`).
  - *Ridge α* (API / `CLSConfig.ridge_alpha` only): Optional Tikhonov regularization on the projected Gram matrix to stabilize strongly overlapping references.
- **Map Integration & Non-Destructive Synthesis**:
  - *Push to Map Viewer* (`Maps` workspace): Merges `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct`, and `CLS_R2` columns into `df_fit_results` on rounded `(Filename, X, Y)` keys without overwriting existing VBF peak-fit columns.
  - *Sum / Subtract Selected Components*: Generates a new derived dataset (added non-destructively to the workspace) containing either the reconstructed sum of selected components or the residual after subtracting them.
- **Visualizations**:
  - *Summary*: Overview of reference Loadings, dominant/score distribution, and fit error statistics.
  - *Spectrum Fit*: Stacked observed/sum/baseline/component overlay + residual subplot with `R²` and `Δ%` badge.
  - *Loadings*: Normalized reference spectra with user-assigned colors and labels.
  - *Heatmap*: Component scores plus `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²`, and `Dominant Component`.
  - *Heatmap* & *Scores*: Interactive click-to-inspect navigation syncs the clicked spectrum to `Spectra Viewer` (and `Map Viewer` in `Maps`) and switches to *Spectrum Fit*.

### **2. Principal Component Analysis (PCA)**

PCA is a dimensionality reduction technique that transforms spectra into a new coordinate system such that the greatest variance by any projection of the data lies on the first coordinate (the first principal component).

- **Implementation Details**: Implemented using Singular Value Decomposition (`numpy.linalg.svd`) on optionally mean-centered data.
- **Parameters**:
  - *Components*: Number of principal components to retain (2–50).
  - *Mean centering*: Whether to subtract the mean spectrum before SVD (default: on). This is standard practice for spectral PCA.
- **Visualizations**:
  - *Summary*: 2×2 overview dashboard combining top Scree, Loadings, and Score pairs.
  - *Scree Plot*: Displays the percentage of variance explained by each principal component and the cumulative variance.
  - *Loadings*: Visualizes the spectral contribution to each principal component, with percentage of explained variance in the legend.
  - *Heatmap*: 2D spatial score plot for a selectable component when `(x, y)` coordinates are encoded in spectrum names.
  - *Scores*: Provides a 2D scatter plot of the spectra projected onto the principal components, with interactive axis selection.
  - *Residuals*: Per-spectrum $L_2$ reconstruction error for model quality assessment.

### **3. Non-negative Matrix Factorization (NMF)**

NMF factors the data matrix into two non-negative matrices (typically $W$ and $H$). This is particularly useful for spectroscopic data, as it yields additive, non-negative components that often correspond to physical endmembers.

- **Implementation Details**: Uses the Lee & Seung multiplicative update rules. It iteratively updates the matrices to minimize the Frobenius norm of the reconstruction error.
- **Parameters**:
  - *Components*: The number of non-negative components (or endmembers) to extract from the dataset.
  - *Max Iterations*: The maximum number of multiplicative update iterations the algorithm is allowed to perform. If the algorithm does not converge within this limit, it will stop.
  - *Tolerance*: The convergence threshold. The algorithm stops early if the relative change in the reconstruction error between successive iterations falls below this value.
  - *Random Seed*: A seed value for the random number generator used to initialize the matrices. Setting a fixed seed ensures that the NMF results are reproducible across runs (default: 42).
- **Visualizations**:
  - *Summary*: Overview dashboard of Loadings and primary NMF score projections.
  - *Loadings*: Displays the non-negative spectral components (endmembers).
  - *Heatmap*: 2D spatial abundance map for a selectable NMF component when `(x, y)` coordinates are present in spectrum names.
  - *Scores*: Provides a 2D scatter plot of the concentration/abundances of these components across the dataset.
  - *Residuals*: Per-spectrum $L_2$ reconstruction error.

> **Why doesn't NMF have a Scree Plot?**  
> Unlike PCA, which strictly orders orthogonal components by the maximum variance they explain, NMF finds non-orthogonal, additive components (endmembers) that mix together. Because NMF components are not orthogonal and are not sequentially ordered by variance, an isolated percentage of "variance explained" cannot be calculated for each individual component. To evaluate an NMF model, rely on the **Residuals** plot to assess reconstruction quality, and the **Loadings** to ensure components correspond to physically meaningful spectra.

## **User Interface**

The MVA view uses a split-panel layout:

### **Left Panel (Controls)**

- **Method Selection**: Radio buttons to switch between `CLS` (default), `PCA`, and `NMF`.
- **Parameter Groups**: Dedicated group boxes for CLS (`VCLSControls`: reference table with live overlap/VIF diagnostics, solver parameters, and Map & Synthesis actions), PCA, and NMF, showing only the relevant controls for the selected method.
- **Run & Reinit Buttons**: Execute the analysis (offloading large matrices to `MVAThread`), or click **Reinit** (`btn_reinit` / `reinit_requested`, kept enabled while busy) to cancel any active worker and explicitly clear persisted and displayed MVA results for the current map via `vm_mva.clear_results()` (emitting `results_cleared` to clear `v_mva` and refresh the viewer overlay) while preserving other maps' MVA results, map context, and CLS references.
- **Export Section**: Sends scores (with spatial `(X, Y)` coordinates attached when available) to the `Graphs` workspace.

### **Right Panel (Tabbed Plots)**

Each plot type occupies its own tab in a `QTabWidget`:

- **Summary**: Combined overview grid (Spectrum Fit / fit-error overview [CLS], Scree Plot [PCA], Loadings, and primary Score/diagnostic projections).
- **Spectrum Fit** (CLS only): Per-spectrum decomposition overlay with residual panel and `◀ / ▶` navigator.
- **Scree Plot** (PCA only): Variance explained per component.
- **Loadings**: Spectral loading/reference profiles.
- **Heatmap**: 2D spatial map of selected component scores or CLS fit-error/dominant metrics with synchronized single-click, `Ctrl + Click`, and drag-box selection across CLS, PCA, and NMF (requires `(x, y)` coordinates).
- **Scores**: Interactive 2D scatter with axis selection and synchronized single-click, `Ctrl + Click`, and drag-box selection across CLS, PCA, and NMF.
- **Residuals**: Per-spectrum reconstruction quality.

Each tab includes a themed bottom control bar (backed by a hidden `matplotlib` `NavigationToolbar2QT`) providing Rescale/Home, Pan, Zoom, live coordinates, a **More view options** gear menu (`MVAOptionsMenuMixin` in `lower_tabs/mva/v_mva_options.py`), Copy figure to clipboard (`Ctrl + Click` copies Excel-ready tab-separated data), and Export figure actions. All plots default to `DEFAULT_COLORS` and heatmaps default to the `jet` colormap; users can select color palettes (`get_colors_for_palette`), heatmap colormaps, Light/Dark plot themes, X-axis units, line width, dot size, legend visibility/outside placement, loading fill area, gridlines, **Remove Outlier** (`remove_outlier`, enabled by default for continuous heatmaps via shared `map_selection.remove_map_outliers`, skipped for discrete `Dominant Component` IDs; uses `adjustable="box"` aspect handling to match `VMapViewer` without fixed-limit Matplotlib warnings), and copied figure size/theme.

## **Data Pipeline**

1. **Selection**: MVA operates exclusively on the *active* (checked) spectra in the `SPECTROview` workspace. `CLS` operates on 1 or more active spectra (`N >= 1`) with at least one enabled reference, whereas `PCA` and `NMF` require at least 2 active spectra (`N >= 2`).
2. **Preprocessing**: `VMMVA` pulls data directly from `SpectraStore` (`md.Y` when preprocessed, falling back to `md.Y0` when raw), meaning it operates on data that has already undergone user-configured preprocessing steps (`baseline` subtraction, cropping, X-correction).
3. **Interpolation**: If the selected spectra (or CLS reference spectra) have varying wavenumber axes, they are automatically intersected to their common overlap range and interpolated onto a unified grid (the active dataset grid).
4. **Persistence, Synchronization & Overlay**: In `Maps` mode, each `MapData.mva_state` (`MapMVAState`, excluded from `_VERSIONED_FIELDS`) persists results independently per method (`cls`, `pca`, `nmf`), and workspace-level CLS references are mirrored on `SpectraStore.mva_cls_references`. In `Spectra` mode, per-method results persist in `VMMVA._spectra_mva_state`. Switching maps, toggling method radio buttons (`VMVA.method_changed` → `VMMVA.set_active_method()`), or clicking empty space in `VMapsList` never destroys saved results; instead, `VMMVA` restores matching entries without recomputation (emitting `status_updated` silently) while `VMVA` restores the corresponding UI parameters (`_set_method_checked_silently()`, `_apply_payload_params()`, `VCLSControls.apply_config()`), or emits `results_cleared` so unrun maps/methods show placeholders. Saving a `.maps` workspace (via either `SpectraPersistenceMixin.save_work()` or `service_datasets.save_workspace()`) serializes `mva_state` and `mva_cls_references` with `allow_pickle=False` and reconstructs `data_matrix` on reload without duplicating raw spectra on disk (falling back gracefully when `data_matrix` is `None` in CLS Spectrum Fit, Summary, and TSV copy). `VMMVA.set_store()` only mirrors CLS references onto the same store instance so loading a new `.maps` archive never overwrites its saved `mva_cls_references` before `sync_from_store(..., load_cls_refs=True)` runs. Older `.maps` files lacking MVA data and corrupted `mva_state` entries load cleanly. Workspaces maintain `selected_fnames` as the single source of truth. External synchronization helpers (`VMVA.set_selected_fnames`, `VMapViewer.set_selected_points`, `VLiveMaps.set_selected_points`, `VSpectraList.set_selected_fnames`) are strictly silent to prevent recursive signal loops, guarded by `_syncing_mva_selection`.
5. **Export**: The results (component weights and fit-quality metrics for CLS, scores for PCA, or $W$ matrix for NMF) can be exported directly to the `Graphs` workspace with spatial `(X, Y)` coordinates attached whenever available.

## **Citations and References**

If these features are used to generate results for publication, users are kindly requested to cite the relevant literature for the implemented algorithms:

[1] **CLS / active-set NNLS algorithm**: Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).

[2] **PCA algorithm**: Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.

[3] **NMF algorithm**: Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
