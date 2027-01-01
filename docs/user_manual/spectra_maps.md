## **Workspace: Spectra and Maps**

The `Maps` and `Spectra` workspaces share a unified design and many core features. However, the `Maps` workspace includes specialized tools engineered for handling large hyperspectral datasets.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/sepctra_maps_ws.gif" alt="Spectra and Maps Workspaces" width="900"><br>
  <i>Interface overview of the <code>Spectra</code> and <code>Maps</code> workspaces. Both interfaces are divided into three primary sections: Top-left (<code>SpectraViewer</code>), bottom-left (<code>FitModelBuilder</code>), and right (<code>SpectraList</code> / <code>MapList</code>).</i>
</div>

_______

### **1. `MapList` and `MapViewer`**

`MapList` and `MapViewer` are widgets designed for the efficient navigation and management of your hyperspectral datasets. The `MapList` displays all loaded map files, including wafer maps and standard 2D maps.

The action buttons located beside the `MapList` allow you to: (1) view the selected map data, (2) delete the selected map(s) from the workspace, or (3) save all selected map(s) as CSV files into a chosen folder.

You can easily navigate between loaded 2D maps using the `MapList`, select multiple maps with `Ctrl+Click` or `Shift+Click`, and **drag and drop** one or more selected maps within the list to reorder them (updating Live Maps comparison order while keeping your active Primary map unchanged). The Primary selected map is rendered in the `MapViewer`. When opening a map with no prior selection, **the first spectrum in the map is automatically selected** and highlighted on the heatmap plot, immediately rendering its curve in `SpectraViewer` and synchronizing the baseline, peak table, and metadata. When switching between loaded maps, **your currently selected data points are maintained** (matching spatial coordinates, or valid positions on shifted maps, and falling back to the first point only if none match). By default, the `MapViewer` displays a heatmap of signal "Intensity" or "Area". If the map has been fitted, you can select and visualize the heatmap of any fitted parameter.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/maps_switching.gif" alt="Switching Maps" width="350"><br>
</div>


- Dual sliders allow you to quickly adjust the spectral range and the data range of the heatmap plot.
- Navigation toolbar controls (**Home / Rescale**, **Pan / Drag**, and **Zoom**) let you interactively navigate, pan, and zoom into map regions using unified SPECTROview vector buttons.
- You can open several `MapViewer` instances simultaneously to compare different fitted parameters.
- The options (`…`) menu includes a **Color scale** selector to switch the heatmap between **Linear** and **Log** normalization. Log is useful when values span several orders of magnitude; it automatically falls back to linear when the data range is not strictly positive.
- The **Export** button next to **Copy** saves the rendered map directly to **PNG**, **SVG**, **PDF**, **TIFF**, or **EPS** with configurable DPI, transparent background, and Light/Dark theme.
- **Line Profile Mode**: In the **Select map type** dropdown, choose **Line Profile** (automatically selected when loading 1D line-scan datasets such as collinear profiles) to plot the selected Z-parameter as an interactive full-canvas 1D curve instead of a thin single-pixel line. Click a point to select its spectrum, use `Ctrl+Click` to toggle multiple points, `Shift+Click` for a contiguous range, click-and-drag horizontally to select a range band (`Ctrl+Drag` to append), or step/extend with the `Left`/`Right` (`Shift+Left`/`Shift+Right`) arrow keys. Hovering snaps the readout to the nearest position, Z value, and rank (`#i/N`). Switching between **Line Profile**, **2Dmap**, and wafer modes never modifies your underlying spectral data, and each map's selected type is stored in its metadata (`Map Type` in the **More** tab) so it is preserved both when switching datasets and after saving and reopening `.maps` workspaces.


<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/mapviewer_sliders.gif" alt="MapViewer Sliders" width="600"><br>
</div>

**Mask Feature**: Isolate specific regions of the heatmap by defining custom, parameter-based numerical filters.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/mask.png" alt="Mask configuration" width="350">
</div>
<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/masked_map.png" alt="Masked map output" width="350"><br>
  <i>Example of the mask feature for 2D maps: An MoS2 flake is isolated by applying a mask (intensity of peak A1g > 40 a.u.) to filter out the surrounding substrate.</i>
</div>


_________

### **2. `SpectraList`**

The `SpectraList` displays all loaded discrete spectra (in the `Spectra` workspace) or all spectra for the currently selected map (in the `Maps` workspace) (see fig below).

You can select one or multiple spectra simultaneously; the selected spectra are immediately visualized in the `SpectraViewer`. Dedicated buttons allow you to select all spectra, reinitialize spectra, save selected data to TXT, or send the currently selected spectra to the `Spectra` workspace for isolated analysis.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/spectralist.png" alt="SpectraList Widget" width="400"><br>
  <i>The <code>SpectraList</code> alongside the progress bar in the <code>Maps</code> workspace.</i>
</div>

**Processing Status Indicators**: A neat circular status indicator dot on the right side of each item indicates its current processing state at a glance (green for converged fit, red for unconverged fit, blue for baselined, gray for cropped, and transparent/no dot for unedited spectra).

The **Progress Bar** under the `SpectraList` displays real-time fitting progress (%), number of converged spectra, and elapsed time (s). A "Stop" button is provided to safely halt an ongoing fitting process.


#### **2.1. Cross-Workspace Transfer**

When sending selected spectra from the `Maps` workspace to the `Spectra` workspace, the system uses deep-copied payload dictionaries. This means that:

- The raw intensity and coordinate arrays are perfectly preserved.
- The `baseline_config` (including anchor points and calculation modes) is transferred exactly as you configured it.
- Your entire `fit_model` (including all peak limits, expressions, and initial guesses) is retained.
- The active spectral cropping bounds and baseline subtraction states are kept identical.

This ensures that transferred spectra retain their full interactive and analytical states in the new workspace tab without affecting the original map.

_______

### **3. `SpectraViewer`**

The `SpectraViewer` is the central plotting widget where all spectra selected via the `SpectraList` (along with their best-fit curves) are visualized.

#### **3.1. `SpectraViewer` with Interactive Mouse Controls**

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/spectraviewer_interactive.gif" alt="SpectraViewer Interactive Controls" width="600">
</div>

- **Show Peak Parameters**: Hover your cursor over any fitted peak to display a tooltip containing its precise parameters.
- **Add/Remove Peaks**: With the "Peak" button enabled in the toolbar, left-click to drop a new peak guess, or right-click near an existing peak to remove it.
- **Adjust Peak Initial Guesses**: Click and drag the center or width of an initial peak guess to manually adjust it before fitting.
- **Quick Rescale Y-axis**: Use your mouse wheel to rapidly scale the Y-axis up or down.

#### **3.2. Toolbar Buttons and View Options**

| Button | Function |
|--------|----------|
| ![Rescale](../assets/user_manual/Spectra_Maps/rescale.png) | **Rescale**: Automatically rescales the plot axes to fit the current data. Shortcut: `Ctrl + R`. |
| ![Zoom](../assets/user_manual/Spectra_Maps/zoom.png) | **Zoom**: When toggled on, enables a click-and-drag box zoom feature using the left mouse button. |
| ![Baseline](../assets/user_manual/Spectra_Maps/add_baseline.png) | **Baseline**: When toggled on, allows you to manually define `baseline` anchor points by clicking directly on the spectra. |
| ![Peaks](../assets/user_manual/Spectra_Maps/add_peaks.png) | **Peaks**: When toggled on, allows you to manually add initial peak guesses by clicking directly on the spectra. |
| ![Normalization](../assets/user_manual/Spectra_Maps/normalize.png) | **Normalization**: Displays the selected spectra normalized to their maximum peak intensity. Enter values into the "min" and "max" fields to normalize based on a specific spectral range.<br>![Normalization Example](../assets/user_manual/Spectra_Maps/ex_normalization.png)<br>*Raw spectra (left) vs. normalized spectra (right) — highly useful for inspecting subtle peak shifts.* |
| ![Bestfit](../assets/user_manual/Spectra_Maps/show_bestfit.png) | **Show Bestfit**: Toggles the display of the best-fit curve(s). |
| ![Legend](../assets/user_manual/Spectra_Maps/show_legend.png) | **Legend**: Toggles the display of the legend box (or colorbar when *Show colorbar instead of legend* is enabled). When displayed inside the canvas, the legend box is pinned to the top right corner (`upper right`) to prevent obstructing lower-intensity spectra (or can be positioned outside adjacent to the canvas via *Move legend box outside* in More Options). Double-click anywhere inside the legend to edit the palette, maximum number of displayed entries, and spectrum colors and labels in one dialog. Changes are applied with **OK** or discarded with **Cancel**. For responsiveness, Spectra and Maps workspace selections are edited in batches of up to 100 spectra; narrow the selection to edit spectra outside the current batch. |
| ![Heatmap](../assets/user_manual/Spectra_Maps/heatmap_button.png) | **Plot Heatmap**: Positioned on the right side of the toolbar directly to the left of **More Options** and **Copy**, toggles the 2D intensity heatmap visualization mode for multiple selected spectra. Displays continuous spectral intensity evolution with dedicated Y-axis selection, custom labeling, and resolution controls directly on the toolbar. |
| ![3D View](../assets/user_manual/Spectra_Maps/view_3d_button.png) | **3D View**: Positioned between **Plot Heatmap** and **More Options** on the right side of the toolbar, toggles the interactive 3D visualization mode for selected spectra. Left-click and drag to rotate viewing angles, middle-drag to pan, right-drag or scroll to zoom, and click **Rescale** (`Ctrl + R`) to reset the camera angle and axis limits. |
| ![More View Options](../assets/user_manual/Spectra_Maps/view_options.png) | **More Options**: Positioned on the right side of the toolbar (preceding Copy), opens a compact 2-column configuration panel allowing you to set **Plot background** (**Light**, **Gray**, or **Dark**), adjust X/Y units, toggle log scales, change plot styles, choose discrete or gradient spectrum color palettes from visual color-strip previews, set the maximum number of legend items (15 by default), toggle **Move legend box outside** to place the legend box adjacent to the canvas instead of overlapping spectra, toggle **Show colorbar instead of legend** (dynamically revealing **Colorbar parameter** for spectrum `Index` or numerical filename tokens and **Colorbar label** when checked) to display a right-side colorbar for ordered spectrum series, toggle **Raw** visibility, toggle **Residual** to show or hide a dedicated residual plot panel directly below the main spectrum plot (with a `Y = 0` reference line and synchronized X-axis zoom/pan) instead of overlaying the residual on the main canvas, toggle **Fill peak area** (enabled by default) to fill the area under fitted peak curves with semi-transparent color (in both 1D and 3D views), toggle **Show average min/max envelope** (enabled by default) to show or hide the solid min/max contour lines (`0.75 px`) and shaded band in Average Selected Spectra mode, enable grids, adjust line widths, and define precise figure dimensions.<br>![More Options Panel](../assets/user_manual/Spectra_Maps/menu_view_options.png) |
| ![Copy](../assets/user_manual/Spectra_Maps/copy.png) | **Copy**: Positioned on the right side of the toolbar next to **Export**, copies the plot to your clipboard as a high-quality image. Use `Ctrl + Click` (or `Cmd + Click` on macOS) to copy the raw numerical plot data to your clipboard instead. |
| ![Export](../assets/user_manual/Spectra_Maps/export.png) | **Export Figure**: Positioned at the far right of the toolbar next to **Copy**, saves the current spectrum, heatmap, or 3D plot directly to **PNG**, **SVG**, **PDF**, **TIFF**, or **EPS** with configurable DPI, transparent background, and Light/Dark theme. |
| ![Y-Scale](../assets/user_manual/Spectra_Maps/log_scale.png) | **Y-Scale (Linear / Log)**: Located at the top of the right-side vertical toolbar directly above **Average Selected Spectra**, toggles the spectrum Y-axis between **Linear** (default, unchecked) and **Log** (checked). Stays synchronized with the **Y-scale** dropdown inside **More Options**. |
| ![Average Selected Spectra](../assets/user_manual/Spectra_Maps/average_spectra.png) | **Average Selected Spectra**: Located on the right-side vertical toolbar directly below **Y-Scale**, calculates and displays the non-destructive point-by-point arithmetic mean of all currently selected spectra as a single highlighted curve (`Average Spectrum (n=…)`) together with solid upper/lower min/max contour lines (`0.75 px`) and a semi-transparent shaded envelope (for 2 or more spectra; toggleable via **Show average min/max envelope** in **More Options**) in both the `Spectra` and `Maps` workspaces. Dynamically updates whenever the selection changes, warns gracefully when no spectra are selected or when spectral axes/dimensions are incompatible, and restores the original multi-spectrum view, colors, waterfall shifts, and selection state when deactivated.<br>![Average Selected Spectra Example](../assets/user_manual/Spectra_Maps/ex_average_spectra.png)<br>*Averaged spectrum (`n=4`) with solid upper/lower min/max contour lines and semi-transparent shaded envelope.* |
| ![Cosmic Ray Eraser](../assets/user_manual/Spectra_Maps/eraser.png) | **Cosmic Ray Eraser**: Located on the right-side vertical toolbar beneath **Average Selected Spectra**, activates interactive spike-removal mode (mutually exclusive with **Zoom**, **Baseline**, **Peaks**, **Average Selected Spectra**, and RGB range selectors). Click and drag horizontally across a cosmic-ray spike (or click a single-pixel artifact) to replace it via linear interpolation matched to local baseline noise — automatically accounting for waterfall offsets and targeting the hovered curve when multiple spectra are overlaid. Reveals **Undo** (`Ctrl + Z`) to revert the last erasure and **Validate** (`✓`) to permanently commit corrections so they survive **Reinitialize** (even on cropped or baseline-subtracted spectra); unchecking the button, switching spectra, or pressing `Esc` cancels unvalidated edits. |

#### **3.3. Batch Legend Editor**

Show the legend with the **Legend** toolbar button, then **double-click anywhere inside the legend box** to open the batch editor. This replaces the older workflow that required opening a separate dialog for every label or color.

The top of the dialog contains two plot-wide controls:

- **Color palette**: Select a palette from its visual color-strip preview. Discrete choices include the 20-color `DEFAULT_COLORS`, `tab20`, `tab20b`, `tab20c`, `Dark2`, `Paired`, and `Accent`. Gradient choices include `viridis`, `plasma`, `jet`, `cividis`, and `magma`.
- **Max legend items**: Set how many entries appear in the plot legend. The default is 15. This setting does not remove spectra from the plot.

The spectrum table provides one row per editable spectrum:

- **Spectrum** identifies the original spectrum or filename.
- **Color** selects a swatch from the active palette. **Automatic** keeps the spectrum linked to its palette-assigned color; selecting a swatch creates a per-spectrum override. Use **More colors…** for a color outside the palette.
- **Label** changes the text shown in the legend. Clearing a custom label restores the spectrum filename.

Changing the palette updates every **Automatic** color preview while preserving manually selected colors. Select **OK** to apply all edits together, or **Cancel** to discard every change made in the dialog. Accepted labels and colors are written back to the underlying spectrum objects, so the spectra list, Spectra workspace, Maps workspace, and saved workspace data remain synchronized.

!!! note "100-spectrum editing batches"
    To keep the interface responsive with large selections, the dialog creates editors for at most the first **100 plotted spectra** in both the Spectra and Maps workspaces. When the selection is larger, the dialog reports **“showing 100 of N”**. Spectra outside the displayed batch are not modified. Narrow the current selection to edit another group.

#### **3.4. Heatmap Visualization Mode**

The **Heatmap Plot** tool transforms multiple plotted spectra into a continuous 2D intensity map. This mode is particularly powerful for analyzing series data, such as in-situ temperature profiles, time-resolved kinetics, spatial line-scans, or composition gradients.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/heatmap_plot_for_spectraviewer_0.png" alt="SpectraViewer Heatmap Mode" width="800"><br>

</div>

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/heatmap_plot_for_spectraviewer.png" alt="SpectraViewer Heatmap Mode" width="800"><br>
  <i>The <code>SpectraViewer</code> in Heatmap visualization mode, displaying a continuous 2D intensity map across an in-situ temperature series.</i>
</div>

##### **Key Controls and Parameters**

When Heatmap mode is activated, specialized configuration controls appear directly on the main toolbar, while incompatible 1D tools (such as peak markers, baseline anchors, cosmic-ray eraser, and normalization entries) are automatically hidden:

- **Heatmap Toggle** (![Heatmap](../assets/user_manual/Spectra_Maps/heatmap_button.png)): Enables or disables 2D heatmap rendering. Unchecking this button instantly restores standard 1D spectrum curves and returns all standard toolbar tools.
- **Y-Axis Parameter Dropdown**:
  - **`Index`**: Stacks spectra uniformly along the vertical axis according to selection order (`0, 1, 2, ...`).
  - **Filename Tokens**: Automatically extracts numerical parameters embedded in filenames separated by underscores (for instance, `sample_25°C.txt`, `sample_100°C.txt`, `sample_200°C.txt` automatically populate tokens such as `25°C`, extracting the corresponding numerical values `25, 100, 200` for physical Y coordinates).
- **Custom Y-Axis Label**: Text field to override the automatic vertical axis title (e.g., `Temperature (°C)`, `Time (min)`, or `Position (µm)`).
- **Y-Axis Interpolation Points (`Pts:`)**: Specifies the number of interpolated vertical slices (default `300` pts) using smooth interpolation. Setting this value to `0` disables interpolation, displaying raw discrete rows.
- **Intensity Colormap**: Respects the active color palette chosen under **More Options** (e.g. `jet`, `viridis`, `plasma`).

#### **3.5. Interactive 3D Visualization Mode**

The **3D View** button (![3D View](../assets/user_manual/Spectra_Maps/view_3d_button.png)), located on the right side of the toolbar between **Plot Heatmap** and **More Options**, displays your selected spectra in an interactive 3D space (spectral axis on **X**, series index or filename parameter on **Y**, and intensity on **Z**):

- **Interactive Camera Navigation**:
  - **Rotate**: Left-click and drag anywhere on the 3D plot to freely rotate elevation and azimuth angles.
  - **Pan / Zoom**: Middle-click and drag to pan; right-click and drag (or use the mouse scroll wheel) to zoom along the intensity axis.
  - **Reset View**: Click **Rescale** (`Ctrl + R`) to restore the default camera angle and fit all data bounds.
- **Shared Series Axis Controls**: Choose `Index` or any numeric parameter parsed from filenames (e.g., `25°C`, `100°C`) from the toolbar dropdown and optionally set a custom Y-axis label.
- **Compatible Options**: Works seamlessly with **Normalization**, **Show Bestfit**, **Legend / Colorbar** modes, **Line / Dot** styles, **Raw** overlay, **Grid**, **Linear / Log** Z-scale, **Light / Gray / Dark** **Plot background** options, and **Copy** to clipboard. Switching between Standard, **Plot Heatmap**, and **3D View** automatically restores the appropriate toolbar tools.

#### **3.6. Interactive Spectral Range Selectors & Live Maps (Spectra & Maps Workspaces)**

In both the **Spectra** and **Maps** workspaces, you can interactively bracket up to three spectral features in the `SpectraViewer` and inspect their variation in real time within the dedicated **Live Maps** tab:

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/rgb_spectra_bracketing.png" alt="RGB Spectral Range Selectors" width="800"><br>
</div>


- **Spectra Workspace**: Displays up to three color-coded (Red, Blue, Green) **1D parameter variation graphs** across the **currently selected spectra** in the `SpectraList`, allowing rapid review of how peak intensity, position, height, or area evolves across a series of selected spectra.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/rgb_live_spectra.png" alt="RGB Live spectra" width="800"><br>
</div>

- **Maps Workspace**: Automatically adapts to the spatial dimensionality of the selected map:
  - **2D maps**: Displays up to three real-time **2D spatial heatmaps** across the active hyperspectral grid.
  - **1D maps (profiles / line scans)**: Automatically detects collinear measurement coordinates and displays the Red, Blue, and Green channels as **1D line plots** along the spatial axis (`X (mm)`, `Y (mm)`, or `Distance (mm)`), seamlessly switching between heatmaps and line plots when you select different maps.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/rgb_live_map.png" alt="RGB Live Maps" width="800"><br>
</div>

##### **Range Selector Controls (Spectra Viewer)**
A vertical toolbar panel located on the right edge of the `SpectraViewer` provides three independent, color-coded toggle buttons:

- **Red** (`R`)
- **Blue** (`B`)
- **Green** (`G`)

Each button activates a corresponding pair of draggable vertical markers (brackets and shaded interval) directly on the spectrum plot and automatically switches the bottom tab bar to the **Live Maps** tab:

- **Interactive Dragging**: Click and drag either vertical boundary line to adjust the minimum or maximum wavenumber. Click and drag the shaded middle area to shift the entire interval without altering its width.
- **Multiple Simultaneous Ranges**: Any combination of the three selectors can be activated at once. Each maintains its own color, interval, and visibility independently.
- **Rescale Integrity**: Range selector markers do not expand or pollute the spectrum autoscale boundaries, ensuring the **Rescale** button (`Ctrl+R`) always zooms perfectly to the loaded spectral data.
- **Auto-Clamping**: When cropping or loading new spectral data, range selectors automatically clamp and reposition within the visible spectrum domain.
- **Real-Time Updating**: Moving any selector or changing the selected spectra/maps immediately recalculates and updates the corresponding 1D variation graph (in the **Spectra Workspace**) or 2D spatial heatmap / 1D profile plot (in the **Maps Workspace**) whenever the **Live Maps** tab is open (with an adaptive 60–250 ms debounce to keep dragging smooth on large datasets). Unchecked spectra in the active map or spectrum list are automatically masked out so masked outliers never bias colorscales or profiles.
- **Multi-Map Selection & Comparison (Maps Workspace)**: Use `Ctrl+Click` or `Shift+Click` in the **Maps** list to select multiple maps simultaneously while keeping your **Primary Map** active for preprocessing, fitting, and the `MapViewer`:
  - **Comparing Multiple 1D Profiles**: When the Primary map is a 1D line scan, all selected 1D profiles are overlaid together inside each channel subpanel with uniform line thickness (toggle the **Legend** button to identify individual curves on the canvas).
  - **Switching Between Selected 2D Maps**: When the Primary map is a 2D map, a compact `◀ [2D Map Selector] ▶` switcher appears in the Live Maps header so you can cycle through selected 2D heatmaps without losing your selection.
  - **Batch Deletion**: Pressing **Delete** while multiple maps are selected prompts for confirmation before removing all selected maps together.
  - **Batch Export**: Clicking the **Save** button while one or multiple maps are selected opens a folder selector and exports each selected map as an individual `.csv` file in that folder.

##### **Live Maps Tab Visualization & Subpanels**
The **Live Maps** tab is located on the bottom tab bar between **Fit Results** and **Multivariate Analysis (MVA)** (with the **More** tab positioned at the end of the tabs list).

- **Subpanels Display**: When one or more range selectors are active, their corresponding panels (Red, Blue, Green) are displayed side-by-side. If no selectors are currently active, a helpful placeholder message guides you to activate a selector button on the right edge of the `SpectraViewer`.
- **Supported Spectral Parameters**: For each subpanel, you can select which parameter is extracted and plotted from the dropdown:

| Parameter | Type | Description |
|-----------|------|-------------|
| **Integrated intensity** | Direct | Integral ($\sum Y \cdot \Delta x$) of intensity across the selected spectral interval. |
| **Mean intensity** | Direct | Average intensity within the selected interval. |
| **Maximum intensity** | Direct | Highest intensity value measured within the interval. |
| **Peak position** | Direct | Wavenumber corresponding to the maximum intensity within the interval. |
| **Peak height** | Direct | Maximum intensity minus local baseline at interval endpoints. |
| **Peak position (fit)** | Fit-based | Center wavenumber ($x_0$) of a fitted peak within the interval (requires prior fitting). |
| **Peak height (fit)** | Fit-based | Fitted amplitude ($A$) of the peak within the interval (requires prior fitting). |
| **Peak area (fit)** | Fit-based | Analytical integrated area of the fitted peak (requires prior fitting). |
| **R/B ratio** *(Green channel only)* | Derived | Pixel-by-pixel (2D map) or point-by-point (1D profile / spectra series) integrated intensity ratio $I_{\mathrm{Red}} / I_{\mathrm{Blue}}$. Updates automatically when Red or Blue brackets are moved or resized; zero or near-zero Blue intensities are safely masked as `NaN`. While **R/B ratio** is selected, the Green bracket is automatically hidden on the spectrum plot so only the Red and Blue brackets driving the ratio are displayed (switching back to any other parameter immediately restores the Green bracket). |
| **Overlay RGB** *(all channels, 2D maps only)* | Derived | Additive RGB composite 2D heatmap combining two or three active brackets (**Red**, **Green**, **Blue**) using each channel's integrated intensity normalized independently (supporting **Linear** and **Log** Z-scale). All active brackets stay visible (Green is excluded if it displays **R/B ratio**). Disables the scalar colormap dropdown and omits the colorbar; enable **Show legend** to display colored channel ranges, and use **`Ctrl` + Click** (or **`Cmd` + Click**) on **Copy** to export `(X, Y, Red, Green, Blue)` columns. |

*Note*: If a fit-based parameter is selected but fit results are not yet available, the panel gracefully displays a notification banner rather than misleading or corrupted values.

##### **Interactive Spectrum Selection from RGB Live Maps *(Maps Workspace)***
When working with 2D maps or 1D profile maps in the **Maps** workspace (whenever the **Pan** and **Zoom** tools are unchecked), you can select spectra directly from any Red, Blue, or Green subpanel without leaving the Live Maps tab:

- **Single Click**: Selects the spectrum nearest the clicked coordinate and immediately displays it in `SpectraViewer`.
- **`Ctrl` + Click**: Adds another spectrum to the current selection (or toggles an already-selected site off).
- **Click & Drag**: Draws a dashed selection box to select all spectra inside the region (`Ctrl` + drag adds the boxed spectra to your existing selection).
- **Synchronized Highlights & Multi-Map Switching**: Selected sites are outlined in red across all active RGB subpanels and kept in sync with the main `MapViewer` and floating `VMapViewerDialog` windows. If you switched to another 2D map via the `◀ [2D Map] ▶` header control, clicking a site on it automatically makes that map your Primary map and loads its spectra. Clicks inside an open legend box remain dedicated to dragging or double-click label editing.

##### **Individual Subpanel Controls**
Each subpanel provides dedicated controls:

- **Rescale / Pan / Zoom**: Independent navigation buttons in each subpanel header allow you to zoom into regions of interest, pan across the curve or heatmap, and reset back to the full plot range without affecting adjacent channels. Double-clicking on a legend still opens the legend editor rather than resetting zoom.
- **1D Curve Normalization** *(1D maps & 1D line plots)*: Toggle the normalization button beside the parameter dropdown (with optional `Xmin` and `Xmax` bounds) in each RGB subpanel to visually normalize each displayed 1D curve independently to `1.0` at its global maximum or within `[Xmin, Xmax]` without modifying underlying data—ideal for comparing profile shapes across maps with different signal amplitudes.
- **Palette** *(2D heatmaps in Maps Workspace)*: Choose any standard colormap (e.g., `viridis`, `plasma`, `inferno`, `jet`, `turbo`, `coolwarm`, `cividis`, `magma`, `Reds`, `Blues`, `Greens`). In the **Spectra Workspace**, each 1D variation curve is automatically styled in its matching selector color (Red, Blue, or Green).
- **Copy**: Copy the subpanel figure to the clipboard at the configured **Copied figure size** and **Copied figure theme** (independent of the current SPECTROview window size). Hold **`Ctrl` + Click** (or **`Cmd` + Click** on macOS) to copy the underlying numerical dataset of that plot as tab-separated columns (`1D` variation series, single/multi-`1D` profile tables, or `2D` `(X, Y, Value)` map points) to the clipboard instead.
- **Export**: Save the subpanel figure directly to **PNG**, **SVG**, **PDF**, **TIFF**, or **EPS** with configurable DPI, transparent background, and Light/Dark theme.
- **Range / Status Badge**: Displays the current interval range $[x_{\min}, x_{\max}]$ or fitting status.

##### **Live Maps View Options & Legend Customization**
Whenever one or more selectors are active, two quick controls appear in the top-right corner of the **Live Maps** tab:

- **Show / Hide Legend (`btn_legend`)**: Toggles interactive canvas legends across 1D subpanels. You can drag inside legends directly with the mouse, or double-click a canvas legend box to customize its labels and colors.
- **More View Options (`⋯`)**: Opens a compact 2-column menu matching `SpectraViewer` spacing (all choices are synchronized between Spectra and Maps workspaces and automatically saved for future startups):
  - **Plot Theme**: Switch Live Maps figures between **Light Mode** (white canvas, default) and **Dark Mode** independently of the global application UI theme.
  - **Axis & Color Scales**: Toggle **X-scale**, **Y-scale**, and **Color (Z) scale** between **Linear** and **Log** (non-positive domains automatically fall back safely).
  - **Plot Style & Sizing**: Switch 1D curves between **Line** (default), **Line + Dots**, and **Dot**, and tune **Line width** (default `1.5`), **Dot size** (default `1.5`), and graph **Text size** (`6–24 pt`, scaling axis titles, labels, ticks, and colorbar labels).
  - **Copied Figure Size & Theme**: Set fixed clipboard figure dimensions in inches (**Copied figure size**, default `5.5` × `4.0`) and choose **Copied figure theme** (**Light Mode** default or **Dark Mode**) so copied figures retain constant proportions and readable text sizes regardless of window resizing.
  - **Legend Box Settings**: Toggle legend visibility, change **Legend location** (`best`, corners, `outside right`, `outside top`), **Legend columns**, **Legend font size**, or open **Edit legend labels...** to rename series labels and pick custom colors directly on the canvas legend box.
  - **Display & Comparison Aids**: Show or hide the **Show figure label** title above each RGB canvas (default Off), toggle **Show grid** (default Off), synchronize Y-limits across panels with **Share Y-axis (1D)**, enable bilinear **Heatmap smoothing**, show/hide **Colorbars**, or **Reset view options**.

_______

### **4. `FitModelBuilder`**

The `FitModelBuilder` tab is where you configure your spectral fit models. It is divided into three main panels: `Fitting`, `PeakTable`, and `FitModelControl`, each explained in the following sections.

You can use global fitting parameters or adjust fitting parameters in the `Settings Panel` (see [Settings](settings.md) for details).

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/fit_model_builder.png" alt="Fit Model Builder UI" width="850"><br>
  <i>The <code>FitModelBuilder</code> tab featuring: (1) The <code>Fitting</code> panel (left), (2) The <code>PeakTable</code> panel (top-right), and (3) The <code>FitModelControl</code> panel (bottom-right).</i>
</div>

#### **4.1. `Fitting` Panel**

The `Fitting` panel guides you through the process of building a robust model in four logical steps:

**Step 1: X-axis Correction (Optional)**: Perform an empirical X-axis correction based on measurements from a known reference sample (e.g., a Silicon peak at exactly 520.7 cm⁻¹). Simply fit your reference data, input the theoretically correct position, and apply the shift to correct calibration offsets globally.

**Step 2: Define the Fitting Range**: Restrict the mathematical fitting process to a specific X-axis region of interest.

**Step 3: Baseline Definition**: **SPECTROview** offers two distinct modes for defining spectral baselines (`Manual` or `Auto`):

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/baseline_widget.png" alt="Baseline Widget" width="600"><br>
   <i>Baseline mode selection: Manual mode (left) vs. Auto mode (right).</i>
</div>

- **Manual Mode (`Linear` or `Polynomial`)**: Define baseline anchor points by clicking directly in the `SpectraViewer`. Check *Attached* to automatically snap your clicked points to the nearest data curve. Check *Correct noise* to calculate the point's intensity as a local average of neighboring data, making the anchor placement robust against high noise.
- **Auto Mode**: Let advanced algorithms automatically generate the baseline curve. Use the slider to fine-tune the algorithm's aggressiveness.
  - **`arPLS`**: Asymmetrically Reweighted PLS. A gold-standard algorithm for typical Raman and IR baselines.
  - **`airPLS`**: A highly aggressive algorithm, excellent for removing strong, complex fluorescence backgrounds. Highly recommended and validated for Raman data.
  - **`AsLS`**: A very stable algorithm, though it can sometimes struggle to distinguish between noise and broad peaks. Best suited for relatively clean spectra.
  - **`ModPoly`**: Modified Polynomial. Extremely popular and effective for simple polynomial fluorescence backgrounds.

  *(Note: The GUI provides these four automatic algorithms. The Python API and MCP tools additionally support `sonneveld_vesser` and any `pybaselines` method name.)*

  *(Subtracting the baseline is optional: clicking **Subtract** removes the baseline from the spectrum so peaks start from zero, whereas leaving it unsubtracted keeps the raw spectrum intact, displays added peak components starting from the baseline curve, and includes the baseline in the fitting model as `Measured = Baseline + Sum of Peaks`. Both workflows produce equivalent peak parameters.)*

**Step 4: Peak Definition**:

- Add peaks directly inside the `SpectraViewer` by left-clicking (ensure the Peak toggle button is active). You can interactively adjust their initial guesses by dragging them with the mouse. When a baseline is defined without subtraction, newly added peaks are initialized relative to the baseline level and rendered directly on top of it.
- Every peak added to the plot is immediately listed in the **`PeakTable`**.
- Supported peak profiles include: `Lorentzian`, `Gaussian`, `PseudoVoigt`, `LorentzianAsym`, `GaussianAsym`, `Fano`, `DecaySingleExp`, and `DecayBiExp`.
- Use the **Peak profile** dropdown in the `Peaks` group to switch directly between global peak limit presets (e.g., Raman, PL (eV), PL (nm), XRD) — which also updates the `SpectraViewer` X-axis unit label automatically — or click the gear button next to it to jump straight to the **Global Peak Limits** section of **Fit Settings**.

#### **4.2. Supported Peak Profiles**

**SPECTROview**'s `VBF Engine` provides heavily optimized implementations for the following mathematical peak profiles:

| Model | Parameters | Formula |
|-------|-----------|---------| 
| `Gaussian` | `ampli`, `fwhm`, `x0` | $a \cdot \exp\!\left(-4\ln(2) \cdot \frac{(x - x_0)^2}{w^2}\right)$ |
| `Lorentzian` | `ampli`, `fwhm`, `x0` | $\frac{a}{1 + 4(x - x_0)^2 / w^2}$ |
| `PseudoVoigt` | `ampli`, `fwhm`, `x0`, `alpha` | $\alpha G + (1 - \alpha) L$ |
| `GaussianAsym` | `ampli`, `fwhm_l`, `fwhm_r`, `x0` | Piecewise Gaussian with left/right `FWHM` |
| `LorentzianAsym` | `ampli`, `fwhm_l`, `fwhm_r`, `x0` | Piecewise Lorentzian with left/right `FWHM` |
| `Fano` | `ampli`, `fwhm`, `x0`, `q` | $a \cdot \frac{(q + \varepsilon)^2}{1 + \varepsilon^2},\ \varepsilon = \frac{2(x - x_0)}{w}$ |
| `DecaySingleExp` | `A`, `tau`, `B` | $A e^{-t/\tau} + B$ |
| `DecayBiExp` | `A1`, `tau1`, `A2`, `tau2`, `B` | $A_1 e^{-t/\tau_1} + A_2 e^{-t/\tau_2} + B$ |

#### **4.3. `PeakTable` Panel**

The `PeakTable` displays all mathematical parameters for the peaks you have defined. When you drag a peak in the viewer, these properties update dynamically.

**Dynamic Peak Indexing**: Every peak is automatically indexed with a suffix (e.g., `_1`, `_2`) indicating its order of creation. When you add, delete, or reorder peaks, **SPECTROview** automatically re-indexes them to maintain consecutive numbering (e.g., if you delete peak 2, peak 3 becomes the new peak 2). This ensures your expressions and fit results remain organized.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/peak_table.png" alt="Peak Table Panel" width="800"><br>
   <i>The <code>PeakTable</code> panel displaying peak parameters and constraints.</i>
</div>

**Add Constraints for Fit Model**:

**Fix**: Check the "fix" box to freeze the parameter value, preventing the optimizer from changing it during the fit.


**Limits**: Enter minimum and maximum boundary values to restrict how far the optimizer can move the parameter.
<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/peak_table_max_min.png" alt="Peak Table Constraints" width="800"><br>
   <i>Example 1: Activate the "Limits" option under the peak table and set "min" and "max" values for each fit parameter.</i>
</div>


**Expression**: Define complex mathematical relationships between parameters. **SPECTROview**'s `VBF Engine` robustly evaluates these expressions mathematically before mapping them to the optimizer. If peaks are re-indexed due to deletions, their references in your mathematical expressions are automatically updated to prevent broken models.



<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/peak_table_expression.png" alt="Peak Table Expressions" width="800"><br>
   <i>Example 2: Using an expression to constrain that (1) the peak position of peak E (P2) is 17 smaller than peak A (P1) or (2) the amplitude of peak E (P2) is exactly half the amplitude of A (P1).</i>
</div>

#### **4.4. `FitModelControl` Panel**

Once your model is fully defined, click the **Fit** button to execute the optimization.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/fit_control_panel.png" alt="Fit Model Control Panel" width="650"><br>
   <i>The <code>FitModelControl</code> panel.</i>
</div>

**Copy / Paste Fit Models**:
A fully configured fit model can be copied from one spectrum and pasted onto another, making it easy to replicate complex setups across isolated files.
>
> - When you **Paste** a model, the engine always fetches the *current* Noise Threshold setting from your active Settings Panel. This means you can copy a model, adjust your noise threshold, and paste it to apply the model with the updated noise settings.

**Saving / Loading Fit Models**:
If you intend to use a model frequently, you can save it as a template. Stored models can be easily accessed and applied to new datasets using the dropdown menu.

- **Select from Dropdown**: Pick any pre-existing model from the `Fit model:` combobox.
- **Load via Button**: Click the **Load** button to browse for and load any `.json` fit model template from your filesystem.
- **Drag & Drop**: You can drag and drop a `.json` fit model file directly onto the `Fit Model Builder` panel or anywhere on the **Spectra** or **Maps** workspace. The file is instantly added to the model list, selected in the dropdown, and ready to be applied.
- **Apply Model**: Click **Apply** to assign the loaded model to the currently selected spectrum (or hold **Ctrl** while clicking **Apply** to assign it to all spectra).
> - When you **Save** a model to a `.json` file, the *current* Noise Threshold is permanently baked into that file. Later, when you **Apply (Load)** that model, the fit engine strictly uses the exact noise threshold saved in the file, ignoring whatever is currently set in your Settings Panel.

_______

### **5. Collect and Save Fit Results**

Once fitting is complete across your spectra or maps, you need to aggregate the best-fit results:

- Navigate to the **Fit Results** tab.
- Click the **Collect** button. **SPECTROview** will instantly aggregate all best-fit parameters into a unified data table. Each spectrum's fit quality (**R2**, the coefficient of determination) is included as a column, so you can filter or plot it (e.g. an $R^2$ heatmap in the `Maps` workspace) just like any fitted parameter. You can click any column header to select the entire column, or drag across headers to select multiple columns for quick clipboard copying.

> **Adjusting decimal precision**: the number of decimal places shown for the numeric results (x0, ampli, fwhm, area, R2, …) is controlled by the **Fit results decimals** spinbox at the top of the **Fit Results** tab, just above the **Collect** button (default 3). Change it, then click **Collect** again to rebuild the table at the new precision. It also applies to computed columns (see below). The X/Y coordinate columns always keep full precision.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/collect_fit_results.gif" alt="Collect Fit Results" width="800"><br>
   <i>The Collect Fit Results interface and aggregated data table.</i>
</div>

#### **Interactive Fit Results & Map Data Tables**

- **Full-Scale Map Data Viewer**: Clicking **View selected map** opens a non-modal read-only window displaying the entire hyperspectral matrix (no `50×50` limit) with frozen `X`/`Y` columns, a **Processed / Raw** toggle, search (`Ctrl+F`), wavenumber jump (`Ctrl+G`), sorting/filtering, live selection statistics, and **Select Spectrum in Viewer**.
- **Protected Fit Results Table**: In the **Fit Results** tab, identity columns (`Filename`, `X`, `Y`) remain locked while custom metadata columns are freely editable. Use **Unlock Fit Values** in the table toolbar if you need to clean or clear fitted parameters, and right-click rows to **Select Spectrum in Viewer** or **Plot Selected Columns in Graphs**.

#### **5.1. Splitting Filename Features**
This tool allows you to automatically extract metadata embedded in your filenames. For example, if your files are named `Sample1_ProcessA_Temp25`, the tool can split the filename by underscores (`_`) and assign the extracted values into distinct new columns in your dataset (see the video above).

#### **5.2. Compute and Add New Columns**
You can easily create new columns derived from mathematical combinations of existing fitted parameters (e.g., calculating a peak shift via `x0_p1 - x0_p2`).
Supported mathematical operations include: `+`, `-`, `*`, `/`, `**`, `%`, and `()`. The computed column is rounded to the same **Fit results decimals** precision set at the top of the tab.
> **Important Note**: If your column names contain spaces or special characters, you must enclose them in backticks. Example: `` `x0_LO(M)` ``

#### **5.3. Save and Visualize**
Once your data table is finalized, you can:

- **Save it with a descriptive name**, then **send it directly to the `Graphs` workspace** for immediate plotting.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/send_to_graph.png" alt="Send to Graphs Button" width="300"><br>
</div>
<br>

- **Export it to an Excel/CSV spreadsheet** for external use.

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/export_to_csv.png" alt="Export to CSV Button" width="300"><br>
</div>

### **6. `More` Tab**

The `More` tab provides access to auxiliary tools and metadata, divided into three sections:
<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/moretab.png" alt="More Tab Overview" width="850"><br>
</div>

- **Left**: Displays comprehensive metadata extracted directly from loaded `.wdf`, `.spc`, `.l6s`, `.l6m`, `.ngs`, or `.ngc` files, showing the exact instrument settings used during acquisition.
- **Middle**: Displays detailed properties and preprocessing state for the currently selected spectrum (label, color, X-correction, source path, **Intensity Correction Factor**, and baseline settings).
- **Right**: Provides **Intensity Correction Factor** controls to divide the entire intensity of the selected spectrum by a numeric factor via **Apply**, or revert it via **Undo** (hold `Ctrl` while clicking to apply/undo across all active spectra).

