## **Workspace: Graphs**

The `Graphs` workspace is exclusively dedicated to data visualization, engineered with a strong emphasis on simplicity, speed, and customization.

<div align="center">
  <img src="../assets/user_manual/Graphs/ui_graph.gif" alt="Graphs Workspace UI" width="900"><br>
  <i>Overview of the Graphs Workspace interface.</i>
</div>
<br>

_______


### **1. Loading Data**

Datasets can be passed seamlessly from the `Spectra` and `Maps` workspaces, or imported directly from external Excel/CSV files. All available datasets are dynamically tracked and displayed in the dataset list widget.

![Dataset List](../assets/user_manual/Graphs/df_list.png)<br>
The four available utility buttons allow you to:

- **View**: Inspect the data table natively.
- **Delete**: Remove the dataset from the workspace.
- **Save**: Export the dataset to Excel or CSV.
- **Refresh**: Dynamically reload the CSV/Excel file if it has been modified externally and automatically update all existing graphs created from that dataset.

#### **Interactive DataFrame Editor**

Clicking **View** opens the selected DataFrame in a non-modal, Excel-like editor window with active workspace filters pre-applied as a non-destructive view mask:

- Edit cells inline, copy/paste TSV ranges from Excel (`Ctrl+C`, `Ctrl+Shift+C` with headers, `Ctrl+V`), clear (`Delete`), fill values, or run math transforms (`x * 1000`, `np.log10(x)`).
- Insert, duplicate, delete, or rename rows and columns; renaming a column automatically updates axis bindings on open graphs.
- Sort by one or multiple columns, search (`Ctrl+F`), jump to rows/columns (`Ctrl+G`), view live selection statistics (Count, Mean, SD, Min, Max, NaN), and revert edits with delta **Undo/Redo** (`Ctrl+Z` / `Ctrl+Y`).
- Keep **Auto-update plots** enabled to refresh dependent graphs live after edits, or click **Save View as New DataFrame** to persist a filtered subset.

________


### **2. Add or Update a Plot**

1. Select your target dataset from the list.
2. Choose the appropriate columns for the X, Y, and Z axes using the provided dropdown menus.
3. Select your desired plot style from all **20 supported scientific styles**:
   - Standard: `point`, `scatter`, `line`, `line_scatter`, `bar`, `step`, `errorbar`
   - Statistical: `box`, `violin`, `histogram`, `kde`, `ecdf`, `strip`, `hist2d`
   - Spectroscopy & multivariate: `trendline`, `waterfall`, `corr_matrix`
   - Spatial: `wafer`, `2Dmap`, `contour`
4. Choose a continuous colormap (`viridis`, `plasma`, `inferno`, `magma`, `cividis`, `turbo`, `coolwarm`, `RdBu_r`, `PiYG`, `jet`, etc.) or discrete accessible palette (`okabe_ito`, `tol_bright`, `tol_muted`, `high_contrast`, `grayscale`, `publication_nature`, `tab10`, `Set2`, `Dark2`).
5. Define your plot labels, axis limits, and wafer diameter dimensions (if applicable).
6. Click **Add Plot** to generate the visualization.

<div align="center">
  <img src="../assets/user_manual/Graphs/add_plot.gif" alt="Adding a Plot" width="800"><br>
  <i>Demonstration of adding a new plot or updating an existing one.</i>
</div>


______


### **3. The Shared Graph Toolbar**

The bottom bar of the workspace hosts every global control plus one shared graph toolbar that always acts on whichever plot window is currently active. To make a plot active: click it, or pick it from the **Active plot** dropdown in the side panel (just above **Add plot** / **Update plot**).

| Control | Description |
|---|---|
| **Delete all** | Removes every plot from the workspace. |
| **Minimize all** | Minimizes every plot window. |
| **Undo / Redo** | Steps backward/forward through the workspace's edit history (`Ctrl+Z` / `Ctrl+Shift+Z`). |
| **Compose Figure** | Combines several open plots into one multi-panel exported figure, with a live preview pane on the right reflecting selection/order, grid layout, shared/panel labels, theme, transparency, and physical dimensions in real time. |
| **Home / Pan / Zoom / Subplots** | Standard Matplotlib navigation: reset the view, pan, zoom to a rectangle, or adjust subplot margins. |

> **Tip:** When you resize or move a plot window by dragging its edge or title bar, you see an outline first. The plot is redrawn once, at its new size, when you release the mouse. This keeps resizing smooth even for large plots. In the same way, while you pan, the margins around the axes stay fixed and are recalculated when you release the mouse.

A vertical separator marks where the plot's own controls start — always aligned to the right edge of the window:

| Control | Description |
|---|---|
| **Replicate** | Creates a duplicate of the active plot. |
| **Customize** | Opens the Customize Graph Dialog for the active plot (`Ctrl+E`, see below). |
| **Copy** | Copies the active plot's figure to the clipboard as an image (`Ctrl+C`). |
| **Export** | Click to export the active plot to file. **Hold Ctrl + Click** to export every open plot at once instead. |
| **Style menu (🎨)** | Apply any of **10 built-in style presets** (`publication`, `minimal`, `classic_scientific`, `presentation`, `high_contrast`, `grayscale`, `colorblind_safe`, `dark_presentation`, `spectroview_light`, `spectroview_dark`), **Apply Style to All Graphs**, save/apply custom templates, copy/paste style (`Ctrl+V` to paste), reset to default, or set the current style as default for new plots. |

> **Note**: `Ctrl+Z`, `Ctrl+Shift+Z`, `Ctrl+C`, `Ctrl+V`, and `Ctrl+E` above only work while the **Graphs** tab is the active tab — they won't interfere with the same shortcuts elsewhere in the app (e.g. typing in a text field).

______


### **4. Customizing a Plot**

You can quickly modify the **labels** of the axes and the **title** of the plot via the `Right Panel`. Click the **Update Plot** button to apply the changes instantly:

<div align="center">
  <img src="../assets/user_manual/Graphs/labels.png" alt="Label Customization" width="400"><br>
  <i>Customize the selected plot via the Right Panel. Click the Update Plot button to apply changes.</i>
</div>

<br>

For advanced customization, click the **Customize** button (⚙) to open the **Customize Graph Dialog** (`Ctrl + E`). The dialog features a modern Settings-like two-panel interface with real-time global search across all options, responsive left category navigation, and in-page option highlighting with automatic scroll-to-view across seven modular categories:

- **General & Typography**: Built-in style preset selector, Figure theme (Light/Dark), Background color, Aspect ratio, Border width, Margins, Grid lines with line style/opacity/target ticks, X-axis label rotation, Font family and sizes (Title, Axis label, Tick label, Colorbar), and intelligent data sorting.
- **Axes & Limits**: Axis limits with interactive range sliders (on top), primary X/Y/Z scales (Linear, Logarithmic, Symlog, Centered), numerical/categorical data types, axis inversion, and broken axis ranges.
- **Ticks & Spines**: Tick mark direction, tick label formatting presets, minor ticks (Top, Bottom, Left, Right), and spine frame border visibility.
- **Legend & Series**: Legend box placement (inside/outside), borders, columns count, title, font size, alpha transparency, location, global marker styling, and left-aligned per-series styling table.
- **Plot Style & Fitting**: Specialized plot options (join points, dodge points, wafer stats), unified error bar controls (show, statistic type, capsize), trendline polynomial fitting with anchor points and live equation tables, and histogram binning/KDE curves.
- **Annotations**: Visual plot annotations (V-Line, H-Line, Text, Arrow, V-Span, H-Span, Box, Callout) with interactive canvas dragging and modal editing.
- **Secondary & Inset Axes**: Secondary twin axes (Y2, Y3, X2 with dedicated labels, limits, log scales, colors, and markers) and Inset zoom sub-axes with connector lines.

All changes across tabs are applied together via the unified **Apply** button at the bottom of the dialog (keeping it open), committed and closed via **OK**, or discarded via **Cancel**.

---

#### 4.1 Axes & Limits, Ticks & Spines, and Secondary & Inset Axes

<div align="center">
  <img src="../assets/user_manual/Graphs/Customize_Axis.png" alt="Axis Categories" width="600"><br>
  <i>Axis configuration in the Customize Graph Dialog.</i>
</div>

The **Axes & Limits**, **Ticks & Spines**, and **Secondary & Inset Axes** categories control axis scaling, data types, limits, tick/spine appearance, axis breaks, inset (zoom) axes, and secondary twin axes. Font sizes for titles/labels/ticks live in the **General & Typography** category.

##### Axis Properties (`Axes & Limits`)

Configure the **scale** and **data type** for each axis independently using dropdown menus:

| Setting | Options | Description |
|---|---|---|
| **X / Y axis Scale** | `Linear`, `Logarithmic`, `Symlog` | Switches the axis between linear, logarithmic, and symmetric logarithmic scale. Logarithmic scale is only applied when the underlying data is numeric. |
| **X / Y axis Data type** | `Auto`, `Category`, `Numerical` | Controls how axis values are interpreted. **Auto** (default): the application auto-detects the best type — numerical if 100% of the data is numeric, otherwise categorical. **Category**: forces categorical indexing. **Numerical**: forces a continuous numeric scale. |
| **Z axis Scale** *(wafer / 2Dmap only)* | `Linear`, `Logarithmic`, `Centered` | Sets the **color-scale** normalization of the heatmap. **Logarithmic** compresses a wide range of values (falls back to linear if the data isn't strictly positive). **Centered** pins the colormap midpoint to a **Center value** you enter — ideal for diverging data such as stress/strain around 0. |

> **Note**: When using `Numerical` data type, the axis adopts a true mathematical scale where spacing reflects actual data values. When using `Category`, each unique value is evenly spaced regardless of its numeric magnitude.

##### Set Axis Limits (`Axes & Limits`)

Manually constrain the visible range of each axis (X, Y, Z) by specifying **min** and **max** values:

| Control | Description |
|---|---|
| **X / Y / Z axis limits** | Enter min and max values to constrain the visible range. Leave a spinbox unset (it shows the plot's real current value, grayed out) to keep that side automatic. |
| **Get current limits from plot** | Captures the current visible limits from the plot and fills the spinboxes. Useful as a starting point before fine-tuning. |
| **Clear limits** | Resets all axis limits back to automatic (unconstrained). |

<div align="center">
  <img src="../assets/user_manual/Graphs/adjust_axis_limits.gif" alt="Adjusting Axis Limits" width="650"><br>
  <i>Adjusting the axis limits of the selected plot.</i>
</div>

##### Axis Appearance (`Ticks & Spines`)

| Control | Description |
|---|---|
| **Minor ticks** (X Bottom/Top, Y Left/Right) | Enable minor tick marks on each edge of the plot independently. By default, minor ticks are automatically enabled only for axes representing numerical values (e.g., both X and Y for scatter/line/histogram plots, Y for bar/box/point plots) and hidden on categorical axes or map plots. Users can toggle minor ticks on or off for any axis independently. |
| **Show spines** (Top/Right/Bottom/Left) | Toggle visibility of each of the four plot border lines independently. |
| **Tick direction** | `Default`, `In`, `Out`, or `In & Out`. |
| **Tick label format** | `Auto`, `Integer`, `1-decimal`, `2-decimal`, or `Scientific`. |

##### Broken Axis (`Axes & Limits` — Beta)

Create a visual break in an axis to omit an uninteresting range and focus on relevant data regions:

| Control | Description |
|---|---|
| **X-axis break** | Enable and specify the `from` / `to` range to break on the X axis. |
| **Y-axis break** | Enable and specify the `from` / `to` range to break on the Y axis. |

> **Note**: This feature is in beta. Axis breaks work best with linear scales.

##### Inset (Zoom) Axes (`Secondary & Inset Axes`)

Draw a small zoomed-in view of a region of the plot inside the main plot area:

| Control | Description |
|---|---|
| **Enable inset axes** | Turns the inset view on/off. |
| **Position (x0, y0) / Size (w, h)** | Placement and size of the inset box, as a fraction of the plot area (0–1). |
| **X / Y limits** | The data range the inset zooms into. Leave at the grayed default to auto-fit. |
| **Show zoom indicator** | Draws connector lines from the inset box back to the region it zooms into on the main plot. |

> **Note**: Inset axes and a broken axis are mutually exclusive — enabling one disables the other.

##### Secondary Axes (`Secondary & Inset Axes`)

Plot additional Y-columns (or a second X-column) against independent scales, one row per axis (**Y2**, **Y3**, **X2**). Each row is enabled once a column is assigned to that axis and lets you set a **Label**, **Min/Max** limits, a **Log scale** toggle, a **Color**, and a **Marker**.

---

#### 4.2 Legend & Series

<div align="center">
  <img src="../assets/user_manual/Graphs/Customize_LegendBox.png" alt="Legend & Series" width="650"><br>
  <i>The Legend & Series category of the Customize Graph Dialog.</i>
</div>

The **Legend & Series** category lets you customize the appearance and placement of the plot legend as well as per-series colors, markers, alpha, and line widths.

##### Legend Box & Series Styling

| Control | Description |
|---|---|
| **Put legend box outside** | Moves the legend box to the right of the plot area, keeping it out of the way of your data. Uncheck to place it inside the plot. |
| **Unify marker size / edge color** | Checked by default: one Marker size / Edge color control at the top applies to every series. Uncheck to reveal per-series Marker size and Edge color columns below (for `scatter`/`point`/`trendline` styles), so each series can be sized/outlined independently. |
| **Label** | Edit the display name for each data series in the legend. |
| **Marker** | Choose a marker symbol for each series (available for `point`/`scatter` plots). |
| **Color** | Pick a color for each series from the predefined palette. |
| **Alpha / Line width** | Per-series transparency, and line width for styles that draw a line (`line`, `trendline`, or `point` with Join enabled). |

> **Tip**: The legend box can be **dragged** to any position directly on the plot canvas using the mouse.

<div align="center">
  <img src="../assets/user_manual/Graphs/adjust_legends.gif" alt="Adjusting Legends" width="650"><br>
  <i>Adjusting legends and colors of the selected plot.</i>
</div>

##### Legend Style

| Control | Description |
|---|---|
| **Columns / Frame / Title / Font size / Alpha / Position** | Layout and appearance of the legend box itself. |

---

#### 4.3 Annotations

<div align="center">
  <img src="../assets/user_manual/Graphs/Customize_Annotation.png" alt="Annotations" width="650"><br>
  <i>The Annotations category of the Customize Graph Dialog.</i>
</div>

The **Annotations** category allows you to overlay reference lines, shapes, and text labels on top of your plot.

##### Adding Annotations

Click one of the buttons at the top to add an annotation at the center of the current plot view:

| Button | Description |
|---|---|
| **V-Line** / **H-Line** | Adds a vertical/horizontal reference line (default: red/blue, dashed). |
| **Text** | Adds a text label with a rounded background box (default: yellow background). |
| **Arrow** | Adds a point-to-point arrow. |
| **V-Span** / **H-Span** | Adds a shaded vertical/horizontal band between two values. |
| **Box** | Adds a filled or outlined rectangle. |
| **Callout** | Adds a text label with a pointer arrow to a specific data point. |

##### Managing Annotations

All current annotations are listed below the buttons. Select an annotation to **Edit** or **Delete** it. Each annotation type's edit dialog exposes the properties relevant to it — line/span/box color, style, and width; text content, font size, color, and background; arrow/callout endpoint and pointer position.

> **Tip**: Annotations can be **dragged** directly on the plot canvas. Their positions are persisted when saving the workspace. Double-clicking an annotation on the canvas also opens its edit dialog.

<div align="center">
  <img src="../assets/user_manual/Graphs/adjust_annotation.gif" alt="Adjusting Annotations" width="600"><br>
  <i>Adjusting the position and appearance of annotations on the selected plot.</i>
</div>

---

#### 4.4 General & Typography and Plot Style & Fitting

<div align="center">
  <img src="../assets/user_manual/Graphs/Customize_MoreOptions.png" alt="General and Plot Style Options" width="450"><br>
  <i>Typography, sorting, and style-specific options in the Customize Graph Dialog.</i>
</div>

The **General & Typography** and **Plot Style & Fitting** categories group global typography, theme, and sorting settings alongside style-specific controls (error bars, trendlines, and histograms).

##### Plot Style Options & Error Bars (`Plot Style & Fitting`)

These controls adapt to the active plot style:

| Option | Applicable style | Description |
|---|---|---|
| **Join data points** | `point` | Connects the mean values with lines between categories. |
| **Dodge overlapping points** | `point` | Offsets overlapping hue groups horizontally to prevent overlap. |
| **Dodge overlapping points** | `scatter` | Offsets overlapping hue groups horizontally for scatter plots. |
| **Show statistics summary** | `wafer` | Overlays statistical summary (mean, std, min, max, uniformity) on the wafer map. |
| **Enable smoothing (2D map)** | `2Dmap` | Applies bilinear interpolation smoothing to 2D map heatmaps, matching the Maps workspace. |
| **Show error bars** | `bar` | Displays error bars on top of each bar. |
| **Error bar type** | `point`, `line`, `bar`, `errorbar` | `Std. Dev.`, `Std. Error`, `95% CI`, or `None` (options depend on plot style). |
| **Cap size** | `point`, `line`, `bar`, `errorbar` | Width of the error bar end caps. |

##### Display, Grid & Font Sizes (`General & Typography`)

| Option | Applicable style | Description |
|---|---|---|
| **Figure theme** | all styles | Figure color scheme: `Light` or `Dark`. |
| **X label rotation** | all styles | Rotates the X-axis tick labels (0–90°). |
| **Show grid lines** | all styles | Toggles the plot's background grid lines. |

Set the point size of the **Title**, **Axis label**, **Tick label**, and **Colorbar** independently (defaults: 12/12/9/10). The **Colorbar** size controls the tick-label text on wafer/2Dmap colorbars. The subtitle has no size control — it always renders 2 pt smaller than the title; its *text* is edited in the side panel, not here.

##### Data Sorting (`General & Typography`)

Controls how categories and legend items are ordered:

| Option | Description |
|---|---|
| **Enable intelligent data sorting** | If checked, sorts the underlying dataset deterministically before plotting (recommended). If unchecked, the plot strictly preserves the original row order of the dataset. |
| **Sort by** | When sorting is enabled, choose the target axis for sorting: <br>- **Z (hue values)**: Sorts categories primarily by legend group (default).<br>- **X values**: Sorts X-axis categories.<br>- **Y values**: Sorts data ascending based on the Y metric. |

> **Note**: Disabling intelligent data sorting is useful if your dataset is already pre-sorted and you wish to explicitly maintain that sequence. When you change sorting settings, the legend colors are automatically reset to the default palette sequence to ensure a clean positional color scheme.

##### Trendline Settings (`Plot Style & Fitting`)

Visible only when the plot style is `trendline`:

| Option | Description |
|---|---|
| **Polynomial order** | Set the degree of the polynomial fit (1 = linear, 2 = quadratic, …, up to 10). |
| **Anchor point** | Constrain the fit to pass through a specific point. Choose **Origin (0, 0)** or enter a **custom $(X_0, Y_0)$**. |
| **Show 95% confidence band** | Toggle the shaded 95% analytical confidence band around unconstrained fits. |
| **Show equation box on plot** | Display the fitted equation and $R^2$ directly inside the figure canvas. |
| **Fit equation(s)** | Displays the computed equation and $R^2$ value for each hue group in a table. Click **Copy** to export as tab-separated text (paste directly into Excel). |

##### Histogram Settings (`Plot Style & Fitting`)

Visible only when the plot style is `histogram`:

| Option | Description |
|---|---|
| **Bins** | Number of histogram bins (2–500, default: 20). |
| **Overlay KDE curve** | Superimposes a smooth Kernel Density Estimate curve on the histogram. |
| **Fill style** | Choose **Filled** bars (default) or **Step** (outline only). |
| **Density / Stacked / Cumulative** | Toggle probability density normalization, stacked series bars, or cumulative histogram counts. |

##### Additional Style-Specific Settings (`Plot Style & Fitting`)

| Style | Available Controls |
|---|---|
| `bar` | Stacked, Horizontal, Bar width |
| `box` | Notched median, Show outliers |
| `violin` | Show inner quartiles |
| `kde` | Fill under curve, Bandwidth scale |
| `ecdf` | Complementary ($1 - F(x)$) |
| `strip` | Jitter |
| `step` | Alignment (`Pre` / `Mid` / `Post`), Fill under curve |
| `errorbar` | Explicit `Y error` / `X error` columns, Connect points |
| `waterfall` | Offset (`0 = auto`), Fill under curves |
| `hist2d` | Bins, Mode (`Rectangular` / `Hexbin`) |
| `contour` | Levels, Filled, Contour labels |
| `corr_matrix` | Method (`Pearson` / `Spearman` / `Kendall`), Annotate values |

> **Colormap scale (wafer / 2Dmap)**: the color-scale normalization (`Linear` / `Logarithmic` / `Centered`) lives in **Axes & Limits** as the **Z axis Scale**.

<br>

_____

### **5. Data Filtering**

You can dynamically filter the plotted data by applying boolean logic expressions in the **Filter** field using the format: `(column_name) (operator) (value)`.
> **Note**: String values must be enclosed in double quotes (`"text"`). Column headers containing spaces must be enclosed in backticks (`` `column name` ``).

<div align="center">
  <img src="../assets/user_manual/Graphs/data_filter.png" alt="Data Filter" width="350"><br>
  <i>An example demonstrating how to apply filters to a dataset dynamically.</i>
</div>
<br>

| Filter Expression | Resulting Behavior |
|-------------------|---------| 
| `Confocal != "high"` | Excludes all data points where the "Confocal" column equals "high". |
| `Thickness == "1ML" or Thickness == "3ML"` | Includes only the data points where the "Thickness" column equals exactly "1ML" or "3ML". |
| `` `Laser Power` <= 5 `` | Includes data points where the "Laser Power" column is less than or equal to 5. |

_____

### **6. Statistical Calculations & Fitting Details**

For statistical plot styles (`point`, `bar`, `box`, and `trendline`), SPECTROview automatically calculates essential metrics and visualizes the distribution of your data.

#### 6.1 **Point and Bar Plots**

- **Central Value (Mean):** The primary data point (the circle marker in a `point` plot or the top of the bar in a `bar` plot) represents the **arithmetic mean** of all Y-values for a given X-category.
- **Error Bars (default 95% CI for `point`/`line`, Std. Dev. for `bar`):** `point` and `line` plots display a **95% Confidence Interval** by default ($\pm 1.96 \times \mathrm{SEM}$, where $\mathrm{SEM} = \mathrm{SD} / \sqrt{N}$). `bar` plots keep error bars hidden until **Show error bars** is checked and default to **Std. Dev.** All error-bar styles (`point`, `line`, `bar`, `errorbar`) can switch among `95% CI`, `Std. Dev.`, `Std. Error`, and `None` in **Plot Style & Fitting**.

#### 6.2 **Box Plot**

The `box` plot natively displays the statistical distribution of the dataset based on standard five-number summaries:

- **Box Bounds (Q1 to Q3):** The main body of the box spans from the first quartile (25th percentile) to the third quartile (75th percentile), known as the Interquartile Range (IQR).
- **Median Line:** The horizontal line inside the box marks the **Median** (50th percentile).
- **Whiskers:** The whiskers extend to the furthest data points that are still within $1.5 \times \mathrm{IQR}$ of the box edges.
- **Fliers (Outliers):** Any data points falling beyond the whiskers are explicitly drawn as individual outlier points.

#### 6.3 **Trendline Estimation**

- **Standard Fit (No Anchor):** The trendline is calculated using an Ordinary Least Squares (OLS) linear regression to fit a polynomial of the specified degree:

    $$y = p_0 x^d + p_1 x^{d-1} + \dots + p_d$$

    where $d$ is the polynomial order.

- **Anchored Fit (Forced through a point $(x_0, y_0)$):** The coordinate system is shifted so that the anchor point becomes the origin ($x' = x - x_0$, $y' = y - y_0$). A polynomial without a constant term (zero intercept) is then fitted to the shifted variables:
  - **For Linear order (1):** The slope $m$ is directly calculated as:

    $$m = \frac{\sum x'_i y'_i}{\sum (x'_i)^2}$$

  - **For Higher orders ($>1$):** The shifted data is fitted with a zero intercept using a linear least squares solver.
  The fitted curve is then translated back to the original coordinate space.

#### 6.4 **Trendline Confidence Intervals**

- **Confidence Level:** The shaded band around standard trendlines represents a **95% confidence interval** for the fitted mean response.
- **Estimation Method:** The interval is computed **analytically** from the regression residuals: the standard error of the estimate $\mathrm{SE} = \sqrt{\frac{\sum (y_i - \hat{y}_i)^2}{N - 2}}$ is combined with the standard mean-response formula $\pm 1.96 \cdot \mathrm{SE} \cdot \sqrt{\frac{1}{N} + \frac{(x - \bar{x})^2}{\sum (x_i - \bar{x})^2}}$, so the band widens away from the center of the data. (This replaces an earlier Seaborn-based bootstrap estimate; the Graphs workspace no longer uses Seaborn.)
- **Anchored Fits:** Confidence intervals are only computed and displayed for standard, unconstrained fits. If an anchor is enabled, the confidence interval band is omitted.
