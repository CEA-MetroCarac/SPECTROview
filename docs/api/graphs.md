# Data Visualization (Graphs)

The `spectroview.api.graphs` module lets you programmatically generate publication-quality plots that pixel-for-pixel replicate the native aesthetic of the SPECTROview Graphs workspace, for all 20 supported plot styles. It delegates to the exact same rendering code the GUI's own Graphs widget uses (no separate re-implementation, no approximation), so scripted plots genuinely match what the GUI draws — same color/marker cycling, same 95% CI computation, same style presets, and same palette resolution.

---

## Preparing Data

Graphing functions expect a standard Pandas DataFrame — typically the output of `SpectraWorkspace.collect_results()` / `MapsWorkspace.collect_results()`, or loaded via `io.load_dataset()`.

```python
import pandas as pd
from spectroview.api import io

df = io.load_dataset("fit_results.csv")["fit_results"]
print(df.columns)
```

Every `plot_*` function accepts an optional `ax=` (draws onto it instead of creating a new figure) and returns the `Axes` it drew on, so you can compose subplots yourself.

---

## Categorical / XY Plots

### Statistical Point Plots

Mean + 95% confidence interval error bars grouped by a categorical variable — good for comparing peak parameters across experimental conditions.

```python
import matplotlib.pyplot as plt
from spectroview.api import graphs

fig, ax = plt.subplots(figsize=(8, 6))
graphs.plot_point(df, x="Sample", y="peak_1_x0", hue="Condition",
                   join=False, dodge=True, title="Peak Shift by Process Condition", ax=ax)
plt.tight_layout()
plt.savefig("point_plot.png", dpi=300)
```

### Line Plots

Like `plot_point`, but connects the per-x means with a line and a shaded 95% CI band — useful for a variable that has a natural order (e.g. depth, time, dose).

```python
graphs.plot_line(df, x="Depth_nm", y="peak_1_ampli", hue="Condition", title="Amplitude vs Depth")
```

### Bar Plots

```python
graphs.plot_bar(df, x="Sample", y="peak_1_ampli", hue="Condition", show_error_bar=True)
```

### Box Plots

```python
graphs.plot_box(df, x="Sample", y="peak_1_fwhm", hue="Condition", title="FWHM Distribution Analysis")
```

### Histograms

```python
graphs.plot_histogram(df, x="peak_1_fwhm", hue="Condition", bins=20, kde=True)
```

### Scatter Plots & Trendlines

```python
graphs.plot_scatter(df, x="peak_1_ampli", y="peak_2_ampli", hue="Condition",
                     title="Peak 1 vs Peak 2 Amplitude Correlation")

graphs.plot_trendline(df, x="peak_1_x0", y="peak_1_fwhm", order=1, hue="Condition",
                       title="Correlation: FWHM vs Peak Position")
```

---

## Spatial Plots

These take a tidy DataFrame with one row per (x, y) sample and a numeric value column `z` — exactly the shape `MapsWorkspace.collect_results()` produces.

### 2D Maps

Fast, exact heatmap on the acquisition's own regular grid (raster/2D-map acquisitions).

```python
graphs.plot_2dmap(df, x="X", y="Y", z="ampli_Si", cmap="jet", title="Amplitude Map")
# Optional bilinear interpolation smoothing (matches the Maps workspace):
graphs.plot_2dmap(df, x="X", y="Y", z="ampli_Si", cmap="jet", title="Amplitude Map", smoothing=True)
```

### Wafer Maps

Interpolated heatmap over a circular wafer outline, with optional summary statistics annotated on the plot.

```python
graphs.plot_wafer(df, x="X", y="Y", z="ampli_Si", wafer_size=300.0, show_stats=True)
```

---

## Extended Scientific, Statistical & Multivariate Plots

All 11 additional plot types share the same `PlotRenderer` backend and accept optional `style_preset=` and `ax=`:

```python
from spectroview.api import graphs

# Standard / spectroscopy
graphs.plot_line_scatter(df, x="X", y=["Spec1", "Spec2"], style_preset="publication")
graphs.plot_step(df, x="X", y="Spec1", where="mid", fill=True)
graphs.plot_errorbar(df, x="X", y="Spec1", yerr_col="yerr", xerr_col="xerr")
graphs.plot_waterfall(df, x="X", y=["Spec1", "Spec2"], fill=False)

# Statistical / distribution
graphs.plot_violin(df, x="Wafer", y="peak_1_fwhm", hue="Zone", show_box=True)
graphs.plot_kde(df, x="peak_1_fwhm", hue="Wafer", fill=True, bw_adjust=1.0)
graphs.plot_ecdf(df, x="peak_1_x0", hue="Wafer", complementary=False)
graphs.plot_strip(df, x="Wafer", y="peak_1_fwhm", jitter=0.2)
graphs.plot_hist2d(df, x="peak_1_x0", y="peak_1_fwhm", bins=30, mode="hexbin")

# Spatial & multivariate
graphs.plot_contour(df, x="X", y="Y", z="peak_1_x0", levels=12, filled=True, labels=True)
graphs.plot_corr_matrix(df, columns=["peak_1_x0", "peak_1_fwhm", "peak_1_ampli"], method="spearman")

# Discovery & built-in style presets
types = graphs.list_plot_types()
presets = graphs.list_style_presets()
graphs.apply_style_preset(graph, "publication")  # apply a named preset to an MGraph/dict
```

---

## Plot Recipes

A plot recipe is a named, reusable set of plot configurations (each shaped like the dict `MGraph.save()` produces in the GUI) saved as a JSON file in a folder — the same mechanism the GUI's "Save Plot Recipe" feature uses. (Not to be confused with a *style template*, which saves only appearance, not data bindings — see `spectroview/model/graphs/m_style_template_store.py`.)

```python
from spectroview.api import graphs

configs = [
    {"plot_style": "scatter", "x": "peak_1_ampli", "y": ["peak_2_ampli"], "z": "Condition"},
    {"plot_style": "box", "x": "Sample", "y": ["peak_1_fwhm"], "z": "Condition"},
]
recipe_id = graphs.save_plot_recipe("./recipes", "Standard QC Plots", configs)

# List and reload later
for summary in graphs.list_plot_recipes("./recipes"):
    print(summary["name"], summary["graph_count"])

configs = graphs.load_plot_recipe("./recipes", recipe_id)
graphs.delete_plot_recipe("./recipes", recipe_id)
```
