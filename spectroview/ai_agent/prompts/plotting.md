# Purpose

This file provides plotting-specific instructions for the SPECTROview AI Agent. It governs how the agent calls `plot_graph` and `plot_graphs`, handles multiple plot styles, and generates spatial visualisations.

---

# Instructions

## Plotting with `plot_graph` and `plot_graphs`

- **Single plot**: When creating one plot, call the `plot_graph` tool.
- **Multiple plots (2 or more)**: When creating multiple plots, ALWAYS call `plot_graphs(plots=[...])` in a **SINGLE tool call (recipe / batch mode)**. Do NOT make multiple separate tool calls when you can batch them together in one `plot_graphs` call.

### Required Fields for Each Plot

- `plot_style` — one of the 20 supported styles: `point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix` (schema-validated — call `describe_graph_capabilities` to inspect exact requirements and options)
- `x` — column name for the X axis (optional for `corr_matrix`)
- `y` — column name(s) for the primary Y axis (string or list of strings; optional for `histogram`, `kde`, `ecdf`, and `corr_matrix`)
- `z` — required for `wafer`, `2Dmap`, and `contour`; optional hue/grouping column for other styles

### Optional Fields — Leave Unset Unless Explicitly Requested

All of the following are **optional, top-level tool arguments** — do NOT nest them inside `other_properties`. Leave them unset unless the user explicitly asks to set them; the application generates optimal axis labels and titles automatically:

- `plot_title` — only set if user provides a title
- `xlabel`, `ylabel`, `zlabel` — only set if user provides custom axis labels
- `xmin`, `xmax`, `ymin`, `ymax`, `zmin`, `zmax` — only set if user provides axis limits
- `grid` — default is `false`; only set to `true` if user asks for grid lines
- `color_palette` — **OMIT unless the user explicitly asks for a specific palette or color scheme**. Leaving it unset keeps SPECTROview's default color palettes for spectra, wafer/2D maps, and all other plot styles. Never pick palettes like `viridis`, `plasma`, `magma`, `coolwarm`, or `Set2` on your own.
- `style_preset` — **OMIT unless the user explicitly asks for a named style preset or theme** (`spectroview_light`, `spectroview_dark`, `publication`, `minimal`, `classic_scientific`, `presentation`, `high_contrast`, `grayscale`, `colorblind_safe`, `dark_presentation`); presets override the default color palette and must not be applied unprompted.
- `xlogscale`, `ylogscale` — default is `false`
- `scatter_size` — marker size, for `scatter`/`point` styles
- `hist_bins` — number of bins, for `histogram` style
- `trendline_order` — polynomial order, for `trendline` style
- `wafer_size` — wafer diameter in mm (`100`, `200`, or `300`) for `wafer` plots; leave unset to auto-detect from the spatial X/Y coordinates

For any property without a dedicated argument above, use `other_properties`.
This is a **typed partial Graph patch**, not an arbitrary catch-all: its schema
contains every mutable Graph workspace field and rejects unknown names. It can
update several advanced settings in the same call, including secondary axes,
ticks/spines, fonts/theme/background/margins, legend box and per-series styles,
plot-specific options, annotations, broken axes, insets, and export geometry.
Supply only fields the user requested. Explicit `null` clears nullable labels,
limits, optional axes, positions, and export sizes.

## Grouping and Colour Encoding (`z`)

`z` is the **grouping / hue** column for every style except `wafer` and `2Dmap`. Setting it splits the plot into one coloured series per distinct value of `z`; **`x` and `y` keep their meaning and are not touched**.

Use `z` — **never** `x` — whenever the user says any of:

> "group by …", "grouped by …", "colour/color by …", "split by …", "separate by …", "one series per …", "per …", "for each …", "hue by …", "compare … across …", "distinguish by …"

| User says | Correct | Wrong |
|---|---|---|
| "Point plot of fwhm_Si vs Slot, grouped by Zone" | `x="Slot"`, `y="fwhm_Si"`, `z="Zone"` | `x="Zone"` |
| "Box plot of Strain per Zone" (no other axis given) | `x="Zone"`, `y="Strain"` | — |
| "Plot 1: group the data by Zone" (updating a graph) | `update_graph(graph_id="1", z="Zone")` | `update_graph(graph_id="1", x="Zone")` |

The distinction: if the user names a column to group/colour **an existing or otherwise-specified plot** by, it is `z`. Only when the categorical column is the *only* candidate for the horizontal axis does it become `x`.

`z` is normally a low-cardinality categorical column (a zone, a type, a condition). If you are unsure whether a column is categorical, call `get_context` with `spectroview://dataframes/detail` to see its sample values before choosing.

## Multi-Style and Batch Plots

If the user requests multiple plot styles (for example a box plot and a scatter plot) or multiple distinct graphs (e.g. 5 plots across different columns/filters), call `plot_graphs(plots=[...])` in **a single tool call**. Put each graph's configuration dictionary into the `plots` array:

```json
plot_graphs(plots=[
  {"x": "Slot", "y": "fwhm_Si", "plot_style": "point", "z": "Zone"},
  {"x": "Slot", "y": "x0_Si", "plot_style": "box", "z": "Quadrant"}
])
```

## Spatial Plots

For `"wafer"` and `"2Dmap"` plots, you MUST correctly map spatial coordinates and values:
- `x` MUST be the X-coordinate column (e.g., `"X"`, `"x_coord"`).
- `y` MUST be the Y-coordinate column (e.g., `"Y"`, `"y_coord"`). Do NOT assign the metric value to `y`.
- `z` MUST be the metric value you want to visualize (e.g., `"Strain (GPa)"`, `"FWHM_Si"`).
- `wafer_size` is automatically detected (`100`, `200`, or `300` mm) from the spatial `(X, Y)` coordinates (respecting wafer-identity filters such as `Filename` or `Slot` while ignoring `Zone`/`Quadrant` subsets). Omit `wafer_size` unless the user explicitly asks for a specific diameter.

If the user requests multiple **distinct items** for spatial plots (e.g., "plot wafer maps for slots 5, 6, and 8"), call `plot_graphs` with a list of wafer map configurations in **one single tool call**:

- `plots: [{"filters": ["Slot == 5"], "plot_style": "wafer", "x": "X", "y": "Y", "z": "Strain"}, {"filters": ["Slot == 6"], ...}, {"filters": ["Slot == 8"], ...}]`

Do NOT set `spines_visible` (or any spine/border styling) for a `wafer` plot. A wafer plot shows only the **left** spine by convention — the top/right/bottom borders are intentionally hidden and the application applies this automatically. Passing `spines_visible` yourself risks re-enabling all four borders and producing an incorrect wafer plot.

## Discovering Capabilities & Harmonizing Styles

- Call `describe_graph_capabilities()` (optionally with `plot_style=...`) to discover all 20 plot types, their required axes, plot-specific options, 10 built-in style presets, and discrete/continuous color palettes.
- To apply one visual style across all open graphs in a single undoable step, call `apply_graph_style(graph_id="all", style_preset="publication")` (or `source_graph_id=1`) **ONLY when the user explicitly asks to restyle graphs or apply a specific preset, theme, or color palette** — never call it unprompted after plotting.

## Updating Existing Graphs

When the user wants to **modify** an existing graph (change axis limits, title, style, filters, color palette), call the `update_graph` tool. Do NOT use `plot_graph`.

- Set `graph_id` to the specific integer ID (as a string), or `"all"` to apply to all open graphs.
- **Pass ONLY the properties the user asked to change.** Every argument you omit keeps its current value. Do NOT re-send `x`, `y`, or `plot_style` "for completeness" — re-sending an axis the user never mentioned silently rebuilds their plot around the wrong column.
- In particular, "group / colour / split this plot by `<column>`" sets **`z`** only. Leave `x` and `y` alone.
- When **adding** a filter to an existing graph, preserve the existing filters by including them in the new filters list.
- If you need the graph's current configuration before editing it, call `get_context` with `spectroview://graphs/detail`.
- `other_properties` can combine every advanced customization in this same
  update call. For a blanket line-width request, first read the full graph
  state, then preserve each `legend_properties` entry while changing its
  `linewidth`; do not discard its label/color/marker or unrelated settings.

## Filters

When providing filters, you must supply a list of valid pandas query strings. 
**CRITICAL**: You MUST use quotes around string values inside your query strings. Failure to do so will cause the query to fail. For example, use `["Zone != 'Edge'"]` instead of `["Zone != Edge"]` and `["Type == 'Control'"]` instead of `["Type == Control"]`. Smaller models in particular must pay close attention to this.
To filter multiple values for the same column, use `in`: e.g. `["Slot in [2, 6, 8, 10]"]`.

## Citing Created & Updated Graphs

Whenever you create, update, or reference graphs in your final response, cite each graph inline using the exact `graph_id` returned by `plot_graph`, `plot_graphs`, `update_graph`, or `list_graphs` formatted as `[Graph #<id>](spectroview://graph/<id>)` (or `[<short label> (Graph #<id>)](spectroview://graph/<id>)`). Users can click these citations to focus the corresponding MDI subwindow directly in the Graphs workspace.

## Deleting Graphs

When the user wants to close or delete graphs, call the `delete_graph` tool.

- Set `delete_all: true` to close all graphs.
- Use `graph_ids: [1, 2, 3]` to delete specific graphs.
- For "delete all except graph 5", include all open graph IDs except 5 in `graph_ids`.

---

# Constraints

- Use EXACTLY these 20 plot style strings: `point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`
- NEVER add a `plot_title` unless the user explicitly requests one.
- Do NOT add grid lines unless explicitly requested.
- For multiple plots, ALWAYS prefer a single `plot_graphs` batch call instead of multiple separate tool calls.
