# Plotting Instructions (`plot_graph`, `plot_graphs`, `update_graph`, `delete_graph`)

- **1 plot** → `plot_graph`. **2+ plots** → ALWAYS batch in ONE `plot_graphs(plots=[...])` call.
- **20 styles**: `point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`. Call `describe_graph_capabilities(plot_style=...)` when unsure.

### Required Fields for Each Plot

`plot_style`, `x`, `y` (optional for `histogram`/`kde`/`ecdf`/`corr_matrix`), `z` (required for `wafer`/`2Dmap`/`contour`).

### Optional Fields

- **Top-level** (omit unless requested; do NOT nest in `other_properties`): `plot_title`, `xlabel`, `ylabel`, `zlabel`, `xmin`/`xmax`, `ymin`/`ymax`, `zmin`/`zmax`, `grid`, `color_palette`, `xlogscale`/`ylogscale`, `scatter_size`, `hist_bins`, `trendline_order`, `style_preset`, `wafer_size` (100/200/300 mm; omit to auto-detect).
- **Palettes & presets**: Never set `color_palette`, `style_preset`, or call `apply_graph_style` unless the user explicitly asks — omit them to preserve SPECTROview's default color palettes.
- **`other_properties`**: Typed partial `MGraph` patch (secondary axes, ticks/spines, fonts, theme, `legend_properties`, annotations, breaks, insets). Explicit `null` clears nullable fields.

## Grouping / Colour Encoding (`z`)

Map "group by", "colour by", "split by", "one series per", "hue by" onto `z` — **`x` and `y` stay unchanged**.

| Request | Correct | Wrong |
|---|---|---|
| "Point plot of fwhm_Si vs Slot, grouped by Zone" | `x="Slot"`, `y="fwhm_Si"`, `z="Zone"` | `x="Zone"` |
| "Plot 1: group the data by Zone" | `update_graph(graph_id="1", z="Zone")` | `update_graph(graph_id="1", x="Zone")` |

## Spatial Plots (`wafer`, `2Dmap`, `contour`)

- `x`=X-coord, `y`=Y-coord, `z`=metric. `2Dmap` for rectangular grids, `wafer` ONLY for circular wafers; ask if ambiguous. Never pass `spines_visible` on `wafer`.

## Updating & Deleting

- **`update_graph`**: Set `graph_id` (int string or `"all"`). Pass **only the properties the user asked to change** — omit everything else to keep existing values. For `legend_properties` edits, read `get_context("spectroview://graphs/detail")` first to preserve entries.
- **`apply_graph_style`**: Only when user asks to restyle/harmonize (`graph_id="all"`).
- **`delete_graph`**: `delete_all=true` or `graph_ids=[...]`.
- **Filters**: Valid pandas queries with **quoted strings** (`["Zone != 'Edge'"]`, `["Slot in [2, 6, 8, 10]"]`).
- **Citations**: Cite returned IDs as `[Graph #<id>](spectroview://graph/<id>)`.
