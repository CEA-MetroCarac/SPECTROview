# Plotting Instructions (`plot_graph`, `plot_graphs`, `update_graph`, `delete_graph`)

- **Single plot** → `plot_graph`. **2+ plots** → ALWAYS batch in ONE `plot_graphs(plots=[...])` call (never issue separate `plot_graph` calls when parameters are known).
- **20 plot styles**: `point`, `scatter`, `box`, `bar`, `line`, `trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`, `violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`, `corr_matrix`. Call `describe_graph_capabilities(plot_style=...)` when unsure of options, presets, or palettes.
### Required Fields for Each Plot

`plot_style` (one of the 20 styles), `x`, `y` (optional for `histogram`/`kde`/`ecdf`/`corr_matrix`), and `z` (required for `wafer`/`2Dmap`/`contour`).

### Optional Fields

- **Top-level optional arguments** (do NOT nest in `other_properties`; leave unset unless user explicitly requests): `plot_title`, `xlabel`, `ylabel`, `zlabel`, `xmin`/`xmax`, `ymin`/`ymax`, `zmin`/`zmax`, `grid` (default `false`), `color_palette`, `xlogscale`/`ylogscale`, `scatter_size`, `hist_bins`, `trendline_order`, `style_preset`, `wafer_size`.
- **Palettes & presets**: Never set `color_palette`, `style_preset`, or call `apply_graph_style` unless the user explicitly requests a specific palette, color scheme, or preset — omit them so SPECTROview keeps its default color palettes. Never invent palettes like `viridis`/`plasma`/`Set2`.
- **`wafer_size`** (100/200/300 mm): omit to auto-detect from spatial X/Y coordinates; set only if the user asks for a specific diameter.
- **`other_properties`**: Typed partial `MGraph` patch for advanced settings (secondary axes, ticks/spines, fonts, theme, legend box/`legend_properties`, annotations, broken axes, insets, export geometry). Explicit `null` clears nullable fields.

## Grouping / Colour Encoding (`z`)

`z` is the grouping/hue column for every style except `wafer` and `2Dmap` — **`x` and `y` stay unchanged**. Map "group by", "colour by", "split by", "one series per", "hue by", "for each" onto `z`.

| User says | Correct | Wrong |
|---|---|---|
| "Point plot of fwhm_Si vs Slot, grouped by Zone" | `x="Slot"`, `y="fwhm_Si"`, `z="Zone"` | `x="Zone"` |
| "Box plot of Strain per Zone" (no other axis) | `x="Zone"`, `y="Strain"` | — |
| "Plot 1: group the data by Zone" | `update_graph(graph_id="1", z="Zone")` | `update_graph(graph_id="1", x="Zone")` |

## Spatial Plots (`wafer`, `2Dmap`, `contour`)

- `x` = X-coordinate column, `y` = Y-coordinate column, `z` = measured metric (never put the metric in `y`).
- Choose `plot_style="2Dmap"` for regular rectangular 2D spatial grids (`geometry=2Dmap`); use `plot_style="wafer"` ONLY for circular wafer coordinates (`geometry=wafer`). If geometry is ambiguous, inspect metadata or ask the user instead of defaulting to `wafer`.
- For multiple wafer/map filters (e.g. slots 5, 6, 8), pass all dicts inside one `plot_graphs(plots=[...])` call.
- Never pass `spines_visible` on `wafer` plots (only the left spine is shown by convention).

## Updating, Deleting & Harmonizing

- **`update_graph`**: Set `graph_id` (integer string or `"all"`). **Pass ONLY the properties the user asked to change** — omit everything else so existing axes, style, and settings are preserved. When adding a filter, include existing filters. For blanket `legend_properties` edits (e.g. linewidth), read `get_context("spectroview://graphs/detail")` first and preserve existing entries.
- **`apply_graph_style`** (ONLY when the user explicitly asks to restyle): Harmonize all open graphs in one undoable step (`graph_id="all"`, `style_preset=...` or `source_graph_id=...`).
- **`delete_graph`**: `delete_all=true` or `graph_ids=[...]`.
- **Filters**: Valid pandas query strings with **quoted string values** (`["Zone != 'Edge'"]`, `["Slot in [2, 6, 8, 10]"]`).
- **Citations**: Cite exact returned graph IDs inline as `[Graph #<id>](spectroview://graph/<id>)`.
