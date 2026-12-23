---
name: spectroview-publication-plotting
category: visualization
description: >-
  Design, customize, batch-create, harmonize, and export publication-quality
  figures in SPECTROview's native Graphs workspace across all 20 plot styles,
  10 built-in style presets, typed GraphPatch customization, multi-panel
  composition, and journal export presets (Nature, ACS, IEEE, PNG/TIFF/SVG/PDF/EPS).
  Use when choosing plot types, configuring wafer/2Dmap/contour/statistical
  plots, styling figures, composing multi-panel layouts, or exporting figures.
triggers:
  - plot
  - plots
  - plotting
  - graph
  - graphs
  - figure
  - chart
  - multipanel
  - multi-panel
  - subplot
  - export graph
  - export figure
  - journal preset
  - nature
  - publication
  - style preset
  - color palette
  - colormap
  - legend
  - histogram
  - violin
  - kde
  - ecdf
  - corr_matrix
  - correlation matrix
  - waterfall
  - contour
  - hist2d
  - errorbar
  - strip plot
  - trendline
  - wafer map
  - 2dmap
  - recipe
workspaces:
  - graphs
---

# SPECTROview Publication Plotting & Multi-Panel Export

Always use SPECTROview's native Graphs workspace MCP tools (`plot_graph`, `plot_graphs`, `update_graph`, `apply_graph_style`, `compose_multipanel_figure`, `export_graph`). Never output standalone `matplotlib`/`seaborn` code.

## Core Plotting Rules

1. **Batch 2+ plots in ONE call**: Use `plot_graphs(plots=[...])` whenever creating 2 or more graphs (optionally pass `recipe_name` to persist). Use `plot_graph` only for a single graph.
2. **Preserve default color palettes**: **NEVER** set `color_palette`, `style_preset`, or call `apply_graph_style` unless the user explicitly asks for a named palette, color scheme, or preset/theme.
3. **Minimal unrequested chrome**: Omit `plot_title`, `grid` (default `false`), `xlabel`/`ylabel`/`zlabel`, limits, and annotations unless explicitly requested.
4. **Never invent column names or graph IDs**: Read columns from Live Context or `list_datasets("graphs")`. Always cite created/updated graphs inline as `[Graph #<id>](spectroview://graph/<id>)`.
5. **Grouping / hue uses `z` (never `x`)**: For non-spatial plots, "group by / color by / split by / per `<col>`" maps to `z="<col>"`, leaving `x` and `y` unchanged.
6. **Spatial plot mapping (`wafer`, `2Dmap`, `contour`)**:
   - `x` = X-coordinate, `y` = Y-coordinate, `z` = measured metric (never put the metric in `y`).
   - Match `spatial.geometry`: `2d_grid` → `2Dmap`; `wafer` → `wafer` (omit `wafer_size` so 100/200/300 mm auto-detects); `line_scan` → `line` / `line_scatter`; `ambiguous` → ask user before choosing `wafer`.
   - Never pass `spines_visible` on `wafer` plots.
7. **Safe partial updates**: On `update_graph(graph_id=..., ...)`, pass **only** changed fields (omitted fields are preserved). When adding a filter, keep existing filters. Before blanket `legend_properties` edits, read `get_context("spectroview://graphs/detail")`.
8. **Filters**: Always quote string values (`["Zone != 'Edge'"]`, `["Slot in [2, 6, 8]"]`). Never pass multiple `==` filters on the same column.

## Quick Plot Style Selection (20 Native Styles)

- **Comparison & trends**: `point`, `scatter`, `line`, `line_scatter`, `step`, `errorbar`, `trendline`, `bar`, `waterfall`
- **Distributions**: `box`, `violin`, `strip`, `histogram`, `kde`, `ecdf`, `hist2d`
- **Spatial & multivariate**: `2Dmap`, `wafer`, `contour`, `corr_matrix`

Need exact option fields, journal presets, or export specs? Fetch [plot_styles_and_recipes.md](./references/plot_styles_and_recipes.md) via `get_skill(skill_name="spectroview-publication-plotting", reference="plot_styles_and_recipes.md")` or call `describe_graph_capabilities(plot_style=...)`.

## Multi-Panel & Export Workflow

1. Create all panel graphs in one `plot_graphs(plots=[...])` call.
2. Only if requested: harmonize styling with `apply_graph_style(graph_id="all", style_preset=... | source_graph_id=...)`.
3. Export single figures via `export_graph(graph_id, output_path, fmt="pdf"|"svg"|"png"|"tiff"|"eps", dpi=300, journal_preset=..., theme="light"|"dark", overwrite=...)` or combine via `compose_multipanel_figure(graph_ids=[...], output_path, rows=..., cols=..., shared_labels=True, show_panel_labels=True)`.
