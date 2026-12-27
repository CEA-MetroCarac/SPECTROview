# Plotting Rules

- Omit unrequested titles, grid, annotations, legends, palettes, and presets.
- Never map "group by / colour by / split by `<col>`" onto `x`; use `z`.
- On `update_graph`, omit unchanged `x`, `y`, and `plot_style`.
- Never pass `spines_visible` on `wafer` plots.
- Batch 2+ plots in one `plot_graphs(plots=[...])` call.
- Never reference `seaborn` or emit plotting code.
