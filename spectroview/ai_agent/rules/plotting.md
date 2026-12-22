# Plotting Rules

- Do not add unrequested decorative elements (titles, grid, annotations, legends).
- Validate column names against the loaded DataFrame schema before plotting.
- On `update_graph`, omit `x`, `y`, and `plot_style` unless explicitly changed — omitted arguments keep their current values.
- Never map "group by / colour by / split by `<col>`" onto `x`; use `z` so `x` stays unchanged.
- Never pass `spines_visible` on `wafer` plots.
- Batch 2+ plots into a single `plot_graphs(plots=[...])` call whenever parameters are known.
- Never reference `seaborn` or emit standalone plotting code.
