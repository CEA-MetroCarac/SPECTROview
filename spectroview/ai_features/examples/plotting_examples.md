# Plotting Examples

Call tools directly — never output JSON text.

1. **Scatter + hue**: `plot_graph(x="Slot", y="center_Si", z="Zone", plot_style="scatter")`
2. **Batch 2 styles**: `plot_graphs(plots=[{"x": "Slot", "y": "FWHM_Si", "plot_style": "box"}, {"x": "Slot", "y": "FWHM_Si", "plot_style": "scatter"}])`
3. **Wafer / 2Dmap**: `plot_graph(x="X", y="Y", z="center_Si", plot_style="wafer")` | `plot_graph(x="X", y="Y", z="x0_A1g", plot_style="2Dmap")`
4. **Histogram / Trendline**: `plot_graph(x="FWHM_Si", plot_style="histogram", hist_bins=30)` | `plot_graph(x="T", y="center_Si", plot_style="trendline", trendline_order=2)`
5. **Batch wafer filters**: `plot_graphs(plots=[{"x": "X", "y": "Y", "z": "center_Si", "filters": ["Slot == 5"], "plot_style": "wafer"}, {"x": "X", "y": "Y", "z": "center_Si", "filters": ["Slot == 6"], "plot_style": "wafer"}])`
6. **Point + filters + grid**: `plot_graph(x="Slot", y="fwhm_Si", z="Zone", filters=["Slot not in [5, 6]", "Zone != 'Edge'"], plot_style="point", grid=true)`
7. **Update (keep omitted)**: `update_graph(graph_id="1", z="Zone", other_properties={"x_rot": 30})` (`x="Zone"` would be wrong).
8. **Update preserving legends**: Call `get_context(uri="spectroview://graphs/detail")`, then `update_graph(graph_id="1", other_properties={"legend_properties": [...]})`.
9. **Delete**: `delete_graph(graph_ids=[1, 3])` or `delete_graph(delete_all=true)`.
