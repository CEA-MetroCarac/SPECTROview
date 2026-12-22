# Plotting Tool-Call Examples

Use real function/tool calls — never output JSON text. Pass common options (`grid`, `hist_bins`, `color_palette`, etc.) as top-level arguments; use `other_properties` only for advanced `MGraph` fields.

1. **Scatter with hue**: `plot_graph(x="Slot", y="center_Si", z="Zone", plot_style="scatter", df_name="fit_results")`
2. **Batch multi-style**: `plot_graphs(plots=[{"x": "Slot", "y": "FWHM_Si", "plot_style": "box", "df_name": "fit_results"}, {"x": "Slot", "y": "FWHM_Si", "plot_style": "scatter", "df_name": "fit_results"}])`
3. **Wafer map** (`geometry=wafer`): `plot_graph(x="X", y="Y", z="center_Si", plot_style="wafer", df_name="fit_results")`
4. **2D spatial map** (`geometry=2Dmap`): `plot_graph(x="X", y="Y", z="x0_A1g", plot_style="2Dmap", df_name="map_fit")`
5. **Histogram**: `plot_graph(x="FWHM_Si", plot_style="histogram", hist_bins=30, df_name="fit_results")`
5. **Trendline**: `plot_graph(x="temperature", y="center_Si", plot_style="trendline", trendline_order=2, df_name="measurements")`
6. **Filtered box plot**: `plot_graph(x="Zone", y="FWHM_Si", filters=["Slot > 5"], plot_style="box", df_name="fit_results")`
7. **Update axis limits**: `update_graph(graph_id="3", ymin=3.5, ymax=4.2)`
8. **Multiple wafer maps (slots 5, 6, 8) — single batch call**:
   `plot_graphs(plots=[{"x": "X", "y": "Y", "z": "center_Si", "filters": ["Slot == 5"], "plot_style": "wafer", "df_name": "fit_results"}, {"x": "X", "y": "Y", "z": "center_Si", "filters": ["Slot == 6"], "plot_style": "wafer", "df_name": "fit_results"}, {"x": "X", "y": "Y", "z": "center_Si", "filters": ["Slot == 8"], "plot_style": "wafer", "df_name": "fit_results"}])`
9. **Point + filters + grid**: `plot_graph(x="Slot", y="fwhm_Si", z="Zone", filters=["Slot not in [5, 6, 7, 10]"], plot_style="point", grid=true, df_name="fit_results")`
10. **Box + multi-filter**: `plot_graph(x="Slot", y="x0_Si", z="Quadrant", filters=["Slot in [2, 6, 8, 10]", "Quadrant != 'Q4'"], plot_style="box", df_name="fit_results")`
11. **Update palette**: `update_graph(graph_id="2", color_palette="viridis")`
12. **Delete graphs**: `delete_graph(graph_ids=[1, 3])` or `delete_graph(delete_all=true)`
13. **Advanced `other_properties`**: `plot_graph(x="FWHM_Si", plot_style="histogram", other_properties={"dpi": 300}, df_name="fit_results")`
14. **Multi-property update preserving `legend_properties`**: Call `get_context(uri="spectroview://graphs/detail")`, then `update_graph(graph_id="1", xlogscale=true, other_properties={"title_fontsize": 16, "legend_loc": "upper left", "legend_properties": [...]})` (copy every entry, change only `linewidth`).
15. **Group existing graph by Zone** (Graph 1 has `x="Slot"`, `y="fwhm_Si"`): `update_graph(graph_id="1", z="Zone", filters=["Slot != 10", "Slot != 11", "Slot != 12"], other_properties={"axis_label_fontsize": 14, "legend_outside": true, "x_rot": 30})` — omit `x`, `y`, `plot_style` (`x="Zone"` would be wrong).
16. **Mixed batch recipe**:
    `plot_graphs(plots=[{"x": "Slot", "y": "fwhm_Si", "plot_style": "point", "z": "Zone", "filters": ["Slot not in [5, 6, 7, 10]"], "df_name": "fit_results"}, {"x": "Slot", "y": "x0_Si", "plot_style": "box", "z": "Quadrant", "filters": ["Slot in [2, 6, 8, 10]"], "df_name": "fit_results"}, {"x": "ampli_Si", "plot_style": "histogram", "plot_title": "Slot 9", "filters": ["Slot == 9"], "df_name": "fit_results"}])`
