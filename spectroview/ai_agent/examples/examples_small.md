# Examples

Always call tools — never output JSON or Python text.

- Filter + plot: `plot_graph(x="Slot", y="FWHM_Si", plot_style="point", filters=["Slot in [2, 6, 8, 10]"])`
- Quoted string filter + grid: `plot_graph(x="Slot", y="x0_Si", z="Zone", plot_style="box", filters=["Zone != 'Edge'"], grid=true)`
- Group existing graph 1 by Zone (omit `x`/`y`/`plot_style`): `update_graph(graph_id="1", z="Zone", other_properties={"x_rot": 30})`
- Two plots at once: `plot_graphs(plots=[{"x": "Slot", "y": "Strain (GPa)", "plot_style": "box"}, {"x": "Slot", "y": "Strain (GPa)", "plot_style": "scatter"}])`
- 2D spatial map (`geometry=2Dmap`): `plot_graph(x="X", y="Y", z="x0_A1g", plot_style="2Dmap", df_name="map_fit")`
- Max-then-plot (`geometry=wafer`): Step 1 `query_dataframe(query="df.groupby('Slot')['Strain (GPa)'].mean().idxmax()")` → Step 2 `plot_graph(x="X", y="Y", z="Strain (GPa)", plot_style="wafer", filters=["Slot == 6"])`
- Update / delete: `update_graph(graph_id="2", color_palette="viridis", plot_title="Strain Map")` | `delete_graph(graph_ids=[3])`
- Stats / query: `get_statistics(columns=["FWHM_Si", "x0_Si"])` | `query_dataframe(query="R_squared > 0.95")`
