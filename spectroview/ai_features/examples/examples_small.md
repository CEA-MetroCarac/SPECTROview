# Examples

- Filter + plot: `plot_graph(x="Slot", y="FWHM_Si", plot_style="point", filters=["Slot in [2, 6]", "Zone != 'Edge'"])`
- Group graph 1: `update_graph(graph_id="1", z="Zone", other_properties={"x_rot": 30})`
- Batch 2: `plot_graphs(plots=[{"x": "Slot", "y": "Strain (GPa)", "plot_style": "box"}, {"x": "Slot", "y": "Strain (GPa)", "plot_style": "scatter"}])`
- Query then wafer: `query_dataframe(query="df.groupby('Slot')['Strain (GPa)'].mean().idxmax()")` → `plot_graph(x="X", y="Y", z="Strain (GPa)", plot_style="wafer", filters=["Slot == 6"])`
- Delete / stats: `delete_graph(graph_ids=[3])` | `get_statistics(columns=["FWHM_Si", "x0_Si"])`
