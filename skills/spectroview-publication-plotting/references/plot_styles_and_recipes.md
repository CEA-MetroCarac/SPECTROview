# Plot Styles, Style Presets, and Publication Export Reference

## 1. All 20 Native Plot Styles & Axis Requirements

| Style | Category | Required Axes | Optional / Special Notes |
|---|---|---|---|
| `point` | Comparison | `x`, `y` | Mean ± 95% CI per `x`; `z` = hue; supports dodge/join. |
| `scatter` | Comparison | `x`, `y` | `z` = hue; `scatter_size`. |
| `line` | Comparison | `x`, `y` | Mean ± 95% CI joined by line; `z` = hue. |
| `line_scatter` | Comparison | `x`, `y` | Combined line + markers; multi-`y` or `z` hue. |
| `step` | Comparison | `x`, `y` | Piecewise constant (`step_where`, `step_fill` via `other_properties`). |
| `errorbar` | Comparison | `x`, `y` | Explicit `yerr_col`/`xerr_col` or statistical fallback. |
| `trendline` | Comparison | `x`, `y` | Polynomial fit (`trendline_order`: 1, 2, ...). |
| `bar` | Comparison | `x`, `y` | Grouped bar means (`show_bar_plot_error_bar`). |
| `waterfall` | Spectral | `x`, `y` | Stacked curves (`waterfall_offset`, `waterfall_fill`). |
| `box` | Distribution | `x`, `y` | Quartiles/whiskers; `z` = hue. |
| `violin` | Distribution | `x`, `y` | KDE distribution (`violin_show_box`). |
| `strip` | Distribution | `x`, `y` | Jittered raw observations (`strip_jitter`). |
| `histogram` | Distribution | `x` (`y` optional) | `hist_bins`, `hist_kde`; `z` = hue. |
| `kde` | Distribution | `x` (`y` optional) | Smooth density (`kde_fill`, `kde_bw_adjust`). |
| `ecdf` | Distribution | `x` (`y` optional) | Empirical CDF (`ecdf_complementary`). |
| `hist2d` | Distribution | `x`, `y` | 2D density bins or hexbin (`hist2d_bins`, `hist2d_mode`). |
| `2Dmap` | Spatial | `x`, `y`, `z` | Regular raster heatmap (optional `heatmap_smoothing`). |
| `wafer` | Spatial | `x`, `y`, `z` | Circular interpolated wafer map; omit `wafer_size` to auto-detect 100/200/300 mm. Gray `x` markers mark measurement sites. |
| `contour` | Spatial | `x`, `y`, `z` | Filled or line contours (`contour_levels`, `contour_filled`, `contour_labels`). |
| `corr_matrix` | Multivariate | none (`y` optional list) | Annotated Pearson/Spearman correlation heatmap (`corr_method`, `corr_annotate`). |

## 2. Built-In Style Presets (Use ONLY When User Requests)

`spectroview_light`, `spectroview_dark`, `publication`, `minimal`, `classic_scientific`, `presentation`, `high_contrast`, `grayscale`, `colorblind_safe`, `dark_presentation`.

Apply to one or all open graphs in one undoable step via:
`apply_graph_style(graph_id="all", style_preset="publication")` or `apply_graph_style(graph_id="all", source_graph_id=1)`.

## 3. Useful `other_properties` (`GraphPatch`) Fields

- **Typography & layout**: `title_fontsize`, `axes_linewidth`, `font_family`, `figure_theme`, `figure_margins`, `aspect_ratio`
- **Scales & breaks**: `xscale_mode` / `yscale_mode` (`linear`/`log`/`symlog`), `axis_breaks`
- **Legend & series**: `legend_visible`, `legend_loc`, `legend_outside`, `legend_properties`
- **Colorbar norm**: `colormap_norm` (`linear`/`log`/`centered`)
- **Annotations**: `annotations` (`vline`, `hline`, `text`, `arrow`, `vspan`, `hspan`, `box`, `callout`)
- **Insets**: `inset_enabled`

Call `describe_graph_capabilities(plot_style="...")` for exact schema field names before sending advanced patches.

## 4. Export Formats & Multi-Panel Composition

- Supported formats: `pdf`, `svg`, `eps` (vector — preferred for journals), `png`, `tiff` (raster, `dpi` 72–1200, default 300).
- `list_graph_styles_and_recipes()` returns the exact live `journal_presets`, saved `style_templates`, and `plot_recipes` on the user's machine.
- Use `theme="light"` when exporting dark-mode graphs for printed manuscripts.
- Filesystem tools refuse to overwrite existing files unless `overwrite=True` and never create missing parent folders implicitly.
