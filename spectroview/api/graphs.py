"""Programmatic graph plotting mimicking the Graphs workspace.

Delegates to the same PlotRenderer the app's own VGraph widget uses (see
spectroview.view.components.graphs.v_plot_renderer) so scripted/notebook plots
genuinely match what the Graphs workspace draws -- same color/marker
cycling, same 95% CI computation, same box/point/trendline/wafer/2Dmap
styling -- rather than approximating it with a different library.

PlotRenderer has no Qt dependency (it only needs an object exposing the
right config attributes plus a matplotlib Axes), so a plain MGraph instance
stands in for the widget it normally reads configuration from; no
QApplication is required to use this module.

All 20 plot styles the Graphs workspace supports are covered here: point,
scatter, box, line, bar, trendline, histogram, wafer, 2Dmap, line_scatter,
step, errorbar, violin, kde, ecdf, strip, hist2d, waterfall, contour, and
corr_matrix. Built-in style presets and plot recipes are also exposed via
``list_plot_types``, ``list_style_presets``, ``apply_style_preset``,
``list_plot_recipes``, ``load_plot_recipe``, ``save_plot_recipe``, and
``delete_plot_recipe``.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import pandas as pd

from spectroview import DEFAULT_COLORS, DEFAULT_MARKERS
from spectroview.api.exceptions import TemplateError
from spectroview.model.graphs.m_graph import MGraph
from spectroview.model.graphs.m_plot_recipe_store import MPlotRecipeStore
from spectroview.model.graphs.plot_registry import list_plot_specs
from spectroview.model.graphs.style_presets import (
    get_style_preset,
    list_style_presets as _list_style_presets,
    resolve_series_colors,
)
from spectroview.view.components.graphs.v_plot_renderer import PlotRenderer


def _apply_preset_if_given(cfg: MGraph, style_preset: Optional[str]) -> None:
    if style_preset:
        for key, value in get_style_preset(style_preset).items():
            setattr(cfg, key, value)


def _make_renderer(df: pd.DataFrame, x: Optional[str], y: Optional[Union[str, List[str]]],
                   hue: Optional[str], ax: plt.Axes, plot_style: str,
                   *, style_preset: Optional[str] = None,
                   color_palette: Optional[str] = None):
    """Build a PlotRenderer bound to a throwaway (non-Qt) MGraph config, and
    compute the (colors, markers, default_color) triplet the same way
    VGraph._plot_primary_axis does before delegating to PlotRenderer."""
    cfg = MGraph()
    _apply_preset_if_given(cfg, style_preset)
    if color_palette is not None:
        cfg.color_palette = color_palette
    y_list = y if isinstance(y, list) else ([y] if y else [])
    cfg.x, cfg.y, cfg.z, cfg.ax, cfg.plot_style = x, y_list, hue, ax, plot_style
    renderer = PlotRenderer(cfg)

    n_categories = df[hue].nunique() if hue and hue in df.columns else 0
    n_series = n_categories if n_categories > 0 else max(len(y_list), 1)
    colors = resolve_series_colors(cfg.color_palette, max(n_series, len(DEFAULT_COLORS)))
    markers = DEFAULT_MARKERS.copy()
    while len(markers) < n_series:
        markers.append(DEFAULT_MARKERS[len(markers) % len(DEFAULT_MARKERS)])
    if n_categories > 0:
        colors, markers = colors[:n_categories], markers[:n_categories]

    default_color = colors[0] if colors else 'steelblue'
    return renderer, colors, markers, default_color


def _finalize(ax: plt.Axes, title: Optional[str]) -> None:
    """Title, legend (only if there are labeled artists), and grid --
    applied the same way for every categorical/xy plot style in this module."""
    if title:
        ax.set_title(title)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='best', framealpha=0.7)
    ax.grid(True, linestyle='--', alpha=0.7)


def plot_scatter(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
                  title: Optional[str] = None, ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled scatter plot."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, _markers, c = _make_renderer(df, x, y, hue, ax, 'scatter')
    renderer._plot_scatter(df, y, colors, c)
    _finalize(ax, title)
    return ax


def plot_point(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
               join: bool = False, dodge: bool = True, title: Optional[str] = None,
               ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled statistical point plot with error bars."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, c = _make_renderer(df, x, y, hue, ax, 'point')
    renderer.vg.join_for_point_plot = join
    renderer.vg.dodge_point_plot = dodge
    renderer._plot_point(df, y, colors, markers, c)
    _finalize(ax, title)
    return ax


def plot_box(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
             title: Optional[str] = None, ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled box plot."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, _markers, c = _make_renderer(df, x, y, hue, ax, 'box')
    renderer._plot_box(df, y, colors, c)
    _finalize(ax, title)
    return ax


def plot_trendline(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
                    order: int = 1, title: Optional[str] = None, ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled trendline (polynomial regression) plot."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, _markers, c = _make_renderer(df, x, y, hue, ax, 'trendline')
    renderer.vg.trendline_order = order
    renderer._plot_trendline(df, y, colors, c)
    _finalize(ax, title)
    return ax


def plot_line(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
              title: Optional[str] = None, ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled line plot (mean +/- 95% CI per x, like plot_point but joined by a line)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, _markers, c = _make_renderer(df, x, y, hue, ax, 'line')
    renderer._plot_line(df, y, colors, c)
    _finalize(ax, title)
    return ax


def plot_bar(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
             show_error_bar: bool = False, title: Optional[str] = None,
             ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled bar plot (mean per x, optionally grouped by hue)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, _markers, c = _make_renderer(df, x, y, hue, ax, 'bar')
    renderer.vg.show_bar_plot_error_bar = show_error_bar
    renderer._plot_bar(df, y, colors, c)
    _finalize(ax, title)
    return ax


def plot_histogram(df: pd.DataFrame, x: str, hue: Optional[str] = None, bins: int = 20,
                    kde: bool = False, title: Optional[str] = None, ax: Optional[plt.Axes] = None):
    """Create a SPECTROview-styled histogram of column `x`, optionally split by `hue`."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, _markers, _c = _make_renderer(df, x, None, hue, ax, 'histogram')
    renderer.vg.hist_bins = bins
    renderer.vg.hist_kde = kde
    renderer._plot_histogram(df, colors)
    _finalize(ax, title)
    return ax


def plot_2dmap(df: pd.DataFrame, x: str, y: str, z: str, title: Optional[str] = None,
               ax: Optional[plt.Axes] = None, cmap: str = 'jet',
               vmin: Optional[float] = None, vmax: Optional[float] = None,
               smoothing: bool = False):
    """Create a SPECTROview-styled 2D map heatmap from a tidy DataFrame with
    one row per (x, y) sample and a value column `z`."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    cfg = MGraph()
    cfg.x, cfg.z, cfg.ax, cfg.plot_style = x, z, ax, '2Dmap'
    cfg.color_palette, cfg.zmin, cfg.zmax = cmap, vmin, vmax
    cfg.heatmap_smoothing = bool(smoothing)
    PlotRenderer(cfg)._plot_2dmap(df, y)
    if title:
        ax.set_title(title)
    return ax


def plot_wafer(df: pd.DataFrame, x: str, y: str, z: str, title: Optional[str] = None,
               ax: Optional[plt.Axes] = None, cmap: str = 'jet',
               vmin: Optional[float] = None, vmax: Optional[float] = None,
               wafer_size: float = 300.0, show_stats: bool = True):
    """Create a SPECTROview-styled wafer map (interpolated heatmap over a
    circular wafer outline) from a tidy DataFrame with one row per (x, y) sample."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    cfg = MGraph()
    cfg.x, cfg.y, cfg.z, cfg.ax, cfg.plot_style = x, [y], z, ax, 'wafer'
    cfg.color_palette, cfg.zmin, cfg.zmax = cmap, vmin, vmax
    cfg.wafer_size, cfg.wafer_stats = wafer_size, show_stats
    PlotRenderer(cfg)._plot_wafer(df)
    if title:
        ax.set_title(title)
    return ax


# ── Extended scientific & statistical plot helpers ─────────────────────────

def plot_line_scatter(df: pd.DataFrame, x: str, y: Union[str, List[str]], hue: Optional[str] = None,
                      title: Optional[str] = None, ax: Optional[plt.Axes] = None,
                      style_preset: Optional[str] = None, color_palette: Optional[str] = None):
    """Create a combined line + scatter plot (supports multi-Y or hue)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    y_list = y if isinstance(y, list) else [y]
    renderer, colors, markers, _c = _make_renderer(
        df, x, y_list, hue, ax, 'line_scatter', style_preset=style_preset, color_palette=color_palette
    )
    renderer.render(df, 'line_scatter', y_list, colors, markers)
    _finalize(ax, title)
    return ax


def plot_step(df: pd.DataFrame, x: str, y: Union[str, List[str]], hue: Optional[str] = None,
              where: str = 'mid', fill: bool = False, title: Optional[str] = None,
              ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
              color_palette: Optional[str] = None):
    """Create a piecewise-constant step plot."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    y_list = y if isinstance(y, list) else [y]
    renderer, colors, markers, _c = _make_renderer(
        df, x, y_list, hue, ax, 'step', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.step_where = where
    renderer.vg.step_fill = fill
    renderer.render(df, 'step', y_list, colors, markers)
    _finalize(ax, title)
    return ax


def plot_errorbar(df: pd.DataFrame, x: str, y: Union[str, List[str]], hue: Optional[str] = None,
                  yerr_col: Optional[str] = None, xerr_col: Optional[str] = None,
                  connect: bool = True, title: Optional[str] = None,
                  ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
                  color_palette: Optional[str] = None):
    """Create an error bar plot using explicit error columns or statistical fallback."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    y_list = y if isinstance(y, list) else [y]
    renderer, colors, markers, _c = _make_renderer(
        df, x, y_list, hue, ax, 'errorbar', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.yerr_col = yerr_col
    renderer.vg.xerr_col = xerr_col
    renderer.vg.errorbar_connect = connect
    renderer.render(df, 'errorbar', y_list, colors, markers)
    _finalize(ax, title)
    return ax


def plot_violin(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
                show_box: bool = True, title: Optional[str] = None,
                ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
                color_palette: Optional[str] = None):
    """Create a grouped or ungrouped violin distribution plot."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, _c = _make_renderer(
        df, x, y, hue, ax, 'violin', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.violin_show_box = show_box
    renderer.render(df, 'violin', [y], colors, markers)
    _finalize(ax, title)
    return ax


def plot_kde(df: pd.DataFrame, x: str, hue: Optional[str] = None,
             fill: bool = True, bw_adjust: float = 1.0, title: Optional[str] = None,
             ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
             color_palette: Optional[str] = None):
    """Create a smooth univariate kernel density estimate (KDE) plot."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, _c = _make_renderer(
        df, x, None, hue, ax, 'kde', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.kde_fill = fill
    renderer.vg.kde_bw_adjust = bw_adjust
    renderer.render(df, 'kde', [], colors, markers)
    _finalize(ax, title)
    return ax


def plot_ecdf(df: pd.DataFrame, x: str, hue: Optional[str] = None,
              complementary: bool = False, title: Optional[str] = None,
              ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
              color_palette: Optional[str] = None):
    """Create an exact empirical cumulative distribution function (ECDF) plot."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, _c = _make_renderer(
        df, x, None, hue, ax, 'ecdf', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.ecdf_complementary = complementary
    renderer.render(df, 'ecdf', [], colors, markers)
    _finalize(ax, title)
    return ax


def plot_strip(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None,
               jitter: float = 0.2, title: Optional[str] = None,
               ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
               color_palette: Optional[str] = None):
    """Create a categorical strip plot with deterministic jitter."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, _c = _make_renderer(
        df, x, y, hue, ax, 'strip', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.strip_jitter = jitter
    renderer.render(df, 'strip', [y], colors, markers)
    _finalize(ax, title)
    return ax


def plot_hist2d(df: pd.DataFrame, x: str, y: str, bins: int = 30, mode: str = 'rect',
                cmap: str = 'viridis', title: Optional[str] = None,
                ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None):
    """Create a 2D rectangular histogram or hexbin density plot."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, _c = _make_renderer(
        df, x, y, None, ax, 'hist2d', style_preset=style_preset, color_palette=cmap
    )
    renderer.vg.hist2d_bins = bins
    renderer.vg.hist2d_mode = mode
    renderer.render(df, 'hist2d', [y], colors, markers)
    if title:
        ax.set_title(title)
    return ax


def plot_waterfall(df: pd.DataFrame, x: str, y: Union[str, List[str]], hue: Optional[str] = None,
                   offset: float = 0.0, fill: bool = False, title: Optional[str] = None,
                   ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None,
                   color_palette: Optional[str] = None):
    """Create a vertically stacked/offset waterfall plot of spectral curves."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    y_list = y if isinstance(y, list) else [y]
    renderer, colors, markers, _c = _make_renderer(
        df, x, y_list, hue, ax, 'waterfall', style_preset=style_preset, color_palette=color_palette
    )
    renderer.vg.waterfall_offset = offset
    renderer.vg.waterfall_fill = fill
    renderer.render(df, 'waterfall', y_list, colors, markers)
    _finalize(ax, title)
    return ax


def plot_contour(df: pd.DataFrame, x: str, y: str, z: str, levels: int = 12,
                 filled: bool = True, labels: bool = False, cmap: str = 'viridis',
                 title: Optional[str] = None, ax: Optional[plt.Axes] = None,
                 style_preset: Optional[str] = None):
    """Create a filled or line contour plot for regular grids or scattered (X, Y, Z) points."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    renderer, colors, markers, _c = _make_renderer(
        df, x, y, z, ax, 'contour', style_preset=style_preset, color_palette=cmap
    )
    renderer.vg.contour_levels = levels
    renderer.vg.contour_filled = filled
    renderer.vg.contour_labels = labels
    renderer.render(df, 'contour', [y], colors, markers)
    if title:
        ax.set_title(title)
    return ax


def plot_corr_matrix(df: pd.DataFrame, columns: Optional[Sequence[str]] = None,
                     method: str = 'pearson', annotate: bool = True,
                     cmap: str = 'coolwarm', title: Optional[str] = None,
                     ax: Optional[plt.Axes] = None, style_preset: Optional[str] = None):
    """Create an annotated correlation matrix heatmap."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    y_list = list(columns) if columns else []
    renderer, colors, markers, _c = _make_renderer(
        df, None, y_list, None, ax, 'corr_matrix', style_preset=style_preset, color_palette=cmap
    )
    renderer.vg.corr_method = method
    renderer.vg.corr_annotate = annotate
    renderer.render(df, 'corr_matrix', y_list, colors, markers)
    if title:
        ax.set_title(title)
    return ax


def list_plot_types(category: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return metadata dicts for all supported plot types (optionally filtered by category)."""
    return [spec.to_dict() for spec in list_plot_specs(category)]


def list_style_presets() -> List[Dict[str, Any]]:
    """Return metadata dicts for all built-in scientific style presets."""
    return _list_style_presets()


def apply_style_preset(graph: MGraph, preset_name: str) -> Dict[str, Any]:
    """Apply a built-in style preset dict onto an :class:`MGraph` instance."""
    preset = get_style_preset(preset_name)
    for key, value in preset.items():
        setattr(graph, key, value)
    graph.legend_properties = []
    return preset


# ── Plot recipes (named, reusable sets of plot configs) ────────────────────

def list_plot_recipes(folder: Union[str, Path]) -> List[Dict[str, Any]]:
    """List plot recipes saved in `folder`.

    Returns:
        List of {'id', 'name', 'created_at', 'graph_count'} summaries.
    """
    store = MPlotRecipeStore(str(folder))
    return [
        {"id": s.id, "name": s.name, "created_at": s.created_at, "graph_count": s.graph_count}
        for s in store.list_recipes()
    ]


def load_plot_recipe(folder: Union[str, Path], recipe_id: str) -> List[Dict[str, Any]]:
    """Load a plot recipe's list of plot-config dicts (each shaped like `MGraph.save()`).

    Raises:
        TemplateError: no recipe with that id exists in `folder`.
    """
    store = MPlotRecipeStore(str(folder))
    recipe = store.load_recipe(recipe_id)
    if recipe is None:
        raise TemplateError(f"No plot recipe with id '{recipe_id}' in {folder}.")
    return recipe.configs


def save_plot_recipe(folder: Union[str, Path], name: str, configs: List[Dict[str, Any]]) -> str:
    """Save a list of plot-config dicts as a named, reusable recipe.

    Args:
        folder: destination folder (created if missing).
        name: display name for the recipe.
        configs: non-empty list of plot-config dicts, each shaped like `MGraph.save()`.

    Returns:
        The new recipe's id.

    Raises:
        TemplateError: `configs` is empty.
    """
    store = MPlotRecipeStore(str(folder))
    recipe = store.save_recipe(name, configs)
    if recipe is None:
        raise TemplateError("configs must be a non-empty list.")
    return recipe.id


def delete_plot_recipe(folder: Union[str, Path], recipe_id: str) -> bool:
    """Delete a plot recipe by id. Returns True if a recipe was deleted."""
    store = MPlotRecipeStore(str(folder))
    return store.delete_recipe(recipe_id)
