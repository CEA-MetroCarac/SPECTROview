import matplotlib.patches as patches
import numpy as np
import pandas as pd

from spectroview.i18n import tr
from spectroview.model.graphs.plot_registry import get_plot_spec
from spectroview.view.components.graphs.v_plot_scientific import ScientificPlotMixin
from spectroview.view.components.graphs.v_plot_spatial import (
    SpatialPlotMixin,
    WaferPlot,
    _build_color_norm,
    _clear_degenerate_zlim,
)
from spectroview.view.components.graphs.v_plot_statistical import StatisticalPlotMixin

__all__ = [
    "PlotRenderer",
    "ScientificPlotMixin",
    "SpatialPlotMixin",
    "StatisticalPlotMixin",
    "WaferPlot",
    "_build_color_norm",
    "_clear_degenerate_zlim",
]


class PlotRenderer(SpatialPlotMixin, StatisticalPlotMixin, ScientificPlotMixin):
    """Class that handles all plot rendering logic, decoupled from the VGraph widget."""

    def __init__(self, vg):
        self.vg = vg  # VGraph instance
        self._dispatch = {
            'point': self._dispatch_point,
            'scatter': self._dispatch_scatter,
            'box': self._dispatch_box,
            'bar': self._dispatch_bar,
            'line': self._dispatch_line,
            'trendline': self._dispatch_trendline,
            'histogram': self._dispatch_histogram,
            'wafer': self._dispatch_wafer,
            '2Dmap': self._dispatch_2dmap,
            'line_scatter': self._dispatch_line_scatter,
            'step': self._dispatch_step,
            'errorbar': self._dispatch_errorbar,
            'violin': self._dispatch_violin,
            'kde': self._dispatch_kde,
            'ecdf': self._dispatch_ecdf,
            'strip': self._dispatch_strip,
            'hist2d': self._dispatch_hist2d,
            'waterfall': self._dispatch_waterfall,
            'contour': self._dispatch_contour,
            'corr_matrix': self._dispatch_corr_matrix,
        }

    def render(self, df, plot_style, y_cols, colors, markers) -> bool:
        """Dispatch rendering by registered ``plot_style``. Returns False if unsupported."""
        handler = self._dispatch.get(plot_style)
        if handler is None:
            return False
        y_list = y_cols if isinstance(y_cols, list) else ([y_cols] if y_cols else [])
        handler(df, y_list, colors, markers)
        return True

    def _dispatch_point(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_point(df, y, colors, markers, c, series_idx=i if multi else 0, series_label=y if multi else None)

    def _dispatch_scatter(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_scatter(df, y, colors, c, series_idx=i if multi else 0, series_label=y if multi else None)

    def _dispatch_box(self, df, y_list, colors, markers):
        c = colors[0] if colors else 'steelblue'
        for y in y_list[:1]:
            self._plot_box(df, y, colors, c)

    def _dispatch_bar(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        if multi:
            self._plot_bar_multi_y(df, y_list, colors)
        else:
            c = colors[0] if colors else 'steelblue'
            for y in y_list[:1]:
                self._plot_bar(df, y, colors, c)

    def _dispatch_line(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_line(df, y, colors, c, series_idx=i if multi else 0, series_label=y if multi else None)

    def _dispatch_trendline(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        self.vg.trendline_equations = []
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_trendline(df, y, colors, c, reset_equations=(i == 0), series_idx=i if multi else 0, series_label=y if multi else None)
        if getattr(self.vg, 'trendline_show_eq_box', False) and self.vg.trendline_equations:
            lines = [f"{e['label']}: {e['equation']} (R²={e['r2']})" for e in self.vg.trendline_equations]
            self.vg.ax.text(
                0.03, 0.97, "\n".join(lines),
                transform=self.vg.ax.transAxes,
                va='top', ha='left', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.82, edgecolor='gray'),
            )

    def _dispatch_histogram(self, df, y_list, colors, markers):
        self._plot_histogram(df, colors)

    def _dispatch_wafer(self, df, y_list, colors, markers):
        self._plot_wafer(df)

    def _dispatch_2dmap(self, df, y_list, colors, markers):
        if y_list:
            self._plot_2dmap(df, y_list[0])

    def _dispatch_line_scatter(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_line_scatter(df, y, colors, markers, c, series_idx=i if multi else 0, series_label=y if multi else None)

    def _dispatch_step(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_step(df, y, colors, c, series_idx=i if multi else 0, series_label=y if multi else None)

    def _dispatch_errorbar(self, df, y_list, colors, markers):
        multi = len(y_list) > 1 and not (self.vg.z and self.vg.z in df.columns)
        for i, y in enumerate(y_list):
            c = colors[i % len(colors)] if multi else (colors[0] if colors else 'steelblue')
            self._plot_errorbar(df, y, colors, markers, c, series_idx=i if multi else 0, series_label=y if multi else None)

    def _dispatch_violin(self, df, y_list, colors, markers):
        c = colors[0] if colors else 'steelblue'
        if y_list:
            self._plot_violin(df, y_list[0], colors, c)

    def _dispatch_kde(self, df, y_list, colors, markers):
        self._plot_kde(df, colors)

    def _dispatch_ecdf(self, df, y_list, colors, markers):
        self._plot_ecdf(df, colors)

    def _dispatch_strip(self, df, y_list, colors, markers):
        c = colors[0] if colors else 'steelblue'
        if y_list:
            self._plot_strip(df, y_list[0], colors, c)

    def _dispatch_hist2d(self, df, y_list, colors, markers):
        if y_list:
            self._plot_hist2d(df, y_list[0])

    def _dispatch_waterfall(self, df, y_list, colors, markers):
        self._plot_waterfall(df, y_list, colors)

    def _dispatch_contour(self, df, y_list, colors, markers):
        if y_list:
            self._plot_contour(df, y_list[0])

    def _dispatch_corr_matrix(self, df, y_list, colors, markers):
        self._plot_corr_matrix(df, y_list)

    def _get_sorted_categories(self, series, df=None, sort_col=None):
        """Return unique values in their current order (dataframe is already sorted)."""
        return [c for c in series.unique() if pd.notna(c)]

    @staticmethod
    def _compute_error_stat(grouped, error_type):
        """Per-group error-bar statistic for `error_type` ('none'/'sd'/'sem'/
        'ci95'), or None if 'none' (caller should omit yerr entirely).
        Returns a pandas Series (not `.values`) so callers needing
        index-based `.get(x, 0)` lookups (bar) and callers needing
        positional `.values` (point/line, whose group order already
        matches x_vals) can each use it as-is."""
        if error_type == 'sd':
            return grouped.std()
        if error_type == 'sem':
            return grouped.sem()
        if error_type == 'ci95':
            return grouped.sem() * 1.96
        return None

    def _series_style(self, idx):
        """Optional per-series style overrides (linewidth/alpha/zorder/
        marker_size/edge_color) for hue category `idx`, read from
        legend_properties. Returns {} if legend_properties hasn't been
        populated yet (e.g. the very first render of a fresh graph) or
        doesn't cover this index -- callers should treat every key as
        possibly absent and fall back to the existing global default."""
        props = getattr(self.vg, 'legend_properties', None) or []
        return props[idx] if idx < len(props) else {}

    def _resolve_marker_size(self, style, fallback):
        """`fallback` (the graph-wide scatter_size-derived value) when
        unify_marker_style is on -- every series must look the same,
        regardless of any per-series marker_size a graph may have saved
        from before Unify existed/was checked. Otherwise the existing
        per-series-override-with-fallback behavior."""
        if getattr(self.vg, 'unify_marker_style', True):
            return fallback
        return style.get('marker_size', fallback)

    def _resolve_edge_color(self, style, fallback):
        """Edge-color counterpart of _resolve_marker_size()."""
        if getattr(self.vg, 'unify_marker_style', True):
            return fallback
        return style.get('edge_color', fallback)

    def _prepare_plot_data(self, df, y):
        """Prepare dataframe and X positions for plotting."""
        cols = []
        if self.vg.x not in cols: cols.append(self.vg.x)
        if y not in cols: cols.append(y)
        if self.vg.z and self.vg.z in df.columns and self.vg.z not in cols:
            cols.append(self.vg.z)
            
        plot_df = df[cols].copy()
        
        # --- Determine numeric X ---
        treat_as_numeric = getattr(self.vg, 'x_as_numeric', None)
        # If 'Auto' (None), auto-detect numeric if plot style expects it by default
        if treat_as_numeric is None:
            try:
                axis_kind = get_plot_spec(self.vg.plot_style).x_axis_kind
            except KeyError:
                axis_kind = 'categorical'
            if axis_kind == 'auto':
                num_vals = pd.to_numeric(plot_df[self.vg.x], errors='coerce')
                if len(num_vals) > 0 and num_vals.notna().sum() == len(num_vals):
                    treat_as_numeric = True
                else:
                    treat_as_numeric = False
            else:
                treat_as_numeric = False
                
        dropna_cols = [self.vg.x, y]
        if self.vg.z and self.vg.z in plot_df.columns:
            dropna_cols.append(self.vg.z)
            
        if treat_as_numeric:
            plot_df[self.vg.x] = pd.to_numeric(plot_df[self.vg.x], errors='coerce')
            
        plot_df = plot_df.dropna(subset=dropna_cols)

        # --- Sort dataframe based on settings and plot requirements ---
        sort_enabled = getattr(self.vg, 'sort_data_enabled', True)
        sort_by = getattr(self.vg, 'sort_data_by', 'Z')
        
        sort_cols = []
        if sort_enabled:
            if sort_by == 'X' and self.vg.x in plot_df.columns:
                sort_cols.append(self.vg.x)
            elif sort_by == 'Y' and y in plot_df.columns:
                sort_cols.append(y)
            elif sort_by == 'Z' and self.vg.z in plot_df.columns:
                sort_cols.append(self.vg.z)
                
        if treat_as_numeric and self.vg.x not in sort_cols:
            # For numeric X, we MUST sort X so the line draws left-to-right.
            # Append it as a secondary sort key to preserve user's primary sort.
            sort_cols.append(self.vg.x)
            
        if sort_cols:
            try:
                plot_df = plot_df.sort_values(by=sort_cols)
            except TypeError:
                # Fallback to string sort if mixed types exist
                # If there are multiple sort columns, convert all to string for sorting
                sort_key_cols = []
                for sc in sort_cols:
                    sk = f"_sort_key_{sc}"
                    plot_df[sk] = plot_df[sc].astype(str)
                    sort_key_cols.append(sk)
                plot_df = plot_df.sort_values(by=sort_key_cols).drop(columns=sort_key_cols)

        if treat_as_numeric:
            x_unique = list(plot_df[self.vg.x].unique())
            x_positions = {v: v for v in x_unique}
        else:
            # Raw unique values in current (sorted) DataFrame order
            x_unique = list(dict.fromkeys(plot_df[self.vg.x]))
            x_positions = {v: i for i, v in enumerate(x_unique)}
            
        return plot_df, x_unique, x_positions, treat_as_numeric


    def _plot_point(self, df, y, colors, markers, c, *, series_idx=0, series_label=None):
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        edge_c = getattr(self.vg, 'scatter_edgecolor', 'black')
        base_area = getattr(self.vg, 'scatter_size', 49)
        join = getattr(self.vg, 'join_for_point_plot', False)
        error_type = getattr(self.vg, 'error_bar_type', 'ci95')
        capsize = getattr(self.vg, 'error_bar_capsize', 3.0)
        global_marker = getattr(self.vg, 'scatter_marker', 'o') or 'o'
        global_lw = getattr(self.vg, 'line_width', None)
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            n_hue = len(categories)
            dodge = getattr(self.vg, 'dodge_point_plot', True) and not is_numeric
            if dodge and n_hue > 1:
                offsets = np.linspace(-0.2, 0.2, n_hue)
            else:
                offsets = np.zeros(n_hue)

            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty: continue
                grouped = subset.groupby(self.vg.x)[y]

                x_cat_vals = list(grouped.groups.keys())
                x_vals = np.array([x_positions[val] + offsets[idx] for val in x_cat_vals], dtype=float)

                means = grouped.mean().values
                error_stat = self._compute_error_stat(grouped, error_type)
                cis = np.nan_to_num(error_stat.values) if error_stat is not None else None

                color = colors[idx % len(colors)]
                marker = markers[idx % len(markers)] if markers else global_marker
                style = self._series_style(idx)
                series_area = self._resolve_marker_size(style, base_area)
                series_ms = np.sqrt(series_area)
                series_edge = self._resolve_edge_color(style, edge_c)
                extra = {k: style[k] for k in ('linewidth', 'alpha', 'zorder') if style.get(k) is not None}
                if 'linewidth' not in extra and global_lw is not None:
                    extra['linewidth'] = global_lw
                if 'alpha' not in extra and global_alpha is not None:
                    extra['alpha'] = float(global_alpha)
                ls = style.get('linestyle') if style.get('linestyle') is not None else (global_ls if join else 'none')

                self.vg.ax.errorbar(
                    x_vals, means, yerr=cis,
                    fmt=marker, color=color, markersize=series_ms,
                    markeredgecolor=series_edge, markeredgewidth=0.5,
                    capsize=capsize, elinewidth=1,
                    linestyle=ls, **extra
                )
                self.vg.ax.plot([], [], marker=marker, color=color, markersize=series_ms,
                             markeredgecolor=series_edge, markeredgewidth=0.5,
                             linestyle=ls, label=str(cat), **extra)
        else:
            grouped = plot_df.groupby(self.vg.x)[y]
            x_cat_vals = list(grouped.groups.keys())
            x_vals = np.array([x_positions[val] for val in x_cat_vals], dtype=float)
            means = grouped.mean().values
            error_stat = self._compute_error_stat(grouped, error_type)
            cis = np.nan_to_num(error_stat.values) if error_stat is not None else None

            style = self._series_style(series_idx)
            series_area = self._resolve_marker_size(style, base_area)
            series_ms = np.sqrt(series_area)
            series_edge = self._resolve_edge_color(style, edge_c)
            extra = {k: style[k] for k in ('linewidth', 'alpha', 'zorder') if style.get(k) is not None}
            if 'linewidth' not in extra and global_lw is not None:
                extra['linewidth'] = global_lw
            if 'alpha' not in extra and global_alpha is not None:
                extra['alpha'] = float(global_alpha)
            ls = style.get('linestyle') if style.get('linestyle') is not None else (global_ls if join else 'none')
            marker = style.get('marker') or global_marker
            eb_kwargs = dict(
                fmt=marker, color=c, markersize=series_ms,
                markeredgecolor=series_edge, markeredgewidth=0.5,
                capsize=capsize, elinewidth=1,
                linestyle=ls, **extra,
            )
            if series_label:
                eb_kwargs['label'] = str(series_label)

            self.vg.ax.errorbar(x_vals, means, yerr=cis, **eb_kwargs)

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _plot_scatter(self, df, y, colors, c, *, series_idx=0, series_label=None):
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        edge_c = getattr(self.vg, 'scatter_edgecolor', 'black')
        dodge = getattr(self.vg, 'dodge_scatter_plot', False) and not is_numeric
        global_marker = getattr(self.vg, 'scatter_marker', 'o') or 'o'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            n_hue = len(categories)
            if dodge and n_hue > 1:
                offsets = np.linspace(-0.3, 0.3, n_hue)
            else:
                offsets = np.zeros(n_hue)

            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty: continue
                color = colors[idx % len(colors)]

                x_vals = np.array([x_positions[val] + offsets[idx] for val in subset[self.vg.x]], dtype=float)

                style = self._series_style(idx)
                series_s = self._resolve_marker_size(style, self.vg.scatter_size)
                series_edge = self._resolve_edge_color(style, edge_c)
                extra = {k: style[k] for k in ('alpha', 'zorder') if style.get(k) is not None}
                if 'alpha' not in extra and global_alpha is not None:
                    extra['alpha'] = float(global_alpha)
                marker = style.get('marker') or global_marker

                self.vg.ax.scatter(
                    x_vals, subset[y].values,
                    color=color, s=series_s, marker=marker,
                    edgecolors=series_edge, linewidths=0.5, label=str(cat), **extra
                )
        else:
            x_vals = np.array([x_positions[val] for val in plot_df[self.vg.x]], dtype=float)
            style = self._series_style(series_idx)
            series_s = self._resolve_marker_size(style, self.vg.scatter_size)
            series_edge = self._resolve_edge_color(style, edge_c)
            extra = {k: style[k] for k in ('alpha', 'zorder') if style.get(k) is not None}
            if 'alpha' not in extra and global_alpha is not None:
                extra['alpha'] = float(global_alpha)
            marker = style.get('marker') or global_marker
            sc_kwargs = dict(
                color=c, s=series_s, marker=marker,
                edgecolors=series_edge, linewidths=0.5, **extra,
            )
            if series_label:
                sc_kwargs['label'] = str(series_label)

            self.vg.ax.scatter(x_vals, plot_df[y].values, **sc_kwargs)

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _draw_styled_boxplot(self, data_groups, positions, width, color):
        """Draw and style a boxplot series if ``data_groups`` is non-empty."""
        if not data_groups:
            return
        notch = bool(getattr(self.vg, 'box_notch', False))
        showfliers = bool(getattr(self.vg, 'box_show_fliers', True))
        alpha = getattr(self.vg, 'series_alpha', None)
        bp = self.vg.ax.boxplot(
            data_groups, positions=positions, widths=width,
            patch_artist=True, manage_ticks=False,
            notch=notch, showfliers=showfliers,
        )
        for patch in bp['boxes']:
            patch.set_facecolor(color)
            patch.set_edgecolor('black')
            patch.set_linewidth(0.8)
            if alpha is not None:
                patch.set_alpha(float(alpha))
        for element in ('whiskers', 'caps', 'medians', 'fliers'):
            for line in bp.get(element, []):
                line.set_color('black')

    def _plot_box(self, df, y, colors, c):
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        
        if len(x_unique) < 2:
            box_width = 0.4
        else:
            if is_numeric:
                min_gap = min(x_positions[x_unique[i+1]] - x_positions[x_unique[i]] for i in range(len(x_unique) - 1))
            else:
                min_gap = 1.0
            box_width = min_gap * 0.6

        if self.vg.z and self.vg.z in plot_df.columns:
            hue_cats = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            n_hue = len(hue_cats)
            if n_hue == 0:
                return
            sub_width = box_width / n_hue
            offsets = np.linspace(-(box_width - sub_width) / 2,
                                  (box_width - sub_width) / 2, n_hue)
            for h_idx, cat in enumerate(hue_cats):
                subset = plot_df[plot_df[self.vg.z] == cat]
                color = colors[h_idx % len(colors)]
                
                data_groups = []
                positions = []
                for xv in x_unique:
                    vals = subset[subset[self.vg.x] == xv][y].values
                    if len(vals) > 0:
                        data_groups.append(vals)
                        positions.append(x_positions[xv] + offsets[h_idx])
                
                self._draw_styled_boxplot(data_groups, positions, sub_width * 0.9, color)
                
                p = patches.Rectangle((0,0), 0, 0, facecolor=color, edgecolor='black', label=str(cat))
                self.vg.ax.add_patch(p)
        else:
            data_groups = []
            positions = []
            for xv in x_unique:
                vals = plot_df[plot_df[self.vg.x] == xv][y].values
                if len(vals) > 0:
                    data_groups.append(vals)
                    positions.append(x_positions[xv])
            
            self._draw_styled_boxplot(data_groups, positions, box_width, c)

        self.vg.ax.set_xticks([x_positions[xv] for xv in x_unique])
        self.vg.ax.set_xticklabels([str(xv) for xv in x_unique])

    def _plot_line(self, df, y, colors, c, *, series_idx=0, series_label=None):
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        error_type = getattr(self.vg, 'error_bar_type', 'ci95')
        global_lw = getattr(self.vg, 'line_width', None)
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty: continue
                grouped = subset.groupby(self.vg.x)[y]

                x_cat_vals = list(grouped.groups.keys())
                x_vals = np.array([x_positions[val] for val in x_cat_vals], dtype=float)

                means = grouped.mean().values
                error_stat = self._compute_error_stat(grouped, error_type)

                color = colors[idx % len(colors)]
                style = self._series_style(idx)
                extra = {k: style[k] for k in ('linewidth', 'alpha', 'zorder') if style.get(k) is not None}
                if 'linewidth' not in extra and global_lw is not None:
                    extra['linewidth'] = global_lw
                if 'alpha' not in extra and global_alpha is not None:
                    extra['alpha'] = float(global_alpha)
                ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls

                self.vg.ax.plot(x_vals, means, color=color, linestyle=ls, label=str(cat), **extra)
                if error_stat is not None:
                    cis = np.nan_to_num(error_stat.values)
                    self.vg.ax.fill_between(x_vals, means - cis, means + cis, color=color, alpha=0.2)
        else:
            grouped = plot_df.groupby(self.vg.x)[y]
            x_cat_vals = list(grouped.groups.keys())
            x_vals = np.array([x_positions[val] for val in x_cat_vals], dtype=float)
            means = grouped.mean().values
            error_stat = self._compute_error_stat(grouped, error_type)

            style = self._series_style(series_idx)
            extra = {k: style[k] for k in ('linewidth', 'alpha', 'zorder') if style.get(k) is not None}
            if 'linewidth' not in extra and global_lw is not None:
                extra['linewidth'] = global_lw
            if 'alpha' not in extra and global_alpha is not None:
                extra['alpha'] = float(global_alpha)
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            kwargs = dict(color=c, linestyle=ls, **extra)
            if series_label:
                kwargs['label'] = str(series_label)

            self.vg.ax.plot(x_vals, means, **kwargs)
            if error_stat is not None:
                cis = np.nan_to_num(error_stat.values)
                self.vg.ax.fill_between(x_vals, means - cis, means + cis, color=c, alpha=0.2)

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _plot_bar_multi_y(self, df, y_list, colors):
        """Render grouped or stacked bars when multiple Y columns are selected without hue."""
        stacked = bool(getattr(self.vg, 'bar_stacked', False))
        horizontal = bool(getattr(self.vg, 'bar_horizontal', False))
        width_scale = float(getattr(self.vg, 'bar_width', 0.8) or 0.8)
        global_alpha = getattr(self.vg, 'series_alpha', None)
        bar_error_type = getattr(self.vg, 'bar_error_bar_type', 'sd')
        capsize = getattr(self.vg, 'error_bar_capsize', 3.0)

        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y_list[0])
        if len(x_unique) < 2:
            base_width = 0.5 * (width_scale / 0.8)
        else:
            min_gap = (
                min(x_positions[x_unique[i + 1]] - x_positions[x_unique[i]] for i in range(len(x_unique) - 1))
                if is_numeric else 1.0
            )
            base_width = min_gap * 0.6 * (width_scale / 0.8)

        n_series = len(y_list)
        sub_width = base_width if stacked else (base_width / n_series)
        offsets = np.zeros(n_series) if stacked else np.linspace(
            -(base_width - sub_width) / 2, (base_width - sub_width) / 2, n_series
        )
        running_base = np.zeros(len(x_unique), dtype=float)

        for idx, y_col in enumerate(y_list):
            if y_col not in df.columns:
                continue
            sdf, _, _, _ = self._prepare_plot_data(df, y_col)
            grouped = sdf.groupby(self.vg.x)[y_col]
            means = grouped.mean()
            stds = self._compute_error_stat(grouped, bar_error_type) if self.vg.show_bar_plot_error_bar else None
            positions = np.array([x_positions[xv] + offsets[idx] for xv in x_unique], dtype=float)
            heights = np.array([float(means.get(xv, 0.0)) for xv in x_unique], dtype=float)
            yerr = [stds.get(xv, 0) for xv in x_unique] if (stds is not None and not stacked) else None
            color = colors[idx % len(colors)]
            style = self._series_style(idx)
            edge = style.get('edge_color', 'black')
            lw = style.get('linewidth', 0.8)
            extra = {k: style[k] for k in ('alpha', 'zorder') if style.get(k) is not None}
            if 'alpha' not in extra and global_alpha is not None:
                extra['alpha'] = float(global_alpha)

            w = sub_width if stacked else sub_width * 0.9
            if horizontal:
                self.vg.ax.barh(
                    positions, heights, height=w,
                    left=running_base if stacked else None,
                    color=color, edgecolor=edge, linewidth=lw,
                    xerr=yerr, capsize=capsize, ecolor='black',
                    label=str(y_col), **extra,
                )
            else:
                self.vg.ax.bar(
                    positions, heights, width=w,
                    bottom=running_base if stacked else None,
                    color=color, edgecolor=edge, linewidth=lw,
                    yerr=yerr, capsize=capsize, ecolor='black',
                    label=str(y_col), **extra,
                )
            if stacked:
                running_base = running_base + heights

        if horizontal:
            self.vg.ax.set_yticks([x_positions[xv] for xv in x_unique])
            self.vg.ax.set_yticklabels([str(xv) for xv in x_unique])
        else:
            self.vg.ax.set_xticks([x_positions[xv] for xv in x_unique])
            self.vg.ax.set_xticklabels([str(xv) for xv in x_unique])

    def _plot_bar(self, df, y, colors, c):
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        bar_error_type = getattr(self.vg, 'bar_error_bar_type', 'sd')
        capsize = getattr(self.vg, 'error_bar_capsize', 3.0)
        stacked = bool(getattr(self.vg, 'bar_stacked', False))
        horizontal = bool(getattr(self.vg, 'bar_horizontal', False))
        width_scale = float(getattr(self.vg, 'bar_width', 0.8) or 0.8)
        global_alpha = getattr(self.vg, 'series_alpha', None)

        if len(x_unique) < 2:
            bar_width = 0.4 * (width_scale / 0.8)
        else:
            if is_numeric:
                min_gap = min(x_positions[x_unique[i+1]] - x_positions[x_unique[i]] for i in range(len(x_unique) - 1))
            else:
                min_gap = 1.0
            bar_width = min_gap * 0.6 * (width_scale / 0.8)

        if self.vg.z and self.vg.z in plot_df.columns:
            hue_cats = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            n_hue = len(hue_cats)
            if n_hue == 0:
                return
            sub_width = bar_width if stacked else (bar_width / n_hue)
            offsets = np.zeros(n_hue) if stacked else np.linspace(
                -(bar_width - sub_width) / 2, (bar_width - sub_width) / 2, n_hue
            )
            running_base = np.zeros(len(x_unique), dtype=float)
            for h_idx, cat in enumerate(hue_cats):
                subset = plot_df[plot_df[self.vg.z] == cat]
                grouped = subset.groupby(self.vg.x)[y]
                means = grouped.mean()
                stds = (self._compute_error_stat(grouped, bar_error_type)
                        if self.vg.show_bar_plot_error_bar else None)
                color = colors[h_idx % len(colors)]

                positions = [x_positions[xv] + offsets[h_idx] for xv in x_unique]
                heights = np.array([float(means.get(xv, 0)) for xv in x_unique], dtype=float)
                yerr = [stds.get(xv, 0) for xv in x_unique] if (stds is not None and not stacked) else None

                style = self._series_style(h_idx)
                edge = style.get('edge_color', 'black')
                lw = style.get('linewidth', 0.8)
                extra = {k: style[k] for k in ('alpha', 'zorder') if style.get(k) is not None}
                if 'alpha' not in extra and global_alpha is not None:
                    extra['alpha'] = float(global_alpha)

                w = sub_width if stacked else sub_width * 0.9
                if horizontal:
                    self.vg.ax.barh(
                        positions, heights, height=w,
                        left=running_base if stacked else None,
                        color=color, edgecolor=edge, linewidth=lw,
                        xerr=yerr, capsize=capsize, ecolor='black',
                        label=str(cat), **extra
                    )
                else:
                    self.vg.ax.bar(
                        positions, heights, width=w,
                        bottom=running_base if stacked else None,
                        color=color, edgecolor=edge, linewidth=lw,
                        yerr=yerr, capsize=capsize, ecolor='black',
                        label=str(cat), **extra
                    )
                if stacked:
                    running_base = running_base + heights
        else:
            grouped = plot_df.groupby(self.vg.x)[y]
            means = grouped.mean()
            stds = (self._compute_error_stat(grouped, bar_error_type)
                    if self.vg.show_bar_plot_error_bar else None)

            positions = [x_positions[xv] for xv in x_unique]
            heights = [means.get(xv, 0) for xv in x_unique]
            yerr = [stds.get(xv, 0) for xv in x_unique] if stds is not None else None

            style = self._series_style(0)
            edge = style.get('edge_color', 'black')
            lw = style.get('linewidth', 0.8)
            extra = {k: style[k] for k in ('alpha', 'zorder') if style.get(k) is not None}
            if 'alpha' not in extra and global_alpha is not None:
                extra['alpha'] = float(global_alpha)

            if horizontal:
                self.vg.ax.barh(
                    positions, heights, height=bar_width,
                    color=c, edgecolor=edge, linewidth=lw,
                    xerr=yerr, capsize=capsize, ecolor='black', **extra
                )
            else:
                self.vg.ax.bar(
                    positions, heights, width=bar_width,
                    color=c, edgecolor=edge, linewidth=lw,
                    yerr=yerr, capsize=capsize, ecolor='black', **extra
                )

        if horizontal:
            self.vg.ax.set_yticks([x_positions[xv] for xv in x_unique])
            self.vg.ax.set_yticklabels([str(xv) for xv in x_unique])
        else:
            self.vg.ax.set_xticks([x_positions[xv] for xv in x_unique])
            self.vg.ax.set_xticklabels([str(xv) for xv in x_unique])

    def _draw_trendline_series(self, subset, y, color, label, idx, anchor):
        """Render scatter points, fitted trendline, optional 95% CI, and record equation."""
        x_data, y_data = self._extract_xy_numeric(subset, y)
        x_fit, y_fit, coeffs = self._fit_trendline(subset, y, _xy=(x_data, y_data))

        style = self._series_style(idx)
        series_s = self._resolve_marker_size(style, self.vg.scatter_size)
        series_edge = self._resolve_edge_color(style, self.vg.scatter_edgecolor)
        marker = style.get('marker') or getattr(self.vg, 'scatter_marker', 'o') or 'o'
        global_lw = getattr(self.vg, 'line_width', None) or 2
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)
        lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
        ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
        alpha = style.get('alpha') if style.get('alpha') is not None else (
            float(global_alpha) if global_alpha is not None else 1.0
        )
        self.vg.ax.scatter(
            subset[self.vg.x], subset[y],
            color=color, s=series_s, marker=marker,
            edgecolors=series_edge, linewidths=0.5,
            alpha=alpha, label=label, zorder=3
        )
        self.vg.ax.plot(x_fit, y_fit, color=color, linewidth=lw, linestyle=ls, alpha=alpha)

        if getattr(self.vg, 'trendline_show_ci', True) and not anchor and len(x_data) > 2:
            p = np.poly1d(coeffs)
            y_model = p(x_data)
            t_targ = 1.96
            se = np.sqrt(np.sum((y_data - y_model)**2) / (len(y_data) - 2))
            denom = np.sum((x_data - x_data.mean())**2)
            if denom > 0:
                ci = t_targ * se * np.sqrt(1 / len(x_data) + (x_fit - x_data.mean())**2 / denom)
                self.vg.ax.fill_between(x_fit, y_fit - ci, y_fit + ci, color=color, alpha=0.2)

        eq_str, r2 = self._build_equation_str(coeffs, subset, y, _xy=(x_data, y_data))
        self.vg.trendline_equations.append({
            'label': label, 'equation': eq_str, 'r2': f"{r2:.4f}"
        })

    def _plot_trendline(self, df, y, colors, c, *, reset_equations=True, series_idx=0, series_label=None):
        if reset_equations:
            self.vg.trendline_equations = []
        anchor = getattr(self.vg, 'trendline_anchor_enabled', False)

        if self.vg.z and self.vg.z in df.columns:
            categories = self._get_sorted_categories(df[self.vg.z], df=df)
            for idx, cat in enumerate(categories):
                subset = df[df[self.vg.z] == cat]
                try:
                    self._draw_trendline_series(
                        subset, y, colors[idx % len(colors)], str(cat), idx, anchor
                    )
                except Exception:
                    continue
        else:
            label = str(series_label) if series_label else tr('All data')
            self._draw_trendline_series(df, y, c, label, series_idx, anchor)

    def _draw_kde_overlay(self, stats_mod, data, x_grid, x_min, x_max, bins, color):
        """Plot a scaled Gaussian KDE curve over histogram bars when data has positive variance."""
        if len(data) <= 1:
            return
        try:
            num_data = pd.to_numeric(data, errors='coerce')
            num_data = num_data[~np.isnan(num_data)]
            if len(num_data) > 1 and np.var(num_data) > 0:
                density = stats_mod.gaussian_kde(num_data)
                bin_width = (x_max - x_min) / bins
                y_grid = density(x_grid) * len(num_data) * bin_width
                self.vg.ax.plot(x_grid, y_grid, color=color, linewidth=2)
        except Exception:
            pass

    def _plot_histogram(self, df, colors):
        from scipy import stats
        plot_df = df.dropna(subset=[self.vg.x])
        bins = self.vg.hist_bins
        hist_step = getattr(self.vg, 'hist_step', False)
        hist_density = bool(getattr(self.vg, 'hist_density', False))
        hist_stacked = bool(getattr(self.vg, 'hist_stacked', False))
        hist_cumulative = bool(getattr(self.vg, 'hist_cumulative', False))
        histtype = 'step' if hist_step else 'bar'
        global_alpha = getattr(self.vg, 'series_alpha', None)
        alpha = float(global_alpha) if global_alpha is not None else (1.0 if hist_step else 0.7)
        kde = getattr(self.vg, 'hist_kde', False)

        hist_kwargs = {
            'bins': bins,
            'histtype': histtype,
            'alpha': alpha,
            'density': hist_density,
            'cumulative': hist_cumulative,
        }
        if histtype == 'bar':
            hist_kwargs['edgecolor'] = 'black'
            hist_kwargs['linewidth'] = 0.8

        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            data_list = []
            labels = []
            c_list = []

            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat][self.vg.x]
                if not subset.empty:
                    data_list.append(subset.values)
                    labels.append(str(cat))
                    c_list.append(colors[idx % len(colors)])

            if data_list:
                self.vg.ax.hist(data_list, color=c_list, label=labels, stacked=hist_stacked, **hist_kwargs)

                if kde and not hist_cumulative:
                    x_min, x_max = self.vg.ax.get_xlim()
                    x_grid = np.linspace(x_min, x_max, 200)
                    for i, data in enumerate(data_list):
                        self._draw_kde_overlay(stats, data, x_grid, x_min, x_max, bins, c_list[i])
        else:
            data = plot_df[self.vg.x].values
            if len(data) > 0:
                color = colors[0] if colors else 'steelblue'
                self.vg.ax.hist(data, color=color, label=tr('All data'), **hist_kwargs)

                if kde and not hist_cumulative and len(data) > 1:
                    x_min, x_max = self.vg.ax.get_xlim()
                    x_grid = np.linspace(x_min, x_max, 200)
                    self._draw_kde_overlay(stats, data, x_grid, x_min, x_max, bins, color)

    def _extract_xy_numeric(self, df, y=None):
        """Extract paired finite float arrays ``(x_data, y_data)`` from ``df``."""
        y_col = y if y is not None else self.vg.y[0]
        try:
            x_raw = df[self.vg.x].to_numpy(dtype=float)
        except (ValueError, TypeError) as e:
            raise ValueError(
                tr(
                    "Could not convert values in X column '{col}' to numeric values. "
                    "Trendline fitting requires numeric columns.",
                    col=self.vg.x,
                )
            ) from e

        try:
            y_raw = df[y_col].to_numpy(dtype=float)
        except (ValueError, TypeError) as e:
            raise ValueError(
                tr(
                    "Could not convert values in Y column '{col}' to numeric values. "
                    "Trendline fitting requires numeric columns.",
                    col=y_col,
                )
            ) from e

        mask = ~(np.isnan(x_raw) | np.isnan(y_raw))
        return x_raw[mask], y_raw[mask]

    def _fit_trendline(self, df, y=None, *, _xy=None):
        """Fit polynomial trendline with optional anchor constraint.

        Returns (x_fit, y_fit, coefficients).
        """
        x_data, y_data = _xy if _xy is not None else self._extract_xy_numeric(df, y)
        
        if self.vg.trendline_anchor_enabled:
            # Determine anchor coordinates
            if self.vg.trendline_anchor_origin:
                ax_val, ay_val = 0.0, 0.0
            else:
                ax_val = float(self.vg.trendline_anchor_x)
                ay_val = float(self.vg.trendline_anchor_y)
            
            # Shift data so anchor becomes origin, then fit without intercept
            x_shifted = x_data - ax_val
            y_shifted = y_data - ay_val
            
            if self.vg.trendline_order == 1:
                # Force through shifted origin: y = m*x
                m = np.dot(x_shifted, y_shifted) / np.dot(x_shifted, x_shifted)
                coeffs = np.array([m, 0.0])  # slope, zero intercept (shifted)
                # Build coefficients back in original space: y = m*(x-ax)+ay
                # Represent as standard polyfit form shifted back:
                x_fit = np.linspace(x_data.min(), x_data.max(), 200)
                y_fit = m * (x_fit - ax_val) + ay_val
            else:
                # Higher order: fit shifted data with zero constant term (no intercept)
                # Use least squares with Vandermonde matrix excluding constant column
                A = np.column_stack([x_shifted**i for i in range(self.vg.trendline_order, 0, -1)])
                result = np.linalg.lstsq(A, y_shifted, rcond=None)
                poly_coeffs = result[0]
                x_fit = np.linspace(x_data.min(), x_data.max(), 200)
                x_fit_shifted = x_fit - ax_val
                y_fit = sum(poly_coeffs[i] * x_fit_shifted**(self.vg.trendline_order - i)
                            for i in range(self.vg.trendline_order)) + ay_val
                coeffs = np.append(poly_coeffs, 0.0)  # zero constant (shifted origin)
        else:
            # Standard unconstrained polynomial fit
            coeffs = np.polyfit(x_data, y_data, self.vg.trendline_order)
            x_fit = np.linspace(x_data.min(), x_data.max(), 200)
            y_fit = np.polyval(coeffs, x_fit)
        
        return x_fit, y_fit, coeffs

    def _build_equation_str(self, coeffs, df, y=None, *, _xy=None):
        """Build human-readable equation string and compute R²."""
        x_data, y_data = _xy if _xy is not None else self._extract_xy_numeric(df, y)
        
        order = self.vg.trendline_order
        
        # Build equation string from coefficients (highest power first)
        _sup = {2: '\u00b2', 3: '\u00b3', 4: '\u2074', 5: '\u2075', 6: '\u2076', 7: '\u2077', 8: '\u2078', 9: '\u2079'}
        terms = []
        for i, c in enumerate(coeffs):
            power = order - i
            if power == 0:
                terms.append(f"{c:+.4f}")
            elif power == 1:
                terms.append(f"{c:+.4f}x")
            else:
                sup = _sup.get(power, f"^{power}")
                terms.append(f"{c:+.4f}x{sup}")
        eq_str = "y = " + " ".join(terms).lstrip("+")
        
        # Compute R²
        y_pred = np.polyval(coeffs, x_data)
        ss_res = np.sum((y_data - y_pred) ** 2)
        ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
        
        return eq_str, r2
