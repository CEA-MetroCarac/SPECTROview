"""Statistical and distribution plot rendering mixin for PlotRenderer.

Implements ``violin``, ``kde``, ``ecdf``, ``strip``, and ``hist2d``.
All ``scipy`` imports are kept strictly inside function bodies to preserve
fast startup and satisfy ``test_view_package_organization.py``.
"""
from __future__ import annotations

import matplotlib.patches as patches
import numpy as np
import pandas as pd

from spectroview.i18n import tr
from spectroview.model.graphs.style_presets import resolve_colormap_name
from spectroview.view.components.graphs.v_plot_spatial import (
    _build_color_norm,
    _clear_degenerate_zlim,
)


class StatisticalPlotMixin:
    """Mixin providing violin, KDE, ECDF, strip, and 2D histogram renderers."""

    def _plot_violin(self, df, y, colors, c):
        """Render grouped or ungrouped violin plots over X categories."""
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        show_box = bool(getattr(self.vg, 'violin_show_box', True))
        alpha = getattr(self.vg, 'series_alpha', None)
        body_alpha = float(alpha) if alpha is not None else 0.7

        if len(x_unique) < 2:
            total_width = 0.6
        elif is_numeric:
            min_gap = min(
                x_positions[x_unique[i + 1]] - x_positions[x_unique[i]]
                for i in range(len(x_unique) - 1)
            )
            total_width = min_gap * 0.7
        else:
            total_width = 0.7

        def _draw_violins(data_groups, positions, width, color):
            valid_groups = []
            valid_pos = []
            for grp, pos in zip(data_groups, positions):
                arr = pd.to_numeric(pd.Series(grp), errors='coerce').dropna().to_numpy(dtype=float)
                if arr.size >= 2 and np.nanvar(arr) > 0:
                    valid_groups.append(arr)
                    valid_pos.append(pos)
            if not valid_groups:
                return
            vp = self.vg.ax.violinplot(
                valid_groups,
                positions=valid_pos,
                widths=width,
                showmeans=False,
                showmedians=show_box,
                showextrema=show_box,
            )
            for body in vp['bodies']:
                body.set_facecolor(color)
                body.set_edgecolor('black')
                body.set_linewidth(0.8)
                body.set_alpha(body_alpha)
            for key in ('cmedians', 'cbars', 'cmins', 'cmaxes'):
                if key in vp and vp[key] is not None:
                    vp[key].set_color('black')
                    vp[key].set_linewidth(1.0)
            if show_box:
                for arr, pos in zip(valid_groups, valid_pos):
                    q1, q3 = np.percentile(arr, [25, 75])
                    self.vg.ax.plot([pos, pos], [q1, q3], color='black', linewidth=3.0, zorder=4)

        if self.vg.z and self.vg.z in plot_df.columns:
            hue_cats = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            n_hue = len(hue_cats)
            if n_hue == 0:
                return
            sub_width = total_width / n_hue
            offsets = np.linspace(
                -(total_width - sub_width) / 2,
                (total_width - sub_width) / 2,
                n_hue,
            )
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
                _draw_violins(data_groups, positions, sub_width * 0.9, color)
                patch = patches.Rectangle(
                    (0, 0), 0, 0, facecolor=color, edgecolor='black', alpha=body_alpha, label=str(cat)
                )
                self.vg.ax.add_patch(patch)
        else:
            data_groups = []
            positions = []
            for xv in x_unique:
                vals = plot_df[plot_df[self.vg.x] == xv][y].values
                if len(vals) > 0:
                    data_groups.append(vals)
                    positions.append(x_positions[xv])
            _draw_violins(data_groups, positions, total_width, c)

        self.vg.ax.set_xticks([x_positions[xv] for xv in x_unique])
        self.vg.ax.set_xticklabels([str(xv) for xv in x_unique])

    def _plot_kde(self, df, colors):
        """Render smooth univariate kernel density estimate(s) for X."""
        from scipy import stats

        if self.vg.x not in df.columns:
            return
        kde_fill = bool(getattr(self.vg, 'kde_fill', True))
        bw_adjust = float(getattr(self.vg, 'kde_bw_adjust', 1.0) or 1.0)
        global_lw = getattr(self.vg, 'line_width', None) or 2.0
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        def _draw_one_kde(raw_vals, color, label, idx):
            vals = pd.to_numeric(raw_vals, errors='coerce').dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return
            style = self._series_style(idx)
            lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            line_alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 1.0
            )
            fill_alpha = min(0.3, line_alpha * 0.35)

            if vals.size < 2 or np.var(vals) == 0:
                # Constant or single-point data: render a clean vertical marker line
                self.vg.ax.axvline(
                    float(vals[0]), color=color, linewidth=lw, linestyle=ls,
                    alpha=line_alpha, label=label,
                )
                return

            n = vals.size
            scott = float(n ** (-1.0 / 5.0)) * bw_adjust
            bw_method = max(scott, 1e-3)
            kde = stats.gaussian_kde(vals, bw_method=bw_method)
            lo, hi = float(vals.min()), float(vals.max())
            pad = 0.1 * (hi - lo) if hi > lo else 1.0
            x_grid = np.linspace(lo - pad, hi + pad, 256)
            y_grid = kde(x_grid)
            self.vg.ax.plot(
                x_grid, y_grid, color=color, linewidth=lw, linestyle=ls,
                alpha=line_alpha, label=label,
            )
            if kde_fill:
                self.vg.ax.fill_between(x_grid, 0, y_grid, color=color, alpha=fill_alpha)

        if self.vg.z and self.vg.z in df.columns:
            plot_df = df.dropna(subset=[self.vg.x, self.vg.z])
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat][self.vg.x]
                if not subset.empty:
                    _draw_one_kde(subset, colors[idx % len(colors)], str(cat), idx)
        else:
            _draw_one_kde(df[self.vg.x], colors[0] if colors else 'steelblue', tr('All data'), 0)

    def _plot_ecdf(self, df, colors):
        """Render exact empirical cumulative distribution function(s) for X."""
        if self.vg.x not in df.columns:
            return
        complementary = bool(getattr(self.vg, 'ecdf_complementary', False))
        global_lw = getattr(self.vg, 'line_width', None) or 1.8
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        def _draw_one_ecdf(raw_vals, color, label, idx):
            vals = pd.to_numeric(raw_vals, errors='coerce').dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return
            x_sorted = np.sort(vals)
            y_cdf = np.arange(1, x_sorted.size + 1, dtype=float) / float(x_sorted.size)
            if complementary:
                y_cdf = 1.0 - y_cdf

            style = self._series_style(idx)
            lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 1.0
            )
            self.vg.ax.step(
                x_sorted, y_cdf, where='post', color=color,
                linewidth=lw, linestyle=ls, alpha=alpha, label=label,
            )

        if self.vg.z and self.vg.z in df.columns:
            plot_df = df.dropna(subset=[self.vg.x, self.vg.z])
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat][self.vg.x]
                if not subset.empty:
                    _draw_one_ecdf(subset, colors[idx % len(colors)], str(cat), idx)
        else:
            _draw_one_ecdf(df[self.vg.x], colors[0] if colors else 'steelblue', tr('All data'), 0)

        self.vg.ax.set_ylim(-0.02, 1.05)

    def _plot_strip(self, df, y, colors, c):
        """Render categorical strip plot with deterministic horizontal jitter."""
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        jitter = float(getattr(self.vg, 'strip_jitter', 0.2))
        edge_c = getattr(self.vg, 'scatter_edgecolor', 'black')
        marker = getattr(self.vg, 'scatter_marker', 'o') or 'o'
        base_s = getattr(self.vg, 'scatter_size', 70)
        global_alpha = getattr(self.vg, 'series_alpha', None)
        rng = np.random.default_rng(42)

        if self.vg.z and self.vg.z in plot_df.columns:
            hue_cats = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            n_hue = len(hue_cats)
            if n_hue == 0:
                return
            span = 0.6
            offsets = np.linspace(-span / 2, span / 2, n_hue) if (n_hue > 1 and not is_numeric) else np.zeros(n_hue)
            local_jitter = jitter * (0.6 / max(n_hue, 1)) if n_hue > 1 else jitter

            for idx, cat in enumerate(hue_cats):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty:
                    continue
                x_base = np.array([x_positions[v] + offsets[idx] for v in subset[self.vg.x]], dtype=float)
                x_vals = x_base + rng.uniform(-local_jitter, local_jitter, size=x_base.size) if local_jitter > 0 else x_base
                y_vals = subset[y].to_numpy(dtype=float)

                style = self._series_style(idx)
                s = self._resolve_marker_size(style, base_s)
                ec = self._resolve_edge_color(style, edge_c)
                m = style.get('marker', marker) or marker
                alpha = style.get('alpha') if style.get('alpha') is not None else (
                    float(global_alpha) if global_alpha is not None else 0.75
                )
                self.vg.ax.scatter(
                    x_vals, y_vals, color=colors[idx % len(colors)],
                    s=s, marker=m, edgecolors=ec, linewidths=0.5,
                    alpha=alpha, label=str(cat),
                )
        else:
            x_base = np.array([x_positions[v] for v in plot_df[self.vg.x]], dtype=float)
            x_vals = x_base + rng.uniform(-jitter, jitter, size=x_base.size) if jitter > 0 else x_base
            y_vals = plot_df[y].to_numpy(dtype=float)

            style = self._series_style(0)
            s = self._resolve_marker_size(style, base_s)
            ec = self._resolve_edge_color(style, edge_c)
            m = style.get('marker', marker) or marker
            alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 0.75
            )
            self.vg.ax.scatter(
                x_vals, y_vals, color=c,
                s=s, marker=m, edgecolors=ec, linewidths=0.5, alpha=alpha,
            )

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _plot_hist2d(self, df, y):
        """Render 2D rectangular histogram or hexbin density plot for numeric (X, Y)."""
        x_col = self.vg.x
        y_col = y
        x_vals = pd.to_numeric(df[x_col], errors='coerce').to_numpy(dtype=float)
        y_vals = pd.to_numeric(df[y_col], errors='coerce').to_numpy(dtype=float)
        mask = np.isfinite(x_vals) & np.isfinite(y_vals)
        x_vals, y_vals = x_vals[mask], y_vals[mask]
        if x_vals.size == 0:
            self.vg.ax.plot([], [])
            return

        bins = max(2, int(getattr(self.vg, 'hist2d_bins', 30) or 30))
        mode = getattr(self.vg, 'hist2d_mode', 'rect') or 'rect'
        cmap = resolve_colormap_name(getattr(self.vg, 'color_palette', 'viridis'), default='viridis')
        norm_kind = getattr(self.vg, 'colormap_norm', 'linear')
        norm_center = getattr(self.vg, 'colormap_center', 0.0)
        zmin, zmax = _clear_degenerate_zlim(getattr(self.vg, 'zmin', None), getattr(self.vg, 'zmax', None))

        if mode == 'hexbin':
            norm = _build_color_norm(zmin, zmax, norm_kind, norm_center) if (zmin is not None and zmax is not None) else None
            if norm is None and norm_kind == 'log':
                from matplotlib.colors import LogNorm
                norm = LogNorm()
            hb_kwargs = {'gridsize': bins, 'cmap': cmap, 'mincnt': 1}
            if norm is not None:
                hb_kwargs['norm'] = norm
            elif zmin is not None or zmax is not None:
                hb_kwargs['vmin'] = zmin
                hb_kwargs['vmax'] = zmax
            mappable = self.vg.ax.hexbin(x_vals, y_vals, **hb_kwargs)
        else:
            norm = _build_color_norm(zmin, zmax, norm_kind, norm_center) if (zmin is not None and zmax is not None) else None
            if norm is None and norm_kind == 'log':
                from matplotlib.colors import LogNorm
                norm = LogNorm()
            h_kwargs = {'bins': bins, 'cmap': cmap, 'cmin': 1}
            if norm is not None:
                h_kwargs['norm'] = norm
            elif zmin is not None or zmax is not None:
                h_kwargs['vmin'] = zmin
                h_kwargs['vmax'] = zmax
            _, _, _, mappable = self.vg.ax.hist2d(x_vals, y_vals, **h_kwargs)

        label = getattr(self.vg, 'zlabel', None) or tr("Count")
        self._attach_colorbar(mappable, attr_name='_hist2d_colorbar', label=label)
