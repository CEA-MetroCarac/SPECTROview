"""Scientific, spectroscopy, contour, and correlation-matrix plot rendering mixin."""
from __future__ import annotations

import numpy as np
import pandas as pd

from spectroview.i18n import tr
from spectroview.model.graphs.style_presets import resolve_colormap_name
from spectroview.view.components.graphs.v_plot_spatial import (
    _build_color_norm,
    _clear_degenerate_zlim,
)


class ScientificPlotMixin:
    """Mixin providing line_scatter, step, errorbar, waterfall, contour, and corr_matrix."""

    def _plot_line_scatter(self, df, y, colors, markers, c, *, series_idx=0, series_label=None):
        """Render connected line overlaid with markers for each series."""
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        edge_c = getattr(self.vg, 'scatter_edgecolor', 'black')
        base_area = getattr(self.vg, 'scatter_size', 70)
        global_lw = getattr(self.vg, 'line_width', None) or 1.5
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)
        global_marker = getattr(self.vg, 'scatter_marker', 'o') or 'o'

        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty:
                    continue
                x_vals = np.array([x_positions[v] for v in subset[self.vg.x]], dtype=float)
                y_vals = subset[y].to_numpy(dtype=float)
                color = colors[idx % len(colors)]
                style = self._series_style(idx)
                marker = style.get('marker') or (
                    markers[idx % len(markers)] if markers and markers[idx % len(markers)] != 'o' else global_marker
                )
                ms = np.sqrt(self._resolve_marker_size(style, base_area))
                ec = self._resolve_edge_color(style, edge_c)
                lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
                ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
                alpha = style.get('alpha') if style.get('alpha') is not None else (
                    float(global_alpha) if global_alpha is not None else 1.0
                )
                extra = {'zorder': style['zorder']} if style.get('zorder') is not None else {}
                self.vg.ax.plot(
                    x_vals, y_vals, color=color, marker=marker, markersize=ms,
                    markeredgecolor=ec, markeredgewidth=0.5, linewidth=lw,
                    linestyle=ls, alpha=alpha, label=str(cat), **extra,
                )
        else:
            x_vals = np.array([x_positions[v] for v in plot_df[self.vg.x]], dtype=float)
            y_vals = plot_df[y].to_numpy(dtype=float)
            style = self._series_style(series_idx)
            marker = style.get('marker') or global_marker
            ms = np.sqrt(self._resolve_marker_size(style, base_area))
            ec = self._resolve_edge_color(style, edge_c)
            lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 1.0
            )
            extra = {'zorder': style['zorder']} if style.get('zorder') is not None else {}
            plot_kwargs = dict(
                color=c, marker=marker, markersize=ms,
                markeredgecolor=ec, markeredgewidth=0.5, linewidth=lw,
                linestyle=ls, alpha=alpha, **extra,
            )
            if series_label:
                plot_kwargs['label'] = str(series_label)
            self.vg.ax.plot(x_vals, y_vals, **plot_kwargs)

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _plot_step(self, df, y, colors, c, *, series_idx=0, series_label=None):
        """Render piecewise-constant step plot with optional fill."""
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        where = getattr(self.vg, 'step_where', 'mid') or 'mid'
        step_fill = bool(getattr(self.vg, 'step_fill', False))
        global_lw = getattr(self.vg, 'line_width', None) or 1.6
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty:
                    continue
                x_vals = np.array([x_positions[v] for v in subset[self.vg.x]], dtype=float)
                y_vals = subset[y].to_numpy(dtype=float)
                color = colors[idx % len(colors)]
                style = self._series_style(idx)
                lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
                ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
                alpha = style.get('alpha') if style.get('alpha') is not None else (
                    float(global_alpha) if global_alpha is not None else 1.0
                )
                self.vg.ax.step(
                    x_vals, y_vals, where=where, color=color,
                    linewidth=lw, linestyle=ls, alpha=alpha, label=str(cat),
                )
                if step_fill:
                    self.vg.ax.fill_between(
                        x_vals, 0, y_vals, step=where, color=color, alpha=min(0.25, alpha * 0.3)
                    )
        else:
            x_vals = np.array([x_positions[v] for v in plot_df[self.vg.x]], dtype=float)
            y_vals = plot_df[y].to_numpy(dtype=float)
            style = self._series_style(series_idx)
            lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 1.0
            )
            kwargs = dict(where=where, color=c, linewidth=lw, linestyle=ls, alpha=alpha)
            if series_label:
                kwargs['label'] = str(series_label)
            self.vg.ax.step(x_vals, y_vals, **kwargs)
            if step_fill:
                self.vg.ax.fill_between(
                    x_vals, 0, y_vals, step=where, color=c, alpha=min(0.25, alpha * 0.3)
                )

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _plot_errorbar(self, df, y, colors, markers, c, *, series_idx=0, series_label=None):
        """Render explicit yerr/xerr error bar plot or aggregated SD/SEM/CI95 fallback."""
        yerr_col = getattr(self.vg, 'yerr_col', None)
        xerr_col = getattr(self.vg, 'xerr_col', None)
        has_yerr = bool(yerr_col and yerr_col in df.columns)
        has_xerr = bool(xerr_col and xerr_col in df.columns)
        connect = bool(getattr(self.vg, 'errorbar_connect', True))
        capsize = float(getattr(self.vg, 'error_bar_capsize', 3.0))
        error_type = getattr(self.vg, 'error_bar_type', 'ci95')
        edge_c = getattr(self.vg, 'scatter_edgecolor', 'black')
        base_area = getattr(self.vg, 'scatter_size', 70)
        global_lw = getattr(self.vg, 'line_width', None) or 1.5
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)
        global_marker = getattr(self.vg, 'scatter_marker', 'o') or 'o'

        if has_yerr or has_xerr:
            cols = [self.vg.x, y]
            if self.vg.z and self.vg.z in df.columns and self.vg.z not in cols:
                cols.append(self.vg.z)
            if has_yerr and yerr_col not in cols:
                cols.append(yerr_col)
            if has_xerr and xerr_col not in cols:
                cols.append(xerr_col)
            sub_df = df[cols].copy()
            x_num = pd.to_numeric(sub_df[self.vg.x], errors='coerce')
            is_numeric = bool(len(x_num) > 0 and x_num.notna().sum() == len(x_num))
            if is_numeric:
                sub_df[self.vg.x] = x_num
            sub_df[y] = pd.to_numeric(sub_df[y], errors='coerce')
            if has_yerr:
                sub_df[yerr_col] = pd.to_numeric(sub_df[yerr_col], errors='coerce')
            if has_xerr:
                sub_df[xerr_col] = pd.to_numeric(sub_df[xerr_col], errors='coerce')
            sub_df = sub_df.dropna(subset=[self.vg.x, y])
            if is_numeric and getattr(self.vg, 'sort_data_enabled', True):
                sub_df = sub_df.sort_values(by=self.vg.x)

            x_unique = list(dict.fromkeys(sub_df[self.vg.x]))
            x_positions = {v: (float(v) if is_numeric else float(i)) for i, v in enumerate(x_unique)}

            def _draw_explicit(frame, color, label, idx):
                if frame.empty:
                    return
                x_vals = np.array([x_positions[v] for v in frame[self.vg.x]], dtype=float)
                y_vals = frame[y].to_numpy(dtype=float)
                ye = np.nan_to_num(frame[yerr_col].to_numpy(dtype=float)) if has_yerr else None
                xe = np.nan_to_num(frame[xerr_col].to_numpy(dtype=float)) if has_xerr else None
                style = self._series_style(idx)
                marker = style.get('marker') or global_marker
                ms = np.sqrt(self._resolve_marker_size(style, base_area))
                ec = self._resolve_edge_color(style, edge_c)
                lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
                ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
                alpha = style.get('alpha') if style.get('alpha') is not None else (
                    float(global_alpha) if global_alpha is not None else 1.0
                )
                self.vg.ax.errorbar(
                    x_vals, y_vals, yerr=ye, xerr=xe,
                    fmt=marker, color=color, markersize=ms,
                    markeredgecolor=ec, markeredgewidth=0.5,
                    capsize=capsize, elinewidth=max(0.8, lw * 0.7),
                    linewidth=lw, linestyle=ls if connect else 'none',
                    alpha=alpha, label=label,
                )

            if self.vg.z and self.vg.z in sub_df.columns:
                categories = self._get_sorted_categories(sub_df[self.vg.z], df=sub_df)
                for idx, cat in enumerate(categories):
                    _draw_explicit(
                        sub_df[sub_df[self.vg.z] == cat],
                        colors[idx % len(colors)],
                        str(cat),
                        idx,
                    )
            else:
                _draw_explicit(sub_df, c, str(series_label) if series_label else None, series_idx)

            if not is_numeric:
                self.vg.ax.set_xticks(list(x_positions.values()))
                self.vg.ax.set_xticklabels([str(v) for v in x_unique])
            return

        # Fallback: aggregate by X with configured statistical error bar type
        plot_df, x_unique, x_positions, is_numeric = self._prepare_plot_data(df, y)
        if self.vg.z and self.vg.z in plot_df.columns:
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for idx, cat in enumerate(categories):
                subset = plot_df[plot_df[self.vg.z] == cat]
                if subset.empty:
                    continue
                grouped = subset.groupby(self.vg.x)[y]
                x_vals = np.array([x_positions[v] for v in grouped.groups.keys()], dtype=float)
                means = grouped.mean().values
                err = self._compute_error_stat(grouped, error_type)
                yerr = np.nan_to_num(err.values) if err is not None else None
                style = self._series_style(idx)
                marker = style.get('marker') or global_marker
                ms = np.sqrt(self._resolve_marker_size(style, base_area))
                ec = self._resolve_edge_color(style, edge_c)
                lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
                ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
                alpha = style.get('alpha') if style.get('alpha') is not None else (
                    float(global_alpha) if global_alpha is not None else 1.0
                )
                self.vg.ax.errorbar(
                    x_vals, means, yerr=yerr,
                    fmt=marker, color=colors[idx % len(colors)], markersize=ms,
                    markeredgecolor=ec, markeredgewidth=0.5,
                    capsize=capsize, elinewidth=max(0.8, lw * 0.7),
                    linewidth=lw, linestyle=ls if connect else 'none',
                    alpha=alpha, label=str(cat),
                )
        else:
            grouped = plot_df.groupby(self.vg.x)[y]
            x_vals = np.array([x_positions[v] for v in grouped.groups.keys()], dtype=float)
            means = grouped.mean().values
            err = self._compute_error_stat(grouped, error_type)
            yerr = np.nan_to_num(err.values) if err is not None else None
            style = self._series_style(series_idx)
            marker = style.get('marker') or global_marker
            ms = np.sqrt(self._resolve_marker_size(style, base_area))
            ec = self._resolve_edge_color(style, edge_c)
            lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 1.0
            )
            kwargs = dict(
                fmt=marker, color=c, markersize=ms,
                markeredgecolor=ec, markeredgewidth=0.5,
                capsize=capsize, elinewidth=max(0.8, lw * 0.7),
                linewidth=lw, linestyle=ls if connect else 'none',
                alpha=alpha,
            )
            if series_label:
                kwargs['label'] = str(series_label)
            self.vg.ax.errorbar(x_vals, means, yerr=yerr, **kwargs)

        if not is_numeric:
            self.vg.ax.set_xticks(list(x_positions.values()))
            self.vg.ax.set_xticklabels([str(v) for v in x_unique])

    def _plot_waterfall(self, df, y_cols, colors):
        """Render vertically stacked/offset spectral curves (wide multi-Y or long Z-hue)."""
        x_col = self.vg.x
        offset_cfg = float(getattr(self.vg, 'waterfall_offset', 0.0) or 0.0)
        fill = bool(getattr(self.vg, 'waterfall_fill', False))
        global_lw = getattr(self.vg, 'line_width', None) or 1.5
        global_ls = getattr(self.vg, 'line_style', '-') or '-'
        global_alpha = getattr(self.vg, 'series_alpha', None)

        series_items = []
        if self.vg.z and self.vg.z in df.columns and y_cols:
            y_col = y_cols[0]
            plot_df = df[[x_col, y_col, self.vg.z]].dropna()
            x_num = pd.to_numeric(plot_df[x_col], errors='coerce')
            is_num = bool(len(x_num) > 0 and x_num.notna().sum() == len(x_num))
            if is_num:
                plot_df = plot_df.assign(**{x_col: x_num}).sort_values(by=[self.vg.z, x_col])
            categories = self._get_sorted_categories(plot_df[self.vg.z], df=plot_df)
            for cat in categories:
                sub = plot_df[plot_df[self.vg.z] == cat]
                if not sub.empty:
                    xv = sub[x_col].to_numpy(dtype=float if is_num else object)
                    yv = pd.to_numeric(sub[y_col], errors='coerce').to_numpy(dtype=float)
                    series_items.append((str(cat), xv, yv))
        else:
            for y_col in y_cols:
                if y_col not in df.columns:
                    continue
                sub = df[[x_col, y_col]].dropna()
                x_num = pd.to_numeric(sub[x_col], errors='coerce')
                is_num = bool(len(x_num) > 0 and x_num.notna().sum() == len(x_num))
                if is_num:
                    sub = sub.assign(**{x_col: x_num}).sort_values(by=x_col)
                xv = sub[x_col].to_numpy(dtype=float if is_num else object)
                yv = pd.to_numeric(sub[y_col], errors='coerce').to_numpy(dtype=float)
                series_items.append((str(y_col), xv, yv))

        if not series_items:
            self.vg.ax.plot([], [])
            return

        if offset_cfg != 0.0:
            step_offset = offset_cfg
        else:
            spans = []
            for _, _, yv in series_items:
                finite = yv[np.isfinite(yv)]
                if finite.size > 0:
                    spans.append(float(finite.max() - finite.min()))
            max_span = max(spans) if spans else 1.0
            step_offset = 0.6 * max(max_span, 1e-9)

        for idx, (label, xv, yv) in enumerate(series_items):
            baseline = idx * step_offset
            y_shifted = yv + baseline
            color = colors[idx % len(colors)]
            style = self._series_style(idx)
            lw = style.get('linewidth') if style.get('linewidth') is not None else global_lw
            ls = style.get('linestyle') if style.get('linestyle') is not None else global_ls
            alpha = style.get('alpha') if style.get('alpha') is not None else (
                float(global_alpha) if global_alpha is not None else 1.0
            )
            self.vg.ax.plot(
                xv, y_shifted, color=color, linewidth=lw, linestyle=ls, alpha=alpha, label=label
            )
            if fill:
                self.vg.ax.fill_between(
                    xv, baseline, y_shifted, color=color, alpha=min(0.25, alpha * 0.3)
                )

    def _plot_contour(self, df, y):
        """Render filled or line contour plot for regular grids or scattered (X, Y, Z) points."""
        x_col = self.vg.x
        y_col = y
        z_col = self.vg.z
        if not z_col or z_col not in df.columns:
            raise KeyError(f"Contour plot requires a valid Z column; got {z_col!r}.")

        work = df[[x_col, y_col, z_col]].copy()
        work[x_col] = pd.to_numeric(work[x_col], errors='coerce')
        work[y_col] = pd.to_numeric(work[y_col], errors='coerce')
        work[z_col] = pd.to_numeric(work[z_col], errors='coerce')
        work = work.dropna()
        if work.empty:
            self.vg.ax.plot([], [])
            return

        # Aggregate duplicate (x, y) pairs so both pivot and triangulation are safe
        work = work.groupby([x_col, y_col], as_index=False)[z_col].mean()

        levels = max(2, int(getattr(self.vg, 'contour_levels', 12) or 12))
        filled = bool(getattr(self.vg, 'contour_filled', True))
        show_labels = bool(getattr(self.vg, 'contour_labels', False))
        cmap = resolve_colormap_name(getattr(self.vg, 'color_palette', 'viridis'), default='viridis')
        zmin, zmax = _clear_degenerate_zlim(getattr(self.vg, 'zmin', None), getattr(self.vg, 'zmax', None))
        vmin = zmin if zmin is not None else float(work[z_col].min())
        vmax = zmax if zmax is not None else float(work[z_col].max())
        vmin, vmax = _clear_degenerate_zlim(vmin, vmax)
        norm = _build_color_norm(
            vmin, vmax,
            getattr(self.vg, 'colormap_norm', 'linear'),
            getattr(self.vg, 'colormap_center', 0.0),
        )
        c_kwargs = dict(levels=levels, cmap=cmap)
        if norm is not None:
            c_kwargs['norm'] = norm
        elif vmin is not None and vmax is not None:
            c_kwargs['vmin'] = vmin
            c_kwargs['vmax'] = vmax

        # Use regular grid contour when complete, else scattered tricontour
        pivot = work.pivot(index=y_col, columns=x_col, values=z_col)
        use_regular = (
            pivot.shape[0] >= 2 and pivot.shape[1] >= 2 and not pivot.isna().any().any()
        )
        if use_regular:
            X, Y = np.meshgrid(pivot.columns.to_numpy(dtype=float), pivot.index.to_numpy(dtype=float))
            Z = pivot.to_numpy(dtype=float)
            if filled:
                cs = self.vg.ax.contourf(X, Y, Z, **c_kwargs)
                if show_labels:
                    lines = self.vg.ax.contour(X, Y, Z, levels=levels, colors='black', linewidths=0.5, alpha=0.6)
                    self.vg.ax.clabel(lines, inline=True, fontsize=8)
            else:
                cs = self.vg.ax.contour(X, Y, Z, **c_kwargs)
                if show_labels:
                    self.vg.ax.clabel(cs, inline=True, fontsize=8)
        else:
            if len(work) < 3:
                raise ValueError(tr("Contour plot requires at least 3 distinct (X, Y) points."))
            xv = work[x_col].to_numpy(dtype=float)
            yv = work[y_col].to_numpy(dtype=float)
            zv = work[z_col].to_numpy(dtype=float)
            if filled:
                cs = self.vg.ax.tricontourf(xv, yv, zv, **c_kwargs)
                if show_labels:
                    lines = self.vg.ax.tricontour(xv, yv, zv, levels=levels, colors='black', linewidths=0.5, alpha=0.6)
                    self.vg.ax.clabel(lines, inline=True, fontsize=8)
            else:
                cs = self.vg.ax.tricontour(xv, yv, zv, **c_kwargs)
                if show_labels:
                    self.vg.ax.clabel(cs, inline=True, fontsize=8)

        formatter = getattr(self.vg, '_format_axis_label', None)
        label = getattr(self.vg, 'zlabel', None) or (formatter(z_col) if callable(formatter) else z_col)
        self._attach_colorbar(cs, attr_name='_contour_colorbar', label=label)

    def _plot_corr_matrix(self, df, y_cols=None):
        """Render annotated correlation matrix heatmap across numeric columns."""
        if y_cols and len(y_cols) >= 2:
            cols = [c for c in y_cols if c in df.columns]
            num_df = df[cols].apply(pd.to_numeric, errors='coerce')
            num_df = num_df.loc[:, num_df.notna().any()]
        else:
            num_df = df.select_dtypes(include=[np.number])

        if num_df.shape[1] < 2:
            raise ValueError(tr("Correlation matrix requires at least 2 numeric columns."))

        method = getattr(self.vg, 'corr_method', 'pearson') or 'pearson'
        annotate = bool(getattr(self.vg, 'corr_annotate', True))
        corr = num_df.corr(method=method)

        palette = getattr(self.vg, 'color_palette', None)
        if not palette or palette in ('jet', 'default'):
            cmap = 'coolwarm'
        else:
            cmap = resolve_colormap_name(palette, default='coolwarm')

        zmin, zmax = _clear_degenerate_zlim(getattr(self.vg, 'zmin', None), getattr(self.vg, 'zmax', None))
        vmin = zmin if zmin is not None else -1.0
        vmax = zmax if zmax is not None else 1.0
        norm = _build_color_norm(
            vmin, vmax,
            getattr(self.vg, 'colormap_norm', 'linear'),
            getattr(self.vg, 'colormap_center', 0.0),
        )
        im_kwargs = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
        im = self.vg.ax.imshow(corr.to_numpy(dtype=float), cmap=cmap, aspect='equal', **im_kwargs)

        labels = list(corr.columns)
        n = len(labels)
        ticks = np.arange(n)
        self.vg.ax.set_xticks(ticks)
        self.vg.ax.set_yticks(ticks)
        self.vg.ax.set_xticklabels(labels)
        self.vg.ax.set_yticklabels(labels)

        if annotate and n <= 20:
            vals = corr.to_numpy(dtype=float)
            mid = (vmin + vmax) / 2.0
            half = max((vmax - vmin) / 2.0, 1e-9)
            fontsize = max(6, min(10, int(120 / max(n, 1))))
            for i in range(n):
                for j in range(n):
                    v = vals[i, j]
                    if np.isnan(v):
                        continue
                    rel = abs(v - mid) / half
                    txt_color = 'white' if rel > 0.55 else 'black'
                    self.vg.ax.text(
                        j, i, f"{v:.2f}",
                        ha='center', va='center', color=txt_color, fontsize=fontsize,
                    )

        cbar_label = getattr(self.vg, 'zlabel', None) or f"{method.title()} r"
        self._attach_colorbar(im, attr_name='_corr_colorbar', label=cbar_label)
