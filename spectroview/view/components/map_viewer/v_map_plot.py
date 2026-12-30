"""Heatmap, wafer map, stats box, selection overlay, and height-profile rendering."""

from __future__ import annotations

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
import numpy as np

from spectroview.i18n import combo_data_or_text, tr
from spectroview.model.spectra.heatmap import MAP_TYPE_LINE_PROFILE, is_wafer_map_type
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.spectra_viewer.common import (
    is_dark_plot_background,
    normalize_plot_background,
    resolve_plot_policy_path,
)
from spectroview.view.theme import current_tokens


class MapPlotMixin:
    """Matplotlib rendering, fast-path updates, stats overlay, and profile line drawing."""

    def apply_plot_style(self, style_name=None):
        """Update figure and axes colors using local style context."""
        if not hasattr(self, 'figure') or not hasattr(self, 'ax'):
            return

        if style_name is not None:
            self.current_style = normalize_plot_background(style_name)

        # Manually replot heatmap to update colorbars and contents with new style
        if self.map_df is None or self.map_df.empty:
            self._do_plot_heatmap()
        else:
            self.plot_heatmap()

    def _line_profile_style(self, n_points: int) -> tuple[str, float, float]:
        """Return (color, linewidth, markersize) adapted to theme and point count."""
        color = "#60A5FA" if is_dark_plot_background(self.current_style) else "#2563EB"
        if n_points <= 35:
            return color, 1.6, 4.5
        if n_points <= 120:
            return color, 1.4, 3.0
        return color, 1.2, 2.0

    def _line_profile_xlabel(self, axis_label: str) -> str:
        """Return localized axis label for Line Profile plots."""
        if axis_label == "Distance":
            return tr("Distance")
        if axis_label == "Spectrum #":
            return tr("Spectrum #")
        return axis_label

    def _apply_line_profile_xlim(self, x_plot: np.ndarray, axis_label: str) -> None:
        """Set X-axis limits and tick locator for a Line Profile plot."""
        n = len(x_plot)
        if n == 0:
            return
        if axis_label == "Spectrum #":
            if n == 1:
                self.ax.set_xlim(0.5, 1.5)
                self.ax.set_xticks([1])
            else:
                margin = max(0.25, 0.04 * (n - 1))
                self.ax.set_xlim(1.0 - margin, float(n) + margin)
                self.ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            return
        finite_x = x_plot[np.isfinite(x_plot)]
        if finite_x.size == 0:
            return
        x_lo = float(np.min(finite_x))
        x_hi = float(np.max(finite_x))
        span = x_hi - x_lo
        pad = span * 0.03 if span > 0 else 0.5
        self.ax.set_xlim(x_lo - pad, x_hi + pad)

    def _apply_line_profile_ylim(self, vmin_plot: float, vmax_plot: float) -> None:
        """Apply Y-axis scale (Linear/Log) and padded limits for Line Profile plots."""
        color_scale = combo_data_or_text(self.cbb_color_scale)
        s_min = float(self.z_range_slider.minimum())
        s_max = float(self.z_range_slider.maximum())
        at_full_range = (
            vmin_plot is not None
            and vmax_plot is not None
            and vmin_plot <= s_min + 1e-9
            and vmax_plot >= s_max - 1e-9
        )

        if (
            color_scale == "Log"
            and vmin_plot is not None
            and vmax_plot is not None
            and vmin_plot > 0
            and vmax_plot > vmin_plot
        ):
            if self.ax.get_yscale() != "log":
                self.ax.set_yscale("log")
            if at_full_range:
                self.ax.set_ylim(max(vmin_plot * 0.9, 1e-300), vmax_plot * 1.1)
            else:
                self.ax.set_ylim(vmin_plot, vmax_plot)
            return

        if self.ax.get_yscale() != "linear":
            self.ax.set_yscale("linear")
        if vmin_plot is None or vmax_plot is None:
            return
        if vmax_plot <= vmin_plot:
            pad = abs(vmin_plot) * 0.1 if abs(vmin_plot) > 1e-12 else 1.0
            self.ax.set_ylim(vmin_plot - pad, vmax_plot + pad)
        elif at_full_range:
            pad = (vmax_plot - vmin_plot) * 0.05
            self.ax.set_ylim(vmin_plot - pad, vmax_plot + pad)
        else:
            self.ax.set_ylim(vmin_plot, vmax_plot)

    def _update_selection_overlay(self):
        """Update selection overlay without full plot redraw (fast).

        Uses PatchCollection for O(1) rendering instead of individual add_patch() calls.
        """
        if self._selector is not None:
            self._selector.clear_overlay()

        # Remove old profile lines and selection guide
        for attr in ("_profile_line", "_profile_height_line", "_profile_selection_guide"):
            artist = getattr(self, attr, None)
            if artist is not None:
                try:
                    artist.remove()
                except Exception:
                    pass
                setattr(self, attr, None)

        # Add new selection overlay
        if self.selected_points:
            try:
                map_type = combo_data_or_text(self.cbb_map_type)
                if map_type == MAP_TYPE_LINE_PROFILE and self._selector is not None:
                    self._selector.ax = self.ax
                    line_geom = self._get_line_profile_geometry()
                    positions = line_geom["positions"]
                    all_x, all_y = self._get_measurement_sites()
                    z_vals = self._last_final_z_col
                    if (
                        len(positions) > 0
                        and len(all_x) == len(positions)
                        and z_vals is not None
                        and len(z_vals) == len(positions)
                    ):
                        coord_to_indices: dict[tuple[float, float], list[int]] = {}
                        for idx in range(len(all_x)):
                            key = (round(float(all_x[idx]), 4), round(float(all_y[idx]), 4))
                            coord_to_indices.setdefault(key, []).append(idx)
                        xs, ys = [], []
                        for px, py in self.selected_points:
                            key = (round(float(px), 4), round(float(py), 4))
                            for idx in coord_to_indices.get(key, []):
                                pos_v = float(positions[idx])
                                val_v = float(z_vals[idx])
                                if np.isfinite(pos_v) and np.isfinite(val_v):
                                    xs.append(pos_v)
                                    ys.append(val_v)
                        if xs:
                            self._selector.draw_1d_overlay(xs, ys, markersize=7.5, draw=False)
                            if len(xs) == 1:
                                self._profile_selection_guide = self.ax.axvline(
                                    xs[0],
                                    color="red",
                                    linestyle="--",
                                    linewidth=1.0,
                                    alpha=0.55,
                                    zorder=9,
                                )
                else:
                    dx = getattr(self, '_current_dx', None)
                    dy = getattr(self, '_current_dy', None)
                    if self._selector is not None:
                        self._selector.ax = self.ax
                        self._selector.draw_2d_overlay(self.selected_points, dx, dy, draw=False)

                    # Plot profile if exactly 2 points selected and in 2D map mode
                    if len(self.selected_points) == 2 and map_type == '2Dmap':
                        self._plot_height_profile_on_map()

            except Exception as e:
                print(f"Error drawing selection overlay: {e}")

        self.canvas.draw_idle()

    def plot_heatmap(self):
        """Schedule a debounced heatmap plot update."""
        self.plot_timer.start()

    def _do_plot_heatmap(self):
        """Wrapper to plot using local style context, isolating from global rcParams."""
        style_path = resolve_plot_policy_path(self.current_style)
        with plt.style.context(style_path):
            self._do_plot_heatmap_internal()

    def _do_plot_heatmap_internal(self):
        """Plot 2D heatmap, Line Profile, or wafer map based on current data and settings."""
        if hasattr(self, "_sync_map_type_controls"):
            self._sync_map_type_controls()

        if self.map_df is None or self.map_df.empty:
            self.figure.clf()
            fig_bg = plt.rcParams.get('figure.facecolor', 'white')
            self.figure.patch.set_facecolor(fig_bg)
            if hasattr(self, "canvas_card"):
                tok = current_tokens()
                fig_hex = fig_bg if str(fig_bg).startswith("#") or str(fig_bg).isalpha() else f"#{fig_bg}"
                self.canvas_card.setStyleSheet(
                    f"QFrame#canvasCard {{ background-color: {fig_hex}; border: 1px solid {tok.border}; border-radius: 8px; }}"
                )
            self.ax = self.figure.add_subplot(111)
            self.img = None
            self.cbar = None
            if self._selector is not None:
                self._selector.ax = self.ax
                self._selector.selection_collection = None
                self._selector.selection_markers = None
                self._selector.rect_patch = None
                self._selector.rect_start = None
            self._profile_line = None
            self._profile_height_line = None
            self._profile_curve = None
            self._profile_selection_guide = None
            self._hover_marker = None
            self._last_stats_text_artist = None
            self.canvas.draw_idle()
            return

        map_type = combo_data_or_text(self.cbb_map_type)
        is_line = map_type == MAP_TYPE_LINE_PROFILE
        is_wafer = is_wafer_map_type(map_type)
        show_stats = self.action_show_stats.isChecked() if map_type != '2Dmap' else False
        show_grid = self.action_grid.isChecked()

        if getattr(self, '_need_z_range_update', False):
            self._need_z_range_update = False
            self._update_z_range()

        cache_key = self._build_cache_key()
        last_rendered_key = getattr(self, '_last_rendered_cache_key', None)

        # Fast path: update existing Artists in-place without rebuilding Figure / tight_layout
        artists_ready = (
            getattr(self, '_profile_curve', None) is not None
            if is_line
            else (getattr(self, 'img', None) is not None and getattr(self, 'cbar', None) is not None)
        )
        can_fast_update = (
            getattr(self, 'ax', None) is not None
            and artists_ready
            and getattr(self, '_last_rendered_map_name', None) == self.map_df_name
            and getattr(self, '_last_map_type', None) == map_type
            and getattr(self, '_last_show_stats', None) == show_stats
            and getattr(self, '_last_grid', None) == show_grid
            and getattr(self, '_last_style', None) == self.current_style
            and not show_stats  # full redraw if stats box is enabled
        )

        if can_fast_update:
            try:
                vmin_plot, vmax_plot = self.z_range_slider.value()

                if is_line:
                    if last_rendered_key == cache_key:
                        line_geom = self._get_line_profile_geometry()
                        self.ax.set_xlabel(self._line_profile_xlabel(line_geom["axis_label"]))
                        self._apply_line_profile_ylim(vmin_plot, vmax_plot)
                        self.ax.set_title(self.cbb_zparameter.currentText(), fontsize=13)
                        self.canvas.draw_idle()
                        return

                    _, _, _, _, _, final_z_col = self._get_data_for_heatmap()
                    self._last_final_z_col = final_z_col
                    self._last_rendered_cache_key = cache_key
                    line_geom = self._get_line_profile_geometry()
                    order = line_geom["order"]
                    positions = line_geom["positions"]
                    x_plot = positions[order] if len(order) > 0 else np.array([], dtype=float)
                    y_plot = (
                        np.asarray(final_z_col, dtype=float)[order]
                        if (final_z_col is not None and len(final_z_col) == len(positions))
                        else np.array([], dtype=float)
                    )
                    color, lw, ms = self._line_profile_style(len(x_plot))
                    self._profile_curve.set_data(x_plot, y_plot)
                    self._profile_curve.set_color(color)
                    self._profile_curve.set_linewidth(lw)
                    self._profile_curve.set_markersize(ms)
                    self.ax.set_xlabel(self._line_profile_xlabel(line_geom["axis_label"]))
                    self._apply_line_profile_xlim(x_plot, line_geom["axis_label"])
                    self._apply_line_profile_ylim(vmin_plot, vmax_plot)
                    title = self.cbb_zparameter.currentText()
                    self.ax.set_title(title, fontsize=13)
                    self._update_selection_overlay()
                    self.canvas.draw_idle()
                    return

                # ULTRA-FAST PATH: if heatmap data parameters did not change,
                # update visual properties (cmap, interpolation, clim/norm, title)
                # and colorbar without touching any data or collections
                if last_rendered_key == cache_key:
                    cmap = plt.get_cmap(self.cbb_palette.currentText()).copy()
                    cmap.set_bad(color='none')
                    self.img.set_cmap(cmap)
                    if hasattr(self.img, 'set_interpolation'):
                        interpolation = 'bilinear' if self.action_smoothing.isChecked() else 'none'
                        self.img.set_interpolation(interpolation)
                    if combo_data_or_text(self.cbb_color_scale) == "Log" and vmin_plot is not None and vmin_plot > 0:
                        self.img.set_norm(LogNorm(vmin=vmin_plot, vmax=vmax_plot))
                    else:
                        self.img.set_norm(None)
                        self.img.set_clim(vmin_plot, vmax_plot)
                    self.cbar.update_normal(self.img)
                    self.ax.set_title(self.cbb_zparameter.currentText(), fontsize=13)
                    self.canvas.draw_idle()
                    return

                heatmap_pivot, extent, vmin, vmax, grid_z, final_z_col = self._get_data_for_heatmap()
                self._last_final_z_col = final_z_col
                self._last_rendered_cache_key = cache_key

                cmap = plt.get_cmap(self.cbb_palette.currentText()).copy()
                cmap.set_bad(color='none')
                interpolation = 'bilinear' if self.action_smoothing.isChecked() else 'none'

                if is_wafer and grid_z is not None:
                    img_data = grid_z
                    if hasattr(self, '_scatter_sites') and self._scatter_sites is not None:
                        all_x, all_y = self._get_measurement_sites()
                        if len(all_x) > 0:
                            self._scatter_sites.set_offsets(np.column_stack([all_x, all_y]))
                elif not heatmap_pivot.empty:
                    img_data = heatmap_pivot.values if hasattr(heatmap_pivot, 'values') else np.asarray(heatmap_pivot)
                elif isinstance(self.img, PatchCollection):
                    if len(self.img.get_paths()) != len(final_z_col):
                        raise ValueError("PatchCollection count mismatch")
                    img_data = None
                    self.img.set_cmap(cmap)
                    if combo_data_or_text(self.cbb_color_scale) == "Log" and vmin_plot is not None and vmin_plot > 0:
                        self.img.set_norm(LogNorm(vmin=vmin_plot, vmax=vmax_plot))
                    else:
                        self.img.set_norm(None)
                        self.img.set_clim(vmin_plot, vmax_plot)
                    self.img.set_array(final_z_col)
                    self.ax.set_xlim(extent[0], extent[1])
                    self.ax.set_ylim(extent[2], extent[3])
                    self.cbar.update_normal(self.img)
                    title = self.cbb_zparameter.currentText()
                    self.ax.set_title(title, fontsize=13)
                    self._update_selection_overlay()
                    self.canvas.draw_idle()
                    return
                else:
                    img_data = None

                if img_data is not None and hasattr(self.img, 'set_data'):
                    self.img.set_cmap(cmap)
                    self.img.set_interpolation(interpolation)
                    if combo_data_or_text(self.cbb_color_scale) == "Log" and vmin_plot is not None and vmin_plot > 0:
                        self.img.set_norm(LogNorm(vmin=vmin_plot, vmax=vmax_plot))
                    else:
                        self.img.set_norm(None)
                        self.img.set_clim(vmin_plot, vmax_plot)
                    self.img.set_data(img_data)
                    self.img.set_extent(extent)
                    self.ax.set_xlim(extent[0], extent[1])
                    self.ax.set_ylim(extent[2], extent[3])
                    self.cbar.update_normal(self.img)
                    title = self.cbb_zparameter.currentText()
                    self.ax.set_title(title, fontsize=13)
                    self._update_selection_overlay()
                    self.canvas.draw_idle()
                    return
            except Exception:
                # If anything fails during fast path, seamlessly fall through to full redraw
                pass

        # Clear figure and recreate axes to ensure no leftover colorbars and reset sizes
        self.figure.clf()
        fig_bg = plt.rcParams.get('figure.facecolor', 'white')
        self.figure.patch.set_facecolor(fig_bg)
        if hasattr(self, "canvas_card"):
            tok = current_tokens()
            fig_hex = fig_bg if str(fig_bg).startswith("#") or str(fig_bg).isalpha() else f"#{fig_bg}"
            self.canvas_card.setStyleSheet(
                f"QFrame#canvasCard {{ background-color: {fig_hex}; border: 1px solid {tok.border}; border-radius: 8px; }}"
            )
        self.ax = self.figure.add_subplot(111)
        self.img = None
        self.cbar = None
        if self._selector is not None:
            self._selector.ax = self.ax
            self._selector.selection_collection = None
            self._selector.selection_markers = None
            self._selector.rect_patch = None
            self._selector.rect_start = None
        self._profile_line = None
        self._profile_height_line = None
        self._profile_curve = None
        self._profile_selection_guide = None
        self._hover_marker = None
        self._last_stats_text_artist = None
        self._last_rendered_map_name = self.map_df_name
        self._last_map_type = map_type
        self._last_show_stats = show_stats
        self._last_grid = show_grid
        self._last_style = self.current_style
        self._last_rendered_cache_key = cache_key
        self._wafer_circle = None
        self._scatter_sites = None

        # Plot wafer circle for wafer maps
        if is_wafer:
            r = self._get_wafer_radius(map_type)
            if r:
                edge_color = plt.rcParams.get('axes.edgecolor', 'black')
                self._wafer_circle = patches.Circle((0, 0), radius=r, fill=False,
                                             color=edge_color, linewidth=1)
                self.ax.add_patch(self._wafer_circle)

                # Show all measurement sites
                all_x, all_y = self._get_measurement_sites()
                self._scatter_sites = self.ax.scatter(all_x, all_y, marker='x', color='gray', s=15)

                # Remove X labels for wafer, keep Y
                self.ax.tick_params(axis='x', which='both', bottom=False,
                                   top=False, labelbottom=False)
                self.ax.tick_params(axis='y', which='both', left=True,
                                   right=False, labelleft=True)
        else:
            # 2D map / Line Profile: show both axes
            self.ax.tick_params(axis='x', which='both', bottom=True,
                               top=False, labelbottom=True)
            self.ax.tick_params(axis='y', which='both', left=True,
                               right=False, labelleft=True)

        # Get heatmap data and plot (consolidated error handling)
        try:
            # Get heatmap data (also updates self._current_dx and self._current_dy)
            heatmap_pivot, extent, vmin, vmax, grid_z, final_z_col = self._get_data_for_heatmap()
            self._last_final_z_col = final_z_col

            vmin_plot, vmax_plot = self.z_range_slider.value()

            if is_line:
                line_geom = self._get_line_profile_geometry()
                order = line_geom["order"]
                positions = line_geom["positions"]
                x_plot = positions[order] if len(order) > 0 else np.array([], dtype=float)
                y_plot = (
                    np.asarray(final_z_col, dtype=float)[order]
                    if (final_z_col is not None and len(final_z_col) == len(positions))
                    else np.array([], dtype=float)
                )
                color, lw, ms = self._line_profile_style(len(x_plot))
                (self._profile_curve,) = self.ax.plot(
                    x_plot,
                    y_plot,
                    color=color,
                    linestyle='-',
                    marker='o',
                    markersize=ms,
                    linewidth=lw,
                    alpha=0.95,
                    zorder=3,
                )
                self.ax.set_aspect('auto')
                self.ax.set_xlabel(self._line_profile_xlabel(line_geom["axis_label"]))
                self.ax.format_coord = self._format_line_profile_coord
                self._apply_line_profile_xlim(x_plot, line_geom["axis_label"])
                self._apply_line_profile_ylim(vmin_plot, vmax_plot)
            else:
                # Plot settings
                cmap = plt.get_cmap(self.cbb_palette.currentText()).copy()
                # Set NaN values to transparent so they don't hide the background
                cmap.set_bad(color='none')

                interpolation = 'bilinear' if self.action_smoothing.isChecked() else 'none'
                color_kwargs = self._build_color_kwargs(vmin_plot, vmax_plot)

                # Plot heatmap - different approaches for wafer vs 2D maps
                if is_wafer and grid_z is not None:
                    # Wafer maps: Use griddata result with user-selected interpolation (default 'none' / nearest-neighbor)
                    self.img = self.ax.imshow(grid_z, extent=extent,
                                             origin='lower', aspect='equal', cmap=cmap,
                                             interpolation=interpolation,
                                             **color_kwargs)
                elif not heatmap_pivot.empty:
                    # 2D maps (regular grid): Use pivot table with optional smoothing
                    self.img = self.ax.imshow(heatmap_pivot, extent=extent,
                                             origin='lower', aspect='equal', cmap=cmap,
                                             interpolation=interpolation, **color_kwargs)
                else:
                    # 2D maps (irregular / scattered grid, e.g. wafer files or non-uniform coordinates in 2Dmap mode):
                    # Render square color pixels centered at actual (x, y) coordinates to eliminate coordinate drift.
                    x_col, y_col = self._get_measurement_sites()
                    dx = getattr(self, '_current_dx', None)
                    dy = getattr(self, '_current_dy', None)
                    if dx is None or dy is None or dx <= 0 or dy <= 0:
                        geom = self._get_2d_spatial_geometry()
                        dx, dy = geom['dx'], geom['dy']
                        self._current_dx = float(dx)
                        self._current_dy = float(dy)
                    rects = [
                        patches.Rectangle((x - dx / 2, y - dy / 2), dx, dy)
                        for x, y in zip(x_col, y_col)
                    ]
                    norm = color_kwargs.get('norm', None)
                    vmin = color_kwargs.get('vmin', None)
                    vmax = color_kwargs.get('vmax', None)

                    collection = PatchCollection(
                        rects, cmap=cmap, norm=norm, edgecolors='none'
                    )
                    if norm is None and vmin is not None and vmax is not None:
                        collection.set_clim(vmin, vmax)
                    collection.set_array(final_z_col)

                    # Enable mouseover for live coordinate and cursor data display
                    collection.set_mouseover(True)

                    def _get_cursor_data(event, _xs=x_col, _ys=y_col, _dx=dx, _dy=dy):
                        zs = getattr(self, '_last_final_z_col', None)
                        if event.xdata is None or event.ydata is None or len(_xs) == 0 or zs is None or len(zs) != len(_xs):
                            return None
                        dists_sq = (_xs - event.xdata) ** 2 + (_ys - event.ydata) ** 2
                        idx = int(np.argmin(dists_sq))
                        if abs(_xs[idx] - event.xdata) <= _dx / 2 and abs(_ys[idx] - event.ydata) <= _dy / 2:
                            same_site = np.where((_xs == _xs[idx]) & (_ys == _ys[idx]))[0]
                            if len(same_site) > 1:
                                valid_site = same_site[~np.isnan(zs[same_site])]
                                if len(valid_site) > 0:
                                    return zs[valid_site[-1]]
                            return zs[idx]
                        return None

                    collection.get_cursor_data = _get_cursor_data

                    self.ax.add_collection(collection)
                    self.ax.set_xlim(extent[0], extent[1])
                    self.ax.set_ylim(extent[2], extent[3])
                    self.ax.set_aspect('equal')
                    self.img = collection

        except (ValueError, TypeError) as e:
            # Handle non-numeric data errors (from both scipy griddata and matplotlib imshow)
            error_msg = str(e)
            if "could not convert string to float" in error_msg or "dtype object cannot be converted to float" in error_msg:
                show_notification(
                    tr("Selected parameter contains non-numeric values and cannot be plotted."),
                    notification_type="warning",
                    title=tr("Non-Numeric Data"),
                )
            else:
                show_notification(
                    tr("Error plotting heatmap: {error}", error=error_msg),
                    notification_type="error",
                    title=tr("Plot Error"),
                )
            self.ax.clear()
            self.canvas.draw_idle()
            return
        except Exception as e:
            # Handle any other errors
            show_notification(
                tr("Error plotting heatmap: {error}", error=str(e)),
                notification_type="error",
                title=tr("Plot Error"),
            )
            self.ax.clear()
            self.canvas.draw_idle()
            return

        # Colorbar (2D / wafer modes only)
        if self.img and not is_line:
            if hasattr(self, 'cbar') and self.cbar is not None:
                try:
                    self.cbar.remove()
                except Exception:
                    pass
            self.cbar = self.ax.figure.colorbar(self.img, ax=self.ax)

        # Grid
        if self.action_grid.isChecked():
            self.ax.grid(True, linestyle='--', linewidth=0.5, color='gray')

        # Show stats (wafer and Line Profile modes)
        if map_type != '2Dmap' and self.action_show_stats.isChecked():
            self._draw_stats_box()

        # Title
        title = self.cbb_zparameter.currentText()
        self.ax.set_title(title, fontsize=13)

        self.ax.get_figure().tight_layout()
        if is_line and hasattr(self, "toolbar"):
            try:
                self.toolbar.update()
            except Exception:
                pass
        self.canvas.draw_idle()

        # Update selection overlay after plot is complete
        # (separate method handles adding/removing selection highlights)
        self._update_selection_overlay()

    def _build_color_kwargs(self, vmin, vmax):
        """imshow color kwargs for the selected color scale.

        Returns a LogNorm when 'Log' is chosen and the range is strictly
        positive; otherwise plain vmin/vmax (linear). Log requires positive
        values -- intensity/area are clipped >=0 and fit parameters can be
        <=0 -- so fall back to linear rather than raising when vmin <= 0.
        """
        if combo_data_or_text(self.cbb_color_scale) == "Log" and vmin is not None and vmin > 0:
            return dict(norm=LogNorm(vmin=vmin, vmax=vmax))
        return dict(vmin=vmin, vmax=vmax)

    def _draw_stats_box(self):
        """Draw statistics text box on the plot (wafer mode)."""
        # Remove old stats
        if self._last_stats_text_artist is not None:
            try:
                self._last_stats_text_artist.remove()
            except Exception:
                pass
            self._last_stats_text_artist = None

        if self._last_final_z_col is None:
            return

        arr = np.asarray(self._last_final_z_col, dtype=float)
        arr_clean = arr[~np.isnan(arr)]
        if len(arr_clean) == 0:
            return

        mean = float(np.mean(arr_clean))
        mn = float(np.min(arr_clean))
        mx = float(np.max(arr_clean))
        std = float(np.std(arr_clean, ddof=1)) if len(arr_clean) > 1 else 0.0
        sigma3 = 3 * std

        txt = (
            f"{tr('mean: {val}', val=f'{mean:.2f}')}\n"
            f"{tr('min: {val}', val=f'{mn:.2f}')}\n"
            f"{tr('max: {val}', val=f'{mx:.2f}')}\n"
            f"3σ: {sigma3:.2f}"
        )

        # Place theme-aware text box on axes
        norm_style = normalize_plot_background(self.current_style)
        if norm_style == "Dark Mode":
            box_fc, box_ec, txt_color = "#2A2A2A", "#888888", "#FFFFFF"
        elif norm_style == "Gray Mode":
            box_fc, box_ec, txt_color = "#3A3A3A", "#9A9A9A", "#FFFFFF"
        else:
            box_fc, box_ec, txt_color = "white", "black", "black"
        self._last_stats_text_artist = self.ax.text(
            0.02, 0.98, txt,
            transform=self.ax.transAxes,
            fontsize=9, va='top', ha='left', color=txt_color,
            bbox=dict(boxstyle="round,pad=0.3", fc=box_fc, alpha=0.82, ec=box_ec)
        )

    def _plot_height_profile_on_map(self):
        """Plot height profile directly on heatmap when exactly 2 points selected."""
        if len(self.selected_points) != 2:
            return

        x, y = zip(*self.selected_points)

        # Draw dotted line connecting the two points
        self._profile_line, = self.ax.plot(
            x, y, color='black', linestyle='dotted', linewidth=2, zorder=11
        )

        # Extract profile values and plot height visualization
        profile_df = self._extract_profile()
        if profile_df is not None and not profile_df.empty:
            extent = self.ax.get_xlim() + self.ax.get_ylim()
            diagonal_length = np.sqrt((extent[1] - extent[0])**2 + (extent[3] - extent[2])**2)
            max_normalized_value = 0.3 * diagonal_length

            # Calculate height values (normalized)
            values = np.asarray(profile_df['values'].values, dtype=float)
            valid_vals = values[~np.isnan(values)]
            val_max = float(valid_vals.max()) if len(valid_vals) > 0 else 0.0
            if val_max > 0:
                height = (values / val_max) * max_normalized_value
                height -= float(np.nanmin(height))

                dx = x[1] - x[0]
                dy = y[1] - y[0]
                length = np.sqrt(dx**2 + dy**2)

                if length > 0:
                    perp_dx = -dy / length
                    perp_dy = dx / length
                    x_vals = profile_df['X'].values + perp_dx * height
                    y_vals = profile_df['Y'].values + perp_dy * height
                    self._profile_height_line, = self.ax.plot(
                        x_vals, y_vals, color='black', linestyle='-', linewidth=2, zorder=11
                    )
