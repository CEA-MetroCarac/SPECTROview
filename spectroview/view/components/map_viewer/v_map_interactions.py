"""Canvas mouse interactions, live coordinates, and figure copy helpers for MapViewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog

from spectroview.i18n import combo_data_or_text, tr
from spectroview.model.spectra.heatmap import MAP_TYPE_LINE_PROFILE
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.graphs.v_export_dialog import VFigureExportDialog
from spectroview.view.components.map_viewer.map_selection import (
    get_drag_box_edgecolor,
    is_ctrl_event,
    is_shift_event,
    resolve_1d_profile_selection,
    resolve_1d_range_selection,
    resolve_xy_selection,
)
from spectroview.view.components.spectra_viewer.common import (
    is_dark_plot_background,
    normalize_plot_background,
)
from spectroview.view.theme import Icons
from spectroview.viewmodel.common.export_utils import copy_fig_to_clb


class MapInteractionMixin:
    """Mouse selection handlers, live coordinate tracking, and clipboard copy feedback."""

    def _on_mouse_click(self, event):
        """Start selection on mouse click."""
        if self.toolbar.mode or self._selector is None:
            return
        self._selector.ax = self.ax
        self._selector.begin_press(event)

    def _update_coordinates(self, event):
        """Update built-in live coordinate display label under the map canvas.

        Uses toolbar._mouse_event_to_message when available so that artist cursor
        data (such as the Z value on 2D heatmaps and wafer maps) is formatted and
        preserved along with the spatial (X, Y) coordinates.
        """
        if hasattr(self, "toolbar") and hasattr(self.toolbar, "_mouse_event_to_message"):
            try:
                msg = self.toolbar._mouse_event_to_message(event)
                self.toolbar.set_message(msg)
                return
            except Exception:
                pass
        if hasattr(self, "lbl_coordinates"):
            if event.inaxes and event.xdata is not None and event.ydata is not None:
                try:
                    coord_str = event.inaxes.format_coord(event.xdata, event.ydata)
                    clean_str = " ".join(coord_str.split())
                    self.lbl_coordinates.setText(clean_str)
                    if hasattr(self.toolbar, "locLabel"):
                        self.toolbar.locLabel.setText(clean_str)
                except Exception:
                    self.lbl_coordinates.setText("")
            else:
                self.lbl_coordinates.setText("")

    def _find_nearest_line_profile_index(self, xdata: float, ydata: float | None = None) -> int | None:
        """Return dataset index of the nearest site along the Line Profile axis."""
        line_geom = self._get_line_profile_geometry()
        positions = line_geom["positions"]
        if len(positions) == 0:
            return None
        z_vals = self._last_final_z_col
        valid = np.isfinite(positions)
        if z_vals is not None and len(z_vals) == len(positions):
            val_finite = np.isfinite(z_vals)
            if np.any(valid & val_finite):
                valid = valid & val_finite
        valid_idx = np.flatnonzero(valid)
        if len(valid_idx) == 0:
            return None
        pos_v = positions[valid_idx]
        dx_arr = np.abs(pos_v - float(xdata))
        min_dx = float(np.min(dx_arr))
        tol = 1e-9 * max(1.0, float(np.ptp(pos_v)))
        cand = valid_idx[dx_arr <= min_dx + tol]
        if len(cand) > 1 and ydata is not None and z_vals is not None and len(z_vals) == len(positions):
            best = int(np.argmin(np.abs(z_vals[cand] - float(ydata))))
            return int(cand[best])
        return int(cand[0])

    def _hide_hover_marker(self, redraw: bool = False) -> None:
        marker = getattr(self, "_hover_marker", None)
        if marker is not None and marker.get_visible():
            marker.set_visible(False)
            if redraw and self.canvas is not None:
                self.canvas.draw_idle()

    def _format_line_profile_coord(self, xdata: float, ydata: float | None = None) -> str:
        """Format snapped position, Z value, and profile rank for Line Profile mode."""
        line_geom = self._get_line_profile_geometry()
        order = line_geom["order"]
        positions = line_geom["positions"]
        all_x, all_y = self._get_measurement_sites()
        n = len(order)
        idx = self._find_nearest_line_profile_index(xdata, ydata)
        if idx is None or n == 0:
            return ""

        rank_matches = np.flatnonzero(order == idx)
        rank = int(rank_matches[0]) if len(rank_matches) > 0 else idx
        pos_val = float(positions[idx])
        x_val = float(all_x[idx])
        y_val = float(all_y[idx])
        z_vals = self._last_final_z_col
        z_val = float(z_vals[idx]) if (z_vals is not None and idx < len(z_vals)) else float("nan")
        z_str = f"{z_val:.2f}" if np.isfinite(z_val) else "NaN"
        axis_label = line_geom["axis_label"]

        if axis_label in ("X", "Y"):
            return f"{axis_label}={pos_val:.2f}  Z={z_str}  (#{rank + 1}/{n})"
        if axis_label == "Distance":
            return f"d={pos_val:.2f} ({x_val:.1f},{y_val:.1f}) Z={z_str} (#{rank + 1}/{n})"
        return f"#{rank + 1}/{n} ({x_val:.1f},{y_val:.1f}) Z={z_str}"

    def _update_line_profile_hover(self, event) -> None:
        """Snap hover marker and live readout to the nearest Line Profile spectrum."""
        if event.inaxes != self.ax or event.xdata is None:
            self._hide_hover_marker(redraw=True)
            if hasattr(self, "lbl_coordinates"):
                self.lbl_coordinates.setText("")
            if hasattr(self.toolbar, "locLabel"):
                self.toolbar.locLabel.setText("")
            return

        line_geom = self._get_line_profile_geometry()
        positions = line_geom["positions"]
        idx = self._find_nearest_line_profile_index(event.xdata, event.ydata)
        if idx is None or len(positions) == 0:
            self._hide_hover_marker(redraw=True)
            return

        msg = self._format_line_profile_coord(event.xdata, event.ydata)
        pos_val = float(positions[idx])
        z_vals = self._last_final_z_col
        z_val = float(z_vals[idx]) if (z_vals is not None and idx < len(z_vals)) else float("nan")

        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText(msg)
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText(msg)

        if not self.toolbar.mode and np.isfinite(z_val):
            is_dark = is_dark_plot_background(self.current_style)
            ring_color = "#FFFFFF" if is_dark else "#111827"
            if self._hover_marker is None or getattr(self._hover_marker, "axes", None) is not self.ax:
                (self._hover_marker,) = self.ax.plot(
                    [pos_val],
                    [z_val],
                    linestyle="None",
                    marker="o",
                    markersize=6.5,
                    markerfacecolor="none",
                    markeredgecolor=ring_color,
                    markeredgewidth=1.4,
                    zorder=8,
                    label="_hover_marker_",
                )
            else:
                self._hover_marker.set_data([pos_val], [z_val])
                self._hover_marker.set_markeredgecolor(ring_color)
                self._hover_marker.set_visible(True)
            self.canvas.draw_idle()
        else:
            self._hide_hover_marker(redraw=True)

    def _on_figure_leave(self, event):
        """Clear live coordinate display and hover marker when cursor leaves the map canvas."""
        self._hide_hover_marker(redraw=True)
        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText("")
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText("")

    def _on_mouse_move(self, event):
        """Update hover readout or selection drag overlay during mouse motion."""
        map_type = combo_data_or_text(self.cbb_map_type)
        if map_type == MAP_TYPE_LINE_PROFILE:
            if (
                not self.toolbar.mode
                and self._selector is not None
                and self._selector.rect_start is not None
            ):
                self._hide_hover_marker(redraw=False)
                edgecolor = get_drag_box_edgecolor(
                    is_dark_plot_background(self.current_style)
                )
                self._selector.ax = self.ax
                self._selector.update_move(event, edgecolor=edgecolor, span_mode=True)
            else:
                self._update_line_profile_hover(event)
            return

        self._update_coordinates(event)
        if self.toolbar.mode or self._selector is None:
            return
        edgecolor = get_drag_box_edgecolor(
            is_dark_plot_background(self.current_style)
        )
        self._selector.ax = self.ax
        self._selector.update_move(event, edgecolor=edgecolor)

    def _on_mouse_release(self, event):
        """Finish selection on mouse release."""
        if self.toolbar.mode or self._selector is None:
            return

        self._selector.ax = self.ax
        gesture = self._selector.finish_release(event)
        if gesture is None:
            return

        x0, y0, x1, y1, is_rect = gesture
        all_x, all_y = self._get_measurement_sites()
        if len(all_x) == 0:
            return

        ctrl_held = is_ctrl_event(event)
        map_type = combo_data_or_text(self.cbb_map_type)
        if map_type == MAP_TYPE_LINE_PROFILE:
            line_geom = self._get_line_profile_geometry()
            positions = line_geom["positions"]
            coords = np.column_stack([all_x, all_y])
            vals = self._last_final_z_col
            shift_held = is_shift_event(event)
            if not is_rect and shift_held:
                self.selected_points = resolve_1d_range_selection(
                    positions,
                    coords,
                    self.selected_points,
                    x1=x1,
                    ctrl_held=ctrl_held,
                    site_values=vals,
                )
            else:
                self.selected_points = resolve_1d_profile_selection(
                    positions,
                    vals,
                    coords,
                    self.selected_points,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    is_rect=is_rect,
                    ctrl_held=ctrl_held,
                    filter_y=False,
                )
        else:
            self.selected_points = resolve_xy_selection(
                all_x,
                all_y,
                self.selected_points,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                is_rect=is_rect,
                ctrl_held=ctrl_held,
            )

        # Emit signal with selected points
        self.spectra_selected.emit(self.selected_points)

        # Update selection overlay without full redraw
        self._update_selection_overlay()

    def _on_key_press(self, event):
        """Step or extend selection along a Line Profile with Left/Right arrow keys."""
        if combo_data_or_text(self.cbb_map_type) != MAP_TYPE_LINE_PROFILE:
            return
        if self.toolbar.mode or self.number_of_points == 0:
            return
        key = str(getattr(event, "key", "") or "").lower()
        if key not in ("left", "right", "shift+left", "shift+right"):
            return

        step = -1 if "left" in key else 1
        extend = key.startswith("shift+")
        line_geom = self._get_line_profile_geometry()
        order = line_geom["order"]
        all_x, all_y = self._get_measurement_sites()
        z_vals = self._last_final_z_col
        if len(order) == 0:
            return

        if z_vals is not None and len(z_vals) == len(all_x):
            valid_order = np.array([i for i in order if np.isfinite(z_vals[i])], dtype=int)
            if len(valid_order) > 0:
                order = valid_order

        if len(order) == 0:
            return

        # Locate current anchor position along the ordered valid indices
        cur_pos = 0 if step > 0 else len(order) - 1
        if self.selected_points:
            last_key = (
                round(float(self.selected_points[-1][0]), 4),
                round(float(self.selected_points[-1][1]), 4),
            )
            for pos_idx, site_idx in enumerate(order):
                if (round(float(all_x[site_idx]), 4), round(float(all_y[site_idx]), 4)) == last_key:
                    cur_pos = pos_idx
                    break
            next_pos = max(0, min(len(order) - 1, cur_pos + step))
        else:
            next_pos = cur_pos

        target_idx = int(order[next_pos])
        target_pt = (float(all_x[target_idx]), float(all_y[target_idx]))

        if extend and self.selected_points:
            new_sel = list(self.selected_points)
            if target_pt in new_sel:
                new_sel.remove(target_pt)
            new_sel.append(target_pt)
            self.selected_points = new_sel
        else:
            self.selected_points = [target_pt]

        self.spectra_selected.emit(self.selected_points)
        self._update_selection_overlay()

    def _copy_figure_to_clipboard(self):
        """Copy the matplotlib figure to clipboard."""
        target_theme = "Light Mode"

        if hasattr(self, 'v_spectra_viewer_ref'):
            sv = self.v_spectra_viewer_ref
            if hasattr(sv, 'cbb_copy_theme'):
                target_theme = combo_data_or_text(sv.cbb_copy_theme)

        target_theme = normalize_plot_background(target_theme)
        original_theme = normalize_plot_background(
            getattr(self, 'current_style', "Light Mode")
        )

        if target_theme != original_theme:
            try:
                self.current_style = target_theme
                self._do_plot_heatmap()
                self.canvas.draw()
                copy_fig_to_clb(self.canvas)
            finally:
                self.current_style = original_theme
                self._do_plot_heatmap()
        else:
            copy_fig_to_clb(self.canvas)
        self._flash_copy_feedback()

    def _flash_copy_feedback(self) -> None:
        """Provide 1-second visual checkmark feedback on copy button."""
        self.btn_copy.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_copy_feedback)

    def _reset_copy_feedback(self) -> None:
        try:
            from spectroview.view.theme import ThemeManager
            icon_color = ThemeManager.instance().icon_color if ThemeManager.instance() else None
            self.btn_copy.setIcon(Icons.copy(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass

    def _export_figure(self):
        """Open the export dialog to save the current map figure (PNG/SVG/PDF/TIFF/EPS)."""
        if self.map_df is None or self.map_df.empty:
            show_notification(tr("No plot to export."), notification_type="warning")
            return

        original_style = getattr(self, "current_style", "Light Mode")
        target_style = original_style
        if hasattr(self, "v_spectra_viewer_ref"):
            sv = self.v_spectra_viewer_ref
            if hasattr(sv, "cbb_copy_theme"):
                target_style = combo_data_or_text(sv.cbb_copy_theme) or original_style

        _theme_to_key = {
            "Light Mode": "light",
            "Gray Mode": "gray",
            "Dark Mode": "dark",
        }
        _key_to_theme = {
            "light": "Light Mode",
            "gray": "Gray Mode",
            "dark": "Dark Mode",
        }
        current_theme_key = _theme_to_key.get(
            normalize_plot_background(original_style), "light"
        )
        default_theme_key = (
            "dark" if normalize_plot_background(target_style) == "Dark Mode" else "light"
        )

        if self.map_df_name:
            param = combo_data_or_text(self.cbb_zparameter) or "heatmap"
            stem = f"{Path(str(self.map_df_name)).stem}_{param}"
        else:
            stem = "map"

        def _retheme(theme_key: str) -> None:
            self.current_style = _key_to_theme.get(theme_key, "Light Mode")
            self._do_plot_heatmap()
            self.canvas.draw()

        dialog = VFigureExportDialog(
            self.canvas,
            default_filename_stem=stem,
            default_theme_key=default_theme_key,
            current_theme_key=current_theme_key,
            retheme_callback=_retheme,
            title_key="Export Map",
            parent=self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._flash_export_feedback()

    def _flash_export_feedback(self) -> None:
        """Provide 1-second visual checkmark feedback on export button."""
        self.btn_export.setIcon(Icons.check())
        QTimer.singleShot(1000, self, self._reset_export_feedback)

    def _reset_export_feedback(self) -> None:
        try:
            from spectroview.view.theme import ThemeManager
            icon_color = ThemeManager.instance().icon_color if ThemeManager.instance() else None
            self.btn_export.setIcon(Icons.export(color=icon_color))
        except (RuntimeError, AttributeError, TypeError):
            pass
