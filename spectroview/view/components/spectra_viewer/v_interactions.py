"""Canvas interactions, peak hover/drag, zoom sync, and cosmic-ray eraser for SpectraViewer."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QCursor, QKeySequence
from PySide6.QtWidgets import QLabel

from spectroview.fit_engine.baseline import has_defined_baseline
from spectroview.i18n import combo_data_or_text, tr
from spectroview.view.components.common.v_notification import show_notification
from spectroview.viewmodel.common.spectral_utils import (
    closest_index,
    erase_cosmic_ray_region,
    fano_display_amplitude,
    fano_internal_amplitude,
    interp_monotonic_1d,
)


class SpectraInteractionMixin:
    """Mouse/scroll interactions, live coordinates, peak dragging, and cosmic-ray eraser."""

    def _on_tool_btn_clicked(self, clicked_btn):
        """Handle mutual exclusivity across toolbar tools while allowing toggling off."""
        if clicked_btn.isChecked() and getattr(self, "_erase_mode", False):
            # Cleanly exit eraser mode without restoring a stale previous tool
            self._pre_erase_tool_btn = None
            self._had_pre_erase_tool = False
            self.btn_eraser.setChecked(False)

        if clicked_btn.isChecked():
            for b in (self.btn_zoom, self.btn_baseline, self.btn_peak):
                if b is not clicked_btn and b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
        if clicked_btn is self.btn_zoom:
            self._set_zoom_tool_active(clicked_btn.isChecked())
        else:
            if self.btn_zoom.isChecked():
                self.btn_zoom.blockSignals(True)
                self.btn_zoom.setChecked(False)
                self.btn_zoom.blockSignals(False)
            self._set_zoom_tool_active(False)

    def _rescale(self):
        """Rescale the spectra plot to fit within the axes."""
        if getattr(self, "_3d_mode", False):
            self._reset_3d_view = True
            self._plot()
            return
        self.ax.autoscale()
        if getattr(self, "ax_residual", None) is not None:
            self._apply_residual_ylim(xlim=self.ax.get_xlim())
        self.canvas.draw_idle()

    def _mpl_zoom_active(self) -> bool:
        """Whether matplotlib's own internal zoom-rectangle mode is currently on."""
        return bool(getattr(self.toolbar.mode, "value", self.toolbar.mode))

    def _set_zoom_tool_active(self, active: bool):
        """Synchronize zoom_pan_active with matplotlib's internal zoom mode.

        `toolbar.zoom()` is a raw toggle, not a setter — calling it
        unconditionally (as every call site used to) silently flips
        matplotlib's zoom-rectangle tool out of sync with our own
        zoom_pan_active flag whenever it's called from more than one place
        (e.g. the eraser tool disabling/restoring zoom around its own
        activation). Routing every on/off request through here makes it
        idempotent: the toolbar is only actually toggled when its current
        state disagrees with what we're asking for.
        """
        if self._mpl_zoom_active() != active:
            self.toolbar.zoom()
        self.zoom_pan_active = active

    def _toggle_zoom_pan(self):
        """Zoom feature for button Zoom."""
        self._set_zoom_tool_active(self.btn_zoom.isChecked())

    def _on_mouse_click(self, event):
        if event.inaxes != self.ax:
            return

        # 3D mode: mouse interactions are handled natively by Axes3D (rotate/pan/zoom)
        if getattr(self, "_3d_mode", False):
            return

        # The cosmic-ray eraser owns press/motion/release while active; block
        # concurrent range-bracket drags and peak/baseline picking.
        if self._erase_mode:
            return

        # ── Check if clicking on a visible range selector marker or span ──
        if self._handle_range_mouse_press(event):
            return

        if self.zoom_pan_active:
            return

        # Heatmap mode: no peak/baseline clicking
        if self._heatmap_mode:
            return

        # Skip legend clicks
        legend_obj = getattr(self, "_legend_obj", None)
        if legend_obj is not None:
            try:
                self._legend_bbox = legend_obj.get_window_extent(
                    self.canvas.get_renderer()
                )
            except Exception:
                pass

        legend_bbox = getattr(self, "_legend_bbox", None)
        if legend_bbox is not None and event.x is not None and event.y is not None:
            if legend_bbox.contains(event.x, event.y):
                return

        x = event.xdata
        y = event.ydata

        if getattr(self, "_average_mode", False) and (
            self.btn_peak.isChecked() or self.btn_baseline.isChecked()
        ):
            show_notification(
                tr("Deactivate Average Selected Spectra before editing peaks or baseline."),
                notification_type="warning",
                title=tr("Average Mode Active"),
            )
            return

        # ─── Peak tool ─────────────────────────
        if self.btn_peak.isChecked():
            if event.button == 1:  # left click
                if self.btn_norm.isChecked():
                    show_notification(
                        "Deactivate Normalization before adding a peak to use the real intensity scale.",
                        notification_type="warning",
                        title="Normalization Active",
                    )
                    return
                # Check if clicking on an existing peak to drag it
                clicked_peak = self._find_peak_at_position(x, y)
                if clicked_peak:
                    # Start dragging
                    self._dragging_peak = clicked_peak
                    # Connect drag events
                    self._drag_cid = self.canvas.mpl_connect(
                        "motion_notify_event", self._on_drag_peak
                    )
                    self._release_cid = self.canvas.mpl_connect(
                        "button_release_event", self._on_release_drag
                    )
                else:
                    # Add new peak
                    self.peak_add_requested.emit(x)
            elif event.button == 3:  # right click
                self.peak_remove_requested.emit(x)

        # ─── Baseline tool ─────────────────────
        elif self.btn_baseline.isChecked():
            if event.button == 1:
                if self.btn_norm.isChecked():
                    show_notification(
                        tr(
                            "Deactivate Normalization before adding a baseline point "
                            "to use the real intensity scale."
                        ),
                        notification_type="warning",
                        title=tr("Normalization Active"),
                    )
                    return
                self.baseline_add_requested.emit(x, y)
            elif event.button == 3:
                self.baseline_remove_requested.emit(x)

    def _on_scroll(self, event):
        if (
            getattr(self, "ax_residual", None) is not None
            and event.inaxes is self.ax_residual
        ):
            y_min, y_max = self.ax_residual.get_ylim()
            factor = 1.15 if event.step < 0 else (1.0 / 1.15)
            if y_min < 0.0 < y_max:
                new_min, new_max = y_min * factor, y_max * factor
            else:
                mid = 0.5 * (y_min + y_max)
                half = 0.5 * (y_max - y_min) * factor
                new_min, new_max = mid - half, mid + half
            if (new_max - new_min) >= 1e-12:
                self.ax_residual.set_ylim(new_min, new_max)
                self.canvas.draw_idle()
            return

        if event.inaxes != self.ax:
            return

        if getattr(self, "_3d_mode", False) and hasattr(self.ax, "get_zlim"):
            z_min, z_max = self.ax.get_zlim()
            dz = (z_max - z_min) * 0.1
            if event.step < 0:  # scroll up
                z_max += dz
            else:  # scroll down
                z_max = max(z_min + 1e-9, z_max - dz)
            self.ax.set_zlim(z_min, z_max)
            self.canvas.draw_idle()
            return

        self._range_drag_bg = None
        self._range_drag_bg_size = None
        y_min, y_max = self.ax.get_ylim()
        dy = (y_max - y_min) * 0.1

        if event.step < 0:  # scroll up
            y_max += dy
        else:  # scroll down
            y_max = max(y_min + 1e-9, y_max - dy)

        self.ax.set_ylim(y_min, y_max)
        self.canvas.draw_idle()

    def _update_coordinates(self, event):
        """Update built-in live coordinate display label under the plot canvas.

        Uses toolbar._mouse_event_to_message when available so that any artist cursor
        data is formatted and preserved along with the spatial (X, Y) coordinates.
        """
        if hasattr(self, "toolbar") and hasattr(
            self.toolbar, "_mouse_event_to_message"
        ):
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

    def _on_figure_leave(self, event):
        """Clear live coordinate display when cursor leaves the plot canvas."""
        if hasattr(self, "lbl_coordinates"):
            self.lbl_coordinates.setText("")
        if hasattr(self.toolbar, "locLabel"):
            self.toolbar.locLabel.setText("")

    def _on_hover(self, event):
        self._update_coordinates(event)

        if getattr(self, "_3d_mode", False):
            self._hide_tooltip()
            self._reset_highlight()
            return

        # Skip heavy hover/peak hit-testing while dragging a range bracket
        if hasattr(self, "range_manager") and self.range_manager.is_dragging():
            return

        if event.inaxes != self.ax:
            self._hide_tooltip()
            self._reset_highlight()
            return

        # ── Range selector hover feedback (suppressed while eraser owns cursor) ──
        if not getattr(self, "_erase_mode", False) and self._handle_range_hover(event):
            return

        if not self._fitted_lines:
            self._hide_tooltip()
            self._reset_highlight()
            return

        for line, info in self._fitted_lines:
            # Check if line still has a valid figure before calling contains()
            if line.figure is None:
                continue

            # Fast bounding check along x before calling expensive line.contains()
            if "x0" in info and event.xdata is not None:
                fwhm = info.get("fwhm", 10.0) or 10.0
                if abs(event.xdata - info["x0"]) > max(3.0 * float(fwhm), 20.0):
                    continue

            hit, _ = line.contains(event)
            if not hit:
                continue

            peak_model_obj = info.get("peak_model")
            model_name = getattr(peak_model_obj, "name2", "") if peak_model_obj else ""

            raw_intensity = info.get("amplitude") or info.get("ampli")
            display_intensity = raw_intensity

            # Fano model correction: show actual peak height for 'ampli'
            if model_name == "Fano" and display_intensity is not None:
                q = info.get("q", 50.0)
                display_intensity = fano_display_amplitude(display_intensity, q)

            fields = [
                (tr("label"), info.get("peak_label")),
                (tr("center"), info.get("x0")),
                (tr("intensity"), display_intensity),
                ("fwhm", info.get("fwhm")),
                ("fwhm_l", info.get("fwhm_l")),
                ("fwhm_r", info.get("fwhm_r")),
                ("alpha", info.get("alpha")),
            ]

            lines = []
            for label, val in fields:
                if val is None:
                    continue
                try:
                    val_str = f"{val:.3f}" if isinstance(val, (float, int)) else str(val)
                except Exception:
                    val_str = str(val)
                lines.append(f"{label}: {val_str}")

            # Do NOT show tooltip if nothing to show
            if not lines:
                self._hide_tooltip()
                self._reset_highlight()
                return

            text = "\n".join(lines)
            self._show_tooltip(event, text)
            self._highlight_line(line)
            return

        # Nothing hit
        self._hide_tooltip()
        self._reset_highlight()

    def _show_tooltip(self, event, text):
        if not hasattr(self, "_tooltip"):
            self._tooltip = QLabel(self.canvas)
            self._tooltip.setStyleSheet("""
                background-color: rgba(255, 255, 255, 0.5);
                color: black;
                border: 0.1px solid gray;
                padding: 2px;
            """)
            self._tooltip.setWindowFlags(Qt.ToolTip)

        self._tooltip.setText(text)
        self._tooltip.move(QCursor.pos() + QPoint(10, -40))
        self._tooltip.show()

    def _hide_tooltip(self, *args):
        if hasattr(self, "_tooltip"):
            self._tooltip.hide()

    def _highlight_line(self, line):
        if self._highlighted_line == line:
            return

        self._reset_highlight()
        line._orig_lw = line.get_linewidth()
        line.set_linewidth(3)
        self._highlighted_line = line
        self.canvas.draw_idle()

    def _reset_highlight(self):
        if self._highlighted_line is not None:
            lw = getattr(self._highlighted_line, "_orig_lw", 1.5)
            self._highlighted_line.set_linewidth(lw)
            self._highlighted_line = None
            self.canvas.draw_idle()

    def _find_peak_at_position(self, x, y):
        """Find if a peak line is near the clicked position."""
        if not self._fitted_lines:
            return None

        # Use pixel-based tolerance for consistent visual click area
        TOLERANCE_PX = 10

        try:
            click_pix = self.ax.transData.transform([(x, 0)])[0][0]
        except Exception:
            return None

        closest_peak = None
        min_distance = float("inf")

        for line, info in self._fitted_lines:
            if "x0" in info:
                peak_x = info["x0"]
                try:
                    peak_pix = self.ax.transData.transform([(peak_x, 0)])[0][0]
                    distance = abs(click_pix - peak_pix)
                    if distance < TOLERANCE_PX and distance < min_distance:
                        min_distance = distance
                        closest_peak = (line, info)
                except Exception:
                    continue

        return closest_peak

    def _on_drag_peak(self, event):
        """Handle peak dragging - update peak position in real-time."""
        if not hasattr(self, "_dragging_peak") or self._dragging_peak is None:
            return

        if event.xdata is None or event.ydata is None:
            return

        line, info = self._dragging_peak
        new_x = event.xdata
        new_y = event.ydata

        # Emit signal to ViewModel to update model
        self.peak_dragged.emit(new_x, new_y)

        # Update visual feedback immediately
        spec_idx = info.get("spec_idx", 0)
        peak_idx_str = str(info.get("index", 0))

        if self._tensor_data:
            fit_models = self._tensor_data.get("fit_models", [])
            if fit_models and spec_idx < len(fit_models):
                fit_model = fit_models[spec_idx]
                if (
                    fit_model
                    and "peak_models" in fit_model
                    and peak_idx_str in fit_model["peak_models"]
                ):
                    pdict = fit_model["peak_models"][peak_idx_str]
                    shape = list(pdict.keys())[0] if pdict else ""
                    if shape:
                        if "x0" in pdict[shape]:
                            pdict[shape]["x0"]["value"] = new_x
                        if "ampli" in pdict[shape] or "amplitude" in pdict[shape]:
                            is_tensor_list = self._tensor_data.get("type") == "tensor_list"
                            proxies = self._tensor_data.get("proxies", [])
                            is_sub = False
                            if spec_idx < len(proxies):
                                is_sub = getattr(
                                    proxies[spec_idx].baseline, "is_subtracted", False
                                )
                                if isinstance(is_sub, np.ndarray):
                                    is_sub = bool(is_sub.any())
                            bl_config = self._get_tensor_item(
                                "baseline_config", spec_idx, is_tensor_list
                            )
                            bl_empty_manual = (
                                isinstance(bl_config, dict)
                                and bl_config.get("mode") in ("Linear", "Polynomial")
                                and not has_defined_baseline(bl_config)
                            )
                            y_base = self._get_tensor_item(
                                "y_baseline", spec_idx, is_tensor_list
                            )
                            x_val = self._tensor_data.get("x")
                            x_spec = (
                                x_val[spec_idx] if isinstance(x_val, list) else x_val
                            )
                            if (
                                y_base is not None
                                and not is_sub
                                and not bl_empty_manual
                                and x_spec is not None
                                and len(x_spec) > 0
                            ):
                                base_at_x = float(
                                    interp_monotonic_1d(new_x, x_spec, y_base)
                                )
                            else:
                                base_at_x = 0.0
                            net_y = max(float(new_y) - base_at_x, 1e-10)
                            if shape == "Fano":
                                q_val = float(
                                    pdict[shape].get("q", {}).get("value", 50.0)
                                )
                                net_y = fano_internal_amplitude(net_y, q_val)
                            if "ampli" in pdict[shape]:
                                pdict[shape]["ampli"]["value"] = net_y
                            elif "amplitude" in pdict[shape]:
                                pdict[shape]["amplitude"]["value"] = net_y

        self._autoscale_residual_y = True
        self._plot()

    def _on_release_drag(self, event):
        """Handle peak drag release - finalize the change."""
        if hasattr(self, "_dragging_peak") and self._dragging_peak is not None:
            if hasattr(self, "_drag_cid"):
                self.canvas.mpl_disconnect(self._drag_cid)
                delattr(self, "_drag_cid")

            if hasattr(self, "_release_cid"):
                self.canvas.mpl_disconnect(self._release_cid)
                delattr(self, "_release_cid")

            self.peak_drag_finished.emit()
            self._dragging_peak = None

    # ═════════════════════════════════════════════════════════════════════
    # Cosmic-Ray Eraser Tool
    # ═════════════════════════════════════════════════════════════════════

    def _update_erase_buttons_state(self):
        """Synchronize Undo button availability with the current erase history."""
        if hasattr(self, "btn_erase_undo"):
            self.btn_erase_undo.setEnabled(bool(self._erase_history))

    def _reset_erase_session_on_data_change(self):
        """Clear per-selection erase history and active drag state on new plot data."""
        self._erase_drag_start_x = None
        self._erase_drag_start_y = None
        self._erase_drag_last_x = None
        self._erase_clear_highlight()
        self._erase_history.clear()
        self._update_erase_buttons_state()

    def _rollback_unvalidated_erasures(self):
        """Restore local tensor buffers and notify ViewModel when exiting without validation."""
        if not self._erase_history:
            return

        # Preserve earliest pre-erase snapshot for each edited (viewer_slot, md_row)
        earliest = {}
        for entry in self._erase_history:
            viewer_slot, md_row, y_snapshot = entry
            key = (viewer_slot, md_row)
            if key not in earliest:
                earliest[key] = y_snapshot

        Y_data = self._tensor_data.get("y") if self._tensor_data else None
        for (viewer_slot, md_row), y_snapshot in earliest.items():
            if Y_data is not None:
                if isinstance(Y_data, list):
                    if viewer_slot < len(Y_data):
                        Y_data[viewer_slot] = y_snapshot.copy()
                elif viewer_slot < len(Y_data):
                    Y_data[viewer_slot] = y_snapshot
            self.cosmicRayErased.emit(md_row, y_snapshot)

        self._erase_history.clear()
        self._update_erase_buttons_state()
        self.cosmicRayCancelled.emit()
        if self._tensor_data:
            self._autoscale_residual_y = True
            self._plot()

    def _toggle_erase_mode(self, checked: bool):
        """Activate or deactivate the cosmic-ray erase mode."""
        self._erase_mode = checked

        # Show/hide companion buttons
        self.btn_erase_undo.setVisible(checked)
        self.btn_erase_validate.setVisible(checked)

        if checked:
            if getattr(self, "_average_mode", False):
                self._clear_average_state(deactivate=True)
                if self._tensor_data:
                    self._plot()
            self._pre_erase_tool_btn = next(
                (
                    b
                    for b in (self.btn_zoom, self.btn_baseline, self.btn_peak)
                    if b.isChecked()
                ),
                None,
            )
            self._had_pre_erase_tool = True
            for b in (self.btn_zoom, self.btn_baseline, self.btn_peak):
                if b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
            self._set_zoom_tool_active(False)

            if getattr(self, "_range_hover_active", False):
                self._range_hover_active = False
            self.canvas.setCursor(Qt.CursorShape.SizeHorCursor)

            cid_press = self.canvas.mpl_connect(
                "button_press_event", self._erase_on_press
            )
            cid_motion = self.canvas.mpl_connect(
                "motion_notify_event", self._erase_on_motion
            )
            cid_release = self.canvas.mpl_connect(
                "button_release_event", self._erase_on_release
            )
            cid_key = self.canvas.mpl_connect(
                "key_press_event", self._erase_on_key_press
            )
            self._erase_cids = [cid_press, cid_motion, cid_release, cid_key]

            self._erase_drag_start_x = None
            self._erase_drag_start_y = None
            self._erase_drag_last_x = None
            self._erase_highlight = None
            self._erase_history.clear()
            self._update_erase_buttons_state()
        else:
            for cid in self._erase_cids:
                self.canvas.mpl_disconnect(cid)
            self._erase_cids.clear()

            self._erase_drag_start_x = None
            self._erase_drag_start_y = None
            self._erase_drag_last_x = None
            self._erase_clear_highlight()
            self.canvas.unsetCursor()

            # Roll back any unvalidated erasures if user exited without clicking Validate
            self._rollback_unvalidated_erasures()
            self._update_erase_buttons_state()

            had_pre = getattr(self, "_had_pre_erase_tool", False)
            restore_btn = getattr(self, "_pre_erase_tool_btn", None) if had_pre else None
            self._pre_erase_tool_btn = None
            self._had_pre_erase_tool = False

            if had_pre:
                for b in (self.btn_zoom, self.btn_baseline, self.btn_peak):
                    want_checked = b is restore_btn
                    if b.isChecked() != want_checked:
                        b.blockSignals(True)
                        b.setChecked(want_checked)
                        b.blockSignals(False)
                self._set_zoom_tool_active(restore_btn is self.btn_zoom)

    def _handle_erase_qt_key(self, event) -> bool:
        """Handle Qt key events (Escape / Undo) while cosmic-ray eraser is active."""
        if not getattr(self, "_erase_mode", False):
            return False
        if event.key() == Qt.Key.Key_Escape:
            if self._erase_drag_start_x is not None:
                self._erase_drag_start_x = None
                self._erase_drag_start_y = None
                self._erase_drag_last_x = None
                self._erase_clear_highlight()
            else:
                self.btn_eraser.setChecked(False)
            return True
        if event.matches(QKeySequence.StandardKey.Undo):
            if self._erase_history:
                self._erase_undo()
            return True
        return False

    def _erase_on_key_press(self, event):
        """Handle Matplotlib canvas key presses while cosmic-ray eraser is active."""
        if not getattr(self, "_erase_mode", False):
            return
        key = (event.key or "").lower()
        if key == "escape":
            if self._erase_drag_start_x is not None:
                self._erase_drag_start_x = None
                self._erase_drag_start_y = None
                self._erase_drag_last_x = None
                self._erase_clear_highlight()
            else:
                self.btn_eraser.setChecked(False)
        elif key in ("ctrl+z", "cmd+z", "super+z"):
            if self._erase_history:
                self._erase_undo()

    def _update_erase_highlight(self, xmin: float, xmax: float):
        """Create or update the red erase selection span in place without artist churn."""
        span = self._erase_highlight
        if span is None or getattr(span, "axes", None) is not self.ax:
            self._erase_highlight = self.ax.axvspan(
                xmin, xmax, color="red", alpha=0.25, zorder=5
            )
            return
        if hasattr(span, "set_x") and hasattr(span, "set_width"):
            span.set_x(xmin)
            span.set_width(xmax - xmin)
        elif hasattr(span, "get_xy") and hasattr(span, "set_xy"):
            xy = np.array(span.get_xy(), copy=True)
            if xy.ndim == 2 and xy.shape[1] >= 1 and len(xy) >= 4:
                old_min = float(np.min(xy[:, 0]))
                old_max = float(np.max(xy[:, 0]))
                if old_max > old_min:
                    is_max = np.isclose(xy[:, 0], old_max)
                    xy[~is_max, 0] = xmin
                    xy[is_max, 0] = xmax
                else:
                    xy[:, 0] = xmin
                span.set_xy(xy)

    def _select_erase_target_slot(
        self,
        x0_axes: float,
        x1_axes: float,
        target_y_axes: float | None,
    ) -> int:
        """Pick which displayed spectrum slot to erase when multiple curves are plotted."""
        x_data = self._tensor_data.get("x")
        Y_data = self._tensor_data.get("y")
        n_specs = len(Y_data) if Y_data is not None else 0
        if n_specs <= 1 or x_data is None:
            return 0

        Y_norm = self._get_normalized_y_tensor(x_data, Y_data)
        x_shift_step, y_shift_step = self._compute_shift_steps(Y_norm=Y_norm)
        ylim = self.ax.get_ylim()
        y_tol = 0.03 * abs(float(ylim[1]) - float(ylim[0]))

        best_rank = None
        best_slot = 0

        for slot in range(n_specs):
            x_offset = (slot + 1) * x_shift_step
            y_offset = (slot + 1) * y_shift_step
            x_i = np.asarray(
                x_data[slot] if isinstance(x_data, list) else x_data, dtype=float
            )
            if len(x_i) < 2:
                continue
            y_i_plot = np.asarray(Y_norm[slot], dtype=float) + y_offset

            lo_i = min(x0_axes, x1_axes) - x_offset
            hi_i = max(x0_axes, x1_axes) - x_offset
            if hi_i < float(np.min(x_i)) or lo_i > float(np.max(x_i)):
                continue

            m_i = (x_i >= lo_i) & (x_i <= hi_i)
            if not m_i.any():
                m_i[closest_index(x_i, 0.5 * (lo_i + hi_i))] = True
            if m_i.all():
                continue

            seg_y = y_i_plot[m_i]
            valid_idx = np.where(~m_i)[0]
            erase_idx = np.where(m_i)[0]
            left_c = valid_idx[valid_idx < erase_idx[0]]
            right_c = valid_idx[valid_idx > erase_idx[-1]]
            if len(left_c) > 0 and len(right_c) > 0:
                il, ir = int(left_c[-1]), int(right_c[0])
                xl, yl = x_i[il], y_i_plot[il]
                xr, yr = x_i[ir], y_i_plot[ir]
                if xr != xl:
                    y_base = yl + ((yr - yl) / (xr - xl)) * (x_i[m_i] - xl)
                else:
                    y_base = np.full(seg_y.shape, 0.5 * (yl + yr))
            elif len(right_c) > 0:
                y_base = np.full(seg_y.shape, y_i_plot[int(right_c[0])])
            else:
                y_base = np.full(seg_y.shape, y_i_plot[int(left_c[-1])])

            if target_y_axes is not None:
                # Include baseline anchor heights so a 1-pixel spike spans base..tip
                seg_ymin = min(float(np.min(seg_y)), float(np.min(y_base)))
                seg_ymax = max(float(np.max(seg_y)), float(np.max(y_base)))
                if seg_ymin <= target_y_axes <= seg_ymax:
                    y_dist = 0.0
                else:
                    y_dist = min(
                        abs(target_y_axes - seg_ymin),
                        abs(target_y_axes - seg_ymax),
                    )
            else:
                y_dist = 0.0

            prominence = float(np.max(np.abs(seg_y - y_base)))
            y_bucket = 0.0 if y_dist <= y_tol else y_dist
            rank = (y_bucket, -prominence, slot)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_slot = slot

        return best_slot

    def _erase_on_press(self, event):
        """Record the start position of an erase drag."""
        if not self._erase_mode:
            return
        if event.inaxes != self.ax or event.button != 1:
            return
        xdata = self._event_to_clamped_xdata(event)
        if xdata is None:
            return

        self._erase_drag_start_x = xdata
        self._erase_drag_last_x = xdata
        self._erase_drag_start_y = (
            float(event.ydata) if event.ydata is not None else None
        )
        self._erase_clear_highlight()

    def _erase_on_motion(self, event):
        """Update the highlight span while the user drags."""
        if not self._erase_mode:
            return
        if self._erase_drag_start_x is None:
            return
        curr_x = self._event_to_clamped_xdata(event)
        if curr_x is None:
            return

        self._erase_drag_last_x = curr_x
        xmin = min(self._erase_drag_start_x, curr_x)
        xmax = max(self._erase_drag_start_x, curr_x)

        self._update_erase_highlight(xmin, xmax)
        self.canvas.draw_idle()

    def _erase_on_release(self, event):
        """Perform the erasure when the user releases the mouse button."""
        if not self._erase_mode:
            return
        if self._erase_drag_start_x is None:
            return
        if event.button != 1:
            self._erase_drag_start_x = None
            self._erase_drag_start_y = None
            self._erase_drag_last_x = None
            self._erase_clear_highlight()
            return

        end_x = self._event_to_clamped_xdata(event)
        if end_x is None:
            self._erase_drag_start_x = None
            self._erase_drag_start_y = None
            self._erase_drag_last_x = None
            self._erase_clear_highlight()
            return

        x0_axes = min(self._erase_drag_start_x, end_x)
        x1_axes = max(self._erase_drag_start_x, end_x)
        start_y = self._erase_drag_start_y
        end_y = (
            float(event.ydata)
            if event.inaxes == self.ax and event.ydata is not None
            else start_y
        )
        if start_y is not None and end_y is not None:
            target_y_axes = 0.5 * (start_y + end_y)
        else:
            target_y_axes = start_y if start_y is not None else end_y

        self._erase_drag_start_x = None
        self._erase_drag_start_y = None
        self._erase_drag_last_x = None
        self._erase_clear_highlight()

        if not self._tensor_data:
            return

        x_data = self._tensor_data.get("x")
        Y_data = self._tensor_data.get("y")
        if x_data is None or Y_data is None or len(Y_data) == 0:
            return

        viewer_slot = self._select_erase_target_slot(x0_axes, x1_axes, target_y_axes)
        tensor_indices = self._tensor_data.get("indices")
        md_row = (
            int(tensor_indices[viewer_slot])
            if tensor_indices is not None and viewer_slot < len(tensor_indices)
            else viewer_slot
        )

        if isinstance(x_data, list):
            if viewer_slot >= len(x_data):
                return
            x_arr = np.asarray(x_data[viewer_slot], dtype=float)
            y_orig = np.asarray(Y_data[viewer_slot], dtype=float).copy()
        else:
            x_arr = np.asarray(x_data, dtype=float)
            y_orig = np.asarray(Y_data[viewer_slot], dtype=float).copy()

        # Undo horizontal waterfall offset so screen drag maps to true wavenumbers
        x_shift_step, _ = self._compute_shift_steps()
        x_offset = (viewer_slot + 1) * x_shift_step
        x0 = x0_axes - x_offset
        x1 = x1_axes - x_offset

        is_log = (
            hasattr(self, "cbb_yscale")
            and combo_data_or_text(self.cbb_yscale) == "Log"
        )
        y_erased = erase_cosmic_ray_region(
            x_arr, y_orig, x0, x1, log_positive=is_log
        )
        if y_erased is None:
            return

        self._erase_history.append((viewer_slot, md_row, y_orig))
        self._update_erase_buttons_state()

        if isinstance(Y_data, list):
            self._tensor_data["y"][viewer_slot] = y_erased
        else:
            Y_data[viewer_slot] = y_erased

        self.cosmicRayErased.emit(md_row, y_erased)
        self._autoscale_residual_y = True
        self._plot()

    def _erase_clear_highlight(self):
        """Remove the selection highlight span from the axes."""
        if self._erase_highlight is not None:
            try:
                self._erase_highlight.remove()
            except Exception:
                pass
            self._erase_highlight = None
            self.canvas.draw_idle()

    def _erase_undo(self):
        """Undo the last erase operation and synchronize with the ViewModel."""
        if not self._erase_history:
            return

        viewer_slot, md_row, y_snapshot = self._erase_history.pop()
        self._update_erase_buttons_state()

        if not self._tensor_data:
            return

        Y_data = self._tensor_data.get("y")
        if Y_data is None:
            return

        if isinstance(Y_data, list):
            if viewer_slot < len(Y_data):
                self._tensor_data["y"][viewer_slot] = y_snapshot.copy()
        elif viewer_slot < len(Y_data):
            Y_data[viewer_slot] = y_snapshot

        self.cosmicRayErased.emit(md_row, y_snapshot)
        self._autoscale_residual_y = True
        self._plot()

    def _erase_validate(self):
        """Accept all erasures and persist them to the model."""
        self._erase_history.clear()
        self._update_erase_buttons_state()
        self.cosmicRayValidated.emit()

        self.btn_eraser.blockSignals(True)
        self.btn_eraser.setChecked(False)
        self.btn_eraser.blockSignals(False)
        self._toggle_erase_mode(False)
