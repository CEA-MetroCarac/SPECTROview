"""1D spectrum plotting, normalization, waterfall shifts, and fit overlays for SpectraViewer."""

from __future__ import annotations

import warnings

import matplotlib as mpl
import matplotlib.collections as mcoll
import matplotlib.lines as mlines
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
import matplotlib.pyplot as plt
import numpy as np
from spectroview.settings import m_settings as _m_settings

from spectroview.fit_engine.baseline import has_defined_baseline
from spectroview.fit_engine.evaluator import eval_peak_initial
from spectroview.fit_engine.noise import detect_noise_level
from spectroview.i18n import combo_data_or_text, tr
from spectroview.view.components.common.v_notification import show_notification
from spectroview.view.components.spectra_viewer.common import (
    _MockPeakModelObj,
    compute_normalized_y,
    compute_normalized_y_tensor,
    get_colors_for_palette,
    get_palette_color_choices,
    is_dark_plot_background,
)
from spectroview.viewmodel.common.spectral_utils import (
    compute_average_spectrum,
    compute_average_spectrum_minmax,
    interp_monotonic_1d,
)


class SpectraPlot1DMixin:
    """1D multi-spectrum segment building, overlays, normalization, and finalization."""

    def _compute_shift_steps(self, Y_norm=None):
        """Compute per-spectrum X and Y shift steps based on slider values and data range."""
        y_slider = self.slider_y_shift.value()  # 0–100
        x_slider = self.slider_x_shift.value()  # 0–100

        if y_slider == 0 and x_slider == 0:
            return 0.0, 0.0

        if not self._tensor_data or len(self._tensor_data["y"]) == 0:
            return 0.0, 0.0

        x = self._tensor_data["x"]
        if Y_norm is None:
            Y = self._tensor_data["y"]
            Y_norm = self._get_normalized_y_tensor(x, Y)

        if isinstance(Y_norm, list):
            y_max = max(np.max(y_arr) for y_arr in Y_norm)
            y_min = min(np.min(y_arr) for y_arr in Y_norm)
            y_range = float(y_max - y_min)
        else:
            y_range = float(np.max(Y_norm) - np.min(Y_norm))

        if isinstance(x, list):
            x_max = max(np.max(x_arr) for x_arr in x)
            x_min = min(np.min(x_arr) for x_arr in x)
            x_range = float(x_max - x_min)
        else:
            x_range = float(np.max(x) - np.min(x))

        # Map slider percentage to a fraction of the data range
        y_shift_step = (y_slider / 100.0) * y_range if y_range > 0 else 0.0
        x_shift_step = (x_slider / 100.0) * x_range if x_range > 0 else 0.0

        return x_shift_step, y_shift_step

    def _get_normalized_y_tensor(self, x, Y):
        """Apply normalization if enabled for a batch of spectra (VIEW-ONLY)."""
        if not self.btn_norm.isChecked():
            return Y

        try:
            xmin = float(self.norm_xmin.text()) if self.norm_xmin.text() else None
            xmax = float(self.norm_xmax.text()) if self.norm_xmax.text() else None
        except ValueError:
            xmin = xmax = None

        return compute_normalized_y_tensor(x, Y, xmin=xmin, xmax=xmax)

    def _get_normalized_y(self, x, y, xmin=None, xmax=None):
        """Apply normalization if enabled (VIEW-ONLY)."""
        if not self.btn_norm.isChecked():
            return y

        if xmin is None and xmax is None:
            try:
                xmin = float(self.norm_xmin.text()) if self.norm_xmin.text() else None
                xmax = float(self.norm_xmax.text()) if self.norm_xmax.text() else None
            except ValueError:
                xmin = xmax = None

        return compute_normalized_y(x, y, xmin=xmin, xmax=xmax)

    def _get_colors_for_palette(self, palette_name, count=None):
        """Return ``count`` colors sampled from a named spectrum palette."""
        return get_colors_for_palette(palette_name, count=count)

    def _get_colors_cycle(self, count=None):
        """Return colors sampled from the currently selected palette."""
        palette_name = (
            self.cbb_color_palette.currentText()
            if hasattr(self, "cbb_color_palette")
            else "DEFAULT_COLORS"
        )
        return self._get_colors_for_palette(palette_name, count)

    def _get_palette_color_choices(self, palette_name, spectrum_count=0):
        """Return the selectable swatches for a palette in the legend editor."""
        return get_palette_color_choices(palette_name, spectrum_count=spectrum_count)

    def _resolve_series_colors(self, count: int) -> list:
        """Resolve per-spectrum colors honoring explicit overrides, colorbar, and palette."""
        if self._is_legend_colorbar_active():
            param_values, _ = self._get_colorbar_values()
            _, _, colors_cycle = self._resolve_colorbar_cmap_and_norm(count, param_values)
        else:
            colors_cycle = self._get_colors_cycle(count)
        t_colors = self._tensor_data.get("colors") if self._tensor_data else None
        if t_colors is None:
            t_colors = []
        return [
            t_colors[i] if i < len(t_colors) and t_colors[i] else colors_cycle[i]
            for i in range(count)
        ]

    def _build_tensor_segments(
        self,
        x_shift_step,
        y_shift_step,
        plot_style,
        lw,
        fg_color,
        colors_cycle,
        Y_norm=None,
    ):
        """Build bulk LineCollection / scatter data for tensor-mode rendering."""
        # These lists are filled below and passed to _finalize_plot, which
        # converts them into a single LineCollection for efficient rendering.
        main_segments, main_colors = [], []
        raw_segments, raw_colors = [], []
        all_x_dots, all_y_dots, all_c_dots = [], [], []

        N = len(self._tensor_data["y"])
        x_offsets = np.arange(1, N + 1) * x_shift_step
        y_offsets = np.arange(1, N + 1) * y_shift_step

        x = self._tensor_data["x"]
        Y = self._tensor_data["y"]
        if Y_norm is None:
            Y_norm = self._get_normalized_y_tensor(x, Y)

        # Resolve each spectrum's color: use stored color if available, else cycle
        t_colors = self._tensor_data.get("colors")
        if t_colors is None:
            t_colors = []
        main_colors = [
            t_colors[i]
            if i < len(t_colors) and t_colors[i]
            else colors_cycle[i]
            for i in range(N)
        ]
        if (
            N == 1
            and self._get_active_mva_overlay() is not None
            and not (t_colors and t_colors[0])
        ):
            is_dark_bg = is_dark_plot_background(combo_data_or_text(self.cbb_theme))
            main_colors[0] = "#E6E8EC" if is_dark_bg else "#1F2937"

        # tensor_list stores ragged arrays as a Python list; tensor stores a uniform 2-D ndarray
        is_list = isinstance(Y, list)

        if plot_style == "line":
            # Build one (M×2) coordinate array per spectrum for LineCollection
            if is_list:  # Ragged case: each spectrum may have a different length
                main_segments = [
                    np.column_stack([
                        (x[i] if isinstance(x, list) else x) + x_offsets[i],
                        Y_norm[i] + y_offsets[i],
                    ])
                    for i in range(N)
                ]
            else:  # Uniform case: broadcast offset addition on the whole 2-D array at once
                Y_plot = Y_norm + y_offsets[:, None]
                X_plot = x + x_offsets[:, None]
                main_segments = [
                    np.column_stack([X_plot[i], Y_plot[i]]) for i in range(N)
                ]
        else:  # "dot" — collect all points into flat arrays for a single scatter call
            if is_list:
                for i in range(N):
                    xi = x[i] if isinstance(x, list) else x
                    all_x_dots.append(xi + x_offsets[i])
                    all_y_dots.append(Y_norm[i] + y_offsets[i])
                    all_c_dots.extend([main_colors[i]] * len(xi))
            else:
                Y_plot = Y_norm + y_offsets[:, None]
                X_plot = x + x_offsets[:, None]
                all_x_dots.append(X_plot.flatten())
                all_y_dots.append(Y_plot.flatten())
                for i in range(N):
                    all_c_dots.extend([main_colors[i]] * len(x))

        # ── Raw (unprocessed) overlay segments ──
        # x0/y0 hold the original data before baseline subtraction / normalisation.
        if self.act_raw.isChecked():
            x0 = self._tensor_data.get("x0")
            Y0 = self._tensor_data.get("y0")
            if x0 is not None and Y0 is not None:
                if isinstance(Y0, list):
                    raw_segments = [
                        np.column_stack([
                            (x0[i] if isinstance(x0, list) else x0) + x_offsets[i],
                            Y0[i] + y_offsets[i],
                        ])
                        for i in range(N)
                    ]
                else:
                    Y0_plot = Y0 + y_offsets[:, None]
                    X0_plot = x0 + x_offsets[:, None]
                    raw_segments = [
                        np.column_stack([X0_plot[i], Y0_plot[i]]) for i in range(N)
                    ]
                raw_colors = [fg_color] * N  # Raw data drawn in a neutral foreground color

        # ── Proxy legend lines ──
        # Capped by spin_max_overlays to avoid an unmanageable legend for large maps.
        # Skipped when colorbar mode replaces the discrete legend box.
        if not self._is_legend_colorbar_active():
            t_labels = self._tensor_data.get("labels", [])
            t_fnames = self._tensor_data.get("fnames", [])
            proxies = self._tensor_data.get("proxies", [])  # Spectrum objects for interactive tooltip
            for spec_idx in range(min(N, self.spin_max_legend_items.value())):
                spec_color = main_colors[spec_idx]
                # Priority: custom label > filename > generic fallback
                label_str = (
                    t_labels[spec_idx]
                    if spec_idx < len(t_labels) and t_labels[spec_idx]
                    else (
                        t_fnames[spec_idx]
                        if spec_idx < len(t_fnames)
                        else tr("Spectrum {index}", index=spec_idx + 1)
                    )
                )
                proxy_line = mlines.Line2D(
                    [], [], color=spec_color, label=label_str, lw=lw
                )  # Zero-length: invisible on plot
                if spec_idx < len(proxies):
                    proxy_line._spectrum_ref = proxies[spec_idx]  # Used by hover tooltip handler
                self.ax.add_line(proxy_line)

        # Return all collected data; _finalize_plot will render it
        return {
            "main_segments": main_segments,
            "main_colors": main_colors,
            "raw_segments": raw_segments,
            "raw_colors": raw_colors,
            "all_x_dots": all_x_dots,
            "all_y_dots": all_y_dots,
            "all_c_dots": all_c_dots,
        }

    def _get_tensor_item(self, key, spec_idx, is_tensor_list):
        """Safely retrieve a per-spectrum item from ``_tensor_data``."""
        items = self._tensor_data.get(key, [])
        if is_tensor_list:
            return items[spec_idx] if items and spec_idx < len(items) else None
        return items[spec_idx] if items is not None and len(items) > spec_idx else None

    def _compute_spectrum_residual(
        self, spec_idx, is_tensor_list, x, y_raw, active_y_base
    ):
        """Return residual array (y - y_model) for one spectrum, or None if unfitted."""
        dragging_peak = getattr(self, "_dragging_peak", None)
        dragging_this_spec = (
            dragging_peak is not None
            and dragging_peak[1].get("spec_idx", 0) == spec_idx
        )
        y_arr = np.asarray(y_raw, dtype=float)

        y_bestfit = self._get_tensor_item("y_bestfit", spec_idx, is_tensor_list)
        if y_bestfit is not None and not dragging_this_spec:
            y_bf = np.asarray(y_bestfit, dtype=float)
            if len(y_bf) == len(y_arr):
                return y_arr - y_bf

        fit_model = self._get_tensor_item("fit_models", spec_idx, is_tensor_list)
        if fit_model and fit_model.get("peak_models") and len(x) > 0:
            x_arr = np.asarray(x, dtype=float)
            y_model = np.zeros(len(x_arr), dtype=float)
            for p_model in fit_model["peak_models"].values():
                y_model += eval_peak_initial(x_arr, p_model)
            if active_y_base is not None and len(active_y_base) == len(y_arr):
                y_model += np.asarray(active_y_base, dtype=float)
            if len(y_model) == len(y_arr):
                return y_arr - y_model

        y_peaks_list = self._tensor_data.get("y_peaks", [])
        y_peaks = None
        if y_peaks_list:
            if is_tensor_list:
                y_peaks = (
                    y_peaks_list[spec_idx] if spec_idx < len(y_peaks_list) else None
                )
            elif all(p is not None and len(p) > spec_idx for p in y_peaks_list):
                y_peaks = [p[spec_idx] for p in y_peaks_list]

        if y_peaks:
            y_model = np.zeros(len(y_arr), dtype=float)
            valid = True
            for p_curve in y_peaks:
                p_arr = np.asarray(p_curve, dtype=float)
                if len(p_arr) != len(y_arr):
                    valid = False
                    break
                y_model += p_arr
            if valid:
                if active_y_base is not None and len(active_y_base) == len(y_arr):
                    y_model += np.asarray(active_y_base, dtype=float)
                return y_arr - y_model

        return None

    def _draw_tensor_overlays(
        self, x_shift_step, y_shift_step, lw, fg_color, main_colors=None
    ):
        """Draw baseline, bestfit peaks, residual, and noise overlays (tensor mode)."""
        n_specs = len(self._tensor_data.get("fnames", []))
        is_tensor_list = self._tensor_data.get("type") == "tensor_list"
        proxies = self._tensor_data.get("proxies", [])
        show_residual = (
            self.act_residual.isChecked()
            and getattr(self, "ax_residual", None) is not None
        )
        resolved_colors = None
        if show_residual and n_specs > 1:
            resolved_colors = (
                main_colors
                if main_colors is not None
                else self._resolve_series_colors(n_specs)
            )
        t_colors = self._tensor_data.get("colors") or []
        is_dark = is_dark_plot_background(combo_data_or_text(self.cbb_theme))

        for spec_idx in range(min(n_specs, self.spin_max_legend_items.value())):
            x_val = self._tensor_data.get("x")
            x = x_val[spec_idx] if isinstance(x_val, list) else x_val

            y_val = self._tensor_data.get("y")
            y_raw = y_val[spec_idx] if isinstance(y_val, list) else y_val[spec_idx]

            x_offset = (spec_idx + 1) * x_shift_step
            y_offset = (spec_idx + 1) * y_shift_step

            # Check if baseline is subtracted
            is_sub = False
            if spec_idx < len(proxies):
                is_sub = getattr(proxies[spec_idx].baseline, "is_subtracted", False)
                if isinstance(is_sub, np.ndarray):
                    is_sub = bool(is_sub.any())

            # ── Baseline curve ──
            y_base = self._get_tensor_item("y_baseline", spec_idx, is_tensor_list)
            bl_config = self._get_tensor_item(
                "baseline_config", spec_idx, is_tensor_list
            )
            bl_empty_manual = (
                isinstance(bl_config, dict)
                and bl_config.get("mode") in ("Linear", "Polynomial")
                and not has_defined_baseline(bl_config)
            )
            active_y_base = (
                y_base
                if (y_base is not None and not is_sub and not bl_empty_manual)
                else None
            )
            if active_y_base is not None:
                self.ax.plot(
                    x + x_offset,
                    active_y_base + y_offset,
                    color=fg_color,
                    ls="--",
                    lw=lw,
                    label=tr("baseline"),
                )

            # ── Baseline anchor points ──
            if bl_config and bl_config.get("points") and not is_sub:
                self._draw_tensor_baseline_points(
                    bl_config, x, y_raw, x_offset, y_offset, fg_color
                )

            # ── Peaks and Bestfit ──
            if self.btn_bestfit.isChecked():
                self._draw_tensor_bestfit(
                    spec_idx,
                    is_tensor_list,
                    x,
                    y_raw,
                    active_y_base,
                    x_offset,
                    y_offset,
                    lw,
                    fg_color,
                )

            # ── Residual (dedicated lower subplot) ──
            if show_residual:
                residual = self._compute_spectrum_residual(
                    spec_idx, is_tensor_list, x, y_raw, active_y_base
                )
                if residual is not None:
                    if n_specs == 1:
                        custom_c = t_colors[0] if t_colors and t_colors[0] else None
                        res_color = custom_c or ("#38BDF8" if is_dark else "#1F78B4")
                    else:
                        res_color = resolved_colors[spec_idx]
                    x_shifted = np.asarray(x, dtype=float) + x_offset
                    self.ax_residual.plot(
                        x_shifted,
                        residual,
                        color=res_color,
                        lw=lw,
                        zorder=2,
                    )
                    self._residual_curves_cache.append((x_shifted, residual))

            # ── Noise level ──
            if self.act_noise_level.isChecked():
                self._draw_noise_level(y_raw, spec_idx, y_offset)

        # ── MVA loading-contribution overlay (single selected spectrum) ──
        self._draw_mva_overlay(x_shift_step, y_shift_step, lw, fg_color)

    def _get_active_mva_overlay(self) -> dict | None:
        """Return the MVA overlay payload when valid for the single displayed spectrum."""
        overlay = getattr(self, "_mva_overlay", None)
        if not isinstance(overlay, dict):
            return None
        if (
            getattr(self, "_heatmap_mode", False)
            or getattr(self, "_3d_mode", False)
            or getattr(self, "_average_mode", False)
        ):
            return None
        td = getattr(self, "_tensor_data", None)
        if not isinstance(td, dict):
            return None
        fnames = td.get("fnames") or []
        if len(fnames) != 1 or overlay.get("fname") != fnames[0]:
            return None
        return overlay

    def _compute_single_norm_scale(self, x, y_raw) -> float:
        """Return the positive normalization divisor used for view-only normalization."""
        if not self.btn_norm.isChecked():
            return 1.0
        try:
            xmin = float(self.norm_xmin.text()) if self.norm_xmin.text() else None
            xmax = float(self.norm_xmax.text()) if self.norm_xmax.text() else None
        except ValueError:
            xmin = xmax = None
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y_raw, dtype=float)
        if x_arr.size == 0 or y_arr.size == 0:
            return 1.0
        if xmin is not None and xmax is not None:
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            imin = int(np.abs(x_arr - xmin).argmin())
            imax = int(np.abs(x_arr - xmax).argmin())
            lo, hi = min(imin, imax), max(imin, imax) + 1
            norm_val = float(np.max(y_arr[lo:hi])) if hi > lo else float(np.max(y_arr))
        else:
            norm_val = float(np.max(y_arr))
        if norm_val == 0.0 or not np.isfinite(norm_val):
            return 1.0
        return norm_val

    def _draw_mva_overlay(self, x_shift_step, y_shift_step, lw, fg_color) -> None:
        """Overlay MVA loading/component contributions, baseline/mean, and sum reconstruction."""
        overlay = self._get_active_mva_overlay()
        if overlay is None:
            return
        td = self._tensor_data
        x_val = td.get("x")
        y_val = td.get("y")
        x_spec = x_val[0] if isinstance(x_val, list) else x_val
        y_spec = y_val[0] if isinstance(y_val, list) else y_val[0]
        scale = self._compute_single_norm_scale(x_spec, y_spec)
        x_off = x_shift_step
        y_off = y_shift_step

        x_ov = np.asarray(overlay["x_axis"], dtype=np.float64)
        is_dark = is_dark_plot_background(combo_data_or_text(self.cbb_theme))
        sum_color = "#38BDF8" if is_dark else "#0284C7"
        base_color = "#9CA3AF" if is_dark else "#6B7280"
        method = overlay.get("method", "cls")
        fill_area = bool(overlay.get("fill_area", True))

        y_bl_raw = overlay.get("y_baseline")
        y_bl = (np.asarray(y_bl_raw, dtype=np.float64) / scale) if y_bl_raw is not None else None
        if y_bl is not None:
            self.ax.plot(
                x_ov + x_off,
                y_bl + y_off,
                lw=max(0.8, lw * 0.9),
                ls="--",
                color=base_color,
                alpha=0.85,
                zorder=2,
                label=tr("Baseline"),
            )

        y_mean_raw = overlay.get("y_mean")
        y_mean = (np.asarray(y_mean_raw, dtype=np.float64) / scale) if y_mean_raw is not None else None
        if y_mean is not None:
            self.ax.plot(
                x_ov + x_off,
                y_mean + y_off,
                lw=max(0.8, lw * 0.9),
                ls=":",
                color=base_color,
                alpha=0.75,
                zorder=2,
                label=tr("Mean"),
            )

        components = overlay.get("components") or []
        base_off = (
            y_bl
            if (overlay.get("baseline_offset_components") and y_bl is not None)
            else 0.0
        )
        if method == "pca" and any(np.any(np.asarray(c["y"]) < 0) for c in components):
            self.ax.axhline(
                y_off,
                color=base_color,
                lw=0.6,
                ls="--",
                alpha=0.45,
                zorder=1,
            )

        for comp in components:
            y_comp = np.asarray(comp["y"], dtype=np.float64) / scale
            y_curve = y_comp + base_off
            self.ax.plot(
                x_ov + x_off,
                y_curve + y_off,
                lw=max(0.85, lw * 0.95),
                color=comp["color"],
                alpha=0.92,
                zorder=3,
                label=comp["name"],
            )
            if fill_area:
                self.ax.fill_between(
                    x_ov + x_off,
                    base_off + y_off,
                    y_curve + y_off,
                    color=comp["color"],
                    alpha=0.12,
                    linewidth=0,
                    zorder=1,
                )

        y_fit_raw = overlay.get("y_fit")
        if y_fit_raw is not None:
            y_fit = np.asarray(y_fit_raw, dtype=np.float64) / scale
            sum_label = tr("Sum Fit") if method == "cls" else tr("Reconstruction")
            self.ax.plot(
                x_ov + x_off,
                y_fit + y_off,
                lw=max(1.1, lw * 1.15),
                ls="-.",
                color=sum_color,
                alpha=0.95,
                zorder=5,
                label=sum_label,
            )

        if (
            self.act_residual.isChecked()
            and getattr(self, "ax_residual", None) is not None
            and not self._residual_curves_cache
            and overlay.get("y_residual") is not None
        ):
            y_res = np.asarray(overlay["y_residual"], dtype=np.float64) / scale
            x_shifted = x_ov + x_off
            self.ax_residual.plot(
                x_shifted,
                y_res,
                color=sum_color,
                lw=max(0.8, lw * 0.9),
                zorder=2,
            )
            self._residual_curves_cache.append((x_shifted, y_res))

    def _draw_mva_readout_box(self, fg_color) -> None:
        """Render a compact color-coded MVA component readout box (LabSpec6 p.106 style)."""
        overlay = self._get_active_mva_overlay()
        if overlay is None:
            return
        is_dark = is_dark_plot_background(combo_data_or_text(self.cbb_theme))
        sum_color = "#38BDF8" if is_dark else "#0284C7"
        muted_color = "#9CA3AF" if is_dark else "#6B7280"
        method_label = str(overlay.get("method", "cls")).upper()

        children = [
            TextArea(
                method_label,
                textprops=dict(color=fg_color, fontsize=7.8, fontweight="bold"),
            )
        ]
        for comp in overlay.get("components") or []:
            children.append(
                TextArea(
                    f"{comp['name']} = {comp['score_text']}",
                    textprops=dict(color=comp["color"], fontsize=7.5),
                )
            )
        hidden_count = int(overlay.get("hidden_count", 0))
        if hidden_count > 0:
            children.append(
                TextArea(
                    tr("(+{count} more)", count=hidden_count),
                    textprops=dict(color=muted_color, fontsize=7.0, style="italic"),
                )
            )
        r2_val = overlay.get("r2", float("nan"))
        if np.isfinite(r2_val):
            children.append(
                TextArea(
                    f"R² = {r2_val:.3f}",
                    textprops=dict(color=sum_color, fontsize=7.5),
                )
            )
        err_val = overlay.get("error_pct", float("nan"))
        if np.isfinite(err_val):
            children.append(
                TextArea(
                    f"Δ(%) = {err_val:.2f}%",
                    textprops=dict(color=sum_color, fontsize=7.5),
                )
            )

        legend_inside = (
            self.btn_legend.isChecked()
            and not self._is_legend_colorbar_active()
            and not (
                getattr(self, "act_legend_outside", None)
                and self.act_legend_outside.isChecked()
            )
        )
        loc = "upper left" if legend_inside else "upper right"
        packer = VPacker(children=children, align="right", pad=0, sep=1.5)
        box = AnchoredOffsetbox(
            loc=loc,
            child=packer,
            pad=0.35,
            frameon=True,
            borderpad=0.5,
        )
        frame = box.patch
        frame.set_boxstyle("round,pad=0.35")
        frame.set_facecolor("#2B2E38" if is_dark else "#F8FAFC")
        frame.set_edgecolor("#4B5563" if is_dark else "#CBD5E1")
        frame.set_alpha(0.88)
        box.set_zorder(12)
        self.ax.add_artist(box)
        self._mva_readout_box = box

    def _draw_tensor_baseline_points(
        self, bl_config, x, y_raw, x_offset, y_offset, fg_color
    ):
        """Draw anchor-point markers for a tensor-mode baseline."""
        mode = bl_config.get("mode", "")
        if mode not in ("Linear", "Polynomial"):
            return
        pts = bl_config["points"]
        if len(pts) != 2 or len(pts[0]) == 0:
            return
        xs_arr = np.asarray(pts[0], dtype=float)
        if bl_config.get("attached", False):
            inds = [np.argmin(np.abs(x - xp)) for xp in xs_arr]
            sigma = bl_config.get("sigma", 4)
            if sigma > 0:
                from scipy.ndimage import gaussian_filter1d

                y_curve = gaussian_filter1d(y_raw, sigma=sigma)
            else:
                y_curve = y_raw
            ys_arr = np.asarray([y_curve[ind] for ind in inds], dtype=float)
            xs_arr = np.asarray([x[ind] for ind in inds], dtype=float)
        else:
            ys_arr = np.asarray(pts[1], dtype=float)
        self.ax.plot(
            xs_arr + x_offset,
            ys_arr + y_offset,
            marker="o",
            color=fg_color,
            mfc="none",
            ms=5,
            ls="none",
        )

    def _fill_peak_curve(self, x_arr, y_arr, y_base_level, color):
        """Fill the area between a peak curve and its baseline offset."""
        self.ax.fill_between(
            x_arr,
            y_base_level,
            y_arr,
            color=color,
            alpha=0.25,
            linewidth=0,
            zorder=1,
        )

    def _draw_tensor_bestfit(
        self,
        spec_idx,
        is_tensor_list,
        x,
        y_raw,
        y_base,
        x_offset,
        y_offset,
        lw,
        fg_color,
    ):
        """Draw bestfit peak curves and composite for one spectrum (tensor mode)."""
        fit_model = self._get_tensor_item("fit_models", spec_idx, is_tensor_list)

        # Retrieve individual peak curves
        y_peaks_list = self._tensor_data.get("y_peaks", [])
        y_peaks = None
        if y_peaks_list:
            if is_tensor_list:
                y_peaks = (
                    y_peaks_list[spec_idx] if spec_idx < len(y_peaks_list) else None
                )
            else:
                y_peaks = [p[spec_idx] for p in y_peaks_list]

        color_kwargs = {}
        if (
            hasattr(self, "act_bestfit_colorful")
            and not self.act_bestfit_colorful.isChecked()
        ):
            color_kwargs["color"] = fg_color

        fill_peak_area = (
            hasattr(self, "act_fill_peak_area")
            and self.act_fill_peak_area.isChecked()
        )

        if fit_model and fit_model.get("peak_models") and len(x) > 1:
            # ── High-resolution smooth curves via eval_peak_initial ──
            # Ensure we don't downsample high-res spectra by using at least 3x the original points
            n_fine_pts = max(3000, len(x) * 5)
            x_fine = np.linspace(x.min(), x.max(), n_fine_pts)
            sorted_keys = sorted(
                fit_model["peak_models"].keys(), key=lambda k: int(k)
            )
            y_base_fine = (
                interp_monotonic_1d(x_fine, x, y_base)
                if y_base is not None
                else None
            )

            y_peaks_sum_fine = np.zeros_like(x_fine)
            for i, k in enumerate(sorted_keys):
                p_model = fit_model["peak_models"][k]
                y_peak_fine = eval_peak_initial(x_fine, p_model)
                y_peaks_sum_fine += y_peak_fine
                y_peak_display = (
                    y_peak_fine + y_base_fine
                    if y_base_fine is not None
                    else y_peak_fine
                )

                curr_kwargs = dict(color_kwargs)
                if "color" not in curr_kwargs:
                    curr_kwargs["color"] = f"C{(i + 1) % 10}"

                (peak_line,) = self.ax.plot(
                    x_fine + x_offset,
                    y_peak_display + y_offset,
                    lw=(lw * 0.6),
                    **curr_kwargs,
                )

                if fill_peak_area:
                    y_fill_base = (
                        y_base_fine + y_offset
                        if y_base_fine is not None
                        else y_offset
                    )
                    self._fill_peak_curve(
                        x_fine + x_offset,
                        y_peak_display + y_offset,
                        y_fill_base,
                        peak_line.get_color(),
                    )

                peak_label = f"Peak{i + 1}"
                if "peak_labels" in fit_model and i < len(fit_model["peak_labels"]):
                    peak_label = fit_model["peak_labels"][i]

                peak_info = self._build_tensor_peak_info(
                    p_model, peak_label, int(k), spec_idx
                )
                self._fitted_lines.append((peak_line, peak_info))

                self._annotate_peak_label(
                    x_fine,
                    y_peak_fine,
                    peak_label,
                    peak_line,
                    x_offset,
                    y_offset,
                    fg_color,
                    y_display_arr=y_peak_display,
                )

            # Composite bestfit = sum(peaks) + active unsubtracted baseline
            y_fit_fine = (
                y_peaks_sum_fine + y_base_fine
                if y_base_fine is not None
                else y_peaks_sum_fine
            )
            self.ax.plot(
                x_fine + x_offset, y_fit_fine + y_offset, lw=(lw * 0.6), color=fg_color
            )

        elif y_peaks is not None:
            # ── Fallback: discrete peak curves ──
            y_base_arr = np.asarray(y_base, dtype=float) if y_base is not None else None
            for i, y_peak in enumerate(y_peaks):
                y_peak_arr = np.asarray(y_peak, dtype=float)
                y_peak_display = (
                    y_peak_arr + y_base_arr
                    if y_base_arr is not None
                    else y_peak_arr
                )
                curr_kwargs = dict(color_kwargs)
                if "color" not in curr_kwargs:
                    curr_kwargs["color"] = f"C{(i + 1) % 10}"

                (peak_line,) = self.ax.plot(
                    x + x_offset,
                    y_peak_display + y_offset,
                    lw=(lw * 0.6),
                    **curr_kwargs,
                )

                if fill_peak_area:
                    y_fill_base = (
                        y_base_arr + y_offset
                        if y_base_arr is not None
                        else y_offset
                    )
                    self._fill_peak_curve(
                        x + x_offset,
                        y_peak_display + y_offset,
                        y_fill_base,
                        peak_line.get_color(),
                    )

                peak_label = f"Peak{i + 1}"
                if (
                    fit_model
                    and "peak_labels" in fit_model
                    and i < len(fit_model["peak_labels"])
                ):
                    peak_label = fit_model["peak_labels"][i]

                if (
                    fit_model
                    and "peak_models" in fit_model
                    and str(i) in fit_model["peak_models"]
                ):
                    peak_info = self._build_tensor_peak_info(
                        fit_model["peak_models"][str(i)], peak_label, i, spec_idx
                    )
                else:
                    peak_info = {
                        "peak_label": peak_label,
                        "peak_model": None,
                        "index": i,
                        "spec_idx": spec_idx,
                    }

                self._fitted_lines.append((peak_line, peak_info))

                self._annotate_peak_label(
                    x,
                    y_peak_arr,
                    peak_label,
                    peak_line,
                    x_offset,
                    y_offset,
                    fg_color,
                    y_display_arr=y_peak_display,
                )

        # Composite bestfit curve (fallback from y_bestfit data)
        y_bestfit = self._get_tensor_item("y_bestfit", spec_idx, is_tensor_list)
        if y_bestfit is not None:
            if not (fit_model and fit_model.get("peak_models")):
                self.ax.plot(
                    x + x_offset,
                    y_bestfit + y_offset,
                    lw=(lw * 0.6),
                    color=fg_color,
                )

    def _build_tensor_peak_info(self, p_model, peak_label, index, spec_idx):
        """Build a peak-info dict from a tensor-mode peak model dictionary."""
        shape_name = list(p_model.keys())[0] if p_model else ""
        peak_info = {
            "peak_label": peak_label,
            "peak_model": (_MockPeakModelObj(shape_name) if shape_name else None),
            "index": index,
            "shape": shape_name,
            "spec_idx": spec_idx,
        }
        if shape_name:
            params = p_model[shape_name]
            for param_name, param_dict in params.items():
                if isinstance(param_dict, dict) and "value" in param_dict:
                    peak_info[param_name] = param_dict["value"]
                    if param_name == "amplitude":
                        peak_info["ampli"] = param_dict["value"]
        return peak_info

    def _annotate_peak_label(
        self,
        x_arr,
        y_arr,
        peak_label,
        peak_line,
        x_offset,
        y_offset,
        fg_color,
        y_display_arr=None,
    ):
        """Draw a text label at the peak maximum if the option is enabled."""
        if not (
            hasattr(self, "act_show_peak_label")
            and self.act_show_peak_label.isChecked()
        ):
            return
        idx = np.argmax(np.abs(y_arr))
        px = x_arr[idx]
        py_intrinsic = y_arr[idx]
        py = y_display_arr[idx] if y_display_arr is not None else py_intrinsic
        txt_color = (
            fg_color
            if not self.act_bestfit_colorful.isChecked()
            else peak_line.get_color()
        )
        self.ax.text(
            px + x_offset,
            py + y_offset,
            peak_label,
            color=txt_color,
            fontsize=9,
            ha="center",
            va="bottom" if py_intrinsic >= 0 else "top",
        )

    def _draw_noise_level(self, y_data, spec_idx, y_offset):
        """Draw a horizontal noise-level line."""
        try:
            coef_noise = _m_settings.QSettings("CEA-Leti", "SPECTROview").value(
                "fit_settings/coef_noise", 1.0, float
            )
            ampli_noise = detect_noise_level(y_data)
            noise_level = coef_noise * ampli_noise
            noise_label = (
                tr("noise ({coef}×{ampli})", coef=coef_noise, ampli=f"{ampli_noise:.1f}")
                if spec_idx == 0
                else None
            )
            self.ax.axhline(
                y=noise_level + y_offset,
                color="orange",
                ls="--",
                lw=1.0,
                alpha=0.8,
                label=noise_label,
            )
        except Exception:
            pass

    def _format_residual_axes(self, fg_color):
        """Apply reference line, labels, ticks, grid, and label alignment to stacked residual axes."""
        self.ax.set_xlabel("")
        self.ax.tick_params(axis="x", labelbottom=False)

        ax_res = self.ax_residual
        ax_res.axhline(
            0.0,
            color=fg_color,
            linestyle="--",
            linewidth=0.8,
            alpha=0.45,
            zorder=1,
        )
        ax_res.set_yscale("linear")
        ax_res.set_xlabel(self.cbb_xaxis.currentText())
        ax_res.set_ylabel(tr("Residual"))
        ax_res.tick_params(axis="x", labelbottom=True)
        ax_res.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        if self.act_grid.isChecked():
            ax_res.grid(True, linestyle="--", linewidth=0.5, color="gray")
        self.figure.align_ylabels([self.ax, ax_res])

    def _apply_residual_ylim(self, xlim=None):
        """Compute zero-inclusive linear Y-limits for the residual subplot."""
        ax_res = getattr(self, "ax_residual", None)
        if ax_res is None:
            return
        cache = getattr(self, "_residual_curves_cache", None) or []
        chunks = []
        if xlim is not None:
            lo_x, hi_x = min(float(xlim[0]), float(xlim[1])), max(
                float(xlim[0]), float(xlim[1])
            )
            for xs, rs in cache:
                mask = (xs >= lo_x) & (xs <= hi_x) & np.isfinite(rs)
                if np.any(mask):
                    chunks.append(rs[mask])
        if not chunks:
            for _xs, rs in cache:
                finite = rs[np.isfinite(rs)]
                if finite.size > 0:
                    chunks.append(finite)
        if not chunks:
            ax_res.set_ylim(-1.0, 1.0)
            return

        vals = np.concatenate(chunks)
        r_min = float(np.min(vals))
        r_max = float(np.max(vals))
        max_abs = max(abs(r_min), abs(r_max))
        if max_abs == 0.0:
            ax_res.set_ylim(-1.0, 1.0)
            return

        lo_core = min(r_min, -0.15 * max_abs)
        hi_core = max(r_max, 0.15 * max_abs)
        span = hi_core - lo_core
        pad = 0.10 * span
        ax_res.set_ylim(lo_core - pad, hi_core + pad)

    def _finalize_plot(
        self,
        segments,
        plot_style,
        lw,
        dot_size,
        fg_color,
        xlim,
        ylim,
        is_default,
        res_ylim=None,
    ):
        """Render bulk collections, then apply legend, grid, axes labels, and limits."""
        main_segments = segments["main_segments"]
        main_colors = segments["main_colors"]
        raw_segments = segments["raw_segments"]
        raw_colors = segments["raw_colors"]
        all_x_dots = segments["all_x_dots"]
        all_y_dots = segments["all_y_dots"]
        all_c_dots = segments["all_c_dots"]

        # ── Render Bulk Collections ──
        if plot_style == "dot" and all_x_dots:
            self.ax.scatter(
                np.concatenate(all_x_dots),
                np.concatenate(all_y_dots),
                s=dot_size,
                c=all_c_dots,
                marker="o",
                edgecolors="none",
            )
            all_points = np.column_stack(
                [np.concatenate(all_x_dots), np.concatenate(all_y_dots)]
            )
            self.ax.update_datalim(all_points)
        elif main_segments:
            lc = mcoll.LineCollection(
                main_segments, colors=main_colors, linewidths=lw
            )
            self.ax.add_collection(lc)
            all_points = np.vstack(main_segments)
            self.ax.update_datalim(all_points)

        if raw_segments:
            lc_raw = mcoll.LineCollection(
                raw_segments, colors=raw_colors, linewidths=0.8, alpha=0.8
            )
            self.ax.add_collection(lc_raw)
            raw_points = np.vstack(raw_segments)
            self.ax.update_datalim(raw_points)

        self.ax.autoscale_view()

        # ── Legend / axes / grid ──
        self._legend_obj = None
        self._legend_bbox = None
        if self.btn_legend.isChecked():
            if self._is_legend_colorbar_active():
                param_values, cbar_label = self._get_colorbar_values()
                cmap, norm, _ = self._resolve_colorbar_cmap_and_norm(
                    len(self._tensor_data.get("y", [])), param_values
                )
                sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                cbar_axes = (
                    [self.ax, self.ax_residual]
                    if getattr(self, "ax_residual", None) is not None
                    else self.ax
                )
                cbar = self.figure.colorbar(sm, ax=cbar_axes)
                cbar.set_label(cbar_label, color=fg_color)
                cbar.ax.tick_params(colors=fg_color)
                self._heatmap_colorbar = cbar
            else:
                handles, labels = self.ax.get_legend_handles_labels()
                max_items = self.spin_max_legend_items.value()
                if (
                    getattr(self, "act_legend_outside", None)
                    and self.act_legend_outside.isChecked()
                ):
                    legend = self.ax.legend(
                        handles[:max_items],
                        labels[:max_items],
                        loc="center left",
                        bbox_to_anchor=(1.02, 0.5),
                    )
                else:
                    legend = self.ax.legend(
                        handles[:max_items], labels[:max_items], loc="upper right"
                    )
                self._make_legend_pickable(legend)

        self._draw_mva_readout_box(fg_color)

        if self.act_grid.isChecked():
            self.ax.grid(True, linestyle="--", linewidth=0.5, color="gray")

        self.ax.set_ylabel(self.cbb_yaxis.currentText())
        if getattr(self, "ax_residual", None) is not None:
            self._format_residual_axes(fg_color)
        else:
            self.ax.set_xlabel(self.cbb_xaxis.currentText())
            self.ax.tick_params(axis="x", labelbottom=True)
        is_log = combo_data_or_text(self.cbb_yscale) == "Log"
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*Attempt to set non-positive .*lim on a log-scaled axis.*",
                category=UserWarning,
            )
            if is_log:
                cur_lo, cur_hi = self.ax.get_ylim()
                if cur_hi > 0 and cur_lo <= 0:
                    self.ax.set_ylim(max(cur_lo, min(cur_hi * 1e-4, 1e-9)), cur_hi)
            self.ax.set_yscale("log" if is_log else "linear")

            if not is_default:
                self.ax.set_xlim(xlim)
                if is_log:
                    if ylim[1] > 0:
                        lo = ylim[0] if ylim[0] > 0 else min(ylim[1] * 1e-4, 1e-9)
                        self.ax.set_ylim(lo, ylim[1])
                else:
                    self.ax.set_ylim(ylim)

        if getattr(self, "ax_residual", None) is not None:
            if (
                is_default
                or getattr(self, "_autoscale_residual_y", False)
                or res_ylim is None
            ):
                self._apply_residual_ylim(xlim=self.ax.get_xlim())
            else:
                self.ax_residual.set_ylim(res_ylim)
            self._autoscale_residual_y = False

        # ── Render active spectral range selectors ──
        if hasattr(self, "range_manager") and self.ax is not None:
            self.range_manager.render(self.ax)

        self.canvas.draw_idle()

    def _plot_average(self):
        """Render the point-by-point arithmetic mean of currently selected spectra."""
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        is_default = getattr(self, "_force_autoscale", False) or (
            xlim == (0.0, 1.0) and ylim == (0.0, 1.0)
        )
        fg_color = plt.rcParams.get("axes.labelcolor", "black")

        self.ax.clear()
        self._erase_highlight = None
        self._remove_heatmap_colorbar()
        self._fitted_lines.clear()
        self._legend_obj = None
        self._legend_bbox = None

        x_avg, y_avg, y_min, y_max, n_spectra, err = compute_average_spectrum_minmax(
            self._tensor_data.get("x"), self._tensor_data.get("y")
        )
        if err is not None or x_avg is None or y_avg is None:
            self._last_average_stats = None
            self.lbl_r2.setText("R²=0")
            self.lbl_noise.setText(tr("Noise={value}", value="0"))
            if err in ("incompatible_axes", "incompatible_dimensions"):
                msg = tr(
                    "Cannot average spectra: incompatible spectral axes or dimensions"
                )
                self.ax.set_title(msg, color=fg_color)
                err_sig = (err, tuple(self._tensor_data.get("fnames", []) or ()))
                if getattr(self, "_last_avg_error_sig", None) != err_sig:
                    self._last_avg_error_sig = err_sig
                    show_notification(msg, notification_type="warning")
            self.ax.set_xlabel(self.cbb_xaxis.currentText())
            self.ax.set_ylabel(self.cbb_yaxis.currentText())
            if self.act_grid.isChecked():
                self.ax.grid(True, linestyle="--", linewidth=0.5, color="gray")
            self.canvas.draw_idle()
            return

        self._last_avg_error_sig = None
        self._last_average_stats = (x_avg, y_avg, y_min, y_max, n_spectra)
        self.lbl_r2.setText("R²=0")
        try:
            coef_noise = _m_settings.QSettings("CEA-Leti", "SPECTROview").value(
                "fit_settings/coef_noise", 1.0, float
            )
            noise_val = coef_noise * detect_noise_level(y_avg)
            self.lbl_noise.setText(tr("Noise={value}", value=f"{noise_val:.1f}"))
        except Exception:
            self.lbl_noise.setText(tr("Noise={value}", value="0"))

        if self.btn_norm.isChecked():
            try:
                xmin = float(self.norm_xmin.text()) if self.norm_xmin.text() else None
                xmax = float(self.norm_xmax.text()) if self.norm_xmax.text() else None
            except ValueError:
                xmin = xmax = None
            if xmin is not None and xmax is not None:
                if xmin > xmax:
                    xmin, xmax = xmax, xmin
                imin = int(np.abs(x_avg - xmin).argmin())
                imax = int(np.abs(x_avg - xmax).argmin())
                idx_start, idx_end = min(imin, imax), max(imin, imax) + 1
                norm_val = (
                    float(np.max(y_avg[idx_start:idx_end]))
                    if idx_end > idx_start
                    else float(np.max(y_avg))
                )
            else:
                norm_val = float(np.max(y_avg))
            if norm_val != 0.0 and np.isfinite(norm_val):
                scale = 1.0 / norm_val
                y_plot = y_avg * scale
                s_min = y_min * scale
                s_max = y_max * scale
                y_lower_plot = np.minimum(s_min, s_max)
                y_upper_plot = np.maximum(s_min, s_max)
            else:
                y_plot = y_avg
                y_lower_plot = y_min
                y_upper_plot = y_max
        else:
            y_plot = y_avg
            y_lower_plot = y_min
            y_upper_plot = y_max

        is_log = combo_data_or_text(self.cbb_yscale) == "Log"
        if is_log:
            pos = y_plot[np.isfinite(y_plot) & (y_plot > 0)]
            log_floor = max(float(np.min(pos)) * 0.1, 1e-9) if pos.size > 0 else 1e-9
            y_upper_draw = np.maximum(y_upper_plot, log_floor)
            y_lower_draw = np.maximum(y_lower_plot, log_floor)
        else:
            y_upper_draw = y_upper_plot
            y_lower_draw = y_lower_plot

        is_dark_plot = is_dark_plot_background(combo_data_or_text(self.cbb_theme))
        avg_color = "#38BDF8" if is_dark_plot else "#0066CC"
        base_lw = self.spin_lw.value()
        avg_lw = max(base_lw * 1.8, 1.5)
        avg_dot_size = max(self.spin_dotsize.value() * 1.5, 4.5)
        avg_label = tr("Average Spectrum (n={count})", count=n_spectra)
        plot_style = combo_data_or_text(self.cbb_plotstyle)

        if plot_style == "dot":
            self.ax.scatter(
                x_avg,
                y_plot,
                s=avg_dot_size,
                c=avg_color,
                marker="o",
                edgecolors="none",
                label=avg_label,
                zorder=4,
            )
            self.ax.update_datalim(np.column_stack([x_avg, y_plot]))
        else:
            self.ax.plot(
                x_avg, y_plot, color=avg_color, lw=avg_lw, label=avg_label, zorder=4
            )

        show_envelope = (
            not hasattr(self, "act_average_envelope")
            or self.act_average_envelope.isChecked()
        )
        if show_envelope and n_spectra >= 2 and y_min is not None and y_max is not None:
            self.ax.fill_between(
                x_avg,
                y_lower_draw,
                y_upper_draw,
                color=avg_color,
                alpha=0.20,
                linewidth=0,
                label=tr("Min–Max envelope"),
                zorder=2,
            )
            for y_contour in (y_upper_draw, y_lower_draw):
                self.ax.plot(
                    x_avg,
                    y_contour,
                    color=avg_color,
                    lw=0.75,
                    ls="-",
                    alpha=0.85,
                    zorder=3,
                )

        if self.act_raw.isChecked():
            x0_avg, y0_avg, _, err0 = compute_average_spectrum(
                self._tensor_data.get("x0"), self._tensor_data.get("y0")
            )
            if err0 is None and x0_avg is not None and y0_avg is not None:
                y0_plot = self._get_normalized_y(x0_avg, y0_avg)
                self.ax.plot(
                    x0_avg,
                    y0_plot,
                    color=fg_color,
                    lw=0.8,
                    alpha=0.8,
                    label=tr("Raw average"),
                    zorder=1,
                )

        if self.act_noise_level.isChecked() and not self.btn_norm.isChecked():
            self._draw_noise_level(y_avg, 0, 0.0)

        self.ax.autoscale_view()

        if getattr(self, "_avg_show_legend", True):
            handles, labels = self.ax.get_legend_handles_labels()
            if handles:
                if (
                    getattr(self, "act_legend_outside", None)
                    and self.act_legend_outside.isChecked()
                ):
                    self.ax.legend(
                        handles,
                        labels,
                        loc="center left",
                        bbox_to_anchor=(1.02, 0.5),
                    )
                else:
                    self.ax.legend(handles, labels, loc="upper right")

        if self.act_grid.isChecked():
            self.ax.grid(True, linestyle="--", linewidth=0.5, color="gray")

        self.ax.set_xlabel(self.cbb_xaxis.currentText())
        self.ax.set_ylabel(self.cbb_yaxis.currentText())
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*Attempt to set non-positive .*lim on a log-scaled axis.*",
                category=UserWarning,
            )
            if is_log:
                cur_lo, cur_hi = self.ax.get_ylim()
                if cur_hi > 0 and cur_lo <= 0:
                    self.ax.set_ylim(max(cur_lo, min(cur_hi * 1e-4, 1e-9)), cur_hi)
            self.ax.set_yscale("log" if is_log else "linear")

            if not is_default:
                self.ax.set_xlim(xlim)
                if is_log:
                    if ylim[1] > 0:
                        lo = ylim[0] if ylim[0] > 0 else min(ylim[1] * 1e-4, 1e-9)
                        self.ax.set_ylim(lo, ylim[1])
                else:
                    self.ax.set_ylim(ylim)

        if hasattr(self, "range_manager") and self.ax is not None:
            self.range_manager.render(self.ax)

        self.canvas.draw_idle()

    def _update_r2_display(self):
        """Display R² value and noise level from the first selected spectrum."""
        if not self._tensor_data:
            self.lbl_r2.setText("R²=0")
            self.lbl_noise.setText(tr("Noise={value}", value="0"))
            return

        r2_vals = self._tensor_data.get("fit_r2")
        y_vals = self._tensor_data.get("y")
        if r2_vals is not None and len(r2_vals) > 0 and r2_vals[0] is not None:
            r2 = r2_vals[0]
            self.lbl_r2.setText(f"R²={r2:.3f}" if r2 > 0 else "R²=0")
        else:
            self.lbl_r2.setText("R²=0")

        if y_vals is not None and len(y_vals) > 0:
            y0 = y_vals[0]
            try:
                coef_noise = _m_settings.QSettings("CEA-Leti", "SPECTROview").value(
                    "fit_settings/coef_noise", 1.0, float
                )
                noise = detect_noise_level(y0)
                noise_val = coef_noise * noise
                self.lbl_noise.setText(tr("Noise={value}", value=f"{noise_val:.1f}"))
            except Exception:
                self.lbl_noise.setText(tr("Noise={value}", value="0"))
