"""Preprocessing, baseline, spectral range, and cosmic-ray mixin for VMWorkspaceSpectra."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from spectroview.fit_engine.baseline import (
    eval_baseline_batch,
    get_active_baseline,
    has_defined_baseline,
)
from spectroview.i18n import tr
from spectroview.viewmodel.common.spectral_utils import (
    closest_index,
    fano_display_amplitude,
    fano_internal_amplitude,
)


class SpectraPreprocessingMixin:
    """Preprocessing operations (X/Y corrections, ROI cropping, baseline, cosmic-ray removal)."""

    def _snapshot_net_reference(self, md) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Snapshot the active spectrum row and its unsubtracted baseline before a baseline edit."""
        if (
            md is None
            or not md.fit_model
            or not md.fit_model.get("peak_models")
            or md.y_matrix is None
        ):
            return None, None
        spec_idx = self._get_selected_spec_index(md)
        y_row = np.asarray(md.y_matrix[spec_idx], dtype=np.float64).copy()
        bl_row = get_active_baseline(md, spec_idx)
        bl_copy = np.asarray(bl_row, dtype=np.float64).copy() if bl_row is not None else None
        return y_row, bl_copy

    def _sync_peaks_after_baseline_change(self, md, y_before_row, bl_before_row):
        """Adjust free peak amplitudes and refresh peak previews after a baseline change."""
        if md is None or not md.fit_model or not md.fit_model.get("peak_models"):
            return
        spec_idx = self._get_selected_spec_index(md)
        if md.has_fit_results():
            self._update_fit_model_from_params(md, spec_idx)
        self._clear_fit_state(md)

        x_arr = md.x_axis
        y_after_row = np.asarray(md.y_matrix[spec_idx], dtype=np.float64)
        bl_after_row = get_active_baseline(md, spec_idx)

        if (
            y_before_row is not None
            and len(y_before_row) == len(y_after_row)
            and x_arr is not None
            and len(x_arr) > 0
        ):
            for pdict in md.fit_model["peak_models"].values():
                shape = list(pdict.keys())[0]
                params = pdict[shape]
                if "x0" not in params or "ampli" not in params:
                    continue
                ampli_dict = params["ampli"]
                if not bool(ampli_dict.get("vary", True)):
                    continue
                expr = ampli_dict.get("expr")
                if expr is not None and str(expr).strip() not in ("", "None", "none"):
                    continue

                idx = closest_index(x_arr, float(params["x0"]["value"]))
                b_old = (
                    float(bl_before_row[idx])
                    if (bl_before_row is not None and idx < len(bl_before_row))
                    else 0.0
                )
                b_new = (
                    float(bl_after_row[idx])
                    if (bl_after_row is not None and idx < len(bl_after_row))
                    else 0.0
                )
                delta_net = (
                    float(y_after_row[idx]) - float(y_before_row[idx])
                ) + (b_old - b_new)
                if abs(delta_net) <= 1e-12:
                    continue

                q_val = 50.0
                if shape == "Fano":
                    q_val = float(params.get("q", {}).get("value", 50.0))
                    curr_h = fano_display_amplitude(
                        float(ampli_dict.get("value", 0.0)), q_val
                    )
                else:
                    curr_h = float(ampli_dict.get("value", 0.0))

                if curr_h <= 1e-9:
                    new_h = max(float(y_after_row[idx]) - b_new, 1e-10)
                else:
                    new_h = max(curr_h + delta_net, 1e-10)

                new_ampli = (
                    fano_internal_amplitude(new_h, q_val)
                    if shape == "Fano"
                    else new_h
                )
                pmin = ampli_dict.get("min")
                pmax = ampli_dict.get("max")
                if pmin is not None:
                    new_ampli = max(new_ampli, float(pmin))
                if (
                    pmax is not None
                    and np.isfinite(float(pmax))
                    and new_ampli > float(pmax)
                ):
                    ampli_dict["max"] = max(float(pmax), new_ampli * 1e6)
                ampli_dict["value"] = float(new_ampli)

        self._reconstruct_y_peaks(md)

    @staticmethod
    def _reset_mapdata_arrays(md):
        """Reset x/Y to their raw x0/Y0, and clear baseline + peak-curve state.

        Shared by reinit_spectra(), apply_spectral_range(), and
        _apply_fit_model_to_mapdata()'s "clean reset" branch. Each caller
        still owns the fields it deliberately doesn't clear here (fit_model,
        range_min/max, colors/labels) since they either want to preserve
        them or are about to repopulate them right afterward.
        """
        if md.x0 is not None:
            md.x = md.x0.copy()
        if md.Y0 is not None:
            md.Y = md.Y0.copy()
        md.baseline_config = None
        md.Y_baseline = None
        md.peak_params = None
        md.Y_peaks = None
        md.Y_bestfit = None
        md.is_baseline_subtracted = False

    def _get_pending_cosmic_ray_backup(self) -> dict:
        """Return lazily initialized dict tracking unvalidated cosmic-ray edits."""
        backup = getattr(self, "_pending_cosmic_ray_backup", None)
        if backup is None:
            backup = {}
            self._pending_cosmic_ray_backup = backup
        return backup

    def _resolve_cosmic_ray_target(self, md_row: int):
        """Resolve ``(MapData, local_row)`` for an interactive cosmic-ray edit.

        In Maps workspace, ``md_row`` indexes directly into the active map's
        ``MapData``. In Spectra workspace (where each selected spectrum is a
        1-row ``MapData``), ``md_row`` is the slot index into selected spectra.
        """
        md = self._get_interactive_map_data()
        if md is None:
            return None, 0
        if 0 <= md_row < md.n_spectra:
            return md, md_row
        selected = self._get_selected_spectra()
        if 0 <= md_row < len(selected):
            alt_md = self.store.get_map_data(selected[md_row])
            if alt_md is not None and alt_md.n_spectra > 0:
                return alt_md, 0
        return None, 0

    def apply_cosmic_ray_erase(self, md_row: int, modified_y):
        """Update the processed spectrum array with the interactively erased data.

        Called on every completed drag-erase (and undo) so the model stays in
        sync with the viewer's live preview while keeping raw ``Y0`` untouched
        until ``validate_cosmic_ray_erase()`` commits the net delta.
        """
        md, local_row = self._resolve_cosmic_ray_target(md_row)
        if md is None:
            return

        y_arr = np.asarray(modified_y, dtype=np.float32)
        base_matrix = md.Y if md.Y is not None else md.Y0
        if (
            base_matrix is None
            or local_row >= base_matrix.shape[0]
            or y_arr.shape != base_matrix[local_row].shape
        ):
            return

        backup = self._get_pending_cosmic_ray_backup()
        key = (md.name, local_row)
        if key not in backup:
            orig_bl = (
                md.Y_baseline[local_row].copy()
                if md.Y_baseline is not None and local_row < md.Y_baseline.shape[0]
                else None
            )
            backup[key] = {
                "had_y": md.Y is not None,
                "orig_y_row": base_matrix[local_row].copy(),
                "orig_baseline_row": orig_bl,
            }

        if md.Y is None:
            md.Y = md.Y0.copy()

        md.Y[local_row] = y_arr
        md.touch()

        is_sub = getattr(md, "is_baseline_subtracted", False)
        is_sub_any = is_sub.any() if isinstance(is_sub, np.ndarray) else bool(is_sub)
        if has_defined_baseline(md.baseline_config) and not is_sub_any:
            md.Y_baseline = eval_baseline_batch(
                md.x_axis, md.y_matrix, md.baseline_config
            )

    def cancel_cosmic_ray_erase(self):
        """Roll back all unvalidated cosmic-ray erasures to their pre-erase state."""
        backup = getattr(self, "_pending_cosmic_ray_backup", None)
        if not backup:
            return

        touched_mds = {}
        for (md_name, local_row), info in list(backup.items()):
            md = self.store.get_map_data(md_name)
            if md is None or md.Y is None:
                continue
            if local_row < md.Y.shape[0] and info["orig_y_row"].shape == md.Y[local_row].shape:
                md.Y[local_row] = info["orig_y_row"]
                md.touch()
            if (
                info["orig_baseline_row"] is not None
                and md.Y_baseline is not None
                and local_row < md.Y_baseline.shape[0]
                and info["orig_baseline_row"].shape == md.Y_baseline[local_row].shape
            ):
                md.Y_baseline[local_row] = info["orig_baseline_row"]
            touched_mds.setdefault(md_name, []).append(info["had_y"])

        for md_name, had_y_flags in touched_mds.items():
            md = self.store.get_map_data(md_name)
            if (
                md is not None
                and not any(had_y_flags)
                and md.x is None
                and md.Y is not None
                and md.Y0 is not None
                and np.array_equal(md.Y, md.Y0)
            ):
                md.Y = None

        backup.clear()

    def validate_cosmic_ray_erase(self):
        """Permanently commit cosmic-ray erasures to both ``Y`` and ``Y0``.

        Applies only the per-sample intensity delta ``Y[row] - orig_Y[row]`` at
        the exact corresponding wavenumber indices in ``Y0[row]`` in-place, so
        cropped ROIs, baseline-subtracted spectra, untouched map rows, and
        buffer-sharing map DataFrames remain completely intact.
        """
        backup = getattr(self, "_pending_cosmic_ray_backup", None)
        if backup:
            for (md_name, local_row), info in list(backup.items()):
                md = self.store.get_map_data(md_name)
                if (
                    md is None
                    or md.Y is None
                    or md.Y0 is None
                    or local_row >= md.Y.shape[0]
                ):
                    continue
                curr_row = md.Y[local_row]
                orig_row = info["orig_y_row"]
                if curr_row.shape != orig_row.shape:
                    continue

                delta = curr_row - orig_row
                changed = delta != 0.0
                if not np.any(changed):
                    if (
                        not info["had_y"]
                        and md.x is None
                        and np.array_equal(md.Y, md.Y0)
                    ):
                        md.Y = None
                    continue

                if md.Y.shape[1] == md.Y0.shape[1] and (
                    md.x is None or np.array_equal(md.x, md.x0)
                ):
                    md.Y0[local_row, changed] += delta[changed]
                elif md.x is not None and len(md.x) == curr_row.shape[0]:
                    raw_idx = np.array(
                        [closest_index(md.x0, xv) for xv in md.x[changed]], dtype=int
                    )
                    md.Y0[local_row, raw_idx] += delta[changed]
                md.touch()

                is_sub = getattr(md, "is_baseline_subtracted", False)
                is_sub_any = (
                    is_sub.any() if isinstance(is_sub, np.ndarray) else bool(is_sub)
                )
                if has_defined_baseline(md.baseline_config) and not is_sub_any:
                    md.Y_baseline = eval_baseline_batch(
                        md.x_axis, md.y_matrix, md.baseline_config
                    )
            backup.clear()
        else:
            md = self._get_interactive_map_data()
            if md is None:
                return
            if md.Y is not None and md.Y0 is not None:
                is_sub = getattr(md, "is_baseline_subtracted", False)
                is_sub_any = (
                    is_sub.any() if isinstance(is_sub, np.ndarray) else bool(is_sub)
                )
                if not is_sub_any:
                    if md.Y.shape == md.Y0.shape:
                        md.Y0[:] = md.Y
                        md.touch()
                    elif md.x is not None and md.Y.shape[1] == len(md.x):
                        raw_idx = np.array(
                            [closest_index(md.x0, xv) for xv in md.x], dtype=int
                        )
                        md.Y0[:, raw_idx] = md.Y
                        md.touch()

        self.notify.emit(tr("Cosmic ray erasure validated and saved."))
        self._emit_selected_spectra()

    def add_baseline_point(self, x: float, y: float):
        """Add an anchor point to the current spectrum's baseline and re-evaluate."""
        md = self._get_interactive_map_data()
        if not md:
            return

        is_sub = getattr(md, "is_baseline_subtracted", False)
        is_sub_any = is_sub.any() if isinstance(is_sub, np.ndarray) else bool(is_sub)
        if is_sub_any:
            self.notify.emit(tr("Baseline already subtracted. Please reinit first."))
            return

        y_before, bl_before = self._snapshot_net_reference(md)

        if md.baseline_config is None:
            # Use current settings if available, else default
            attached = True
            mode = "Linear"
            if hasattr(self, "_baseline_settings") and self._baseline_settings:
                attached = bool(self._baseline_settings.get("attached", True))
                mode = self._baseline_settings.get("mode", "Linear")
            md.baseline_config = {"points": [[], []], "mode": mode, "attached": attached}

        pts = md.baseline_config.get("points", [[], []])
        if not pts or len(pts) < 2:
            pts = [[], []]
            md.baseline_config["points"] = pts

        pts[0].append(x)
        pts[1].append(y)

        # Sort by x
        sorted_pts = sorted(zip(pts[0], pts[1]))
        md.baseline_config["points"] = (
            [list(t) for t in zip(*sorted_pts)] if sorted_pts else [[], []]
        )

        # Dynamically evaluate the baseline curve
        x_arr = md.x_axis
        y_arr = md.y_matrix
        md.Y_baseline = (
            eval_baseline_batch(x_arr, y_arr, md.baseline_config)
            if has_defined_baseline(md.baseline_config)
            else None
        )
        self._sync_peaks_after_baseline_change(md, y_before, bl_before)

        self._emit_selected_spectra()

    def remove_baseline_point(self, x: float):
        """Remove the baseline anchor point closest to *x* and re-evaluate."""
        md = self._get_interactive_map_data()
        if not md or not md.baseline_config:
            return

        pts = md.baseline_config.get("points", [[], []])
        if not pts or not pts[0]:
            return

        y_before, bl_before = self._snapshot_net_reference(md)

        xs, ys = pts[0], pts[1]
        idx = min(range(len(xs)), key=lambda i: abs(xs[i] - x))
        xs.pop(idx)
        ys.pop(idx)

        md.baseline_config["points"] = [xs, ys]

        # Dynamically evaluate the baseline curve
        x_arr = md.x_axis
        y_arr = md.y_matrix
        md.Y_baseline = (
            eval_baseline_batch(x_arr, y_arr, md.baseline_config)
            if has_defined_baseline(md.baseline_config)
            else None
        )
        self._sync_peaks_after_baseline_change(md, y_before, bl_before)

        self._emit_selected_spectra()

    def apply_x_correction(self, measured_peak: float):
        """Shift X-axis so *measured_peak* aligns with the 520.7 cm^-1 Si reference."""
        if not self.selected_fnames:
            self.notify.emit(tr("No spectrum selected."))
            return

        fnames = self._get_selected_spectra()
        si_ref = 520.7
        delta_x = si_ref - measured_peak

        mds = self._get_unique_map_data(fnames)
        for md in mds:
            prev_delta = md.xcorrection_value
            if prev_delta != 0.0:
                if md.x is not None:
                    md.x = md.x - prev_delta
                md.x0 = md.x0 - prev_delta

            if md.x is not None:
                md.x = md.x + delta_x
            md.x0 = md.x0 + delta_x
            md.xcorrection_value = delta_x

            if "xcorrection_value" in md.map_metadata:
                del md.map_metadata["xcorrection_value"]

        # Trigger plot refresh
        self.show_xcorrection_value.emit(mds[0].xcorrection_value)
        self._emit_selected_spectra()

    def undo_x_correction(self):
        """Undo X-axis correction for selected spectra."""
        if not self.selected_fnames:
            self.notify.emit(tr("No spectrum selected."))
            return

        fnames = self._get_selected_spectra()

        for md in self._get_unique_map_data(fnames):
            delta = md.xcorrection_value
            if delta != 0.0:
                if md.x is not None:
                    md.x = md.x - delta
                md.x0 = md.x0 - delta
                md.xcorrection_value = 0.0

            if "xcorrection_value" in md.map_metadata:
                del md.map_metadata["xcorrection_value"]

        self.show_xcorrection_value.emit(0.0)
        self._emit_selected_spectra()

    def apply_y_normalization(self, norm_factor: float, apply_all: bool = False):
        """Apply intensity normalization for selected spectra."""
        fnames = (
            self._get_active_spectra() if apply_all else self._get_selected_spectra()
        )

        for md in self._get_unique_map_data(fnames):
            # Undo existing normalization if there is one
            if (
                getattr(md, "intensity_norm_factor", 1.0) != 1.0
                and getattr(md, "intensity_norm_factor", 1.0) != 0
            ):
                if md.Y is not None:
                    md.Y = (md.Y * md.intensity_norm_factor).astype(np.float32, copy=False)
                if md.Y0 is not None:
                    md.Y0 = (md.Y0 * md.intensity_norm_factor).astype(np.float32, copy=False)

            # Apply new normalization (divide by factor)
            md.intensity_norm_factor = norm_factor
            if norm_factor != 0:
                if md.Y is not None:
                    md.Y = (md.Y / norm_factor).astype(np.float32, copy=False)
                if md.Y0 is not None:
                    md.Y0 = (md.Y0 / norm_factor).astype(np.float32, copy=False)

        self._emit_selected_spectra()

    def undo_y_normalization(self, apply_all: bool = False):
        """Undo intensity normalization for selected spectra."""
        fnames = (
            self._get_active_spectra() if apply_all else self._get_selected_spectra()
        )

        for md in self._get_unique_map_data(fnames):
            if (
                getattr(md, "intensity_norm_factor", 1.0) != 1.0
                and getattr(md, "intensity_norm_factor", 1.0) != 0
            ):
                if md.Y is not None:
                    md.Y = (md.Y * md.intensity_norm_factor).astype(np.float32, copy=False)
                if md.Y0 is not None:
                    md.Y0 = (md.Y0 * md.intensity_norm_factor).astype(np.float32, copy=False)
                md.intensity_norm_factor = 1.0

        self._emit_selected_spectra()

    def reinit_spectra(self, apply_all: bool = False):
        """Reinitialize spectra to original data."""
        mds = self._get_target_mds(apply_all)
        if not mds:
            if not apply_all:
                self.notify.emit(tr("No spectrum selected."))
            return

        if getattr(self, "_pending_cosmic_ray_backup", None):
            self._pending_cosmic_ray_backup.clear()

        for md in mds:
            self._reset_mapdata_arrays(md)
            md.fit_model = None
            md.range_min = None
            md.range_max = None
            md.colors = [None] * len(md.fnames)
            md.labels = [None] * len(md.fnames)

            self._on_map_data_changed(md, "reinit_spectra")

        self._post_bulk_action(apply_all, "reinit_spectra")

    def apply_spectral_range(self, xmin: float, xmax: float, apply_all: bool):
        """Crop spectra to the [xmin, xmax] wavenumber interval."""
        mds = self._get_target_mds(apply_all)
        if not mds:
            if not apply_all:
                self.notify.emit(tr("No spectrum selected."))
            return

        if getattr(self, "_pending_cosmic_ray_backup", None):
            self.cancel_cosmic_ray_erase()

        if xmin > xmax:
            xmin, xmax = xmax, xmin

        for md in mds:
            # 1) Reinit completely to avoid dimension mismatches if previously cropped with baseline/peaks
            self._reset_mapdata_arrays(md)
            md.fit_model = None

            # 2) Perform crop
            if md.x is None:
                curr_x = md.x0
                curr_y = md.Y0
            else:
                curr_x = md.x
                curr_y = md.Y

            i_min = closest_index(curr_x, xmin)
            i_max = closest_index(curr_x, xmax)
            if i_min > i_max:
                i_min, i_max = i_max, i_min

            md.x = curr_x[i_min : i_max + 1].copy()
            md.Y = curr_y[:, i_min : i_max + 1].copy()
            md.range_min = float(md.x[0])
            md.range_max = float(md.x[-1])
            self._on_map_data_changed(md, "apply_spectral_range")

        self._post_bulk_action(apply_all, "apply_spectral_range")

    def copy_baseline(self) -> bool:
        """Copy baseline configuration of the primary selected spectrum."""
        if not self.selected_fnames:
            self.notify.emit(tr("No spectrum selected."))
            return False

        md = self._get_primary_selected_map_data()
        if not (md and md.baseline_config):
            self.notify.emit(tr("No baseline to copy."))
            return False

        self._baseline_clipboard = deepcopy(md.baseline_config)
        self.clipboard_action_succeeded.emit("baseline_copy")
        return True

    def paste_baseline(self, apply_all: bool = False) -> bool:
        """Paste the copied baseline configuration onto target spectra."""
        if self._baseline_clipboard is None:
            self.notify.emit(tr("No baseline copied."))
            return False

        mds = self._get_target_mds(apply_all)
        if not mds:
            if not apply_all:
                self.notify.emit(tr("No spectrum selected."))
            return False

        baseline_data = deepcopy(self._baseline_clipboard)
        for md in mds:
            y_before, bl_before = self._snapshot_net_reference(md)
            is_sub = getattr(md, "is_baseline_subtracted", False)
            is_sub_any = is_sub.any() if isinstance(is_sub, np.ndarray) else bool(is_sub)
            if is_sub_any:
                if md.x is not None and md.x0 is not None and len(md.x) != len(md.x0):
                    i_min = closest_index(md.x0, md.x[0])
                    i_max = closest_index(md.x0, md.x[-1])
                    if i_min > i_max:
                        i_min, i_max = i_max, i_min
                    md.Y = md.Y0[:, i_min : i_max + 1].copy()
                else:
                    md.Y = md.Y0.copy()
                md.is_baseline_subtracted = False

            md.baseline_config = deepcopy(baseline_data)

            x_arr = md.x_axis
            y_arr = md.y_matrix
            md.Y_baseline = (
                eval_baseline_batch(x_arr, y_arr, md.baseline_config)
                if has_defined_baseline(md.baseline_config)
                else None
            )
            self._on_map_data_changed(md, "paste_baseline")
            self._sync_peaks_after_baseline_change(md, y_before, bl_before)

        self._post_bulk_action(apply_all, "paste_baseline")
        self.clipboard_action_succeeded.emit("baseline_paste")
        return True

    def subtract_baseline(self, apply_all: bool = False):
        """Subtract evaluated baseline from target spectra."""
        mds = self._get_target_mds(apply_all)
        if not mds:
            if not apply_all:
                self.notify.emit(tr("No spectrum selected."))
            return

        subtracted_any = False
        for md in mds:
            if md and has_defined_baseline(md.baseline_config) and md.Y_baseline is not None:
                is_sub = getattr(md, "is_baseline_subtracted", False)

                if isinstance(is_sub, np.ndarray):
                    indices_to_sub = [i for i in range(len(is_sub)) if not is_sub[i]]
                    if indices_to_sub:
                        if md.Y is None:
                            md.Y = md.Y0.copy()
                        if md.x is None:
                            md.x = md.x0.copy()
                        md.Y[indices_to_sub] = (
                            md.Y[indices_to_sub] - md.Y_baseline[indices_to_sub]
                        ).astype(np.float32, copy=False)
                        if md.Y_bestfit is not None and md.Y_bestfit.shape == md.Y.shape:
                            md.Y_bestfit[indices_to_sub] = (
                                md.Y_bestfit[indices_to_sub] - md.Y_baseline[indices_to_sub]
                            ).astype(np.float32, copy=False)
                        md.Y_baseline[indices_to_sub] = 0.0
                        md.is_baseline_subtracted[indices_to_sub] = True
                        subtracted_any = True
                        self._on_map_data_changed(md, "subtract_baseline")
                else:
                    if not is_sub:
                        if md.Y is None:
                            md.Y = md.Y0.copy()
                        if md.x is None:
                            md.x = md.x0.copy()
                        md.Y = (md.Y - md.Y_baseline).astype(np.float32, copy=False)
                        if md.Y_bestfit is not None and md.Y_bestfit.shape == md.Y.shape:
                            md.Y_bestfit = (md.Y_bestfit - md.Y_baseline).astype(
                                np.float32, copy=False
                            )
                        md.Y_baseline = None
                        md.is_baseline_subtracted = True
                        subtracted_any = True
                        self._on_map_data_changed(md, "subtract_baseline")

        if subtracted_any:
            self._post_bulk_action(apply_all, "subtract_baseline")
        else:
            self.notify.emit(tr("Baseline already subtracted for all selected spectra."))

    def delete_baseline(self, apply_all: bool = False):
        """Undo baseline subtraction: reinitialise spectrum data, re-apply crop range."""
        mds = self._get_target_mds(apply_all)
        if not mds:
            if not apply_all:
                self.notify.emit(tr("No spectrum selected."))
            return

        for md in mds:
            if md:
                y_before, bl_before = self._snapshot_net_reference(md)
                md.baseline_config = None
                md.Y_baseline = None
                md.is_baseline_subtracted = False

                if md.x is not None:
                    xmin = md.x[0]
                    xmax = md.x[-1]
                    i_min = closest_index(md.x0, xmin)
                    i_max = closest_index(md.x0, xmax)
                    if i_min > i_max:
                        i_min, i_max = i_max, i_min

                    md.Y = md.Y0[:, i_min : i_max + 1].copy()
                else:
                    md.Y = md.Y0.copy()
                self._on_map_data_changed(md, "delete_baseline")
                self._sync_peaks_after_baseline_change(md, y_before, bl_before)

        self._post_bulk_action(apply_all, "delete_baseline")

    # ── Baseline mode / settings helpers ──────────────────────────────────

    def _apply_baseline_settings(self, settings: dict, fnames):
        """Push mode/params from 'settings' dict onto each MapData baseline_config."""
        mode = settings.get("mode")
        coef = float(settings.get("coef", 5.0))
        order = int(settings.get("order_max", 1))
        sigma = int(settings.get("sigma", 4))
        attached = bool(settings.get("attached", True))

        for md in self._get_unique_map_data(fnames):
            is_sub = getattr(md, "is_baseline_subtracted", False)
            is_sub_all = (
                bool(np.all(is_sub)) if isinstance(is_sub, np.ndarray) else bool(is_sub)
            )
            if is_sub_all:
                continue

            y_before, bl_before = self._snapshot_net_reference(md)
            if md.baseline_config is None:
                md.baseline_config = {"points": [[], []]}
            bl = md.baseline_config
            bl["mode"] = mode
            bl["coef"] = coef
            bl["order_max"] = order
            bl["sigma"] = sigma
            bl["attached"] = attached

            x_arr = md.x_axis
            y_arr = md.y_matrix
            md.Y_baseline = (
                eval_baseline_batch(x_arr, y_arr, md.baseline_config)
                if has_defined_baseline(md.baseline_config)
                else None
            )
            self._sync_peaks_after_baseline_change(md, y_before, bl_before)

    def set_baseline_settings(self, settings: dict):
        """Store baseline settings and apply to currently selected spectra."""
        self._baseline_settings = settings
        if not self.selected_fnames:
            return
        fnames = self._get_selected_spectra()
        self._apply_baseline_settings(settings, fnames)

    def preview_baseline(self, settings: dict):
        """Apply baseline settings to selected spectra and emit plot refresh."""
        self._baseline_settings = settings
        if not self.selected_fnames:
            return

        fnames = self._get_selected_spectra()
        self._apply_baseline_settings(settings, fnames)

        self._emit_selected_spectra()
