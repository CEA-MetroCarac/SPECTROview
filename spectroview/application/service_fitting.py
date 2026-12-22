"""Preprocessing, fit model configuration, template management, fitting, and results mixin."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from spectroview.application.errors import ApplicationAPIError

SUPPORTED_BASELINE_MODES = (
    "arpls",
    "airpls",
    "asls",
    "modpoly",
    "sonneveld_vesser",
    "Linear",
    "Polynomial",
)

SUPPORTED_PEAK_MODELS = (
    "Lorentzian",
    "Gaussian",
    "PseudoVoigt",
    "GaussianAsym",
    "LorentzianAsym",
    "Fano",
    "DecaySingleExp",
    "DecayBiExp",
)

_BASELINE_MODE_CANONICAL = {m.lower(): m for m in SUPPORTED_BASELINE_MODES}


def _expected_params_for_model(model: str) -> tuple[str, ...]:
    if model == "DecaySingleExp":
        return ("A", "tau", "B")
    if model == "DecayBiExp":
        return ("A1", "tau1", "A2", "tau2", "B")
    if model in ("GaussianAsym", "LorentzianAsym"):
        return ("ampli", "x0", "fwhm_l", "fwhm_r")
    if model == "PseudoVoigt":
        return ("ampli", "x0", "fwhm", "alpha")
    if model == "Fano":
        return ("ampli", "x0", "fwhm", "q")
    return ("ampli", "x0", "fwhm")


def _auto_linear_baseline_points(x: np.ndarray, y: np.ndarray) -> List[List[float]]:
    """Compute robust endpoint anchor points for a Linear baseline."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) < 2 or len(y_arr) < 2:
        raise ApplicationAPIError(
            "INVALID_BASELINE_POINTS",
            "Cannot auto-anchor Linear baseline with fewer than 2 spectral points.",
        )
    edge = min(5, max(1, len(x_arr) // 20))
    y_left = float(np.nanmedian(y_arr[:edge]))
    y_right = float(np.nanmedian(y_arr[-edge:]))
    if not math.isfinite(y_left):
        y_left = float(y_arr[0]) if math.isfinite(float(y_arr[0])) else 0.0
    if not math.isfinite(y_right):
        y_right = float(y_arr[-1]) if math.isfinite(float(y_arr[-1])) else 0.0
    return [[float(x_arr[0]), float(x_arr[-1])], [y_left, y_right]]


class ApplicationFittingMixin:
    """Preprocessing, peak detection, fit model CRUD, VBF execution, progress, and results."""

    def _init_fit_tracking(self) -> None:
        self._fit_progress: Dict[str, Dict[str, Any]] = {
            "spectra": {"in_progress": False, "percent": 0, "message": "", "timings": None},
            "maps": {"in_progress": False, "percent": 0, "message": "", "timings": None},
        }
        for ws, attr in (("spectra", "v_spectra_workspace"), ("maps", "v_maps_workspace")):
            ws_widget = getattr(self._application, attr, None)
            vm = getattr(ws_widget, "vm", None) if ws_widget is not None else None
            if vm is None:
                continue
            sig_prog = getattr(vm, "fit_progress_updated", None)
            if sig_prog is not None and hasattr(sig_prog, "connect"):
                try:
                    def _on_progress(*args, _ws=ws):
                        # Native signal: (converged, total, pct, elapsed, converged_count)
                        if len(args) >= 3:
                            done, total, pct = int(args[0]), int(args[1]), int(args[2])
                            self._fit_progress[_ws].update({
                                "percent": pct,
                                "message": f"{done}/{total}" if total else "",
                            })
                        elif len(args) == 2:
                            self._fit_progress[_ws].update({
                                "percent": int(args[0]),
                                "message": str(args[1]),
                            })
                        elif len(args) == 1:
                            self._fit_progress[_ws].update({"percent": int(args[0])})

                    sig_prog.connect(_on_progress)
                except Exception:
                    pass
            sig_active = getattr(vm, "fit_in_progress", None)
            if sig_active is not None and hasattr(sig_active, "connect"):
                try:
                    sig_active.connect(
                        lambda active, _ws=ws: self._fit_progress[_ws].update(
                            {"in_progress": bool(active), "percent": 0 if active else 100}
                        )
                    )
                except Exception:
                    pass
            sig_timings = getattr(vm, "fit_timings_ready", None)
            if sig_timings is not None and hasattr(sig_timings, "connect"):
                try:
                    sig_timings.connect(
                        lambda timings, _ws=ws: self._fit_progress[_ws].update(
                            {"timings": copy.deepcopy(timings)}
                        )
                    )
                except Exception:
                    pass

    def _require_spectral_vm(self, workspace: str):
        target = self._require_workspace(workspace)
        if target == "graphs":
            raise ApplicationAPIError(
                "UNSUPPORTED_WORKSPACE", "This operation applies only to spectra or maps."
            )
        return target, self._workspace_vm(target)

    def _target_mds(self, workspace: str, vm: Any, apply_all: bool) -> List[Any]:
        if workspace == "maps":
            if apply_all:
                return [vm.store.get_map_data(n) for n in vm.store.map_names if vm.store.get_map_data(n) is not None]
            md = vm.store.get_map_data(vm.current_map_name) if vm.current_map_name else None
            return [md] if md is not None else []
        fnames = vm._get_active_spectra() if apply_all else vm._get_selected_spectra()
        return [vm.store.get_map_data(n) for n in fnames if vm.store.get_map_data(n) is not None]

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def normalize_spectrum(
        self,
        workspace: str,
        factor: Optional[float] = 1.0,
        apply_all: bool = False,
        mode: str = "factor",
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            norm_mode = str(mode or "factor").strip().lower()
            if norm_mode not in ("factor", "max"):
                raise ApplicationAPIError(
                    "INVALID_NORMALIZATION", "mode must be 'factor' or 'max'."
                )
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "Spectral data cannot be normalized while fitting is active."
                )
            targets = (
                [self._maps_vm.current_map_name]
                if target_workspace == "maps" and self._maps_vm.current_map_name
                else self._processing_targets(target_workspace, apply_all)
            )
            if not targets:
                raise ApplicationAPIError(
                    "NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}."
                )
            if norm_mode == "max":
                mds = self._target_mds(target_workspace, vm, apply_all)
                peak_max = max(float(np.nanmax(md.y_matrix)) for md in mds if md.y_matrix is not None and md.y_matrix.size)
                if not math.isfinite(peak_max) or peak_max == 0.0:
                    raise ApplicationAPIError(
                        "INVALID_NORMALIZATION", "Cannot normalize by max intensity because maximum is 0 or non-finite."
                    )
                resolved_factor = peak_max
            else:
                if factor is None or not math.isfinite(float(factor)) or float(factor) == 0.0:
                    raise ApplicationAPIError(
                        "INVALID_NORMALIZATION", "factor must be a finite non-zero number."
                    )
                resolved_factor = float(factor)
            vm.apply_y_normalization(resolved_factor, bool(apply_all))
            return {
                "workspace": target_workspace,
                "targets": targets,
                "mode": norm_mode,
                "factor": resolved_factor,
            }

        return self._call(mutate)

    def configure_baseline(
        self,
        workspace: str,
        mode: str,
        coef: float = 5.0,
        order_max: int = 3,
        sigma: float = 3.0,
        points: Optional[List[List[float]]] = None,
        attached: bool = True,
        subtract: bool = False,
        apply_all: bool = False,
    ) -> Dict[str, Any]:
        def mutate():
            from spectroview.fit_engine.baseline import eval_baseline_batch

            target_workspace, vm = self._require_spectral_vm(workspace)
            canonical_mode = _BASELINE_MODE_CANONICAL.get(str(mode).strip().lower())
            if canonical_mode is None:
                raise ApplicationAPIError(
                    "INVALID_BASELINE_MODE",
                    f"Unsupported baseline mode {mode!r}. Valid modes: {list(SUPPORTED_BASELINE_MODES)}.",
                )
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "Baseline cannot be modified while fitting is active."
                )
            mds = self._target_mds(target_workspace, vm, apply_all)
            if not mds:
                raise ApplicationAPIError(
                    "NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}."
                )

            bl_points = points
            auto_linear = False
            if canonical_mode == "Linear":
                if not bl_points:
                    auto_linear = True
                elif len(bl_points) != 2 or len(bl_points[0]) < 2 or len(bl_points[1]) != len(bl_points[0]):
                    raise ApplicationAPIError(
                        "INVALID_BASELINE_POINTS",
                        "Baseline mode 'Linear' requires points=[[x1, x2, ...], [y1, y2, ...]] with matching lengths (>= 2) or omit points to auto-anchor to endpoints.",
                    )
            elif canonical_mode == "Polynomial":
                if not bl_points or len(bl_points) != 2 or len(bl_points[0]) < 2 or len(bl_points[1]) != len(bl_points[0]):
                    raise ApplicationAPIError(
                        "INVALID_BASELINE_POINTS",
                        f"Baseline mode {canonical_mode!r} requires points=[[x1, x2, ...], [y1, y2, ...]] with at least 2 anchor points.",
                    )

            cfg: Dict[str, Any] = {
                "mode": canonical_mode,
                "coef": float(coef),
                "order_max": int(order_max),
                "sigma": float(sigma),
                "attached": bool(attached),
                "is_subtracted": False,
            }
            if bl_points is not None and not auto_linear:
                cfg["points"] = [list(map(float, bl_points[0])), list(map(float, bl_points[1]))]

            already_sub = []
            for md in mds:
                sub = md.is_baseline_subtracted
                if isinstance(sub, np.ndarray):
                    if np.all(sub):
                        already_sub.append(md.name if hasattr(md, "name") else "")
                elif sub:
                    already_sub.append(getattr(md, "name", ""))
            if subtract and already_sub:
                raise ApplicationAPIError(
                    "BASELINE_ALREADY_SUBTRACTED",
                    "Baseline is already subtracted on one or more targets. Call reset_preprocessing first.",
                    {"targets": already_sub},
                )

            targets = self._processing_targets(target_workspace, apply_all)
            last_cfg = copy.deepcopy(cfg)
            for md in mds:
                if md.x is None and md.x0 is not None:
                    md.x = md.x0.copy()
                if md.Y is None and md.Y0 is not None:
                    md.Y = md.Y0.copy()
                md_cfg = copy.deepcopy(cfg)
                if auto_linear:
                    md_cfg["points"] = _auto_linear_baseline_points(md.x_axis, md.y_matrix[0])
                    md_cfg["attached"] = True
                last_cfg = copy.deepcopy(md_cfg)
                md.baseline_config = md_cfg
                md.Y_baseline = eval_baseline_batch(md.x_axis, md.y_matrix, md.baseline_config)
                if hasattr(vm, "_on_map_data_changed"):
                    vm._on_map_data_changed(md, "set_baseline")
            if subtract:
                vm.subtract_baseline(bool(apply_all))
            return {
                "workspace": target_workspace,
                "targets": targets,
                "baseline": last_cfg,
                "auto_anchored": auto_linear,
                "subtracted": bool(subtract),
            }

        return self._call(mutate)

    def apply_x_correction(
        self,
        workspace: str,
        measured_peak: Optional[float] = None,
        undo: bool = False,
        apply_all: bool = False,
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "X-axis correction cannot be changed while fitting is active."
                )
            if not undo and (measured_peak is None or not math.isfinite(float(measured_peak))):
                raise ApplicationAPIError(
                    "INVALID_X_CORRECTION", "measured_peak must be a finite number."
                )

            if apply_all:
                targets: List[str] = []
                if target_workspace == "maps":
                    prev_map = getattr(vm, "current_map_name", "")
                    prev_sel = list(getattr(vm, "selected_fnames", []) or [])
                    try:
                        for mname in list(vm.store.map_names):
                            vm.current_map_name = mname
                            md = vm.store.get_map_data(mname)
                            vm.selected_fnames = list(md.fnames) if md is not None else []
                            if undo:
                                vm.undo_x_correction()
                            else:
                                vm.apply_x_correction(float(measured_peak))
                            targets.append(mname)
                    finally:
                        vm.current_map_name = prev_map
                        vm.selected_fnames = prev_sel
                else:
                    prev_sel = list(getattr(vm, "selected_fnames", []) or [])
                    try:
                        all_names = list(vm.store.map_names)
                        vm.selected_fnames = all_names
                        if undo:
                            vm.undo_x_correction()
                        else:
                            vm.apply_x_correction(float(measured_peak))
                        targets.extend(all_names)
                    finally:
                        vm.selected_fnames = prev_sel
                if undo:
                    return {
                        "workspace": target_workspace,
                        "undone": True,
                        "apply_all": True,
                        "targets": targets,
                    }
                return {
                    "workspace": target_workspace,
                    "measured_peak": float(measured_peak),
                    "reference_peak": 520.7,
                    "delta_x": 520.7 - float(measured_peak),
                    "apply_all": True,
                    "targets": targets,
                }

            if undo:
                vm.undo_x_correction()
                return {"workspace": target_workspace, "undone": True}
            vm.apply_x_correction(float(measured_peak))
            return {
                "workspace": target_workspace,
                "measured_peak": float(measured_peak),
                "reference_peak": 520.7,
                "delta_x": 520.7 - float(measured_peak),
            }

        return self._call(mutate)

    def reset_preprocessing(
        self, workspace: str, what: str = "all", apply_all: bool = False
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            action = str(what or "all").strip().lower()
            if action not in ("all", "baseline", "normalization", "x_correction"):
                raise ApplicationAPIError(
                    "INVALID_RESET_MODE",
                    "what must be one of: all, baseline, normalization, x_correction.",
                )
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "Cannot reset preprocessing while fitting is active."
                )
            if action == "all":
                if target_workspace == "maps" and hasattr(vm, "reinit_current_map_spectra"):
                    vm.reinit_current_map_spectra(bool(apply_all))
                else:
                    vm.reinit_spectra(bool(apply_all))
            elif action == "baseline":
                vm.delete_baseline(bool(apply_all))
            elif action == "normalization":
                vm.undo_y_normalization(bool(apply_all))
            elif action == "x_correction":
                vm.undo_x_correction()
            return {"workspace": target_workspace, "reset": action, "apply_all": bool(apply_all)}

        return self._call(mutate)

    # ------------------------------------------------------------------
    # Peak detection and fit configuration
    # ------------------------------------------------------------------

    def detect_peaks(
        self,
        dataset_id: str,
        spectrum: Optional[Any] = None,
        prominence: Optional[float] = None,
        min_distance_points: int = 5,
        max_peaks: int = 10,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
    ) -> Dict[str, Any]:
        def read():
            from scipy.signal import find_peaks

            kind, name = self._split_dataset_id(dataset_id)
            if kind not in ("spectra", "map"):
                raise ApplicationAPIError(
                    "INVALID_DATASET_KIND", "detect_peaks requires a spectra or map dataset."
                )
            vm = self._spectra_vm if kind == "spectra" else self._maps_vm
            md = vm.store.get_map_data(name)
            if md is None:
                self._dataset_not_found(dataset_id)
            if spectrum is None:
                row = 0
            elif isinstance(spectrum, int):
                row = spectrum
            else:
                try:
                    row = md.fnames.index(str(spectrum))
                except ValueError as exc:
                    raise ApplicationAPIError("SPECTRUM_NOT_FOUND", f"Spectrum {spectrum!r} not found.") from exc
            if row < 0 or row >= md.n_spectra:
                raise ApplicationAPIError("SPECTRUM_NOT_FOUND", f"Spectrum index {row} out of range.")

            x = np.asarray(md.x_axis, dtype=float)
            y = np.asarray(md.y_matrix[row], dtype=float)
            if len(x) < 3:
                return {"dataset_id": dataset_id, "spectrum_index": row, "peaks": []}

            full_x_range = [float(np.nanmin(x)), float(np.nanmax(x))]
            if xmin is not None or xmax is not None:
                lo = float(xmin) if xmin is not None else full_x_range[0]
                hi = float(xmax) if xmax is not None else full_x_range[1]
                if lo > hi:
                    lo, hi = hi, lo
                win_mask = (x >= lo) & (x <= hi)
                orig_indices = np.where(win_mask)[0]
                if len(orig_indices) < 3:
                    raise ApplicationAPIError(
                        "INVALID_RANGE",
                        f"Window [{lo}, {hi}] contains fewer than 3 points (full X range: {full_x_range}).",
                    )
                x_win = x[orig_indices]
                y_win = y[orig_indices]
            else:
                orig_indices = np.arange(len(x))
                x_win = x
                y_win = y

            baseline_est = float(np.nanpercentile(y_win, 10))
            diffs = np.diff(y_win)
            finite_diffs = diffs[np.isfinite(diffs)]
            noise_est = (
                float(np.median(np.abs(finite_diffs - np.median(finite_diffs))) / (0.6745 * math.sqrt(2.0)))
                if len(finite_diffs) > 0
                else 0.0
            )
            y_span = float(np.nanmax(y_win) - np.nanmin(y_win))
            prom = float(prominence) if prominence is not None else max(y_span * 0.05, 1e-12)
            idx, props = find_peaks(y_win, prominence=prom, distance=max(1, int(min_distance_points)))
            order = np.argsort(props["prominences"])[::-1][: max(1, int(max_peaks))]
            dx = float(np.median(np.abs(np.diff(x_win)))) if len(x_win) > 1 else 1.0
            peaks = []
            for oi in order:
                wi = int(idx[oi])
                pi = int(orig_indices[wi])
                amp = float(y_win[wi])
                p_prom = float(props["prominences"][oi])
                height_above_bl = amp - baseline_est
                peaks.append({
                    "index": pi,
                    "x0": float(x_win[wi]),
                    "amplitude": amp,
                    "prominence": p_prom,
                    "height_above_baseline": float(height_above_bl),
                    "snr_estimate": float(height_above_bl / noise_est) if noise_est > 1e-12 else None,
                    "suggested_fwhm": round(max(dx * 4.0, 1.0), 4),
                })
            peaks.sort(key=lambda p: p["x0"])
            return {
                "dataset_id": dataset_id,
                "spectrum_index": row,
                "spectrum_name": md.fnames[row],
                "x_range": [float(np.nanmin(x_win)), float(np.nanmax(x_win))],
                "full_x_range": full_x_range,
                "window_y_range": [float(np.nanmin(y_win)), float(np.nanmax(y_win))],
                "baseline_estimate": baseline_est,
                "noise_estimate": noise_est,
                "peaks": peaks,
            }

        return self._call(read)

    def list_fitting_models(self) -> Dict[str, Any]:
        def read():
            from spectroview.fit_engine.baseline import get_baseline_method_meta

            models = []
            for name in SUPPORTED_PEAK_MODELS:
                models.append({
                    "name": name,
                    "parameters": list(_expected_params_for_model(name)),
                    "category": "decay" if name.startswith("Decay") else "peak",
                })
            baselines = []
            for mode in SUPPORTED_BASELINE_MODES:
                meta = get_baseline_method_meta(mode) or {}
                baselines.append({
                    "mode": mode,
                    "label": meta.get("label", mode),
                    "category": meta.get("category", "Automatic"),
                    "requires_points": bool(meta.get("use_points", False)),
                })
            return {
                "peak_models": models,
                "baseline_modes": baselines,
                "fit_params_defaults": {
                    "fit_method": "leastsq",
                    "max_nfev": 1000,
                    "ftol": 1e-8,
                    "xtol": 1e-8,
                    "default_fwhm": None,
                },
            }

        return self._call(read)

    def set_fit_configuration(
        self,
        workspace: str,
        peaks: List[Dict[str, Any]],
        range_min: Optional[float] = None,
        range_max: Optional[float] = None,
        baseline: Optional[Dict[str, Any]] = None,
        fit_params: Optional[Dict[str, Any]] = None,
        apply_all: bool = False,
        reset_preprocessing: bool = False,
    ) -> Dict[str, Any]:
        def mutate():
            from spectroview.model.spectra.peak_model import initialize_peak_params

            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "Cannot modify fit model while fitting is active."
                )
            if not peaks:
                raise ApplicationAPIError("INVALID_FIT_MODEL", "At least one peak is required.")
            mds = self._target_mds(target_workspace, vm, apply_all)
            if not mds:
                raise ApplicationAPIError(
                    "NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}."
                )

            ref_md = mds[0]
            x_ref = np.asarray(ref_md.x_axis, dtype=float)
            y_ref = np.asarray(ref_md.y_matrix[0], dtype=float) if ref_md.y_matrix is not None and len(ref_md.y_matrix) else np.array([1.0])

            default_fwhm = (fit_params or {}).get("default_fwhm")
            peak_models: Dict[str, Dict[str, Any]] = {}
            peak_labels: List[str] = []

            for idx, pspec in enumerate(peaks):
                model_name = pspec.get("model", "Lorentzian")
                if model_name not in SUPPORTED_PEAK_MODELS:
                    raise ApplicationAPIError(
                        "INVALID_PEAK_MODEL",
                        f"Unsupported peak model {model_name!r}. Valid models: {list(SUPPORTED_PEAK_MODELS)}.",
                    )
                x0 = float(pspec["x0"])
                if not math.isfinite(x0):
                    raise ApplicationAPIError("INVALID_PEAK_MODEL", f"Peak {idx}: x0 must be finite.")
                if pspec.get("amplitude") is not None:
                    ampli = float(pspec["amplitude"])
                else:
                    nearest = int(np.argmin(np.abs(x_ref - x0))) if len(x_ref) else 0
                    ampli = float(max(y_ref[nearest], 1e-3)) if len(y_ref) else 1.0
                min_fwhm = float(pspec.get("min_fwhm", 0.5))
                max_fwhm = float(pspec.get("max_fwhm", 100.0))
                max_shift = float(pspec.get("max_shift", 50.0))
                if min_fwhm <= 0 or max_fwhm < min_fwhm:
                    raise ApplicationAPIError(
                        "INVALID_BOUNDS",
                        f"Peak {idx}: require 0 < min_fwhm <= max_fwhm (got {min_fwhm}, {max_fwhm}).",
                    )
                params: Dict[str, Any] = {}
                initialize_peak_params(
                    params,
                    model_name,
                    x0=x0,
                    ampli=ampli,
                    minfwhm=min_fwhm,
                    maxfwhm=max_fwhm,
                    maxshift=max_shift,
                    y_arr=y_ref,
                    default_fwhm=pspec.get("fwhm") if pspec.get("fwhm") is not None else default_fwhm,
                )
                expected = set(_expected_params_for_model(model_name))
                overrides = pspec.get("params") or {}
                for pname, hint in overrides.items():
                    if pname not in expected:
                        raise ApplicationAPIError(
                            "INVALID_PARAMETER_NAME",
                            f"Peak {idx} ({model_name}): unknown parameter {pname!r}. Valid: {sorted(expected)}.",
                        )
                    entry = params[pname]
                    if hint.get("value") is not None:
                        entry["value"] = float(hint["value"])
                    if hint.get("min") is not None:
                        entry["min"] = float(hint["min"])
                    if hint.get("max") is not None:
                        entry["max"] = float(hint["max"])
                    if hint.get("vary") is not None:
                        entry["vary"] = bool(hint["vary"])
                    if "expr" in hint and hint["expr"] is not None:
                        entry["expr"] = str(hint["expr"])
                    if entry.get("min") is not None and entry.get("max") is not None:
                        if float(entry["min"]) > float(entry["max"]):
                            raise ApplicationAPIError(
                                "INVALID_BOUNDS",
                                f"Peak {idx}.{pname}: min ({entry['min']}) > max ({entry['max']}).",
                            )
                peak_models[str(idx)] = {model_name: params}
                peak_labels.append(pspec.get("label") or f"Peak{idx + 1}")

            merged_fit_params = {}
            settings_obj = getattr(vm, "settings", None)
            if settings_obj is not None and hasattr(settings_obj, "load_fit_settings"):
                try:
                    merged_fit_params.update(settings_obj.load_fit_settings() or {})
                except Exception:
                    pass
            if fit_params:
                merged_fit_params.update({k: v for k, v in fit_params.items() if v is not None})

            fit_model: Dict[str, Any] = {
                "peak_models": peak_models,
                "peak_labels": peak_labels,
                "fit_params": merged_fit_params,
            }
            if range_min is not None and range_max is not None:
                fit_model["range_min"] = float(min(range_min, range_max))
                fit_model["range_max"] = float(max(range_min, range_max))
            if baseline is not None:
                bl_mode = _BASELINE_MODE_CANONICAL.get(str(baseline.get("mode", "")).strip().lower())
                if bl_mode is None:
                    raise ApplicationAPIError(
                        "INVALID_BASELINE_MODE",
                        f"Unsupported baseline mode {baseline.get('mode')!r}.",
                    )
                bl_dict = copy.deepcopy(baseline)
                bl_dict["mode"] = bl_mode
                bl_dict.setdefault("is_subtracted", True)
                if bl_mode == "Linear" and not bl_dict.get("points"):
                    raw_x = np.asarray(ref_md.x0 if ref_md.x0 is not None else ref_md.x_axis, dtype=float)
                    raw_y = np.asarray(
                        ref_md.Y0[0] if ref_md.Y0 is not None and len(ref_md.Y0) else y_ref,
                        dtype=float,
                    )
                    if range_min is not None and range_max is not None:
                        lo, hi = float(min(range_min, range_max)), float(max(range_min, range_max))
                        mask = (raw_x >= lo) & (raw_x <= hi)
                        if int(np.count_nonzero(mask)) >= 2:
                            raw_x, raw_y = raw_x[mask], raw_y[mask]
                    bl_dict["points"] = _auto_linear_baseline_points(raw_x, raw_y)
                    bl_dict.setdefault("attached", True)
                fit_model["baseline"] = bl_dict

            should_reset = bool(
                reset_preprocessing
                or (range_min is not None and range_max is not None)
                or (baseline is not None)
            )
            for md in mds:
                if should_reset and hasattr(vm, "_apply_fit_model_to_mapdata"):
                    vm._apply_fit_model_to_mapdata(md, copy.deepcopy(fit_model))
                else:
                    md.fit_model = copy.deepcopy(fit_model)
                    if md.range_min is not None and "range_min" not in md.fit_model:
                        md.fit_model["range_min"] = md.range_min
                        md.fit_model["range_max"] = md.range_max
                    if md.baseline_config is not None and "baseline" not in md.fit_model:
                        md.fit_model["baseline"] = copy.deepcopy(md.baseline_config)
                    if hasattr(vm, "_reconstruct_y_peaks"):
                        try:
                            vm._reconstruct_y_peaks(md)
                        except Exception:
                            pass
                if hasattr(vm, "_on_map_data_changed"):
                    vm._on_map_data_changed(md, "set_fit_configuration")

            return {
                "workspace": target_workspace,
                "targets": self._processing_targets(target_workspace, apply_all),
                "peak_count": len(peak_models),
                "peak_labels": peak_labels,
                "configuration": copy.deepcopy(fit_model),
            }

        return self._call(mutate)

    def delete_peaks(self, workspace: str, apply_all: bool = False) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm._is_fitting:
                raise ApplicationAPIError("FIT_IN_PROGRESS", "Cannot delete peaks while fitting is active.")
            vm.delete_peaks(bool(apply_all))
            return {"workspace": target_workspace, "deleted": True, "apply_all": bool(apply_all)}

        return self._call(mutate)

    # ------------------------------------------------------------------
    # Fit model template management
    # ------------------------------------------------------------------

    def _fit_model_folder(self, vm: Any) -> Optional[Path]:
        settings_obj = getattr(vm, "settings", None)
        if settings_obj is not None and hasattr(settings_obj, "get_fit_models_folder"):
            folder = settings_obj.get_fit_models_folder()
            if folder:
                return Path(folder)
        return None

    def list_fit_model_templates(self, folder: Optional[str] = None) -> Dict[str, Any]:
        def read():
            from spectroview.model.spectra.m_fit_model_manager import MFitModelManager

            target_dir = Path(folder).expanduser().resolve() if folder else self._fit_model_folder(self._spectra_vm)
            if target_dir is None or not target_dir.is_dir():
                return {"folder": str(target_dir) if target_dir else None, "templates": []}
            mgr = MFitModelManager()
            names = mgr.scan_folder(str(target_dir))
            return {
                "folder": str(target_dir),
                "templates": [{"name": n, "path": str(mgr.resolve_path(n))} for n in names],
            }

        return self._call(read)

    def load_fit_model_template(
        self, workspace: str, path: str, apply_all: bool = False, run_fit: bool = False
    ) -> Dict[str, Any]:
        def mutate():
            import json

            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm._is_fitting:
                raise ApplicationAPIError("FIT_IN_PROGRESS", "Cannot load fit model while fitting is active.")
            tpl_path = Path(path).expanduser().resolve()
            if not tpl_path.is_file():
                raise ApplicationAPIError("FILE_NOT_FOUND", f"Fit model file not found: {path}")
            try:
                fit_model = json.loads(tpl_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ApplicationAPIError("INVALID_FIT_MODEL", f"Failed to parse fit model JSON: {exc}") from exc
            if not isinstance(fit_model, dict) or not fit_model.get("peak_models"):
                raise ApplicationAPIError("INVALID_FIT_MODEL", "Fit model JSON must contain 'peak_models'.")

            mds = self._target_mds(target_workspace, vm, apply_all)
            if not mds:
                raise ApplicationAPIError("NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}.")
            for md in mds:
                if hasattr(vm, "_apply_fit_model_to_mapdata"):
                    vm._apply_fit_model_to_mapdata(md, copy.deepcopy(fit_model))
                else:
                    md.fit_model = copy.deepcopy(fit_model)
                if hasattr(vm, "_on_map_data_changed"):
                    vm._on_map_data_changed(md, "load_fit_model_template")

            result: Dict[str, Any] = {
                "workspace": target_workspace,
                "template_path": str(tpl_path),
                "peak_count": len(fit_model.get("peak_models", {})),
                "peak_labels": list(fit_model.get("peak_labels", [])),
                "fit_started": False,
            }
            if run_fit:
                fit_out = self.fit_spectrum(target_workspace, apply_all=apply_all)
                result["fit_started"] = True
                result["fit"] = fit_out
            return result

        return self._call(mutate)

    def save_fit_model_template(
        self, workspace: str, output_path: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        def write():
            import json

            target_workspace, vm = self._require_spectral_vm(workspace)
            mds = self._target_mds(target_workspace, vm, apply_all=False)
            if not mds or not mds[0].fit_model:
                raise ApplicationAPIError("FIT_NOT_CONFIGURED", "No fit model is configured on the active target.")
            out_p = Path(output_path).expanduser().resolve()
            if out_p.suffix.lower() != ".json":
                raise ApplicationAPIError("INVALID_EXPORT_PATH", "Fit model template must end in .json.")
            if not out_p.parent.exists():
                raise ApplicationAPIError("INVALID_EXPORT_PATH", f"Parent folder does not exist: {out_p.parent}")
            if out_p.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {out_p}. Set overwrite=true explicitly.",
                )
            model_dict = copy.deepcopy(mds[0].fit_model)
            out_p.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
            return {"path": str(out_p), "bytes": out_p.stat().st_size}

        return self._call(write)

    # ------------------------------------------------------------------
    # Fit execution, monitoring, cancellation, and results
    # ------------------------------------------------------------------

    def fit_spectrum(
        self,
        workspace: str,
        apply_all: bool = False,
        scope: str = "auto",
        dataset_id: str = "",
        wait: bool = False,
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        scope_norm = str(scope or "auto").strip().lower()
        if scope_norm not in ("auto", "selected", "active_map", "all"):
            raise ApplicationAPIError(
                "INVALID_SCOPE", "scope must be one of: auto, selected, active_map, all."
            )

        def start():
            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", f"A fit is already running in {target_workspace}."
                )

            if dataset_id:
                kind, ds_name = self._split_dataset_id(dataset_id)
                if kind == "map" and target_workspace == "maps":
                    vm.select_map(ds_name)
                elif kind == "spectra" and target_workspace == "spectra":
                    vm.set_selected_fnames([ds_name])

            effective_all = bool(apply_all or scope_norm == "all")
            if target_workspace == "maps" and not effective_all and scope_norm in ("auto", "active_map"):
                map_name = vm.current_map_name
                if not map_name:
                    raise ApplicationAPIError("NO_ACTIVE_DATASET", "No map is active in maps.")
                md = vm.store.get_map_data(map_name)
                if md is None or not md.fit_model or not md.fit_model.get("peak_models"):
                    raise ApplicationAPIError("FIT_NOT_CONFIGURED", f"Map {map_name!r} has no configured fit model.")
                if hasattr(vm, "_reindex_fit_model"):
                    vm._reindex_fit_model(md)
                active_mask = np.asarray(md.is_active, dtype=bool) if md.is_active is not None else np.ones(md.n_spectra, dtype=bool)
                indices = np.where(active_mask)[0]
                if len(indices) == 0:
                    raise ApplicationAPIError("NO_ACTIVE_SPECTRUM", f"Map {map_name!r} has no active spectra.")
                tasks = [{"map_name": map_name, "indices": indices, "fit_model": md.fit_model}]
                vm._launch_fit_thread(tasks)
                configured = [map_name]
            else:
                targets = self._processing_targets(target_workspace, effective_all)
                if not targets:
                    raise ApplicationAPIError(
                        "NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}."
                    )
                configured = [
                    name for name in targets
                    if (vm.store.get_map_data(name) is not None and vm.store.get_map_data(name).fit_model)
                ]
                if not configured:
                    raise ApplicationAPIError(
                        "FIT_NOT_CONFIGURED", "No target dataset has a configured fit model."
                    )
                vm.fit(effective_all)

            if not vm._is_fitting:
                raise ApplicationAPIError("FIT_START_FAILED", "The fitting engine did not start.")
            return {"workspace": target_workspace, "status": "started", "targets": configured}

        out = self._call(start)
        if not wait:
            return out

        # Safe wait handling for both GUI/same-thread and background HTTP/worker threads.
        # In headless tests running inside asyncio.run(...), the main Qt event loop may
        # not pump queued QThread.finished signals while an MCP tool waits; if the fit
        # thread has already terminated while _is_fitting is still True, finalize cleanly.
        deadline = time.monotonic() + max(1.0, float(timeout))
        while time.monotonic() < deadline:
            def _poll():
                vm = self._workspace_vm(workspace)
                thread = getattr(vm, "_fit_thread", None)
                if vm._is_fitting and thread is not None and not thread.isRunning():
                    # If the thread already finished and emitted finished, wait briefly
                    # for Qt event loop; finalize if still pending after poll.
                    return "thread_done"
                return "running" if vm._is_fitting else "done"

            state = self._call(_poll)
            if state == "done":
                status = self.get_fit_status(workspace)
                out["status"] = "completed"
                out["fit_status"] = status
                return out
            try:
                from PySide6.QtCore import QCoreApplication, QThread
                app = QCoreApplication.instance()
                if app is not None and QThread.currentThread() == app.thread():
                    app.processEvents()
            except Exception:
                pass
            if state == "thread_done":
                def _finalize_if_stuck():
                    vm = self._workspace_vm(workspace)
                    thread = getattr(vm, "_fit_thread", None)
                    if vm._is_fitting and thread is not None and not thread.isRunning():
                        if hasattr(vm, "_on_fit_finished"):
                            vm._on_fit_finished()
                    return not bool(vm._is_fitting)

                if self._call(_finalize_if_stuck):
                    status = self.get_fit_status(workspace)
                    out["status"] = "completed"
                    out["fit_status"] = status
                    return out
            time.sleep(0.05)

        out["status"] = "timeout"
        return out

    def get_fit_status(self, workspace: str) -> Dict[str, Any]:
        def read():
            target_workspace, vm = self._require_spectral_vm(workspace)
            tracked = self._fit_progress.get(target_workspace, {})
            total_spectra = 0
            converged = 0
            for name in vm.store.map_names:
                md = vm.store.get_map_data(name)
                if md is None:
                    continue
                total_spectra += md.n_spectra
                if md.fit_success is not None:
                    converged += int(np.count_nonzero(md.fit_success))
            return {
                "workspace": target_workspace,
                "in_progress": bool(vm._is_fitting),
                "percent": int(tracked.get("percent", 100 if converged and not vm._is_fitting else 0)),
                "message": str(tracked.get("message", "")),
                "timings": copy.deepcopy(tracked.get("timings")),
                "total_spectra": total_spectra,
                "converged_spectra": converged,
                "has_results_table": bool(vm.df_fit_results is not None and not vm.df_fit_results.empty),
            }

        return self._call(read)

    def cancel_fit(self, workspace: str) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            was_running = bool(vm._is_fitting)
            if was_running:
                vm.stop_fit()
            return {"workspace": target_workspace, "was_running": was_running, "in_progress": bool(vm._is_fitting)}

        return self._call(mutate)

    def get_fit_results(
        self,
        workspace: str,
        collect: bool = False,
        limit: int = 100,
        offset: int = 0,
        only_converged: Optional[bool] = None,
        decimals: Optional[int] = None,
        send_to_graphs_as: Optional[str] = None,
    ) -> Dict[str, Any]:
        def read():
            from spectroview.application.service import _json_value

            target_workspace, vm = self._require_spectral_vm(workspace)
            if not 1 <= int(limit) <= 1000:
                raise ApplicationAPIError("INVALID_LIMIT", "limit must be between 1 and 1000.")
            if int(offset) < 0:
                raise ApplicationAPIError("INVALID_OFFSET", "offset must be >= 0.")
            if collect and vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "Wait for fitting to finish before collecting results."
                )
            if decimals is not None and hasattr(vm, "set_results_decimals"):
                vm.set_results_decimals(int(decimals))
            if collect:
                vm.collect_fit_results()
            dataframe = vm.df_fit_results
            if dataframe is None or dataframe.empty:
                raise ApplicationAPIError(
                    "FIT_RESULTS_NOT_AVAILABLE", "No collected fit results are available."
                )

            df_view = dataframe
            if only_converged is not None:
                if "fit_success" in df_view.columns:
                    conv_mask = df_view["fit_success"].astype(bool).to_numpy()
                else:
                    # Reconstruct convergence flags aligned to collected active rows.
                    conv_flags: List[bool] = []
                    for name in vm.store.map_names:
                        md = vm.store.get_map_data(name)
                        if md is None or not md.has_fit_results():
                            continue
                        act = (
                            np.asarray(md.is_active, dtype=bool)
                            if getattr(md, "is_active", None) is not None
                            else np.ones(md.n_spectra, dtype=bool)
                        )
                        if md.fit_success is not None:
                            conv_flags.extend(bool(v) for v in np.asarray(md.fit_success, dtype=bool)[act])
                        else:
                            conv_flags.extend([True] * int(np.count_nonzero(act)))
                    conv_mask = np.asarray(conv_flags, dtype=bool) if len(conv_flags) == len(df_view) else None
                if conv_mask is not None:
                    df_view = df_view[conv_mask] if only_converged else df_view[~conv_mask]

            if send_to_graphs_as:
                target_df_name = str(send_to_graphs_as)
                self._graphs_vm.add_dataframe(target_df_name, dataframe.copy(), force_replace=True)
                try:
                    self._graphs_vm.select_dataframe(target_df_name)
                except Exception:
                    pass

            r2_summary = None
            r2_col = next((c for c in ("R2", "r2", "fit_r2") if c in df_view.columns), None)
            if r2_col is not None and len(df_view) > 0:
                s = df_view[r2_col].dropna().astype(float)
                if len(s) > 0:
                    r2_summary = {
                        "column": r2_col,
                        "count": int(len(s)),
                        "min": float(s.min()),
                        "median": float(s.median()),
                        "mean": float(s.mean()),
                        "max": float(s.max()),
                    }

            total_active = 0
            converged_active = 0
            failed_active = 0
            for name in vm.store.map_names:
                md = vm.store.get_map_data(name)
                if md is None:
                    continue
                act = (
                    np.asarray(md.is_active, dtype=bool)
                    if getattr(md, "is_active", None) is not None
                    else np.ones(md.n_spectra, dtype=bool)
                )
                total_active += int(np.count_nonzero(act))
                if md.fit_success is not None:
                    succ = np.asarray(md.fit_success, dtype=bool)[act]
                    converged_active += int(np.count_nonzero(succ))
                    failed_active += int(len(succ) - np.count_nonzero(succ))

            low_r2_threshold = 0.85
            low_r2_count = 0
            per_dataset: Dict[str, Dict[str, Any]] = {}
            if r2_col is not None and len(dataframe) > 0:
                r2_all = dataframe[r2_col].astype(float)
                low_r2_count = int((r2_all < low_r2_threshold).sum())
                if "Filename" in dataframe.columns:
                    for ds_name, grp in dataframe.groupby("Filename", sort=False):
                        gs = grp[r2_col].dropna().astype(float)
                        per_dataset[str(ds_name)] = {
                            "count": int(len(grp)),
                            "median_r2": float(gs.median()) if len(gs) else None,
                            "min_r2": float(gs.min()) if len(gs) else None,
                            "low_r2_count": int((gs < low_r2_threshold).sum()) if len(gs) else 0,
                        }

            warnings: List[str] = []
            unsubtracted_maps: List[str] = []
            for name in vm.store.map_names:
                md = vm.store.get_map_data(name)
                if md is None or md.baseline_config is None:
                    continue
                sub_flag = getattr(md, "is_baseline_subtracted", False)
                is_sub = bool(np.any(sub_flag)) if isinstance(sub_flag, np.ndarray) else bool(sub_flag)
                if not is_sub:
                    unsubtracted_maps.append(str(name))
            if unsubtracted_maps:
                warnings.append(
                    f"Baseline is configured on {unsubtracted_maps} but NOT subtracted before fitting; pass is_subtracted=true."
                )
            if failed_active > 0:
                warnings.append(f"{failed_active} active spectrum/spectra failed to converge.")

            fit_quality = {
                "total_spectra": total_active,
                "converged_count": converged_active,
                "failed_count": failed_active,
                "low_r2_threshold": low_r2_threshold,
                "low_r2_count": low_r2_count,
                "per_dataset": per_dataset,
                "warnings": warnings,
            }

            page = df_view.iloc[int(offset) : int(offset) + int(limit)]
            return _json_value({
                "workspace": target_workspace,
                "total_rows": len(df_view),
                "offset": int(offset),
                "returned_rows": len(page),
                "columns": [str(c) for c in df_view.columns],
                "r2_summary": r2_summary,
                "fit_quality": fit_quality,
                "sent_to_graphs_as": send_to_graphs_as,
                "rows": page.to_dict(orient="records"),
            })

        return self._call(read)

    def run_batch_fit_workflow(
        self,
        workspace: str,
        peaks: List[Dict[str, Any]],
        range_min: Optional[float] = None,
        range_max: Optional[float] = None,
        baseline: Optional[Dict[str, Any]] = None,
        fit_params: Optional[Dict[str, Any]] = None,
        map_type: Optional[str] = None,
        apply_all: bool = True,
        reset_first: bool = True,
        collect: bool = True,
        send_to_graphs_as: Optional[str] = None,
        derived_columns: Optional[List[Dict[str, str]]] = None,
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        """High-level orchestrator delegating to native preprocessing, VBF fit,
        collection, enrichment, and in-memory Graphs transfer APIs."""
        target_workspace = self._require_workspace(workspace)
        if target_workspace not in ("spectra", "maps"):
            raise ApplicationAPIError(
                "UNSUPPORTED_WORKSPACE", "run_batch_fit_workflow requires workspace 'spectra' or 'maps'."
            )

        if target_workspace == "maps" and map_type:
            def _set_mtype():
                from spectroview.model.spectra.heatmap import resolve_wafer_map_type

                cur = self._maps_vm.current_map_name
                if not cur and self._maps_vm.store.map_names:
                    cur = self._maps_vm.store.map_names[0]
                    self._maps_vm.select_map(cur)
                if cur:
                    md = self._maps_vm.store.get_map_data(cur)
                    cx = cy = None
                    coords = getattr(md, "coords", None) if md is not None else None
                    if coords is not None and len(coords) > 0:
                        c_arr = np.asarray(coords, dtype=float)
                        if c_arr.ndim == 2 and c_arr.shape[1] >= 2:
                            cx, cy = c_arr[:, 0], c_arr[:, 1]
                    self._maps_vm.map_type = resolve_wafer_map_type(map_type, cx, cy)
            self._call(_set_mtype)

        if reset_first:
            self.reset_preprocessing(target_workspace, what="all", apply_all=apply_all)

        bl_cfg = copy.deepcopy(baseline) if baseline is not None else None
        if bl_cfg is not None and "is_subtracted" not in bl_cfg:
            bl_cfg["is_subtracted"] = True

        cfg_out = self.set_fit_configuration(
            target_workspace,
            peaks=peaks,
            range_min=range_min,
            range_max=range_max,
            baseline=bl_cfg,
            fit_params=fit_params,
            apply_all=apply_all,
            reset_preprocessing=False,
        )
        fit_out = self.fit_spectrum(
            target_workspace,
            apply_all=apply_all,
            wait=True,
            timeout=timeout,
        )

        result: Dict[str, Any] = {
            "workspace": target_workspace,
            "targets": cfg_out.get("targets", []),
            "peak_labels": cfg_out.get("peak_labels", []),
            "fit_status": fit_out.get("fit_status"),
            "status": fit_out.get("status"),
            "derived_columns": [],
            "sent_to_graphs_as": None,
        }

        if collect and fit_out.get("status") == "completed":
            res_out = self.get_fit_results(
                target_workspace,
                collect=True,
                limit=5,
                send_to_graphs_as=None,
            )
            added_cols: List[str] = []
            for spec in (derived_columns or []):
                col_name = str(spec.get("name", "")).strip()
                expr = str(spec.get("expression", "")).strip()
                if col_name and expr:
                    self.enrich_fit_results(
                        target_workspace,
                        mode="expression",
                        column_name=col_name,
                        expression=expr,
                    )
                    added_cols.append(col_name)
            if send_to_graphs_as:
                self.send_results_to_graphs(
                    target_workspace, str(send_to_graphs_as), force_replace=True
                )
                self._call(lambda: self._graphs_vm.select_dataframe(str(send_to_graphs_as)))
                result["sent_to_graphs_as"] = str(send_to_graphs_as)
            if added_cols:
                res_out = self.get_fit_results(
                    target_workspace, collect=False, limit=5, send_to_graphs_as=None
                )

            def _param_summary():
                vm = self._workspace_vm(target_workspace)
                df_res = vm.df_fit_results
                if df_res is None or df_res.empty:
                    return {}
                summary: Dict[str, Dict[str, float]] = {}
                for col in df_res.columns:
                    if col in ("X", "Y", "R2"):
                        continue
                    series = df_res[col]
                    if not hasattr(series, "dtype") or series.dtype.kind not in ("i", "u", "f"):
                        continue
                    valid = series.dropna().astype(float)
                    if len(valid) == 0:
                        continue
                    summary[str(col)] = {
                        "min": round(float(valid.min()), 4),
                        "median": round(float(valid.median()), 4),
                        "mean": round(float(valid.mean()), 4),
                        "max": round(float(valid.max()), 4),
                    }
                return summary

            result.update({
                "total_rows": res_out.get("total_rows", 0),
                "columns": res_out.get("columns", []),
                "r2_summary": res_out.get("r2_summary"),
                "parameter_summary": self._call(_param_summary),
                "fit_quality": res_out.get("fit_quality"),
                "derived_columns": added_cols,
                "rows_preview": res_out.get("rows", []),
            })

        return result

    def enrich_fit_results(
        self,
        workspace: str,
        mode: str,
        column_name: str,
        expression: Optional[str] = None,
        part_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm.df_fit_results is None or vm.df_fit_results.empty:
                raise ApplicationAPIError("FIT_RESULTS_NOT_AVAILABLE", "Collect fit results first.")
            before_cols = set(vm.df_fit_results.columns)
            op = str(mode).strip().lower()
            if op == "expression":
                if not expression:
                    raise ApplicationAPIError("INVALID_EXPRESSION", "expression is required for mode='expression'.")
                try:
                    vm.compute_column_from_expression(str(column_name), str(expression))
                except Exception:
                    pass
                col_failed = (
                    column_name not in vm.df_fit_results.columns
                    or (column_name not in before_cols and vm.df_fit_results[column_name].isna().all())
                )
                if col_failed:
                    from spectroview.ai_agent.utils.safe_eval import evaluate_pandas_expression

                    val, err = evaluate_pandas_expression(vm.df_fit_results, str(expression))
                    if err is None:
                        try:
                            vm.df_fit_results[str(column_name)] = val
                        except Exception:
                            pass
            elif op == "filename_part":
                if part_index is None:
                    raise ApplicationAPIError("INVALID_EXPRESSION", "part_index is required for mode='filename_part'.")
                vm.add_column_from_filename(str(column_name), int(part_index))
            else:
                raise ApplicationAPIError("INVALID_MODE", "mode must be 'expression' or 'filename_part'.")

            if column_name not in vm.df_fit_results.columns or (column_name not in before_cols and vm.df_fit_results[column_name].isna().all()):
                raise ApplicationAPIError(
                    "ENRICHMENT_FAILED",
                    f"Column {column_name!r} could not be created or evaluated cleanly.",
                )
            return {
                "workspace": target_workspace,
                "column": column_name,
                "columns": [str(c) for c in vm.df_fit_results.columns],
                "rows": len(vm.df_fit_results),
            }

        return self._call(mutate)

    def send_results_to_graphs(
        self, workspace: str, df_name: str, force_replace: bool = False
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace, vm = self._require_spectral_vm(workspace)
            if vm.df_fit_results is None or vm.df_fit_results.empty:
                raise ApplicationAPIError("FIT_RESULTS_NOT_AVAILABLE", "Collect fit results first.")
            name = str(df_name).strip()
            if not name:
                raise ApplicationAPIError("INVALID_NAME", "df_name cannot be empty.")
            vm.send_results_to_graphs(name, force_replace=bool(force_replace))
            df = self._graphs_vm.get_dataframe(name)
            if df is None or force_replace:
                self._graphs_vm.add_dataframe(name, vm.df_fit_results.copy(), force_replace=bool(force_replace))
                df = self._graphs_vm.get_dataframe(name)
            try:
                self._graphs_vm.select_dataframe(name)
            except Exception:
                pass
            return {
                "workspace": target_workspace,
                "df_name": name,
                "rows": len(df) if df is not None else len(vm.df_fit_results),
                "columns": [str(c) for c in (df.columns if df is not None else vm.df_fit_results.columns)],
            }

        return self._call(mutate)

    def export_results(
        self,
        workspace: str,
        output_path: str,
        overwrite: bool = False,
        df_name: str = "",
    ) -> Dict[str, Any]:
        def write():
            from spectroview.api.io import export_results as export_results_file

            target_workspace = self._require_workspace(workspace)
            if target_workspace == "graphs":
                key = df_name or self._graphs_vm.selected_df_name or ""
                dataframe = self._graphs_vm.get_dataframe(key)
                if dataframe is None or dataframe.empty:
                    raise ApplicationAPIError(
                        "DATAFRAME_NOT_FOUND",
                        f"DataFrame {key!r} is not loaded or is empty.",
                    )
            else:
                vm = self._workspace_vm(target_workspace)
                dataframe = vm.df_fit_results
                if dataframe is None or dataframe.empty:
                    raise ApplicationAPIError(
                        "FIT_RESULTS_NOT_AVAILABLE", "Collect fit results before exporting them."
                    )
            path = Path(output_path).expanduser().resolve()
            if path.suffix.lower() not in (".csv", ".xlsx", ".xls"):
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", "Export path must end in .csv, .xlsx, or .xls."
                )
            if not path.parent.exists():
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", f"Parent folder does not exist: {path.parent}"
                )
            if path.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {path}. Set overwrite=true explicitly.",
                )
            try:
                exported = export_results_file(dataframe, path)
            except Exception as exc:
                raise ApplicationAPIError("EXPORT_FAILED", str(exc)) from exc
            return {
                "path": str(exported),
                "rows": len(dataframe),
                "bytes": exported.stat().st_size,
            }

        return self._call(write)
