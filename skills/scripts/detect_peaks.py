"""Detect spectral peaks and generate a GUI-compatible SPECTROview fit_model template."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _estimate_noise_and_clean(y_raw: np.ndarray) -> Tuple[np.ndarray, float]:
    arr = np.asarray(y_raw, dtype=np.float64).copy()
    idx_pos = np.arange(len(arr), dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.all(finite):
        if np.any(finite):
            arr[~finite] = np.interp(idx_pos[~finite], idx_pos[finite], arr[finite])
        else:
            arr[:] = 0.0

    if len(arr) >= 4:
        d2 = np.diff(arr, n=2)
        noise = float(np.median(np.abs(d2 - np.median(d2))) / (0.6745 * math.sqrt(6.0)))
    elif len(arr) >= 2:
        d1 = np.diff(arr)
        noise = float(np.median(np.abs(d1 - np.median(d1))) / (0.6745 * math.sqrt(2.0)))
    else:
        noise = 0.0

    q10, q50, q90 = np.percentile(arr, [10, 50, 90])
    iqr_hi = max(float(q90 - q50), noise * 3.0, 1e-9)
    arr_clean = np.maximum(arr, float(q10) - 2.0 * iqr_hi)
    return arr_clean, noise


def main() -> None:
    parser = _common.SkillArgumentParser(
        description="Detect peaks and build a SPECTROview fit_model template."
    )
    parser.add_argument("inputs", nargs="+", help="Input spectrum/map file or workspace.")
    parser.add_argument("--kind", choices=["auto", "spectra", "map"], default="auto")
    parser.add_argument("--pixel-idx", type=int, default=None,
                        help="For maps, detect peaks on this 0-based pixel index instead of mean + p95 envelope.")
    parser.add_argument("--range-min", type=float, default=None)
    parser.add_argument("--range-max", type=float, default=None)
    parser.add_argument("--baseline-mode", default=None,
                        choices=["arpls", "airpls", "asls", "modpoly", "sonneveld_vesser", "Linear", "Polynomial"])
    parser.add_argument("--baseline-coef", type=float, default=5.0)
    parser.add_argument("--baseline-order", type=int, default=3)
    parser.add_argument("--baseline-points", default=None)
    parser.add_argument("--baseline-attached", action="store_true")
    parser.add_argument("--baseline-sigma", type=float, default=4.0)
    parser.add_argument("--model", default="Lorentzian",
                        choices=["Lorentzian", "Gaussian", "PseudoVoigt", "GaussianAsym", "LorentzianAsym", "Fano"])
    parser.add_argument("--prominence-snr", type=float, default=5.0,
                        help="Minimum peak prominence in units of MAD noise.")
    parser.add_argument("--min-prominence-rel", type=float, default=0.02,
                        help="Minimum prominence as a fraction of positive dynamic range.")
    parser.add_argument("--min-distance", type=int, default=5, help="Minimum channel spacing between peaks.")
    parser.add_argument("--max-peaks", type=int, default=8)
    parser.add_argument("--max-shift", type=float, default=None,
                        help="Half-width of x0 bounds around detected center (auto-scaled if omitted).")
    parser.add_argument("--min-fwhm", type=float, default=None)
    parser.add_argument("--max-fwhm", type=float, default=None)
    parser.add_argument("--labels", default=None, help="Optional comma-separated peak labels.")
    parser.add_argument("--save-template", default=None, help="Optional JSON path for GUI-compatible fit template.")
    args = parser.parse_args()

    try:
        from scipy.ndimage import percentile_filter
        from scipy.signal import find_peaks, peak_widths
        from spectroview.api import fitting, preprocessing

        paths = [Path(p) for p in args.inputs]
        kind, ws = _common.load_any_spectral(paths, force_kind=args.kind)
        first_name = ws.names[0]
        md = ws.store.get_map_data(first_name)

        x = md.x_axis.copy()
        Y = md.y_matrix.astype(np.float64)

        p95_target = None
        if kind == "maps":
            if args.pixel_idx is not None:
                if args.pixel_idx < 0 or args.pixel_idx >= Y.shape[0]:
                    raise IndexError(f"pixel-idx {args.pixel_idx} out of range [0, {Y.shape[0] - 1}].")
                y_target = Y[args.pixel_idx : args.pixel_idx + 1]
                primary_source = f"pixel_{args.pixel_idx}"
            else:
                act = (
                    np.asarray(md.is_active, dtype=bool)
                    if getattr(md, "is_active", None) is not None and len(md.is_active) == Y.shape[0]
                    else np.ones(Y.shape[0], dtype=bool)
                )
                act_idx = np.flatnonzero(act)
                if act_idx.size == 0:
                    act_idx = np.arange(Y.shape[0])
                if act_idx.size > 512:
                    act_idx = act_idx[np.linspace(0, act_idx.size - 1, 512, dtype=int)]
                y_target = np.nanmean(Y[act_idx], axis=0, keepdims=True)
                p95_target = np.nanpercentile(Y[act_idx], 95, axis=0, keepdims=True)
                primary_source = "mean"
        else:
            y_target = Y[0:1]
            primary_source = "spectrum"

        if len(x) > 1 and x[0] > x[-1]:
            order = np.argsort(x)
            x = x[order]
            y_target = y_target[:, order]
            if p95_target is not None:
                p95_target = p95_target[:, order]

        if args.range_min is not None or args.range_max is not None:
            x_crop, y_target = preprocessing.crop_spectra(x, y_target, args.range_min, args.range_max)
            if p95_target is not None:
                _, p95_target = preprocessing.crop_spectra(x, p95_target, args.range_min, args.range_max)
            x = x_crop
            if len(x) < 5:
                raise ValueError("Cropped range has fewer than 5 points.")

        bl_cfg = _common.build_baseline_config(
            mode=args.baseline_mode,
            coef=args.baseline_coef,
            order=args.baseline_order,
            points_arg=args.baseline_points,
            attached=args.baseline_attached,
            sigma=args.baseline_sigma,
            is_subtracted=True,
            x_ref=x,
            y_ref=y_target,
        )
        if bl_cfg is not None:
            y_target, _ = preprocessing.subtract_baseline(x, y_target, bl_cfg)
            if p95_target is not None:
                p95_bl = _common.materialize_baseline_config(bl_cfg, x, p95_target)
                p95_target, _ = preprocessing.subtract_baseline(x, p95_target, p95_bl)

        dx_med = float(np.median(np.abs(np.diff(x)))) if len(x) > 1 else 1.0
        x_span = float(x[-1] - x[0])
        idx_pos = np.arange(len(x), dtype=np.float64)

        def _scan_curve(curve_1d: np.ndarray, source_tag: str):
            y_clean, noise_val = _estimate_noise_and_clean(curve_1d)
            if bl_cfg is not None or bool(
                np.any(md.is_baseline_subtracted)
                if isinstance(md.is_baseline_subtracted, np.ndarray)
                else md.is_baseline_subtracted
            ):
                local_bl = np.zeros_like(y_clean)
            elif len(y_clean) >= 15:
                win_pts = max(15, min(251, len(y_clean) // 4))
                local_bl = percentile_filter(y_clean, percentile=15, size=win_pts, mode="nearest")
            else:
                local_bl = np.full_like(y_clean, float(np.percentile(y_clean, 15)))

            y_corr = np.maximum(y_clean - local_bl, 0.0)
            pos_span = float(np.max(y_corr))
            if len(local_bl) >= 3:
                lin_trend = np.linspace(float(local_bl[0]), float(local_bl[-1]), len(local_bl))
                bl_curve = float(np.max(np.abs(local_bl - lin_trend)))
            else:
                bl_curve = 0.0
            rec_bl = "arpls" if bl_curve > max(noise_val * 4.0, pos_span * 0.04, 1e-12) else "Linear"

            thresh = max(
                args.prominence_snr * max(noise_val, 1e-12),
                args.min_prominence_rel * max(pos_span, 1e-12),
            )
            p_idx, props = find_peaks(y_corr, prominence=thresh, distance=max(1, args.min_distance))
            records: List[Dict[str, Any]] = []
            if len(p_idx) > 0:
                widths, _, left_ips, right_ips = peak_widths(y_corr, p_idx, rel_height=0.5)
                for k, raw_i in enumerate(p_idx):
                    pi = int(raw_i)
                    amp_above = float(y_corr[pi])
                    snr_v = amp_above / max(noise_val, 1e-12)
                    if len(x) > 60 and widths[k] < 1.3 and snr_v < 40.0:
                        continue
                    x0_v = float(x[pi])
                    lx = float(np.interp(left_ips[k], idx_pos, x))
                    rx = float(np.interp(right_ips[k], idx_pos, x))
                    fwhm_v = max(rx - lx, dx_med * 1.5)
                    asym_v = (rx - x0_v) / max(x0_v - lx, dx_med * 0.5)
                    records.append({
                        "x0": x0_v,
                        "ampli_est": max(amp_above, 1e-6),
                        "fwhm_est": fwhm_v,
                        "prominence": float(props["prominences"][k]),
                        "snr": snr_v,
                        "asymmetry": round(float(asym_v), 3),
                        "source": source_tag,
                    })
            return records, noise_val, thresh, rec_bl

        candidates, noise, prom_thresh, rec_bl = _scan_curve(y_target[0], primary_source)

        if p95_target is not None:
            p95_cands, _, _, _ = _scan_curve(p95_target[0], "map_p95")
            for cand in p95_cands:
                min_sep = max(0.6 * cand["fwhm_est"], dx_med * max(3, args.min_distance))
                if all(abs(cand["x0"] - p["x0"]) > min_sep for p in candidates):
                    candidates.append(cand)

        if not candidates:
            raise ValueError(
                f"No peaks found above prominence threshold {prom_thresh:.3g} "
                f"(noise={noise:.3g}). Lower --prominence-snr or --min-prominence-rel."
            )

        candidates.sort(key=lambda item: item["prominence"], reverse=True)
        selected = candidates[: args.max_peaks]
        selected.sort(key=lambda item: item["x0"])

        max_shift = float(args.max_shift) if args.max_shift is not None else (
            min(15.0, 0.1 * x_span) if x_span > 20.0 else 0.05 * x_span
        )
        min_fwhm = float(args.min_fwhm) if args.min_fwhm is not None else max(dx_med * 0.5, 1e-4 * x_span)
        max_fwhm = float(args.max_fwhm) if args.max_fwhm is not None else max(x_span * 0.5, min_fwhm * 10.0)

        y_max_global = max(float(np.max(y_target[0])), max(c["ampli_est"] for c in selected))
        peak_defs: List[Dict[str, Any]] = []
        detected_table: List[Dict[str, Any]] = []

        for rec in selected:
            x0_est = float(rec["x0"])
            amp_est = float(rec["ampli_est"])
            fwhm_est = float(np.clip(rec["fwhm_est"], min_fwhm * 1.1, max_fwhm * 0.9))

            p_def: Dict[str, Any] = {
                "model": args.model,
                "x0": {"value": x0_est, "min": x0_est - max_shift, "max": x0_est + max_shift},
                "ampli": {"value": amp_est, "min": 0.0, "max": max(amp_est * 100.0, y_max_global * 100.0)},
            }
            if args.model in ("GaussianAsym", "LorentzianAsym"):
                p_def["fwhm_l"] = {"value": fwhm_est, "min": min_fwhm, "max": max_fwhm}
                p_def["fwhm_r"] = {"value": fwhm_est, "min": min_fwhm, "max": max_fwhm}
            else:
                p_def["fwhm"] = {"value": fwhm_est, "min": min_fwhm, "max": max_fwhm}

            if args.model == "PseudoVoigt":
                p_def["alpha"] = {"value": 0.5, "min": 0.0, "max": 1.0}
            elif args.model == "Fano":
                p_def["q"] = {"value": 20.0, "min": -200.0, "max": 200.0}
                p_def["ampli"]["value"] = amp_est / (20.0 ** 2 + 1.0)

            peak_defs.append(p_def)
            detected_table.append({
                "x0": round(x0_est, 4),
                "ampli_est": round(amp_est, 4),
                "fwhm_est": round(fwhm_est, 4),
                "prominence": round(float(rec["prominence"]), 4),
                "snr": round(float(rec["snr"]), 2),
                "asymmetry": rec["asymmetry"],
                "source": rec["source"],
            })

        fit_model = fitting.build_fit_model(peak_defs)
        if args.range_min is not None:
            fit_model["range_min"] = float(args.range_min)
        if args.range_max is not None:
            fit_model["range_max"] = float(args.range_max)
        if bl_cfg is not None:
            fit_model["baseline"] = bl_cfg

        labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()] if args.labels else None
        _common.ensure_peak_labels(fit_model, labels)

        cal_hint = _common.detect_si_calibration_hint(
            detected_table,
            float(x[0]),
            float(x[-1]),
            float(getattr(md, "xcorrection_value", 0.0) or 0.0),
        )

        payload: Dict[str, Any] = {
            "source_block": first_name,
            "kind": kind,
            "noise_mad": round(noise, 6),
            "prominence_threshold": round(prom_thresh, 6),
            "recommended_baseline": bl_cfg["mode"] if bl_cfg is not None else rec_bl,
            "n_peaks": len(detected_table),
            "detected_peaks": detected_table,
            "fit_model": fit_model,
        }
        if cal_hint is not None:
            payload["calibration_hint"] = cal_hint
        if args.save_template:
            tpl_path = _common.ensure_parent(Path(args.save_template))
            fitting.save_fit_model_template(fit_model, tpl_path)
            payload["saved_template"] = str(tpl_path.resolve())

        _common.emit_ok(payload)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
