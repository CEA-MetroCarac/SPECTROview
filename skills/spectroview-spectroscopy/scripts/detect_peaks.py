"""Detect spectral peaks and generate a GUI-compatible SPECTROview fit_model template."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect peaks and build a SPECTROview fit_model template.")
    parser.add_argument("inputs", nargs="+", help="Input spectrum/map file or workspace.")
    parser.add_argument("--kind", choices=["auto", "spectra", "map"], default="auto")
    parser.add_argument("--pixel-idx", type=int, default=None,
                        help="For maps, detect peaks on this 0-based pixel index instead of the mean spectrum.")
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
    parser.add_argument("--prominence-snr", type=float, default=6.0,
                        help="Minimum peak prominence in units of MAD noise.")
    parser.add_argument("--min-prominence-rel", type=float, default=0.03,
                        help="Minimum prominence as a fraction of dynamic range.")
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
        from scipy.signal import find_peaks, peak_widths
        from spectroview.api import fitting, preprocessing
        from spectroview.fit_engine.noise import mad_noise

        paths = [Path(p) for p in args.inputs]
        kind, ws = _common.load_any_spectral(paths, force_kind=args.kind)
        first_name = ws.names[0]
        md = ws.store.get_map_data(first_name)

        x = md.x_axis.copy()
        Y = md.y_matrix.astype(np.float64)
        if kind == "maps":
            if args.pixel_idx is not None:
                if args.pixel_idx < 0 or args.pixel_idx >= Y.shape[0]:
                    raise IndexError(f"pixel-idx {args.pixel_idx} out of range [0, {Y.shape[0] - 1}].")
                y_target = Y[args.pixel_idx:args.pixel_idx + 1]
            else:
                y_target = np.mean(Y, axis=0, keepdims=True)
        else:
            y_target = Y[0:1]

        # Sort ascending if needed before cropping and peak detection
        if len(x) > 1 and x[0] > x[-1]:
            order = np.argsort(x)
            x = x[order]
            y_target = y_target[:, order]

        if args.range_min is not None or args.range_max is not None:
            x, y_target = preprocessing.crop_spectra(x, y_target, args.range_min, args.range_max)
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
        )
        if bl_cfg is not None:
            y_target, _ = preprocessing.subtract_baseline(x, y_target, bl_cfg)

        y_1d = y_target[0]
        noise = float(mad_noise(y_target, axis=1)[0])
        dyn_range = float(np.max(y_1d) - np.median(y_1d))
        prom_thresh = max(args.prominence_snr * max(noise, 1e-12), args.min_prominence_rel * max(dyn_range, 1e-12))

        peaks, props = find_peaks(y_1d, prominence=prom_thresh, distance=max(1, args.min_distance))
        if len(peaks) == 0:
            raise ValueError(
                f"No peaks found above prominence threshold {prom_thresh:.3g} "
                f"(noise={noise:.3g}, dyn_range={dyn_range:.3g}). Lower --prominence-snr or --min-prominence-rel."
            )

        widths, _, _, _ = peak_widths(y_1d, peaks, rel_height=0.5)
        dx_med = float(np.median(np.abs(np.diff(x)))) if len(x) > 1 else 1.0
        x_span = float(x[-1] - x[0])

        # Select strongest max_peaks, then sort by ascending x0
        prominences = props["prominences"]
        keep = np.argsort(prominences)[::-1][:args.max_peaks]
        keep = keep[np.argsort(peaks[keep])]

        max_shift = float(args.max_shift) if args.max_shift is not None else (
            min(15.0, 0.1 * x_span) if x_span > 20.0 else 0.05 * x_span
        )
        min_fwhm = float(args.min_fwhm) if args.min_fwhm is not None else max(dx_med * 0.5, 1e-4 * x_span)
        max_fwhm = float(args.max_fwhm) if args.max_fwhm is not None else max(x_span * 0.5, min_fwhm * 10.0)

        y_max_global = float(np.max(y_1d))
        peak_defs: List[Dict[str, Any]] = []
        detected_table: List[Dict[str, Any]] = []

        for idx in keep:
            p_i = int(peaks[idx])
            x0_est = float(x[p_i])
            amp_est = max(float(y_1d[p_i]), 1e-6)
            fwhm_est = float(np.clip(widths[idx] * dx_med, min_fwhm * 1.1, max_fwhm * 0.9))
            prom_val = float(prominences[idx])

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
                "x0": x0_est,
                "ampli_est": amp_est,
                "fwhm_est": fwhm_est,
                "prominence": prom_val,
                "snr": prom_val / max(noise, 1e-12),
            })

        fit_model = fitting.build_fit_model(peak_defs)
        if args.range_min is not None:
            fit_model["range_min"] = float(args.range_min)
        if args.range_max is not None:
            fit_model["range_max"] = float(args.range_max)
        if bl_cfg is not None:
            fit_model["baseline"] = bl_cfg

        labels = [l.strip() for l in args.labels.split(",")] if args.labels else None
        _common.ensure_peak_labels(fit_model, labels)

        payload: Dict[str, Any] = {
            "source_block": first_name,
            "kind": kind,
            "noise_mad": noise,
            "prominence_threshold": prom_thresh,
            "n_peaks": len(detected_table),
            "detected_peaks": detected_table,
            "fit_model": fit_model,
        }
        if args.save_template:
            tpl_path = _common.ensure_parent(Path(args.save_template))
            fitting.save_fit_model_template(fit_model, tpl_path)
            payload["saved_template"] = str(tpl_path.resolve())

        _common.emit_ok(payload)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
