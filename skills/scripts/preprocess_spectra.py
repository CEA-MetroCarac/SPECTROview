"""Non-destructive spectral preprocessing via SPECTROview workspaces."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _save_preprocessing_plot(kind: str, ws: Any, names: List[str], plot_out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _common.ensure_parent(plot_out)
    target = names[0]
    md = ws.store.get_map_data(target)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    y_raw = md.Y0[0] if kind == "spectra" else np.mean(md.Y0, axis=0)
    y_proc = md.y_matrix[0] if kind == "spectra" else np.mean(md.y_matrix, axis=0)

    axes[0].plot(md.x0, y_raw, color="#6c757d", lw=1.2, label="Raw (x0, Y0)")
    if md.Y_baseline is not None:
        bl = md.Y_baseline[0] if kind == "spectra" else np.mean(md.Y_baseline, axis=0)
        axes[0].plot(md.x_axis, bl, color="#e67e22", lw=1.2, ls="--", label="Baseline")
    axes[0].set_title(f"{target}: Raw Reference")
    axes[0].set_xlabel("Spectral Axis")
    axes[0].set_ylabel("Intensity")
    axes[0].legend(loc="best")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(md.x_axis, y_proc, color="#1f77b4", lw=1.4, label="Processed (x, Y)")
    axes[1].set_title(f"{target}: Processed Output")
    axes[1].set_xlabel("Spectral Axis")
    axes[1].set_ylabel("Intensity")
    axes[1].legend(loc="best")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(plot_out, dpi=150)
    plt.close(fig)
    return str(plot_out.resolve())


def _export_processed_csv(ws: Any, names: List[str], export_path: Path) -> str:
    _common.ensure_parent(export_path)
    frames = []
    for name in names:
        md = ws.store.get_map_data(name)
        x = md.x_axis
        Y = md.y_matrix
        cols = [str(v) for v in x]
        df = pd.DataFrame(Y, columns=cols)
        df.insert(0, "Y", md.coords[:, 1])
        df.insert(0, "X", md.coords[:, 0])
        df.insert(0, "Spectrum", md.fnames)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv(export_path, index=False)
    return str(export_path.resolve())


def main() -> None:
    parser = _common.SkillArgumentParser(
        description="Non-destructively preprocess spectra or maps via SPECTROview."
    )
    parser.add_argument("inputs", nargs="+", help="Input spectral files or workspace (.spectra / .maps).")
    parser.add_argument("--kind", choices=["auto", "spectra", "map"], default="auto")
    parser.add_argument("--map-type", default="auto", choices=list(_common.ALLOWED_MAP_TYPES))
    parser.add_argument("--names", default=None, help="Optional comma-separated subset of block/spectrum names.")
    parser.add_argument("--reinit", action="store_true", help="Revert loaded workspace to raw x0/Y0 first.")
    parser.add_argument("--range-min", type=float, default=None, help="Minimum X value to keep.")
    parser.add_argument("--range-max", type=float, default=None, help="Maximum X value to keep.")
    parser.add_argument("--baseline-mode", default=None,
                        choices=["arpls", "airpls", "asls", "modpoly", "sonneveld_vesser", "Linear", "Polynomial"])
    parser.add_argument("--baseline-coef", type=float, default=5.0, help="log10(lambda) for Whittaker baselines.")
    parser.add_argument("--baseline-order", type=int, default=3, help="Polynomial order for Polynomial/modpoly.")
    parser.add_argument(
        "--baseline-points",
        default=None,
        help="Anchor points for Linear/Polynomial: JSON [[x...],[y...]] or comma-separated x values (optional for Linear, which auto-anchors endpoints).",
    )
    parser.add_argument("--baseline-attached", action="store_true", help="Attach manual anchor points to smoothed Y.")
    parser.add_argument("--baseline-sigma", type=float, default=4.0, help="Gaussian sigma for attached anchors.")
    parser.add_argument("--no-subtract", action="store_true", help="Evaluate baseline without subtracting into Y.")
    parser.add_argument("--normalize", default=None, help="'max' to normalize per spectrum or a positive float divisor.")
    parser.add_argument("--x-shift", type=float, default=None, help="Additive shift applied to X axis.")
    parser.add_argument("--calibrate-si-measured", type=float, default=None,
                        help="Measured Si peak position; shifts X by (520.7 - measured).")
    parser.add_argument("--save-workspace", default=None, help="Optional .spectra or .maps output path.")
    parser.add_argument("--export-csv", default=None, help="Optional CSV output path for processed spectra.")
    parser.add_argument("--plot-out", default=None, help="Optional PNG showing raw vs processed spectra.")
    args = parser.parse_args()

    try:
        paths = [Path(p) for p in args.inputs]
        kind, ws = _common.load_any_spectral(paths, force_kind=args.kind, map_type=args.map_type)
        target_names = (
            [n.strip() for n in args.names.split(",") if n.strip()]
            if args.names
            else list(ws.names)
        )
        if not target_names:
            raise ValueError("No spectra or maps loaded.")

        if args.reinit:
            for name in target_names:
                md = ws.store.get_map_data(name)
                if md is not None and float(getattr(md, "xcorrection_value", 0.0) or 0.0) != 0.0:
                    _common.apply_x_shift_to_mapdata(md, -float(md.xcorrection_value))
                    md.xcorrection_value = 0.0
            ws.reinit(names=target_names)

        applied_x_shift = 0.0
        if args.calibrate_si_measured is not None:
            applied_x_shift += 520.7 - float(args.calibrate_si_measured)
        if args.x_shift is not None:
            applied_x_shift += float(args.x_shift)

        if applied_x_shift != 0.0:
            for name in target_names:
                md = ws.store.get_map_data(name)
                if md is None:
                    raise ValueError(f"Spectrum/map '{name}' not found.")
                _common.apply_x_shift_to_mapdata(md, applied_x_shift)

        if args.range_min is not None or args.range_max is not None:
            ws.crop(range_min=args.range_min, range_max=args.range_max, names=target_names)

        bl_cfg_template = _common.build_baseline_config(
            mode=args.baseline_mode,
            coef=args.baseline_coef,
            order=args.baseline_order,
            points_arg=args.baseline_points,
            attached=args.baseline_attached,
            sigma=args.baseline_sigma,
            is_subtracted=not args.no_subtract,
        )
        effective_bl = None
        if bl_cfg_template is not None:
            for name in target_names:
                md = ws.store.get_map_data(name)
                mat_bl = _common.materialize_baseline_config(bl_cfg_template, md.x_axis, md.y_matrix)
                effective_bl = mat_bl
                ws.set_baseline(mat_bl, names=[name])
            if not args.no_subtract:
                ws.subtract_baseline(names=target_names)

        norm_desc: Any = None
        if args.normalize is not None:
            if args.normalize.strip().lower() == "max":
                ws.normalize(factor=None, names=target_names)
                norm_desc = "max"
            else:
                factor = float(args.normalize)
                if factor == 0.0 or not np.isfinite(factor):
                    raise ValueError("Normalization divisor must be finite and non-zero.")
                ws.normalize(factor=factor, names=target_names)
                norm_desc = factor

        summaries: List[Dict[str, Any]] = []
        for name in target_names:
            md = ws.store.get_map_data(name)
            x_cur = md.x_axis
            Y_cur = md.y_matrix
            is_sub = md.is_baseline_subtracted
            sub_flag = bool(is_sub.any()) if isinstance(is_sub, np.ndarray) else bool(is_sub)
            summaries.append({
                "name": name,
                "n_spectra": int(md.n_spectra),
                "n_points_raw": int(md.n_wavenumbers),
                "n_points_processed": int(len(x_cur)),
                "x_min": float(np.min(x_cur)),
                "x_max": float(np.max(x_cur)),
                "is_baseline_subtracted": sub_flag,
                "xcorrection_value": float(md.xcorrection_value),
                "y_raw_stats": _common.summary_stats(md.Y0),
                "y_processed_stats": _common.summary_stats(Y_cur),
            })

        result: Dict[str, Any] = {
            "kind": kind,
            "operations": {
                "reinit": bool(args.reinit),
                "x_shift_applied": applied_x_shift,
                "range_min": args.range_min,
                "range_max": args.range_max,
                "baseline": effective_bl,
                "normalize": norm_desc,
            },
            "blocks": summaries,
        }
        if kind == "maps":
            result["map_type"] = ws.map_type

        if args.save_workspace:
            out_ws = _common.ensure_parent(Path(args.save_workspace))
            ws.save(out_ws)
            result["saved_workspace"] = str(out_ws.resolve())
        if args.export_csv:
            result["exported_csv"] = _export_processed_csv(ws, target_names, Path(args.export_csv))
        if args.plot_out:
            result["plot_path"] = _save_preprocessing_plot(kind, ws, target_names, Path(args.plot_out))

        _common.emit_ok(result)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
