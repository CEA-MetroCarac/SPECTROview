"""Run SPECTROview Vectorized Batch Fit (VBF) on single spectra, batches, or maps."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _load_peaks_json(arg: str, labels: Optional[List[str]]) -> Dict[str, Any]:
    from spectroview.api import fitting
    from spectroview.fit_engine.models import BATCHED_MODELS

    p = Path(arg)
    raw = p.read_text(encoding="utf-8") if p.is_file() else arg
    parsed = json.loads(raw)

    if isinstance(parsed, dict) and "0" in parsed and isinstance(parsed["0"], dict) and "peak_models" in parsed["0"]:
        fm = parsed["0"]
    elif isinstance(parsed, dict) and "peak_models" in parsed:
        fm = parsed
    elif isinstance(parsed, list):
        for i, pk in enumerate(parsed):
            m_name = pk.get("model") if isinstance(pk, dict) else None
            if m_name not in BATCHED_MODELS:
                raise ValueError(
                    f"Peak {i} has unsupported model '{m_name}'. Allowed: {sorted(BATCHED_MODELS)}."
                )
        fm = fitting.build_fit_model(parsed)
    else:
        raise ValueError("--peaks-json must be a JSON list of peak dicts, a fit_model dict, or a file path.")

    for idx_key, entry in fm.get("peak_models", {}).items():
        for m_name in entry.keys():
            if m_name not in BATCHED_MODELS:
                raise ValueError(
                    f"Peak '{idx_key}' uses unsupported model '{m_name}'. Allowed: {sorted(BATCHED_MODELS)}."
                )

    _common.ensure_peak_labels(fm, labels)
    return fm


def _check_bound_pinning(ws: Any, fit_model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Detect fitted parameters pinned against min/max bounds across spectra."""
    from spectroview.fit_engine.evaluator import VBFevaluator

    ev = VBFevaluator.from_fit_model(fit_model)
    n_total = ev._n_total
    lo_all = np.array(ev._param_lower, dtype=np.float64)
    hi_all = np.array(ev._param_upper, dtype=np.float64)
    vary_all = np.array(ev._param_vary, dtype=bool)
    names_all = list(ev._param_names)

    labels = fit_model.get("peak_labels") or []
    warnings: List[Dict[str, Any]] = []

    for block_name in ws.names:
        md = ws.store.get_map_data(block_name)
        if md is None or md.peak_params is None or md.peak_params.shape[1] != n_total:
            continue
        p = md.peak_params
        n_rows = p.shape[0]
        for k in range(n_total):
            if not vary_all[k]:
                continue
            col_name = names_all[k]
            if labels and "_" in col_name:
                pref, prop = col_name.split("_", 1)
                if pref.startswith("m") and pref[1:].isdigit():
                    idx = int(pref[1:]) - 1
                    if 0 <= idx < len(labels):
                        col_name = f"{prop}_{labels[idx]}"

            lo = lo_all[k]
            hi = hi_all[k]
            if np.isfinite(lo):
                tol_lo = max(1e-6, 1e-4 * max(abs(lo), 1.0))
                n_lo = int(np.count_nonzero(np.abs(p[:, k] - lo) <= tol_lo))
                if n_lo > 0 and (n_lo / n_rows) >= 0.1:
                    warnings.append({
                        "block": block_name,
                        "parameter": col_name,
                        "bound": "min",
                        "bound_value": float(lo),
                        "n_pinned": n_lo,
                        "n_total": int(n_rows),
                        "fraction": float(n_lo / n_rows),
                    })
            if np.isfinite(hi):
                tol_hi = max(1e-6, 1e-4 * max(abs(hi), 1.0))
                n_hi = int(np.count_nonzero(np.abs(p[:, k] - hi) <= tol_hi))
                if n_hi > 0 and (n_hi / n_rows) >= 0.1:
                    warnings.append({
                        "block": block_name,
                        "parameter": col_name,
                        "bound": "max",
                        "bound_value": float(hi),
                        "n_pinned": n_hi,
                        "n_total": int(n_rows),
                        "fraction": float(n_hi / n_rows),
                    })
    return warnings


def _save_fit_plot(kind: str, ws: Any, plot_out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _common.ensure_parent(plot_out)

    # Select up to 4 representative spectra (median R2 for maps, else first blocks)
    samples = []
    if kind == "maps":
        md = ws.store.get_map_data(ws.names[0])
        if md.fit_r2 is not None and md.n_spectra > 1:
            med_r2 = float(np.nanmedian(md.fit_r2))
            rep_idx = int(np.nanargmin(np.abs(md.fit_r2 - med_r2)))
            samples.append((f"{md.name} (pixel #{rep_idx}, median R²)", md, rep_idx))
        else:
            samples.append((f"{md.name} (pixel #0)", md, 0))
    else:
        for name in ws.names[:4]:
            md = ws.store.get_map_data(name)
            samples.append((name, md, 0))

    n_panels = len(samples)
    fig, axes = plt.subplots(2, n_panels, figsize=(6.2 * n_panels, 6.0), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)

    for col_i, (label, md, row_i) in enumerate(samples):
        ax_top = axes[0, col_i]
        ax_bot = axes[1, col_i]
        x = md.x_axis
        y_data = md.y_matrix[row_i]
        ax_top.plot(x, y_data, color="#2c3e50", lw=1.2, label="Data")
        if md.Y_bestfit is not None:
            y_fit = md.Y_bestfit[row_i]
            ax_top.plot(x, y_fit, color="#e74c3c", lw=1.5, label="Total Fit")
            resid = y_data - y_fit
            ax_bot.axhline(0.0, color="#7f8c8d", lw=0.8, ls="--")
            ax_bot.plot(x, resid, color="#8e44ad", lw=1.0)
        if md.Y_peaks:
            pk_labels = (md.fit_model or {}).get("peak_labels") or [f"P{j + 1}" for j in range(len(md.Y_peaks))]
            for j, p_arr in enumerate(md.Y_peaks):
                lbl = pk_labels[j] if j < len(pk_labels) else f"P{j + 1}"
                ax_top.plot(x, p_arr[row_i], lw=1.0, ls="--", alpha=0.85, label=lbl)

        r2_val = float(md.fit_r2[row_i]) if md.fit_r2 is not None else float("nan")
        ax_top.set_title(f"{label} (R²={r2_val:.4f})")
        ax_top.set_ylabel("Intensity")
        ax_top.legend(loc="best", fontsize=8)
        ax_top.grid(True, linestyle="--", alpha=0.35)
        ax_bot.set_ylabel("Residual")
        ax_bot.set_xlabel("Spectral Axis")
        ax_bot.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(plot_out, dpi=150)
    plt.close(fig)
    return str(plot_out.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SPECTROview VBF fitting on spectra or maps.")
    parser.add_argument("inputs", nargs="+", help="Input spectral files or workspace (.spectra / .maps).")
    parser.add_argument("--kind", choices=["auto", "spectra", "map"], default="auto")
    parser.add_argument("--map-type", default="2Dmap", choices=["2Dmap", "wafer_300", "wafer_200", "wafer_100"])
    parser.add_argument("--template", default=None, help="Path to GUI-compatible fit-model JSON template.")
    parser.add_argument("--peaks-json", default=None, help="Inline JSON or path to JSON peak list / fit_model.")
    parser.add_argument("--labels", default=None, help="Optional comma-separated peak labels.")
    parser.add_argument("--range-min", type=float, default=None)
    parser.add_argument("--range-max", type=float, default=None)
    parser.add_argument("--baseline-mode", default=None,
                        choices=["arpls", "airpls", "asls", "modpoly", "sonneveld_vesser", "Linear", "Polynomial"])
    parser.add_argument("--baseline-coef", type=float, default=5.0)
    parser.add_argument("--baseline-order", type=int, default=3)
    parser.add_argument("--baseline-points", default=None)
    parser.add_argument("--baseline-attached", action="store_true")
    parser.add_argument("--baseline-sigma", type=float, default=4.0)
    parser.add_argument("--loss", default=None, choices=["linear", "soft_l1", "huber"])
    parser.add_argument("--f-scale", type=float, default=None)
    parser.add_argument("--max-ite", type=int, default=None)
    parser.add_argument("--xtol", type=float, default=None)
    parser.add_argument("--ftol", type=float, default=None)
    parser.add_argument("--coef-noise", type=float, default=None)
    parser.add_argument("--fit-negative", action="store_true")
    parser.add_argument("--min-r2", type=float, default=0.90, help="R² quality threshold for warnings.")
    parser.add_argument("--only-converged", action="store_true", help="Filter collected rows to converged spectra.")
    parser.add_argument("--export-results", default=None, help="Optional .csv or .xlsx export path.")
    parser.add_argument("--save-workspace", default=None, help="Optional .spectra or .maps workspace path.")
    parser.add_argument("--save-template", default=None, help="Optional .json fit-model template output path.")
    parser.add_argument("--plot-out", default=None, help="Optional PNG path showing data, fit, components, residuals.")
    args = parser.parse_args()

    try:
        from spectroview.api import fitting, io

        if args.template and args.peaks_json:
            raise ValueError("Provide either --template or --peaks-json, not both.")

        paths = [Path(p) for p in args.inputs]
        kind, ws = _common.load_any_spectral(paths, force_kind=args.kind, map_type=args.map_type)
        labels = [l.strip() for l in args.labels.split(",") if l.strip()] if args.labels else None

        base_fit_model: Optional[Dict[str, Any]] = None
        if args.template:
            base_fit_model = fitting.load_fit_model_template(Path(args.template))
            _common.ensure_peak_labels(base_fit_model, labels)
        elif args.peaks_json:
            base_fit_model = _load_peaks_json(args.peaks_json, labels)

        bl_cfg = _common.build_baseline_config(
            mode=args.baseline_mode,
            coef=args.baseline_coef,
            order=args.baseline_order,
            points_arg=args.baseline_points,
            attached=args.baseline_attached,
            sigma=args.baseline_sigma,
            is_subtracted=True,
        )

        effective_models: Dict[str, Dict[str, Any]] = {}
        for name in ws.names:
            md = ws.store.get_map_data(name)
            fm = base_fit_model if base_fit_model is not None else md.fit_model
            if not fm:
                raise ValueError(
                    f"No fit model provided (--template or --peaks-json) and '{name}' has no attached fit_model."
                )
            fm_merged = _common.merge_existing_preprocessing(
                md, fm, range_min=args.range_min, range_max=args.range_max, baseline_cfg=bl_cfg
            )
            _common.ensure_peak_labels(fm_merged, labels)

            fp = dict(fm_merged.get("fit_params") or {})
            if args.loss is not None:
                fp["loss"] = args.loss
            if args.f_scale is not None:
                fp["f_scale"] = float(args.f_scale)
            if args.max_ite is not None:
                fp["max_ite"] = int(args.max_ite)
            if args.xtol is not None:
                fp["xtol"] = float(args.xtol)
            if args.ftol is not None:
                fp["ftol"] = float(args.ftol)
            if args.coef_noise is not None:
                fp["coef_noise"] = float(args.coef_noise)
            if args.fit_negative:
                fp["fit_negative"] = True
            fm_merged["fit_params"] = fp

            ws.set_fit_model(fm_merged, names=[name])
            effective_models[name] = fm_merged

        t0 = time.perf_counter()
        if kind == "maps":
            ws.fit(map_names=list(ws.names))
        else:
            ws.fit(names=list(ws.names))
        elapsed_s = time.perf_counter() - t0

        df = ws.collect_results(only_converged=args.only_converged)

        n_total = 0
        n_converged = 0
        all_r2: List[np.ndarray] = []
        low_r2_items: List[str] = []
        bound_warnings: List[Dict[str, Any]] = []

        for name in ws.names:
            md = ws.store.get_map_data(name)
            n_total += int(md.n_spectra)
            if md.fit_success is not None:
                n_converged += int(np.count_nonzero(md.fit_success))
            if md.fit_r2 is not None:
                all_r2.append(md.fit_r2)
                bad_idx = np.flatnonzero(~np.isfinite(md.fit_r2) | (md.fit_r2 < args.min_r2))
                for i in bad_idx[:20]:
                    low_r2_items.append(md.fnames[i] if i < len(md.fnames) else f"{name}#{i}")
            bound_warnings.extend(_check_bound_pinning(ws, effective_models[name]))

        r2_vec = np.concatenate(all_r2) if all_r2 else np.array([], dtype=np.float64)
        param_summary: Dict[str, Any] = {}
        rows: List[Dict[str, Any]] = []
        rows_truncated = False
        if df is not None and not df.empty:
            for col in df.columns:
                if col in ("Filename", "X", "Y", "Zone", "Quadrant"):
                    continue
                if np.issubdtype(df[col].dtype, np.number):
                    param_summary[col] = _common.summary_stats(df[col].to_numpy())
            if len(df) > 50:
                rows_truncated = True
                rows = df.head(50).to_dict(orient="records")
            else:
                rows = df.to_dict(orient="records")

        payload: Dict[str, Any] = {
            "kind": kind,
            "elapsed_seconds": float(elapsed_s),
            "ms_per_spectrum": float(elapsed_s / max(n_total, 1) * 1000.0),
            "validation": {
                "n_total": n_total,
                "n_converged": n_converged,
                "convergence_rate": float(n_converged / max(n_total, 1)),
                "r_squared": _common.summary_stats(r2_vec),
                "min_r2_threshold": float(args.min_r2),
                "n_below_min_r2": len(low_r2_items),
                "below_min_r2_sample": low_r2_items[:10],
                "bound_warnings": bound_warnings,
            },
            "parameter_summary": param_summary,
            "n_result_rows": int(len(df)) if df is not None else 0,
            "rows_truncated": rows_truncated,
            "rows": rows,
        }

        if args.export_results:
            if df is None or df.empty:
                raise ValueError("No fit result rows available to export.")
            out_res = _common.ensure_parent(Path(args.export_results))
            io.export_results(df, out_res)
            payload["exported_results"] = str(out_res.resolve())

        if args.save_workspace:
            out_ws = _common.ensure_parent(Path(args.save_workspace))
            ws.save(out_ws)
            payload["saved_workspace"] = str(out_ws.resolve())

        if args.save_template:
            out_tpl = _common.ensure_parent(Path(args.save_template))
            first_model = effective_models[ws.names[0]]
            fitting.save_fit_model_template(first_model, out_tpl)
            payload["saved_template"] = str(out_tpl.resolve())

        if args.plot_out:
            payload["plot_path"] = _save_fit_plot(kind, ws, Path(args.plot_out))

        _common.emit_ok(payload)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
