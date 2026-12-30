"""Run SPECTROview Vectorized Batch Fit (VBF) on single spectra, batches, or maps."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _check_bound_pinning(ws: Any, fit_model: Dict[str, Any], block_name: str) -> List[Dict[str, Any]]:
    """Detect fitted parameters pinned against min/max bounds across spectra."""
    from spectroview.fit_engine.evaluator import VBFevaluator

    md = ws.store.get_map_data(block_name)
    ev = VBFevaluator.from_fit_model(fit_model)
    n_total = ev._n_total
    if md is None or md.peak_params is None or md.peak_params.shape[1] != n_total:
        return []

    lo_all = np.array(ev._param_lower, dtype=np.float64)
    hi_all = np.array(ev._param_upper, dtype=np.float64)
    vary_all = np.array(ev._param_vary, dtype=bool)
    names_all = list(ev._param_names)

    labels = fit_model.get("peak_labels") or []
    warnings: List[Dict[str, Any]] = []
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
                    "fraction": round(float(n_lo / n_rows), 4),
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
                    "fraction": round(float(n_hi / n_rows), 4),
                })
    return warnings


def _check_unmodeled_residuals(md: Any, block_name: str) -> List[Dict[str, Any]]:
    """Detect structured positive residual peaks indicating missing peak components."""
    y_bf = getattr(md, "Y_bestfit", None)
    x_ax = np.asarray(md.x_axis, dtype=np.float64)
    if y_bf is None or len(x_ax) < 8 or len(y_bf) != md.n_spectra:
        return []

    act = (
        np.asarray(md.is_active, dtype=bool)
        if getattr(md, "is_active", None) is not None and len(md.is_active) == md.n_spectra
        else np.ones(md.n_spectra, dtype=bool)
    )
    if md.fit_success is not None and len(md.fit_success) == md.n_spectra:
        act = act & np.asarray(md.fit_success, dtype=bool)

    valid_rows = np.flatnonzero(act & np.any(np.asarray(y_bf, dtype=np.float64) != 0.0, axis=1))
    if valid_rows.size == 0:
        return []
    if valid_rows.size > 256:
        valid_rows = valid_rows[np.linspace(0, valid_rows.size - 1, 256, dtype=int)]

    y_obs = np.asarray(md.y_matrix[valid_rows], dtype=np.float64)
    y_mod = np.asarray(y_bf[valid_rows], dtype=np.float64)
    if y_obs.shape != y_mod.shape:
        return []

    res_mat = y_obs - y_mod
    if x_ax[0] > x_ax[-1]:
        x_ax = x_ax[::-1]
        res_mat = res_mat[:, ::-1]
        y_mod = y_mod[:, ::-1]

    if res_mat.shape[0] == 1:
        res_p90 = res_mat[0]
        mod_hi = float(np.nanmax(y_mod[0]))
        mod_lo = float(np.nanmin(y_mod[0]))
    else:
        res_p90 = np.nanpercentile(res_mat, 90, axis=0)
        mod_hi = float(np.nanmax(np.nanpercentile(y_mod, 90, axis=0)))
        mod_lo = float(np.nanmin(np.nanpercentile(y_mod, 10, axis=0)))

    sig_span = max(mod_hi - mod_lo, 0.0)
    d2_res = np.diff(res_mat, n=2, axis=1)
    fin_d2 = d2_res[np.isfinite(d2_res)]
    sigma_res = (
        float(np.median(np.abs(fin_d2 - np.median(fin_d2))) / (0.6745 * math.sqrt(6.0)))
        if fin_d2.size > 0
        else 0.0
    )
    thresh = max(sigma_res * 6.0, sig_span * 0.08, 1e-9)
    res_pos = np.nan_to_num(res_p90, nan=0.0)
    if float(np.max(res_pos)) <= thresh:
        return []

    from scipy.signal import find_peaks

    r_idx, r_props = find_peaks(
        np.maximum(res_pos, 0.0),
        height=thresh,
        prominence=thresh * 0.6,
        width=2,
    )
    if r_idx.size == 0:
        return []

    top_k = np.argsort(r_props["prominences"])[::-1][:3]
    xs = sorted(round(float(x_ax[r_idx[k]]), 2) for k in top_k)
    return [{
        "block": block_name,
        "peak_positions": xs,
        "message": (
            f"Unmodeled positive residual peak(s) near X={xs} in '{block_name}'; "
            "consider adding missing peak component(s)."
        ),
    }]


def _apply_derived_columns(df: Any, derived_args: Optional[List[str]]) -> List[str]:
    """Compute optional derived columns via sandboxed pandas evaluation."""
    if not derived_args or df is None or df.empty:
        return []

    from spectroview.ai_features.utils.safe_eval import evaluate_pandas_expression

    pairs: List[tuple[str, str]] = []
    for raw in derived_args:
        text = raw.strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("--derived-columns JSON must be an object of {col_name: expression}.")
            for k, v in parsed.items():
                pairs.append((str(k).strip(), str(v).strip()))
        elif "=" in text:
            col_name, expr = text.split("=", 1)
            pairs.append((col_name.strip(), expr.strip()))
        else:
            raise ValueError(
                f"Invalid --derived-columns entry {raw!r}; expected 'col_name=expression' or JSON dict."
            )

    added: List[str] = []
    for col_name, expr in pairs:
        if not col_name or not expr:
            raise ValueError(f"Empty column name or expression in --derived-columns: {col_name!r}={expr!r}")
        try:
            df[col_name] = df.eval(expr)
        except Exception:
            val, err = evaluate_pandas_expression(df, expr)
            if err is not None:
                raise ValueError(f"Failed to compute derived column '{col_name}': {err}")
            df[col_name] = val
        added.append(col_name)
    return added


def _save_fit_plot(kind: str, ws: Any, plot_out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _common.ensure_parent(plot_out)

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
                ax_top.fill_between(x, 0.0, p_arr[row_i], alpha=0.18, linewidth=0)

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
    parser = _common.SkillArgumentParser(
        description="Run SPECTROview VBF fitting on spectra or maps."
    )
    parser.add_argument("inputs", nargs="+", help="Input spectral files or workspace (.spectra / .maps).")
    parser.add_argument("--kind", choices=["auto", "spectra", "map"], default="auto")
    parser.add_argument("--map-type", default="auto", choices=list(_common.ALLOWED_MAP_TYPES))
    parser.add_argument("--template", default=None, help="Path to GUI or MCP fit-model JSON template.")
    parser.add_argument("--peaks-json", default=None, help="Inline JSON or path to JSON peak list / fit_model.")
    parser.add_argument("--labels", default=None, help="Optional comma-separated peak labels.")
    parser.add_argument("--x-shift", type=float, default=None, help="Optional additive X shift applied before fitting.")
    parser.add_argument("--calibrate-si-measured", type=float, default=None,
                        help="Measured Si peak position; shifts X by (520.7 - measured) before fitting.")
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
    parser.add_argument(
        "--derived-columns",
        action="append",
        default=None,
        help="Optional derived column(s): 'col_name=expression' (repeatable) or JSON dict.",
    )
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
        labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()] if args.labels else None

        applied_x_shift = 0.0
        if args.calibrate_si_measured is not None:
            applied_x_shift += 520.7 - float(args.calibrate_si_measured)
        if args.x_shift is not None:
            applied_x_shift += float(args.x_shift)
        if applied_x_shift != 0.0:
            for name in ws.names:
                md = ws.store.get_map_data(name)
                if md is not None:
                    _common.apply_x_shift_to_mapdata(md, applied_x_shift)

        base_fit_model: Optional[Dict[str, Any]] = None
        if args.template:
            tpl_p = Path(args.template)
            if not tpl_p.is_file():
                raise FileNotFoundError(f"Fit model template not found: {tpl_p}")
            base_fit_model = _common.load_fit_model_any(str(tpl_p), labels)
        elif args.peaks_json:
            base_fit_model = _common.load_fit_model_any(args.peaks_json, labels)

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
        added_derived = _apply_derived_columns(df, args.derived_columns)
        if added_derived:
            ws.df_fit_results = df

        n_total = 0
        n_converged = 0
        all_r2: List[np.ndarray] = []
        low_r2_items: List[str] = []
        bound_warnings: List[Dict[str, Any]] = []
        residual_warnings: List[Dict[str, Any]] = []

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
            bound_warnings.extend(_check_bound_pinning(ws, effective_models[name], name))
            residual_warnings.extend(_check_unmodeled_residuals(md, name))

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
            "elapsed_seconds": round(float(elapsed_s), 4),
            "ms_per_spectrum": round(float(elapsed_s / max(n_total, 1) * 1000.0), 4),
            "x_shift_applied": applied_x_shift,
            "validation": {
                "n_total": n_total,
                "n_converged": n_converged,
                "convergence_rate": round(float(n_converged / max(n_total, 1)), 6),
                "r_squared": _common.summary_stats(r2_vec),
                "min_r2_threshold": float(args.min_r2),
                "n_below_min_r2": len(low_r2_items),
                "below_min_r2_sample": low_r2_items[:10],
                "bound_warnings": bound_warnings,
                "residual_warnings": residual_warnings,
            },
            "parameter_summary": param_summary,
            "derived_columns": added_derived,
            "n_result_rows": int(len(df)) if df is not None else 0,
            "rows_truncated": rows_truncated,
            "rows": rows,
        }
        if kind == "maps":
            payload["map_type"] = ws.map_type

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
