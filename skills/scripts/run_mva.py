"""Multivariate Analysis (PCA / NMF) and spectral anomaly detection via SPECTROview."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _top_loading_peaks(x: np.ndarray, loading: np.ndarray, top_k: int = 3) -> Dict[str, List[Dict[str, float]]]:
    order_pos = np.argsort(loading)[::-1][:top_k]
    order_neg = np.argsort(loading)[:top_k]
    return {
        "positive_peaks": [{"x": round(float(x[i]), 4), "weight": round(float(loading[i]), 6)} for i in order_pos],
        "negative_peaks": [{"x": round(float(x[i]), 4), "weight": round(float(loading[i]), 6)} for i in order_neg],
    }


def main() -> None:
    parser = _common.SkillArgumentParser(
        description="Run PCA or NMF on spectra or hyperspectral maps via SPECTROview."
    )
    parser.add_argument("inputs", nargs="+", help="Input spectral file(s), map file, or workspace.")
    parser.add_argument("--kind", choices=["auto", "spectra", "map"], default="auto")
    parser.add_argument("--method", required=True, choices=["pca", "nmf"])
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--no-center", action="store_true", help="Disable mean-centering for PCA.")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum iterations for NMF.")
    parser.add_argument("--range-min", type=float, default=None)
    parser.add_argument("--range-max", type=float, default=None)
    parser.add_argument("--baseline-mode", default=None,
                        choices=["arpls", "airpls", "asls", "modpoly", "sonneveld_vesser", "Linear"])
    parser.add_argument("--baseline-coef", type=float, default=5.0)
    parser.add_argument("--normalize", default=None, choices=["max"])
    parser.add_argument("--anomaly-sigma", type=float, default=3.0,
                        help="Threshold mean + k * std on reconstruction error.")
    parser.add_argument("--top-anomalies", type=int, default=10)
    parser.add_argument("--export-scores", default=None, help="Optional CSV path for scores & reconstruction error.")
    parser.add_argument("--export-loadings", default=None, help="Optional CSV path for loadings/endmembers.")
    parser.add_argument("--plot-out", default=None, help="Optional PNG overview plot.")
    args = parser.parse_args()

    try:
        from spectroview.api import analysis, io, preprocessing

        paths = [Path(p) for p in args.inputs]
        first_kind = _common.detect_input_kind(paths[0]) if args.kind == "auto" else args.kind

        coords = None
        if first_kind in ("map", "maps_workspace"):
            _, ws = _common.load_any_spectral(paths, force_kind="map")
            md = ws.store.get_map_data(ws.names[0])
            x = md.x_axis.copy()
            Y = md.y_matrix.astype(np.float64)
            names = list(md.fnames)
            coords = md.coords.copy()
            kind = "maps"
        elif first_kind == "spectra_workspace":
            _, ws = _common.load_any_spectral(paths, force_kind="spectra")
            mds = [ws.store.get_map_data(n) for n in ws.names]
            x = mds[0].x_axis.copy()
            Y = np.vstack([m.y_matrix for m in mds]).astype(np.float64)
            names = list(ws.names)
            kind = "spectra"
        else:
            mat = io.load_spectra_to_matrix(paths)
            x = mat["x"]
            Y = mat["Y"]
            names = mat["names"]
            kind = "spectra"

        if args.range_min is not None or args.range_max is not None:
            x, Y = preprocessing.crop_spectra(x, Y, args.range_min, args.range_max)
        if args.baseline_mode:
            bl_cfg = _common.build_baseline_config(
                mode=args.baseline_mode, coef=args.baseline_coef, x_ref=x, y_ref=Y
            )
            Y, _ = preprocessing.subtract_baseline(x, Y, bl_cfg)
        if args.normalize == "max":
            Y = preprocessing.normalize_spectra(Y)

        if Y.shape[0] < 2:
            raise ValueError(f"MVA ({args.method.upper()}) requires at least 2 spectra, got {Y.shape[0]}.")

        if args.method == "pca":
            res = analysis.pca(Y, n_components=args.n_components, center=not args.no_center)
            scores = res.scores
            loadings = res.loadings
            err = analysis.reconstruction_error(Y, scores, loadings, mean_spectrum=res.mean_spectrum)
            comp_info = [
                {
                    "component": f"PC{i + 1}",
                    "explained_variance_ratio": round(float(res.explained_variance_ratio[i]), 6),
                    "cumulative_variance": round(float(res.cumulative_variance[i]), 6),
                    **_top_loading_peaks(x, loadings[i]),
                }
                for i in range(res.n_components)
            ]
            method_summary: Dict[str, Any] = {
                "centered": not args.no_center,
                "n_components": int(res.n_components),
                "total_explained_variance": round(float(res.cumulative_variance[-1]), 6) if res.n_components > 0 else 0.0,
                "components": comp_info,
            }
        else:
            n_neg = int(np.count_nonzero(Y < 0.0))
            res = analysis.nmf(Y, n_components=args.n_components, max_iter=args.max_iter)
            scores = res.W
            loadings = res.H
            err = analysis.reconstruction_error(np.maximum(Y, 0.0), scores, loadings, mean_spectrum=None)
            comp_info = [
                {
                    "component": f"NMF{i + 1}",
                    **_top_loading_peaks(x, loadings[i]),
                }
                for i in range(loadings.shape[0])
            ]
            method_summary = {
                "n_components": int(loadings.shape[0]),
                "reconstruction_error_fro": round(float(res.reconstruction_error), 6),
                "n_iterations": int(res.n_iterations),
                "n_clipped_negatives": n_neg,
                "components": comp_info,
            }

        err_mean = float(np.mean(err))
        err_std = float(np.std(err))
        thresh = err_mean + args.anomaly_sigma * err_std
        anom_idx = np.flatnonzero(err > thresh)
        anom_sorted = anom_idx[np.argsort(err[anom_idx])[::-1]][:args.top_anomalies]
        anomalies = []
        for idx in anom_sorted:
            item: Dict[str, Any] = {
                "index": int(idx),
                "name": names[idx] if idx < len(names) else f"#{idx}",
                "reconstruction_error": round(float(err[idx]), 6),
            }
            if coords is not None:
                item["x"] = float(coords[idx, 0])
                item["y"] = float(coords[idx, 1])
            anomalies.append(item)

        payload: Dict[str, Any] = {
            "kind": kind,
            "method": args.method,
            "n_spectra": int(Y.shape[0]),
            "n_points": int(Y.shape[1]),
            "x_range": [round(float(np.min(x)), 4), round(float(np.max(x)), 4)],
            **method_summary,
            "reconstruction_error": {
                **_common.summary_stats(err),
                "anomaly_threshold": round(float(thresh), 6),
                "n_anomalies": int(len(anom_idx)),
                "top_anomalies": anomalies,
            },
        }

        if args.export_scores:
            out_s = _common.ensure_parent(Path(args.export_scores))
            pref = "PC" if args.method == "pca" else "NMF"
            df_s = pd.DataFrame(scores, columns=[f"{pref}{i + 1}" for i in range(scores.shape[1])])
            df_s.insert(0, "name", names)
            if coords is not None:
                df_s.insert(1, "X", coords[:, 0])
                df_s.insert(2, "Y", coords[:, 1])
            df_s["reconstruction_error"] = err
            df_s.to_csv(out_s, index=False)
            payload["exported_scores"] = str(out_s.resolve())

        if args.export_loadings:
            out_l = _common.ensure_parent(Path(args.export_loadings))
            pref = "PC" if args.method == "pca" else "NMF"
            df_l = pd.DataFrame(loadings.T, columns=[f"{pref}{i + 1}" for i in range(loadings.shape[0])])
            df_l.insert(0, "x", x)
            df_l.to_csv(out_l, index=False)
            payload["exported_loadings"] = str(out_l.resolve())

        if args.plot_out:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            out_p = _common.ensure_parent(Path(args.plot_out))
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            pref = "PC" if args.method == "pca" else "NMF"
            for i in range(loadings.shape[0]):
                axes[0].plot(x, loadings[i], lw=1.2, label=f"{pref}{i + 1}")
            axes[0].set_title(f"{args.method.upper()} Loadings / Components")
            axes[0].set_xlabel("Spectral Axis")
            axes[0].set_ylabel("Weight")
            axes[0].legend(loc="best", fontsize=8)
            axes[0].grid(True, linestyle="--", alpha=0.4)

            if coords is not None:
                from spectroview.model.spectra.spectral_parameters import compute_map_grid

                grid, extent, vmin, vmax = compute_map_grid(coords, scores[:, 0])
                if grid is not None:
                    im = axes[1].imshow(grid, extent=extent, origin="lower", cmap="viridis",
                                        vmin=vmin, vmax=vmax, aspect="auto")
                    fig.colorbar(im, ax=axes[1], label=f"{pref}1 Score")
                axes[1].set_title(f"{pref}1 Spatial Score Map")
                axes[1].set_xlabel("X")
                axes[1].set_ylabel("Y")
            elif scores.shape[1] >= 2:
                axes[1].scatter(scores[:, 0], scores[:, 1], c=err, cmap="viridis", s=35)
                axes[1].set_title(f"{pref}1 vs {pref}2 Scores")
                axes[1].set_xlabel(f"{pref}1")
                axes[1].set_ylabel(f"{pref}2")
                axes[1].grid(True, linestyle="--", alpha=0.4)
            else:
                axes[1].bar(range(len(scores)), scores[:, 0])
                axes[1].set_title(f"{pref}1 Scores")

            fig.tight_layout()
            fig.savefig(out_p, dpi=150)
            plt.close(fig)
            payload["plot_path"] = str(out_p.resolve())

        _common.emit_ok(payload)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
