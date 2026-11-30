"""Inspect spectroscopic files, workspaces, or tabular datasets via SPECTROview."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _find_prominent_peaks(x: np.ndarray, y: np.ndarray, noise: float, max_peaks: int) -> List[Dict[str, Any]]:
    from scipy.signal import find_peaks, peak_widths

    if len(x) < 5 or len(y) < 5 or max_peaks <= 0:
        return []
    y_f = np.asarray(y, dtype=np.float64)
    x_f = np.asarray(x, dtype=np.float64)
    order = np.argsort(x_f)
    x_s = x_f[order]
    y_s = y_f[order]

    dyn_range = float(np.nanmax(y_s) - np.nanmedian(y_s))
    prom_thresh = max(5.0 * max(noise, 1e-12), 0.03 * max(dyn_range, 1e-12))
    peaks, props = find_peaks(y_s, prominence=prom_thresh, distance=max(3, len(x_s) // 100))
    if len(peaks) == 0:
        return []

    widths, _, _, _ = peak_widths(y_s, peaks, rel_height=0.5)
    dx_med = float(np.median(np.abs(np.diff(x_s)))) if len(x_s) > 1 else 1.0
    prominences = props["prominences"]
    top_order = np.argsort(prominences)[::-1][:max_peaks]

    out: List[Dict[str, Any]] = []
    for idx in top_order:
        p_i = int(peaks[idx])
        out.append({
            "x": float(x_s[p_i]),
            "y": float(y_s[p_i]),
            "prominence": float(prominences[idx]),
            "fwhm_est": float(widths[idx] * dx_med),
        })
    out.sort(key=lambda item: item["x"])
    return out


def _quality_diagnostics(Y: np.ndarray) -> Dict[str, Any]:
    from spectroview.fit_engine.noise import mad_noise

    Y64 = np.asarray(Y, dtype=np.float64)
    noise_vec = mad_noise(Y64, axis=1)
    med_noise = float(np.median(noise_vec)) if noise_vec.size else 0.0
    spec_range = np.nanmax(Y64, axis=1) - np.nanmedian(Y64, axis=1)
    snr_vec = spec_range / np.maximum(noise_vec, 1e-12)

    # Second-difference cosmic-ray spike heuristic
    spike_spectra = 0
    if Y64.shape[1] >= 5:
        d2 = -np.diff(Y64, n=2, axis=1)
        med_d2 = np.median(d2, axis=1, keepdims=True)
        mad_d2 = np.median(np.abs(d2 - med_d2), axis=1, keepdims=True) / 0.6745
        spike_mask = (d2 - med_d2) > (15.0 * np.maximum(mad_d2, 1e-12))
        spike_spectra = int(np.count_nonzero(np.any(spike_mask, axis=1)))

    # Flat/zero spectra & saturation suspect heuristic
    flat_spectra = int(np.count_nonzero(np.ptp(Y64, axis=1) <= 1e-9))
    sat_spectra = 0
    if Y64.shape[1] >= 3:
        row_max = np.max(Y64, axis=1, keepdims=True)
        at_max = (np.abs(Y64 - row_max) <= 1e-6 * np.maximum(np.abs(row_max), 1.0)) & (row_max > 0)
        consec3 = at_max[:, :-2] & at_max[:, 1:-1] & at_max[:, 2:]
        sat_spectra = int(np.count_nonzero(np.any(consec3, axis=1)))

    return {
        "mad_noise": _common.summary_stats(noise_vec),
        "estimated_snr": _common.summary_stats(snr_vec),
        "median_noise": med_noise,
        "negative_points": int(np.count_nonzero(Y64 < 0)),
        "non_finite_points": int(np.count_nonzero(~np.isfinite(Y64))),
        "flat_or_zero_spectra": flat_spectra,
        "cosmic_ray_spike_suspect_spectra": spike_spectra,
        "saturation_suspect_spectra": sat_spectra,
    }


def _save_inspection_plot(kind: str, ws: Any, plot_out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _common.ensure_parent(plot_out)
    names = ws.store.map_names
    if kind == "maps":
        md = ws.store.get_map_data(names[0])
        x = md.x_axis
        Y = md.y_matrix.astype(np.float64)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        mean_y = np.nanmean(Y, axis=0)
        std_y = np.nanstd(Y, axis=0)
        axes[0].plot(x, mean_y, color="#1f77b4", lw=1.5, label="Mean")
        axes[0].fill_between(x, mean_y - std_y, mean_y + std_y, color="#1f77b4", alpha=0.2, label="±1 SD")
        axes[0].set_title(f"{md.name}: Mean Spectrum (N={md.n_spectra})")
        axes[0].set_xlabel(md.map_metadata.get("X-axis Unit", "Spectral Axis"))
        axes[0].set_ylabel("Intensity")
        axes[0].legend(loc="best")
        axes[0].grid(True, linestyle="--", alpha=0.4)

        from spectroview.model.spectra.spectral_parameters import compute_map_grid, compute_spectral_parameter, PARAM_INTEGRATED_INTENSITY

        vals, ok, _ = compute_spectral_parameter(x, Y, (float(np.min(x)), float(np.max(x))), PARAM_INTEGRATED_INTENSITY)
        if ok:
            grid, extent, vmin, vmax = compute_map_grid(md.coords, vals)
            if grid is not None:
                im = axes[1].imshow(grid, extent=extent, origin="lower", cmap="jet", vmin=vmin, vmax=vmax, aspect="auto")
                fig.colorbar(im, ax=axes[1], label="Integrated Intensity")
        axes[1].set_title(f"{md.name}: Total Integrated Intensity")
        axes[1].set_xlabel("X")
        axes[1].set_ylabel("Y")
        fig.tight_layout()
        fig.savefig(plot_out, dpi=150)
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for name in names[:12]:
            md = ws.store.get_map_data(name)
            ax.plot(md.x_axis, md.y_matrix[0], lw=1.2, label=name)
        ax.set_title(f"Loaded Spectra ({len(names)} total)")
        ax.set_xlabel("Spectral Axis")
        ax.set_ylabel("Intensity")
        if len(names) <= 12:
            ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(plot_out, dpi=150)
        plt.close(fig)

    return str(plot_out.resolve())


def _inspect_dataset(paths: List[Path]) -> Dict[str, Any]:
    from spectroview.api import io

    tables: List[Dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")
        ds_map = io.load_dataset(p)
        for name, df in ds_map.items():
            cols = []
            for c in df.columns:
                col_info: Dict[str, Any] = {
                    "name": str(c),
                    "dtype": str(df[c].dtype),
                    "missing": int(df[c].isna().sum()),
                }
                if np.issubdtype(df[c].dtype, np.number):
                    col_info["stats"] = _common.summary_stats(df[c].to_numpy())
                else:
                    col_info["n_unique"] = int(df[c].nunique(dropna=True))
                cols.append(col_info)
            tables.append({
                "source_path": str(p.resolve()),
                "table_name": name,
                "n_rows": int(len(df)),
                "n_columns": int(len(df.columns)),
                "columns": cols,
            })
    return {"kind": "dataset", "n_tables": len(tables), "tables": tables}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect spectroscopic files, workspaces, or datasets using SPECTROview.")
    parser.add_argument("inputs", nargs="+", help="One or more input file paths.")
    parser.add_argument("--kind", choices=["auto", "spectra", "map", "dataset"], default="auto",
                        help="Override automatic file type detection.")
    parser.add_argument("--max-peaks", type=int, default=10, help="Maximum prominent peaks to report per block.")
    parser.add_argument("--plot-out", default=None, help="Optional PNG path for an inspection overview figure.")
    args = parser.parse_args()

    paths = [Path(p) for p in args.inputs]
    try:
        resolved_kind = args.kind
        if resolved_kind == "auto":
            first_kind = _common.detect_input_kind(paths[0])
            resolved_kind = "dataset" if first_kind == "dataset" else first_kind

        if resolved_kind == "dataset":
            payload = _inspect_dataset(paths)
            _common.emit_ok(payload)
            return

        kind, ws = _common.load_any_spectral(paths, force_kind=args.kind)
        blocks: List[Dict[str, Any]] = []

        for name in ws.store.map_names:
            md = ws.store.get_map_data(name)
            x_cur = md.x_axis
            Y_cur = md.y_matrix
            diffs = np.diff(np.sort(x_cur)) if len(x_cur) > 1 else np.array([0.0])
            is_mono_inc = bool(np.all(np.diff(x_cur) > 0)) if len(x_cur) > 1 else True
            is_mono_dec = bool(np.all(np.diff(x_cur) < 0)) if len(x_cur) > 1 else False

            qual = _quality_diagnostics(Y_cur)
            mean_spec = np.nanmean(np.asarray(Y_cur, dtype=np.float64), axis=0)
            peaks = _find_prominent_peaks(x_cur, mean_spec, qual["median_noise"], args.max_peaks)

            is_sub = md.is_baseline_subtracted
            sub_flag = bool(is_sub.any()) if isinstance(is_sub, np.ndarray) else bool(is_sub)

            block: Dict[str, Any] = {
                "name": name,
                "n_spectra": int(md.n_spectra),
                "n_points_raw": int(md.n_wavenumbers),
                "n_points_current": int(len(x_cur)),
                "has_processed_state": md.Y is not None or md.x is not None,
                "is_baseline_subtracted": sub_flag,
                "baseline_config": md.baseline_config,
                "range_min": md.range_min,
                "range_max": md.range_max,
                "xcorrection_value": float(md.xcorrection_value),
                "intensity_norm_factor": float(md.intensity_norm_factor),
                "has_fit_model": bool(md.fit_model),
                "has_fit_results": bool(md.has_fit_results()),
                "x_axis": {
                    "min": float(np.min(x_cur)),
                    "max": float(np.max(x_cur)),
                    "median_step": float(np.median(diffs)),
                    "monotonic": is_mono_inc or is_mono_dec,
                    "direction": "ascending" if is_mono_inc else ("descending" if is_mono_dec else "non-monotonic"),
                    "unit_hint": md.map_metadata.get("X-axis Unit") or md.map_metadata.get("Spectral Unit"),
                },
                "y_stats": _common.summary_stats(Y_cur),
                "quality": qual,
                "prominent_peaks": peaks,
                "metadata": md.map_metadata,
            }

            if kind == "maps":
                from spectroview.model.spectra.spectral_parameters import analyze_map_geometry

                geom = analyze_map_geometry(md.coords)
                block["spatial"] = {
                    "geometry": "1D_profile" if geom.is_profile else "2D_map",
                    "profile_axis": geom.axis_label if geom.is_profile else None,
                    "x_min": float(np.min(md.coords[:, 0])),
                    "x_max": float(np.max(md.coords[:, 0])),
                    "y_min": float(np.min(md.coords[:, 1])),
                    "y_max": float(np.max(md.coords[:, 1])),
                    "n_unique_x": int(len(np.unique(np.round(md.coords[:, 0], 6)))),
                    "n_unique_y": int(len(np.unique(np.round(md.coords[:, 1], 6)))),
                    "n_active": int(np.count_nonzero(md.is_active)),
                }

            blocks.append(block)

        result: Dict[str, Any] = {
            "kind": kind,
            "n_blocks": len(blocks),
            "total_spectra": int(ws.store.n_spectra),
            "blocks": blocks,
        }
        if args.plot_out:
            result["plot_path"] = _save_inspection_plot(kind, ws, Path(args.plot_out))

        _common.emit_ok(result)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
