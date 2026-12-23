"""Spatial hyperspectral map and wafer analysis via SPECTROview."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def _ensure_df_results(ws: Any) -> Optional[pd.DataFrame]:
    if ws.df_fit_results is not None and not ws.df_fit_results.empty:
        return ws.df_fit_results
    return ws.collect_results(only_converged=False)


def _resolve_wafer_diameter(ws: Any, x_vec: np.ndarray, y_vec: np.ndarray, explicit_size: Optional[float]) -> float:
    from spectroview.model.spectra.heatmap import infer_wafer_diameter, wafer_diameter_from_map_type

    if explicit_size is not None:
        return float(explicit_size)
    from_mt = wafer_diameter_from_map_type(ws.map_type)
    if from_mt is not None:
        return float(from_mt)
    inferred = infer_wafer_diameter(x_vec, y_vec)
    return float(inferred) if inferred is not None else 300.0


def _plot_grid_or_wafer(
    ws: Any,
    map_name: str,
    col_label: str,
    x_vec: np.ndarray,
    y_vec: np.ndarray,
    z_vec: np.ndarray,
    plot_out: Path,
    cmap: str,
    vmin: Optional[float],
    vmax: Optional[float],
    wafer_size: Optional[float],
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spectroview.api import graphs
    from spectroview.model.spectra.heatmap import is_line_profile_map_type, is_wafer_map_type
    from spectroview.model.spectra.spectral_parameters import analyze_map_geometry, compute_map_grid

    _common.ensure_parent(plot_out)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    if is_wafer_map_type(ws.map_type):
        eff_diam = _resolve_wafer_diameter(ws, x_vec, y_vec, wafer_size)
        df_plot = pd.DataFrame({"X": x_vec, "Y": y_vec, col_label: z_vec})
        graphs.plot_wafer(
            df_plot,
            x="X",
            y="Y",
            z=col_label,
            title=f"{map_name}: {col_label}",
            ax=ax,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            wafer_size=eff_diam,
            show_stats=True,
        )
    elif is_line_profile_map_type(ws.map_type):
        geom = analyze_map_geometry(np.column_stack([x_vec, y_vec]))
        pos = geom.positions[geom.order] if geom.is_profile and geom.positions is not None else x_vec
        vals = z_vec[geom.order] if geom.is_profile and geom.order is not None else z_vec
        ax.plot(pos, vals, marker="o", ms=4, lw=1.6, color="#1f77b4")
        ax.set_title(f"{map_name}: {col_label}")
        ax.set_xlabel(geom.axis_label if geom.is_profile else "X")
        ax.set_ylabel(col_label)
        ax.grid(True, linestyle="--", alpha=0.4)
    else:
        grid, extent, auto_vmin, auto_vmax = compute_map_grid(np.column_stack([x_vec, y_vec]), z_vec)
        if grid is None:
            raise ValueError(f"Could not construct 2D grid for '{col_label}'.")
        use_vmin = vmin if vmin is not None else auto_vmin
        use_vmax = vmax if vmax is not None else auto_vmax
        im = ax.imshow(grid, extent=extent, origin="lower", cmap=cmap, vmin=use_vmin, vmax=use_vmax, aspect="auto")
        fig.colorbar(im, ax=ax, label=col_label)
        ax.set_title(f"{map_name}: {col_label}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

    fig.tight_layout()
    fig.savefig(plot_out, dpi=150)
    plt.close(fig)
    return str(plot_out.resolve())


def main() -> None:
    try:
        from spectroview.model.spectra.heatmap import (
            classify_spatial_map,
            get_wafer_radius,
            is_wafer_map_type,
        )
        from spectroview.model.spectra.spectral_parameters import (
            PARAM_INTEGRATED_INTENSITY,
            SPECTRAL_PARAMETERS,
            analyze_map_geometry,
            compute_intensity_ratio,
            compute_map_grid,
            compute_spectral_parameter,
        )
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))

    parser = _common.SkillArgumentParser(
        description="Analyze hyperspectral 2D, Line Profile, or wafer maps via SPECTROview."
    )
    parser.add_argument("input", help="Map file (.txt/.csv/.wdf/.spc/.l6m/.ngc) or .maps workspace.")
    parser.add_argument("--map-name", default=None, help="Target map name (defaults to first loaded map).")
    parser.add_argument("--map-type", default="auto", choices=list(_common.ALLOWED_MAP_TYPES))
    parser.add_argument("--action", required=True,
                        choices=["band_map", "fit_map", "extract_spectra", "line_profile", "zone_stats"])
    parser.add_argument("--x-min", type=float, default=None, help="Lower spectral bound for band_map.")
    parser.add_argument("--x-max", type=float, default=None, help="Upper spectral bound for band_map.")
    parser.add_argument("--parameter", default=PARAM_INTEGRATED_INTENSITY, choices=SPECTRAL_PARAMETERS)
    parser.add_argument("--ratio-min", type=float, default=None, help="Optional denominator band lower bound.")
    parser.add_argument("--ratio-max", type=float, default=None, help="Optional denominator band upper bound.")
    parser.add_argument("--column", default=None, help="Column name in fit results (or 'Intensity'/'Area').")
    parser.add_argument("--interp-method", default="linear", choices=["linear", "cubic", "nearest"])
    parser.add_argument("--pixel-idx", type=int, default=None)
    parser.add_argument("--xy", nargs=2, type=float, default=None, metavar=("X", "Y"))
    parser.add_argument("--roi", nargs=4, type=float, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    parser.add_argument("--zone", default=None, choices=["Center", "Mid-Radius", "Edge"])
    parser.add_argument("--p1", nargs=2, type=float, default=None, metavar=("X1", "Y1"))
    parser.add_argument("--p2", nargs=2, type=float, default=None, metavar=("X2", "Y2"))
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--cmap", default="jet")
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument(
        "--wafer-size",
        type=float,
        default=None,
        help="Optional wafer diameter in mm (100/200/300). Omit to auto-detect from map_type or coordinates.",
    )
    parser.add_argument("--export-csv", default=None, help="Optional CSV output path.")
    parser.add_argument("--plot-out", default=None, help="Optional PNG plot output path.")
    args = parser.parse_args()

    try:
        kind, ws = _common.load_any_spectral([Path(args.input)], force_kind="map", map_type=args.map_type)
        if kind != "maps" or not ws.names:
            raise ValueError("Input did not load as a hyperspectral map.")

        map_name = args.map_name or ws.names[0]
        md = ws.store.get_map_data(map_name)
        if md is None:
            raise ValueError(f"Map '{map_name}' not found. Available: {ws.names}")

        geom = analyze_map_geometry(md.coords)
        cls = classify_spatial_map(md.coords[:, 0], md.coords[:, 1], md.map_metadata)
        x_ax = md.x_axis
        Y_mat = md.y_matrix
        x_coords = md.coords[:, 0]
        y_coords = md.coords[:, 1]
        is_sub = md.is_baseline_subtracted
        sub_flag = bool(is_sub.any()) if isinstance(is_sub, np.ndarray) else bool(is_sub)
        is_wafer = is_wafer_map_type(ws.map_type)

        payload: Dict[str, Any] = {
            "map_name": map_name,
            "map_type": ws.map_type,
            "action": args.action,
            "n_pixels": int(md.n_spectra),
            "geometry": "1D_profile" if geom.is_profile else ("wafer" if is_wafer else "2D_map"),
            "spatial_classification": cls["geometry"],
        }
        if is_wafer:
            payload["wafer_diameter_mm"] = _resolve_wafer_diameter(ws, x_coords, y_coords, args.wafer_size)

        if args.action == "band_map":
            lo = args.x_min if args.x_min is not None else float(np.min(x_ax))
            hi = args.x_max if args.x_max is not None else float(np.max(x_ax))
            has_fit = md.has_fit_results()
            vals, ok, msg = compute_spectral_parameter(
                x_axis=x_ax,
                Y=Y_mat,
                x_range=(lo, hi),
                parameter=args.parameter,
                baseline_subtracted=sub_flag,
                peak_params=md.peak_params if has_fit else None,
                param_names=md.param_names if has_fit else None,
                fit_model=md.fit_model,
                active_mask=md.is_active,
            )
            if not ok:
                raise ValueError(msg)

            label = f"{args.parameter} [{lo:.2f}, {hi:.2f}]"
            if args.ratio_min is not None and args.ratio_max is not None:
                den, ok_den, msg_den = compute_spectral_parameter(
                    x_axis=x_ax,
                    Y=Y_mat,
                    x_range=(args.ratio_min, args.ratio_max),
                    parameter=args.parameter,
                    baseline_subtracted=sub_flag,
                    active_mask=md.is_active,
                )
                if not ok_den:
                    raise ValueError(msg_den)
                vals, n_masked = compute_intensity_ratio(vals, den)
                payload["ratio_masked_pixels"] = int(n_masked)
                label = f"Ratio [{lo:.2f}, {hi:.2f}] / [{args.ratio_min:.2f}, {args.ratio_max:.2f}]"

            grid, extent, auto_vmin, auto_vmax = compute_map_grid(md.coords, vals)
            payload["spectral_range"] = [lo, hi]
            payload["parameter"] = label
            payload["stats"] = _common.summary_stats(vals)
            payload["extent"] = extent
            payload["grid_shape"] = list(grid.shape) if grid is not None else None

            if args.export_csv:
                out_csv = _common.ensure_parent(Path(args.export_csv))
                pd.DataFrame({"X": x_coords, "Y": y_coords, "value": vals}).to_csv(out_csv, index=False)
                payload["exported_csv"] = str(out_csv.resolve())
            if args.plot_out:
                payload["plot_path"] = _plot_grid_or_wafer(
                    ws, map_name, label, x_coords, y_coords, vals, Path(args.plot_out),
                    args.cmap, args.vmin, args.vmax, args.wafer_size,
                )

        elif args.action == "fit_map":
            if not args.column:
                raise ValueError("--column is required for action 'fit_map'.")
            _ensure_df_results(ws)
            x_range = (args.x_min, args.x_max) if (args.x_min is not None and args.x_max is not None) else None
            xi, yi, zi = ws.get_heatmap(map_name, args.column, x_range=x_range, method=args.interp_method)
            payload["column"] = args.column
            payload["grid_shape"] = list(zi.shape)
            payload["extent"] = [float(xi.min()), float(xi.max()), float(yi.min()), float(yi.max())]
            payload["stats"] = _common.summary_stats(zi)

            if args.export_csv:
                out_csv = _common.ensure_parent(Path(args.export_csv))
                df_res = _ensure_df_results(ws)
                sub = df_res[df_res["Filename"] == map_name][["X", "Y", args.column]]
                sub.to_csv(out_csv, index=False)
                payload["exported_csv"] = str(out_csv.resolve())

            if args.plot_out:
                if is_wafer:
                    df_res = _ensure_df_results(ws)
                    sub = df_res[df_res["Filename"] == map_name]
                    payload["plot_path"] = _plot_grid_or_wafer(
                        ws, map_name, args.column,
                        sub["X"].to_numpy(), sub["Y"].to_numpy(), sub[args.column].to_numpy(),
                        Path(args.plot_out), args.cmap, args.vmin, args.vmax, args.wafer_size,
                    )
                else:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt

                    out_p = _common.ensure_parent(Path(args.plot_out))
                    fig, ax = plt.subplots(figsize=(6.5, 5.5))
                    im = ax.imshow(
                        zi, extent=[xi.min(), xi.max(), yi.min(), yi.max()],
                        origin="lower", cmap=args.cmap, vmin=args.vmin, vmax=args.vmax, aspect="auto",
                    )
                    fig.colorbar(im, ax=ax, label=args.column)
                    ax.set_title(f"{map_name}: {args.column}")
                    ax.set_xlabel("X")
                    ax.set_ylabel("Y")
                    fig.tight_layout()
                    fig.savefig(out_p, dpi=150)
                    plt.close(fig)
                    payload["plot_path"] = str(out_p.resolve())

        elif args.action == "extract_spectra":
            if args.pixel_idx is not None:
                if args.pixel_idx < 0 or args.pixel_idx >= md.n_spectra:
                    raise IndexError(f"pixel-idx {args.pixel_idx} out of range [0, {md.n_spectra - 1}].")
                mask = np.zeros(md.n_spectra, dtype=bool)
                mask[args.pixel_idx] = True
                mode = f"pixel_idx={args.pixel_idx}"
            elif args.xy is not None:
                tx, ty = args.xy
                dist = (x_coords - tx) ** 2 + (y_coords - ty) ** 2
                nearest = int(np.argmin(dist))
                mask = np.zeros(md.n_spectra, dtype=bool)
                mask[nearest] = True
                mode = f"nearest_xy=({tx}, {ty})->({x_coords[nearest]}, {y_coords[nearest]})"
            elif args.roi is not None:
                rx1, rx2, ry1, ry2 = args.roi
                mask = (
                    (x_coords >= min(rx1, rx2))
                    & (x_coords <= max(rx1, rx2))
                    & (y_coords >= min(ry1, ry2))
                    & (y_coords <= max(ry1, ry2))
                )
                mode = f"roi=[{rx1},{rx2}]x[{ry1},{ry2}]"
            elif args.zone is not None:
                radius = _resolve_wafer_diameter(ws, x_coords, y_coords, args.wafer_size) / 2.0
                dist = np.hypot(x_coords, y_coords)
                if args.zone == "Center":
                    mask = dist <= radius * 0.35
                elif args.zone == "Mid-Radius":
                    mask = (dist > radius * 0.35) & (dist < radius * 0.8)
                else:
                    mask = dist >= radius * 0.8
                mode = f"zone={args.zone}"
            else:
                raise ValueError("Specify one of --pixel-idx, --xy, --roi, or --zone for extract_spectra.")

            n_sel = int(np.count_nonzero(mask))
            if n_sel == 0:
                raise ValueError(f"Selection ({mode}) matched 0 pixels.")
            Y_sel = Y_mat[mask].astype(np.float64)
            mean_spec = np.mean(Y_sel, axis=0)
            std_spec = np.std(Y_sel, axis=0)

            payload["selection"] = mode
            payload["n_selected_pixels"] = n_sel
            payload["selected_coords_sample"] = md.coords[mask][:10].tolist()
            payload["mean_spectrum_stats"] = _common.summary_stats(mean_spec)
            idx_max = int(np.argmax(mean_spec))
            payload["max_peak"] = {"x": float(x_ax[idx_max]), "y": float(mean_spec[idx_max])}

            if args.export_csv:
                out_csv = _common.ensure_parent(Path(args.export_csv))
                pd.DataFrame({"x": x_ax, "y_mean": mean_spec, "y_std": std_spec}).to_csv(out_csv, index=False)
                payload["exported_csv"] = str(out_csv.resolve())
            if args.plot_out:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                out_p = _common.ensure_parent(Path(args.plot_out))
                fig, ax = plt.subplots(figsize=(7.5, 4.5))
                ax.plot(x_ax, mean_spec, color="#1f77b4", lw=1.4, label=f"Mean (N={n_sel})")
                if n_sel > 1:
                    ax.fill_between(x_ax, mean_spec - std_spec, mean_spec + std_spec, color="#1f77b4", alpha=0.2, label="±1 SD")
                ax.set_title(f"{map_name}: Extracted Spectrum ({mode})")
                ax.set_xlabel("Spectral Axis")
                ax.set_ylabel("Intensity")
                ax.legend(loc="best")
                ax.grid(True, linestyle="--", alpha=0.4)
                fig.tight_layout()
                fig.savefig(out_p, dpi=150)
                plt.close(fig)
                payload["plot_path"] = str(out_p.resolve())

        elif args.action == "line_profile":
            if not args.column or args.p1 is None or args.p2 is None:
                raise ValueError("--column, --p1, and --p2 are required for action 'line_profile'.")
            _ensure_df_results(ws)
            x_range = (args.x_min, args.x_max) if (args.x_min is not None and args.x_max is not None) else None
            prof_df = ws.extract_profile(
                map_name,
                args.column,
                tuple(args.p1),
                tuple(args.p2),
                n_samples=args.n_samples,
                x_range=x_range,
                method=args.interp_method,
            )
            payload["column"] = args.column
            payload["p1"] = list(args.p1)
            payload["p2"] = list(args.p2)
            payload["n_samples"] = int(len(prof_df))
            payload["stats"] = _common.summary_stats(prof_df["values"].to_numpy())
            payload["profile_preview"] = prof_df.head(10).to_dict(orient="records")

            if args.export_csv:
                out_csv = _common.ensure_parent(Path(args.export_csv))
                prof_df.to_csv(out_csv, index=False)
                payload["exported_csv"] = str(out_csv.resolve())
            if args.plot_out:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                out_p = _common.ensure_parent(Path(args.plot_out))
                fig, ax = plt.subplots(figsize=(7, 4.2))
                ax.plot(prof_df["distance"], prof_df["values"], color="#1f77b4", lw=1.6)
                ax.set_title(f"{map_name}: Line Profile of {args.column}")
                ax.set_xlabel("Distance along profile")
                ax.set_ylabel(args.column)
                ax.grid(True, linestyle="--", alpha=0.4)
                fig.tight_layout()
                fig.savefig(out_p, dpi=150)
                plt.close(fig)
                payload["plot_path"] = str(out_p.resolve())

        elif args.action == "zone_stats":
            if not is_wafer:
                payload["geometry_note"] = (
                    f"Map '{map_name}' is classified as '{cls['geometry']}' (map_type='{ws.map_type}'), "
                    "not a circular wafer map; radial wafer zones may not be physically meaningful."
                )
            df_res = _ensure_df_results(ws)
            if df_res is not None and not df_res.empty:
                sub = df_res[df_res["Filename"] == map_name].copy()
                col = args.column or [c for c in sub.columns if c not in ("Filename", "X", "Y", "Zone", "Quadrant")][0]
            else:
                lo = args.x_min if args.x_min is not None else float(np.min(x_ax))
                hi = args.x_max if args.x_max is not None else float(np.max(x_ax))
                vals, ok, msg = compute_spectral_parameter(
                    x_ax, Y_mat, (lo, hi), parameter=args.parameter, baseline_subtracted=sub_flag
                )
                if not ok:
                    raise ValueError(msg)
                col = args.parameter
                sub = pd.DataFrame({"X": x_coords, "Y": y_coords, col: vals})

            if "Zone" not in sub.columns or "Quadrant" not in sub.columns:
                radius = (
                    float(args.wafer_size) / 2.0
                    if args.wafer_size is not None
                    else (
                        get_wafer_radius(ws.map_type)
                        if is_wafer
                        else _resolve_wafer_diameter(ws, sub["X"].to_numpy(), sub["Y"].to_numpy(), None) / 2.0
                    )
                )
                xv, yv = sub["X"].to_numpy(dtype=np.float64), sub["Y"].to_numpy(dtype=np.float64)
                dist = np.hypot(xv, yv)
                sub["Zone"] = np.where(
                    dist <= radius * 0.35,
                    "Center",
                    np.where(dist >= radius * 0.8, "Edge", "Mid-Radius"),
                )
                # Match SpectraStore.build_fit_results_df strictly (axis points x==0 or y==0 stay NaN)
                quad = np.full(len(xv), np.nan, dtype=object)
                quad[(xv < 0) & (yv < 0)] = "Q1"
                quad[(xv < 0) & (yv > 0)] = "Q2"
                quad[(xv > 0) & (yv > 0)] = "Q3"
                quad[(xv > 0) & (yv < 0)] = "Q4"
                sub["Quadrant"] = quad

            zone_summary = {
                str(z): _common.summary_stats(grp[col].to_numpy())
                for z, grp in sub.groupby("Zone", dropna=True)
            }
            quad_summary = {
                str(q): _common.summary_stats(grp[col].to_numpy())
                for q, grp in sub.groupby("Quadrant", dropna=True)
            }
            payload["column"] = col
            payload["overall"] = _common.summary_stats(sub[col].to_numpy())
            payload["by_zone"] = zone_summary
            payload["by_quadrant"] = quad_summary

            if args.export_csv:
                out_csv = _common.ensure_parent(Path(args.export_csv))
                sub.to_csv(out_csv, index=False)
                payload["exported_csv"] = str(out_csv.resolve())

        _common.emit_ok(payload)
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
