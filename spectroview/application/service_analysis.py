"""Statistical analysis, DataFrame transforms, PCA/NMF, spectral parameters, map heatmaps/profiles, and calculators mixin."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from spectroview.application.errors import ApplicationAPIError


class ApplicationAnalysisMixin:
    """Data analysis, MVA, spectral band parameters, spatial analysis, and spectroscopy calculators."""

    def analyze_dataframe(
        self,
        df_name: str = "",
        columns: Optional[List[str]] = None,
        group_by: Optional[str] = None,
        include_correlations: bool = True,
        correlation_method: str = "pearson",
        top_n_correlations: int = 15,
    ) -> Dict[str, Any]:
        def read():
            from spectroview.ai_features.utils.cache import dataframe_fingerprint
            from spectroview.application.service import _json_value

            key = df_name or self._graphs_vm.selected_df_name or ""
            df = self._graphs_vm.get_dataframe(key)
            if df is None:
                raise ApplicationAPIError(
                    "DATAFRAME_NOT_FOUND", f"DataFrame {key!r} is not loaded."
                )

            analysis_cache = getattr(self, "_analysis_cache", None)
            cache_key = (
                key,
                dataframe_fingerprint(df),
                tuple(str(c) for c in columns) if columns else (),
                str(group_by) if group_by else None,
                bool(include_correlations),
                str(correlation_method or "pearson").strip().lower(),
                int(top_n_correlations),
            )
            if analysis_cache is not None:
                cached = analysis_cache.get(cache_key)
                if cached is not None:
                    return cached

            if columns:
                missing = [c for c in columns if c not in df.columns]
                if missing:
                    raise ApplicationAPIError(
                        "COLUMN_NOT_FOUND", f"Unknown column(s): {missing}", {"missing": missing}
                    )
                sub = df[columns]
            else:
                sub = df

            num_cols = [str(c) for c in sub.select_dtypes(include=[np.number]).columns]
            def _r4(val: Any) -> Any:
                return round(float(val), 4) if val is not None and pd.notna(val) and math.isfinite(float(val)) else None

            stats: Dict[str, Any] = {}
            for col in num_cols:
                s = pd.to_numeric(sub[col], errors="coerce").dropna()
                if len(s) == 0:
                    continue
                stats[col] = {
                    "count": int(len(s)),
                    "mean": _r4(s.mean()),
                    "std": _r4(s.std()) if len(s) > 1 else 0.0,
                    "min": _r4(s.min()),
                    "q25": _r4(s.quantile(0.25)),
                    "median": _r4(s.median()),
                    "q75": _r4(s.quantile(0.75)),
                    "max": _r4(s.max()),
                }

            result: Dict[str, Any] = {
                "df_name": key,
                "row_count": len(df),
                "numeric_columns": num_cols,
                "statistics": stats,
            }

            if group_by:
                if group_by not in df.columns:
                    raise ApplicationAPIError(
                        "COLUMN_NOT_FOUND", f"group_by column {group_by!r} not in DataFrame."
                    )
                grouped: Dict[str, Any] = {}
                target_cols = num_cols[:12]
                if target_cols:
                    g = df.groupby(group_by, dropna=False)[target_cols]
                    means = g.mean(numeric_only=True)
                    stds = g.std(numeric_only=True)
                    counts = g.count()
                    for gval in means.index[:50]:
                        gkey = str(gval)
                        grouped[gkey] = {
                            c: {
                                "count": int(counts.loc[gval, c]),
                                "mean": _r4(means.loc[gval, c]),
                                "std": _r4(stds.loc[gval, c]),
                            }
                            for c in target_cols
                        }
                result["group_by"] = group_by
                result["groups"] = grouped

            if include_correlations and len(num_cols) >= 2:
                method = str(correlation_method or "pearson").strip().lower()
                if method not in ("pearson", "spearman"):
                    raise ApplicationAPIError(
                        "INVALID_METHOD", "correlation_method must be 'pearson' or 'spearman'."
                    )
                corr = df[num_cols].corr(method=method)
                pairs = []
                for i in range(len(num_cols)):
                    for j in range(i + 1, len(num_cols)):
                        val = corr.iloc[i, j]
                        if pd.notna(val) and math.isfinite(float(val)):
                            pairs.append({
                                "col_a": num_cols[i],
                                "col_b": num_cols[j],
                                "r": round(float(val), 4),
                            })
                pairs.sort(key=lambda p: abs(p["r"]), reverse=True)
                corr_payload: Dict[str, Any] = {
                    "method": method,
                    "top_pairs": pairs[: max(1, int(top_n_correlations))],
                }
                if len(num_cols) <= 8:
                    corr_payload["matrix"] = {
                        c1: {c2: _r4(corr.loc[c1, c2]) for c2 in num_cols}
                        for c1 in num_cols
                    }
                else:
                    corr_payload["matrix_omitted_columns"] = len(num_cols)
                result["correlations"] = corr_payload

            payload = _json_value(result)
            if analysis_cache is not None:
                analysis_cache.set(cache_key, payload)
            return payload

        return self._call(read)

    def transform_dataframe(
        self,
        df_name: str = "",
        filters: Optional[List[str]] = None,
        new_column_name: Optional[str] = None,
        new_column_expression: Optional[str] = None,
        output_df_name: Optional[str] = None,
        new_columns: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        def mutate():
            from spectroview.ai_features.utils.safe_eval import (
                evaluate_pandas_expression,
                safe_dataframe_eval,
                safe_dataframe_query,
            )

            key = df_name or self._graphs_vm.selected_df_name or ""
            df = self._graphs_vm.get_dataframe(key)
            if df is None:
                raise ApplicationAPIError(
                    "DATAFRAME_NOT_FOUND", f"DataFrame {key!r} is not loaded."
                )
            out = df.copy()
            if filters:
                for expr in filters:
                    if not isinstance(expr, str) or not expr.strip():
                        continue
                    try:
                        out = safe_dataframe_query(out, expr.strip())
                    except Exception as exc:
                        raise ApplicationAPIError(
                            "INVALID_FILTER",
                            f"Invalid filter expression {expr!r}: {exc}",
                        ) from exc
                if len(out) == 0:
                    raise ApplicationAPIError(
                        "EMPTY_RESULT",
                        "The supplied filters matched 0 rows.",
                    )

            pending_cols: List[tuple[str, str]] = []
            if new_column_name:
                if not new_column_expression:
                    raise ApplicationAPIError(
                        "INVALID_EXPRESSION",
                        "new_column_expression is required when new_column_name is set.",
                    )
                pending_cols.append((str(new_column_name), str(new_column_expression)))
            if new_columns:
                if not isinstance(new_columns, dict):
                    raise ApplicationAPIError(
                        "INVALID_EXPRESSION",
                        "new_columns must be a mapping of {column_name: expression}.",
                    )
                for col_name, col_expr in new_columns.items():
                    if not str(col_name).strip() or not isinstance(col_expr, str) or not col_expr.strip():
                        raise ApplicationAPIError(
                            "INVALID_EXPRESSION",
                            f"Invalid entry in new_columns: {col_name!r} -> {col_expr!r}.",
                        )
                    pending_cols.append((str(col_name), col_expr.strip()))

            for col_name, col_expr in pending_cols:
                try:
                    out[col_name] = safe_dataframe_eval(out, col_expr)
                except Exception as eval_exc:
                    val, err = evaluate_pandas_expression(out, col_expr)
                    if err is not None:
                        raise ApplicationAPIError(
                            "INVALID_EXPRESSION",
                            f"Failed to compute column {col_name!r}: {eval_exc} (fallback: {err})",
                        ) from eval_exc
                    try:
                        out[col_name] = val
                    except Exception as assign_exc:
                        raise ApplicationAPIError(
                            "INVALID_EXPRESSION",
                            f"Failed to assign column {col_name!r}: {assign_exc}",
                        ) from assign_exc

            target_name = str(output_df_name or key).strip()
            out = out.reset_index(drop=True)
            self._graphs_vm.add_dataframe(target_name, out, force_replace=True)
            return {
                "source_df": key,
                "df_name": target_name,
                "row_count": len(out),
                "columns": [str(c) for c in out.columns],
                **({"added_columns": [c for c, _ in pending_cols]} if pending_cols else {}),
            }

        return self._call(mutate)

    def _run_mva_helper(self, workspace: str, dataset_id: str = ""):
        target = self._require_workspace(workspace)
        if target == "graphs":
            raise ApplicationAPIError("UNSUPPORTED_WORKSPACE", "MVA applies only to spectra or maps.")
        vm = self._workspace_vm(target)
        if dataset_id:
            kind, name = self._split_dataset_id(dataset_id)
            if kind == "map" and target == "maps":
                md = vm.store.get_map_data(name)
                if md is None:
                    self._dataset_not_found(dataset_id)
                x = np.asarray(md.x_axis, dtype=float)
                X = np.asarray(md.y_matrix, dtype=float)
                labels = list(md.fnames)
                coords = np.asarray(md.coords, dtype=float) if md.coords is not None else None
                return x, X, labels, coords, name
            if kind == "spectra" and target == "spectra":
                md = vm.store.get_map_data(name)
                if md is None:
                    self._dataset_not_found(dataset_id)
                x = np.asarray(md.x_axis, dtype=float)
                X = np.asarray(md.y_matrix, dtype=float)
                labels = list(md.fnames)
                return x, X, labels, None, name

        if target == "maps":
            name = vm.current_map_name
            if not name:
                raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")
            md = vm.store.get_map_data(name)
            if md is None:
                raise ApplicationAPIError("NO_ACTIVE_MAP", f"Map {name!r} not loaded.")
            x = np.asarray(md.x_axis, dtype=float)
            X = np.asarray(md.y_matrix, dtype=float)
            labels = list(md.fnames)
            coords = np.asarray(md.coords, dtype=float) if md.coords is not None else None
            return x, X, labels, coords, name

        # Spectra workspace: stack active spectra on common x axis
        names = vm._get_active_spectra() or list(vm.store.map_names)
        if not names:
            raise ApplicationAPIError("NO_ACTIVE_DATASET", "No spectra are loaded.")
        mds = [vm.store.get_map_data(n) for n in names if vm.store.get_map_data(n) is not None]
        x = np.asarray(mds[0].x_axis, dtype=float)
        rows = []
        labels = []
        for n, md in zip(names, mds):
            y = np.asarray(md.y_matrix[0], dtype=float)
            mx = np.asarray(md.x_axis, dtype=float)
            if len(mx) != len(x) or not np.allclose(mx, x):
                y = np.interp(x, mx, y)
            rows.append(y)
            labels.append(n)
        return x, np.vstack(rows), labels, None, "spectra_batch"

    def run_pca(
        self,
        workspace: str,
        n_components: int = 3,
        center: bool = True,
        dataset_id: str = "",
        send_to_graphs_as: Optional[str] = None,
    ) -> Dict[str, Any]:
        def compute():
            from spectroview.application.service import _json_value
            from spectroview.model.analysis.m_mva import MMVA

            x, X, labels, coords, src_name = self._run_mva_helper(workspace, dataset_id)
            if X.shape[0] < 2:
                raise ApplicationAPIError("INSUFFICIENT_DATA", "PCA requires at least 2 spectra.")
            k = max(1, min(int(n_components), min(X.shape[0], X.shape[1])))
            res = MMVA.run_pca(X, n_components=k, center=bool(center))
            recon_err = MMVA.reconstruction_error_per_spectrum(
                X, res.scores, res.loadings, res.mean_spectrum
            )

            df_name = send_to_graphs_as
            if df_name:
                data: Dict[str, Any] = {"Filename": labels}
                if coords is not None and coords.shape[0] == len(labels) and coords.shape[1] >= 2:
                    data["X"] = coords[:, 0]
                    data["Y"] = coords[:, 1]
                for i in range(res.scores.shape[1]):
                    data[f"PC{i + 1}"] = res.scores[:, i]
                data["Reconstruction_Error"] = recon_err
                self._graphs_vm.add_dataframe(str(df_name), pd.DataFrame(data), force_replace=True)

            return _json_value({
                "source": src_name,
                "n_spectra": int(X.shape[0]),
                "n_points": int(X.shape[1]),
                "n_components": k,
                "explained_variance_ratio": res.explained_variance_ratio.tolist(),
                "cumulative_variance_ratio": res.cumulative_variance.tolist(),
                "mean_reconstruction_error": float(np.mean(recon_err)),
                "scores_preview": res.scores[:50].tolist(),
                "labels_preview": labels[:50],
                "sent_to_graphs_as": df_name,
            })

        return self._call(compute)

    def run_nmf(
        self,
        workspace: str,
        n_components: int = 3,
        max_iter: int = 500,
        tol: float = 1e-4,
        seed: int = 42,
        dataset_id: str = "",
        send_to_graphs_as: Optional[str] = None,
    ) -> Dict[str, Any]:
        def compute():
            from spectroview.application.service import _json_value
            from spectroview.model.analysis.m_mva import MMVA

            x, X, labels, coords, src_name = self._run_mva_helper(workspace, dataset_id)
            if X.shape[0] < 2:
                raise ApplicationAPIError("INSUFFICIENT_DATA", "NMF requires at least 2 spectra.")
            k = max(1, min(int(n_components), min(X.shape[0], X.shape[1])))
            res = MMVA.run_nmf(X, n_components=k, max_iter=int(max_iter), tol=float(tol), seed=int(seed))
            recon_err = MMVA.reconstruction_error_per_spectrum(
                X, res.W, res.H
            )

            df_name = send_to_graphs_as
            if df_name:
                data: Dict[str, Any] = {"Filename": labels}
                if coords is not None and coords.shape[0] == len(labels) and coords.shape[1] >= 2:
                    data["X"] = coords[:, 0]
                    data["Y"] = coords[:, 1]
                for i in range(res.W.shape[1]):
                    data[f"NMF{i + 1}"] = res.W[:, i]
                data["Reconstruction_Error"] = recon_err
                self._graphs_vm.add_dataframe(str(df_name), pd.DataFrame(data), force_replace=True)

            return _json_value({
                "source": src_name,
                "n_spectra": int(X.shape[0]),
                "n_points": int(X.shape[1]),
                "n_components": k,
                "reconstruction_error": float(res.reconstruction_error),
                "mean_reconstruction_error": float(np.mean(recon_err)),
                "weights_preview": res.W[:50].tolist(),
                "labels_preview": labels[:50],
                "sent_to_graphs_as": df_name,
            })

        return self._call(compute)

    def compute_spectral_parameters(
        self,
        dataset_id: str,
        x_range: List[float],
        parameter: str = "Integrated intensity",
        ratio_range: Optional[List[float]] = None,
        send_to_graphs_as: Optional[str] = None,
    ) -> Dict[str, Any]:
        def compute():
            from spectroview.application.service import _json_value
            from spectroview.model.spectra.spectral_parameters import (
                SPECTRAL_PARAMETERS,
                compute_intensity_ratio,
                compute_spectral_parameter,
            )

            kind, name = self._split_dataset_id(dataset_id)
            if kind not in ("spectra", "map"):
                raise ApplicationAPIError(
                    "INVALID_DATASET_KIND", "compute_spectral_parameters requires a spectra or map dataset."
                )
            if parameter not in SPECTRAL_PARAMETERS:
                raise ApplicationAPIError(
                    "INVALID_PARAMETER",
                    f"Unsupported spectral parameter {parameter!r}. Valid values: {list(SPECTRAL_PARAMETERS)}.",
                )
            if not x_range or len(x_range) != 2:
                raise ApplicationAPIError("INVALID_RANGE", "x_range must be [xmin, xmax].")

            vm = self._spectra_vm if kind == "spectra" else self._maps_vm
            md = vm.store.get_map_data(name)
            if md is None:
                self._dataset_not_found(dataset_id)

            x_min, x_max = float(min(x_range)), float(max(x_range))
            bl_sub = bool(np.all(md.is_baseline_subtracted)) if isinstance(md.is_baseline_subtracted, np.ndarray) else bool(md.is_baseline_subtracted)
            vals, ok, msg = compute_spectral_parameter(
                md.x_axis,
                md.y_matrix,
                (x_min, x_max),
                parameter=parameter,
                baseline_subtracted=bl_sub,
                peak_params=md.peak_params,
                param_names=md.param_names,
                fit_model=md.fit_model,
                active_mask=md.is_active,
            )
            if not ok:
                raise ApplicationAPIError("COMPUTATION_FAILED", msg or "Failed to compute spectral parameter.")

            ratio_vals = None
            skipped_ratio = 0
            if ratio_range is not None:
                if len(ratio_range) != 2:
                    raise ApplicationAPIError("INVALID_RANGE", "ratio_range must be [xmin, xmax].")
                denom, ok2, msg2 = compute_spectral_parameter(
                    md.x_axis,
                    md.y_matrix,
                    (float(min(ratio_range)), float(max(ratio_range))),
                    parameter=parameter,
                    baseline_subtracted=bl_sub,
                    peak_params=md.peak_params,
                    param_names=md.param_names,
                    fit_model=md.fit_model,
                    active_mask=md.is_active,
                )
                if not ok2:
                    raise ApplicationAPIError("COMPUTATION_FAILED", msg2 or "Failed to compute ratio denominator.")
                ratio_vals, skipped_ratio = compute_intensity_ratio(vals, denom)

            out_vals = ratio_vals if ratio_vals is not None else vals
            finite = out_vals[np.isfinite(out_vals)]

            if send_to_graphs_as:
                data: Dict[str, Any] = {"Filename": list(md.fnames)}
                if md.coords is not None and len(md.coords) == len(md.fnames) and md.coords.shape[1] >= 2:
                    data["X"] = md.coords[:, 0]
                    data["Y"] = md.coords[:, 1]
                col_label = f"Ratio_{parameter}" if ratio_vals is not None else parameter
                data[col_label] = out_vals
                self._graphs_vm.add_dataframe(str(send_to_graphs_as), pd.DataFrame(data), force_replace=True)

            return _json_value({
                "dataset_id": dataset_id,
                "parameter": parameter,
                "x_range": [x_min, x_max],
                "ratio_range": [float(min(ratio_range)), float(max(ratio_range))] if ratio_range else None,
                "skipped_zero_denominator": int(skipped_ratio),
                "count": int(len(out_vals)),
                "summary": {
                    "min": float(np.min(finite)) if finite.size else None,
                    "mean": float(np.mean(finite)) if finite.size else None,
                    "median": float(np.median(finite)) if finite.size else None,
                    "std": float(np.std(finite)) if finite.size else None,
                    "max": float(np.max(finite)) if finite.size else None,
                },
                "values_preview": out_vals[:200].tolist(),
                "sent_to_graphs_as": send_to_graphs_as,
            })

        return self._call(compute)

    def get_map_heatmap(
        self,
        column: str,
        dataset_id: str = "",
        grid_size: int = 40,
        method: str = "linear",
        map_type: Optional[str] = None,
        include_grid: bool = True,
    ) -> Dict[str, Any]:
        def read():
            from spectroview.application.service import _json_value
            from spectroview.model.spectra.heatmap import (
                build_heatmap_grid,
                classify_spatial_map,
                resolve_wafer_map_type,
            )

            if dataset_id:
                kind, name = self._split_dataset_id(dataset_id)
                if kind != "map":
                    raise ApplicationAPIError("INVALID_DATASET_KIND", "get_map_heatmap requires a map dataset.")
                if self._maps_vm.store.get_map_data(name) is None:
                    self._dataset_not_found(dataset_id)
            else:
                name = self._maps_vm.current_map_name
                if not name:
                    raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")

            md = self._maps_vm.store.get_map_data(name)
            cx = cy = None
            meta = getattr(md, "map_metadata", None) if md is not None else None
            coords = getattr(md, "coords", None) if md is not None else None
            if coords is not None and len(coords) > 0:
                c_arr = np.asarray(coords, dtype=float)
                if c_arr.ndim == 2 and c_arr.shape[1] >= 2:
                    cx, cy = c_arr[:, 0], c_arr[:, 1]
            if map_type is not None:
                mtype = resolve_wafer_map_type(map_type, cx, cy, metadata=meta) or "2Dmap"
            else:
                cls = classify_spatial_map(cx, cy, meta) if cx is not None else None
                if cls and cls["geometry"] == "line_scan":
                    mtype = "Line Profile"
                elif cls and cls["geometry"] == "2d_grid":
                    mtype = "2Dmap"
                elif cls and cls["geometry"] == "wafer" and cls["confidence"] == "high" and cls["suggested_map_type"]:
                    mtype = cls["suggested_map_type"]
                else:
                    mtype = getattr(self._maps_vm, "map_type", "2Dmap")
            df = self._maps_vm.df_fit_results
            if df is None or df.empty:
                self._maps_vm.collect_fit_results()
                df = self._maps_vm.df_fit_results

            df_map = None
            if df is not None and not df.empty:
                df_map = df[df["Filename"] == name] if "Filename" in df.columns else df
            if df_map is None or df_map.empty:
                if md is not None and md.has_fit_results():
                    peak_labels = md.fit_model.get("peak_labels") if md.fit_model else None
                    df_map = self._maps_vm.store.build_fit_results_df(
                        name=name,
                        map_type=mtype,
                        peak_labels=peak_labels,
                        only_converged=False,
                        decimals=getattr(self._maps_vm, "results_decimals", 4),
                    )
            if df_map is None or df_map.empty:
                raise ApplicationAPIError(
                    "FIT_RESULTS_NOT_AVAILABLE",
                    f"No map fit results available for {name!r}.",
                )
            if column not in df_map.columns:
                raise ApplicationAPIError("COLUMN_NOT_FOUND", f"Column {column!r} not in map results.")
            if "X" not in df_map.columns or "Y" not in df_map.columns:
                raise ApplicationAPIError("INVALID_DATA", "Map results DataFrame lacks X/Y columns.")

            keep_cols = ["X", "Y", column]
            if "Zone" in df_map.columns:
                keep_cols.append("Zone")
            if "Quadrant" in df_map.columns:
                keep_cols.append("Quadrant")
            sub = df_map[keep_cols].dropna(subset=["X", "Y", column])
            if sub.empty:
                raise ApplicationAPIError("EMPTY_RESULT", f"No finite values for column {column!r}.")
            x = sub["X"].to_numpy(dtype=float)
            y = sub["Y"].to_numpy(dtype=float)
            z = sub[column].to_numpy(dtype=float)

            gsize = max(5, min(int(grid_size), 200))
            min_idx = int(np.argmin(z))
            max_idx = int(np.argmax(z))
            spatial_extrema = {
                "min": round(float(z[min_idx]), 4),
                "max": round(float(z[max_idx]), 4),
                "mean": round(float(np.mean(z)), 4),
                "std": round(float(np.std(z)), 4),
                "min_xy": [round(float(x[min_idx]), 4), round(float(y[min_idx]), 4)],
                "max_xy": [round(float(x[max_idx]), 4), round(float(y[max_idx]), 4)],
            }

            # Zone & quadrant stats apply to wafer maps (omitted for 2D spatial grids)
            is_wafer_map = str(mtype).strip().lower() != "2dmap"
            zone_stats: Dict[str, Dict[str, Any]] = {}
            quadrant_stats: Dict[str, Dict[str, Any]] = {}
            if is_wafer_map:
                if "Zone" in sub.columns and sub["Zone"].notna().any():
                    for zname, grp in sub.dropna(subset=["Zone"]).groupby("Zone"):
                        vals = grp[column].to_numpy(dtype=float)
                        zone_stats[str(zname)] = {
                            "count": int(len(vals)),
                            "mean": round(float(np.mean(vals)), 4),
                            "std": round(float(np.std(vals)), 4),
                            "min": round(float(np.min(vals)), 4),
                            "max": round(float(np.max(vals)), 4),
                        }
                else:
                    r = np.hypot(x, y)
                    rmax = float(np.max(r)) if r.size else 0.0
                    if rmax > 0:
                        for zname, mask in (
                            ("center", r <= rmax / 3.0),
                            ("mid", (r > rmax / 3.0) & (r <= 2.0 * rmax / 3.0)),
                            ("edge", r > 2.0 * rmax / 3.0),
                        ):
                            if np.any(mask):
                                vals = z[mask]
                                zone_stats[zname] = {
                                    "count": int(np.sum(mask)),
                                    "mean": round(float(np.mean(vals)), 4),
                                    "std": round(float(np.std(vals)), 4),
                                    "min": round(float(np.min(vals)), 4),
                                    "max": round(float(np.max(vals)), 4),
                                }

                if "Quadrant" in sub.columns and sub["Quadrant"].notna().any():
                    for qname, grp in sub.dropna(subset=["Quadrant"]).groupby("Quadrant"):
                        vals = grp[column].to_numpy(dtype=float)
                        quadrant_stats[str(qname)] = {
                            "count": int(len(vals)),
                            "mean": round(float(np.mean(vals)), 4),
                            "std": round(float(np.std(vals)), 4),
                            "min": round(float(np.min(vals)), 4),
                            "max": round(float(np.max(vals)), 4),
                        }
                else:
                    for qname, mask in (
                        ("Q1", (x < 0) & (y < 0)),
                        ("Q2", (x < 0) & (y > 0)),
                        ("Q3", (x > 0) & (y > 0)),
                        ("Q4", (x > 0) & (y < 0)),
                    ):
                        if np.any(mask):
                            vals = z[mask]
                            quadrant_stats[qname] = {
                                "count": int(np.sum(mask)),
                                "mean": round(float(np.mean(vals)), 4),
                                "std": round(float(np.std(vals)), 4),
                                "min": round(float(np.min(vals)), 4),
                                "max": round(float(np.max(vals)), 4),
                            }

            payload: Dict[str, Any] = {
                "map_name": name,
                "map_type": mtype,
                "column": column,
                "point_count": int(len(sub)),
                "grid_size": gsize,
                "x_range": [round(float(np.min(x)), 4), round(float(np.max(x)), 4)],
                "y_range": [round(float(np.min(y)), 4), round(float(np.max(y)), 4)],
                "z_summary": {
                    "min": round(float(np.min(z)), 4),
                    "mean": round(float(np.mean(z)), 4),
                    "median": round(float(np.median(z)), 4),
                    "std": round(float(np.std(z)), 4),
                    "max": round(float(np.max(z)), 4),
                },
                "spatial_extrema": spatial_extrema,
                "zone_stats": zone_stats,
                "quadrant_stats": quadrant_stats,
            }
            if include_grid:
                gx, gy, gz = build_heatmap_grid(x, y, z, map_type=mtype, method=method, grid_size=gsize)
                payload["grid_x"] = np.round(gx[0, :] if gx.ndim == 2 else gx, 4).tolist()
                payload["grid_y"] = np.round(gy[:, 0] if gy.ndim == 2 else gy, 4).tolist()
                payload["grid_z"] = np.round(gz, 4).tolist()
            else:
                payload["grid_omitted"] = True
            return _json_value(payload)

        return self._call(read)

    def extract_map_profile(
        self,
        column: str,
        start_xy: List[float],
        end_xy: List[float],
        n_samples: int = 50,
        send_to_graphs_as: Optional[str] = None,
        dataset_id: str = "",
    ) -> Dict[str, Any]:
        def compute():
            from scipy.interpolate import RegularGridInterpolator
            from spectroview.application.service import _json_value
            from spectroview.model.spectra.heatmap import build_heatmap_grid

            if len(start_xy) != 2 or len(end_xy) != 2:
                raise ApplicationAPIError("INVALID_RANGE", "start_xy and end_xy must be [x, y].")
            if dataset_id:
                kind, name = self._split_dataset_id(dataset_id)
                if kind != "map":
                    raise ApplicationAPIError("INVALID_DATASET_KIND", "extract_map_profile requires a map dataset.")
                if self._maps_vm.store.get_map_data(name) is None:
                    self._dataset_not_found(dataset_id)
            else:
                name = self._maps_vm.current_map_name or ""

            mtype = getattr(self._maps_vm, "map_type", "2Dmap")
            df = self._maps_vm.df_fit_results
            if df is None or df.empty:
                raise ApplicationAPIError("FIT_RESULTS_NOT_AVAILABLE", "Collect map fit results first.")
            df_map = df[df["Filename"] == name] if (name and "Filename" in df.columns) else df
            if df_map.empty and name:
                md = self._maps_vm.store.get_map_data(name)
                if md is not None and md.has_fit_results():
                    peak_labels = md.fit_model.get("peak_labels") if md.fit_model else None
                    df_map = self._maps_vm.store.build_fit_results_df(
                        name=name,
                        map_type=mtype,
                        peak_labels=peak_labels,
                        only_converged=False,
                        decimals=getattr(self._maps_vm, "results_decimals", 4),
                    )
            if df_map is None or df_map.empty:
                raise ApplicationAPIError("FIT_RESULTS_NOT_AVAILABLE", f"No map fit results available for {name!r}.")
            if column not in df_map.columns or "X" not in df_map.columns or "Y" not in df_map.columns:
                raise ApplicationAPIError("COLUMN_NOT_FOUND", f"Map results must contain X, Y, and {column!r}.")

            sub = df_map[["X", "Y", column]].dropna()
            x = sub["X"].to_numpy(dtype=float)
            y = sub["Y"].to_numpy(dtype=float)
            z = sub[column].to_numpy(dtype=float)
            gx, gy, gz = build_heatmap_grid(x, y, z, map_type=mtype, method="linear", grid_size=80)
            xs = gx[0, :] if gx.ndim == 2 else gx
            ys = gy[:, 0] if gy.ndim == 2 else gy
            interp = RegularGridInterpolator((ys, xs), gz, bounds_error=False, fill_value=np.nan)

            n = max(2, min(int(n_samples), 1000))
            px = np.linspace(float(start_xy[0]), float(end_xy[0]), n)
            py = np.linspace(float(start_xy[1]), float(end_xy[1]), n)
            dist = np.hypot(px - px[0], py - py[0])
            vals = interp(np.column_stack([py, px]))

            if send_to_graphs_as:
                prof_df = pd.DataFrame({"Distance": dist, "X": px, "Y": py, column: vals})
                self._graphs_vm.add_dataframe(str(send_to_graphs_as), prof_df, force_replace=True)

            return _json_value({
                "map_name": name,
                "column": column,
                "start_xy": [round(float(start_xy[0]), 4), round(float(start_xy[1]), 4)],
                "end_xy": [round(float(end_xy[0]), 4), round(float(end_xy[1]), 4)],
                "distance": np.round(dist, 4).tolist(),
                "x": np.round(px, 4).tolist(),
                "y": np.round(py, 4).tolist(),
                "values": np.round(vals, 4).tolist(),
                "sent_to_graphs_as": send_to_graphs_as,
            })

        return self._call(compute)

    def spectroscopy_calculator(
        self, calculator: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        def compute():
            from spectroview.model.analysis.m_quick_calculators import (
                calc_penetration_depth,
                calc_spot_size,
                convert_absolute_units,
                convert_relative_units,
            )

            name = str(calculator).strip().lower()
            try:
                if name == "spot_size":
                    res = calc_spot_size(
                        wavelength_nm=float(params["wavelength_nm"]),
                        na=float(params["na"]),
                        working_distance_mm=float(params.get("working_distance_mm", 0.0)),
                        refractive_index=float(params.get("refractive_index", 1.0)),
                        laser_power_mw=float(params.get("laser_power_mw", 1.0)),
                    )
                elif name == "penetration_depth":
                    res = calc_penetration_depth(
                        wavelength_nm=float(params["wavelength_nm"]),
                        k=float(params["k"]),
                    )
                elif name == "absolute_units":
                    res = convert_absolute_units(
                        value=float(params["value"]),
                        from_unit=str(params["from_unit"]),
                    )
                elif name == "raman_shift":
                    res = convert_relative_units(
                        laser_wavelength_nm=float(params["laser_wavelength_nm"]),
                        shift_cm1=float(params["shift_cm1"]) if params.get("shift_cm1") is not None else None,
                        scattered_wavelength_nm=float(params["scattered_wavelength_nm"]) if params.get("scattered_wavelength_nm") is not None else None,
                    )
                else:
                    raise ApplicationAPIError(
                        "INVALID_CALCULATOR",
                        f"Unknown calculator {calculator!r}. Valid: spot_size, penetration_depth, absolute_units, raman_shift.",
                    )
            except KeyError as exc:
                raise ApplicationAPIError(
                    "MISSING_PARAMETER", f"Missing required parameter for {name!r}: {exc}"
                ) from exc
            except ApplicationAPIError:
                raise
            except Exception as exc:
                raise ApplicationAPIError("COMPUTATION_FAILED", str(exc)) from exc
            return {"calculator": name, "result": res}

        return self._call(compute)
