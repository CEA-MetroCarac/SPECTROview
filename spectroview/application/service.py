"""Domain-oriented facade over the currently running desktop application.

This is the single live-application boundary used by the embedded MCP server
and by graph commands emitted from the existing AI Chat.  It intentionally
speaks in datasets, spectra, fits, maps and graphs; Qt widget mechanics are
contained inside this adapter and never leak into MCP tool schemas.
"""

from __future__ import annotations

import copy
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from spectroview.ai_features.agent.commands import CreatePlot, DeletePlots, UpdatePlot
from spectroview.application.dispatch import DirectDispatcher, Dispatcher
from spectroview.application.errors import ApplicationAPIError
from spectroview.application.service_analysis import ApplicationAnalysisMixin
from spectroview.application.service_datasets import ApplicationDatasetsMixin
from spectroview.application.service_fitting import ApplicationFittingMixin
from spectroview.application.service_graphs import ApplicationGraphsMixin


WORKSPACES = ("spectra", "maps", "graphs")
DATASET_KINDS = ("spectra", "map", "dataframe")


def _json_value(value: Any) -> Any:
    """Convert NumPy/pandas values and non-finite floats to JSON-safe data."""
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_value(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class SpectroviewApplicationAPI(
    ApplicationDatasetsMixin,
    ApplicationFittingMixin,
    ApplicationAnalysisMixin,
    ApplicationGraphsMixin,
):
    """Stable operations over one running SPECTROview ``Main`` controller.

    Parameters
    ----------
    application:
        The desktop controller. It is deliberately accepted structurally so
        tests can provide small fakes instead of constructing pixels/widgets.
    dispatcher:
        Marshals calls onto the controller's owning thread. Production passes
        :class:`QtMainThreadDispatcher`; tests may use ``DirectDispatcher``.
    """

    def __init__(self, application: Any, dispatcher: Optional[Dispatcher] = None) -> None:
        self._application = application
        self._dispatcher: Dispatcher = dispatcher or DirectDispatcher()
        self._ready = True
        self._skill_registry: Optional[Any] = None
        from spectroview.ai_features.utils.cache import BoundedLRUCache

        self._spatial_cache = BoundedLRUCache(maxsize=64)
        self._analysis_cache = BoundedLRUCache(maxsize=64)
        self._peak_cache = BoundedLRUCache(maxsize=64)
        self._init_fit_tracking()

    # ------------------------------------------------------------------
    # Boundary helpers & Domain Skills
    # ------------------------------------------------------------------

    @property
    def skill_registry(self):
        """Lazily initialized dual-source ``SkillRegistry`` backed by app settings."""
        if self._skill_registry is None:
            from spectroview.ai_features.skills.m_skill_registry import SkillRegistry

            app_settings = getattr(self._application, "settings", None)
            if app_settings is not None:
                self._skill_registry = SkillRegistry.from_settings(app_settings)
            else:
                self._skill_registry = SkillRegistry.from_settings()
        return self._skill_registry

    def refresh_skill_registry(self) -> None:
        """Reload built-in and user skill caches after Settings changes."""
        if self._skill_registry is not None:
            self._skill_registry.reload()

    def close(self) -> None:
        self._ready = False
        close = getattr(self._dispatcher, "close", None)
        if close is not None:
            close()

    def _call(self, callback):
        if not self._ready:
            raise ApplicationAPIError(
                "APPLICATION_NOT_READY", "The running application is not available."
            )
        return self._dispatcher.call(callback)

    @property
    def _spectra_vm(self):
        return self._application.v_spectra_workspace.vm

    @property
    def _maps_vm(self):
        return self._application.v_maps_workspace.vm

    @property
    def _graphs_workspace(self):
        return self._application.v_graphs_workspace

    @property
    def _graphs_vm(self):
        return self._graphs_workspace.vm

    @staticmethod
    def _dataset_id(kind: str, name: str) -> str:
        return f"{kind}:{name}"

    def _split_dataset_id(self, dataset_id: str) -> Tuple[str, str]:
        if not dataset_id or ":" not in dataset_id:
            raise ApplicationAPIError(
                "INVALID_DATASET_ID",
                "dataset_id must use '<kind>:<name>', for example 'spectra:sample'.",
            )
        kind, name = dataset_id.split(":", 1)
        if kind not in DATASET_KINDS or not name:
            raise ApplicationAPIError(
                "INVALID_DATASET_ID",
                "Dataset kind must be spectra, map, or dataframe and the name cannot be empty.",
                {"dataset_id": dataset_id},
            )
        return kind, name

    @staticmethod
    def _require_workspace(workspace: str) -> str:
        value = str(workspace).strip().lower()
        if value not in WORKSPACES:
            raise ApplicationAPIError(
                "INVALID_WORKSPACE", "workspace must be spectra, maps, or graphs."
            )
        return value

    def _workspace_vm(self, workspace: str):
        workspace = self._require_workspace(workspace)
        if workspace == "spectra":
            return self._spectra_vm
        if workspace == "maps":
            return self._maps_vm
        raise ApplicationAPIError(
            "UNSUPPORTED_WORKSPACE", "This operation applies only to spectra or maps."
        )

    def _sync_maps_workspace_map_type(self, resolved_map_type: str) -> None:
        """Update maps ViewModel ``map_type`` and notify the GUI view if attached."""
        self._maps_vm.map_type = resolved_map_type
        ws = getattr(self._application, "v_maps_workspace", None)
        if ws is not None and hasattr(ws, "_on_map_type_changed"):
            try:
                ws._on_map_type_changed(resolved_map_type)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Existing AppContext surface (used by the graph/DataFrame MCP tools)
    # ------------------------------------------------------------------

    def load_dataframes(self, file_paths: List[str]) -> List[str]:
        def mutate():
            self._graphs_vm.load_dataframes(file_paths)
            return list(self._graphs_vm.dataframes.keys())
        return self._call(mutate)

    def show_graph(self, graph_id: Optional[Union[str, int]] = None) -> None:
        def call():
            self._application.show()
            self._application.raise_()
            self._application.activateWindow()
            self._application.tabWidget.setCurrentWidget(self._graphs_workspace)
            if graph_id is not None:
                try:
                    self._graphs_workspace.activate_graph(int(graph_id))
                except Exception:
                    pass
        self._call(call)

    def list_dataframes(self) -> List[str]:
        return self._call(lambda: list(self._graphs_vm.dataframes))

    def active_dataframe_name(self) -> str:
        return self._call(lambda: self._graphs_vm.selected_df_name or "")

    def get_dataframe(self, name: str = "") -> Optional[pd.DataFrame]:
        def read():
            key = name or self._graphs_vm.selected_df_name or ""
            dataframe = self._graphs_vm.get_dataframe(key)
            return dataframe.copy(deep=False) if dataframe is not None else None

        return self._call(read)

    def list_graphs(self) -> Dict[int, Dict[str, Any]]:
        return self._call(
            lambda: {gid: graph.save() for gid, graph in self._graphs_vm.graphs.items()}
        )

    def submit(self, command: Any) -> Any:
        """Execute a validated agent command through this same facade."""
        if isinstance(command, CreatePlot):
            return self.create_graph(command.config)
        if isinstance(command, UpdatePlot):
            return self.update_graph(command.graph_id, command.properties)
        if isinstance(command, DeletePlots):
            return self.delete_graphs(command.delete_all, command.graph_ids)
        raise ApplicationAPIError(
            "UNSUPPORTED_COMMAND", f"Unsupported application command: {type(command).__name__}."
        )

    # ------------------------------------------------------------------
    # Application/workspace state
    # ------------------------------------------------------------------

    def get_active_workspace(self) -> Dict[str, Any]:
        def read():
            tabs = self._application.tabWidget
            index = tabs.currentIndex()
            current_widget = tabs.currentWidget() if hasattr(tabs, "currentWidget") else None
            if current_widget is getattr(self._application, "v_spectra_workspace", None):
                name = "spectra"
            elif current_widget is getattr(self._application, "v_maps_workspace", None):
                name = "maps"
            elif current_widget is getattr(self._application, "v_graphs_workspace", None):
                name = "graphs"
            else:
                name = tabs.tabText(index).strip().lower() if index >= 0 else ""
            return {"name": name, "index": index}

        return self._call(read)

    def get_current_selection(self) -> Dict[str, Any]:
        def read():
            workspace = self.get_active_workspace()["name"]
            if workspace == "spectra":
                return {
                    "workspace": workspace,
                    "spectrum_names": list(self._spectra_vm.selected_fnames),
                }
            if workspace == "maps":
                return {
                    "workspace": workspace,
                    "map_name": self._maps_vm.current_map_name,
                    "spectrum_names": list(self._maps_vm.selected_fnames),
                }
            active_graph = self._active_graph_id_unchecked()
            return {
                "workspace": "graphs",
                "dataframe_name": self._graphs_vm.selected_df_name,
                "graph_id": active_graph,
            }

        return self._call(read)

    def get_application_state(self) -> Dict[str, Any]:
        def read():
            active = self.get_active_workspace()["name"]
            runtime = getattr(self._application, "_mcp_runtime", None)
            settings_obj = getattr(self._graphs_workspace, "m_settings", None)
            working_folder = None
            if settings_obj is not None and hasattr(settings_obj, "get_working_folder"):
                try:
                    working_folder = settings_obj.get_working_folder() or None
                except Exception:
                    working_folder = None
            return {
                "ready": self._ready,
                "active_workspace": active,
                "working_folder": working_folder,
                "selection": self.get_current_selection(),
                "counts": {
                    "spectra_datasets": len(self._spectra_vm.store.map_names),
                    "map_datasets": len(self._maps_vm.store.map_names),
                    "dataframes": len(self._graphs_vm.dataframes),
                    "graphs": len(self._graphs_vm.graphs),
                },
                "fitting": {
                    "spectra": bool(self._spectra_vm._is_fitting),
                    "maps": bool(self._maps_vm._is_fitting),
                },
                "fit_progress": copy.deepcopy(self._fit_progress),
                "mcp": {
                    "running": bool(runtime is not None and runtime.running),
                    "endpoint": runtime.endpoint if runtime is not None else None,
                },
            }

        return self._call(read)

    # ------------------------------------------------------------------
    # Dataset & spectrum inspection
    # ------------------------------------------------------------------

    def list_datasets(self, workspace: Optional[str] = None) -> List[Dict[str, Any]]:
        def read():
            target = self._require_workspace(workspace) if workspace else None
            result: List[Dict[str, Any]] = []
            if target in (None, "spectra"):
                for name in self._spectra_vm.store.map_names:
                    md = self._spectra_vm.store.get_map_data(name)
                    result.append({
                        "dataset_id": self._dataset_id("spectra", name),
                        "name": name,
                        "kind": "spectrum" if md.n_spectra == 1 else "spectra",
                        "workspace": "spectra",
                        "spectrum_count": md.n_spectra,
                        "point_count": len(md.x_axis),
                    })
            if target in (None, "maps"):
                for name in self._maps_vm.store.map_names:
                    md = self._maps_vm.store.get_map_data(name)
                    result.append({
                        "dataset_id": self._dataset_id("map", name),
                        "name": name,
                        "kind": "map",
                        "workspace": "maps",
                        "spectrum_count": md.n_spectra,
                        "point_count": len(md.x_axis),
                    })
            if target in (None, "graphs"):
                for name, dataframe in self._graphs_vm.dataframes.items():
                    result.append({
                        "dataset_id": self._dataset_id("dataframe", name),
                        "name": name,
                        "kind": "dataframe",
                        "workspace": "graphs",
                        "row_count": len(dataframe),
                        "columns": [str(c) for c in dataframe.columns],
                    })
            return result

        return self._call(read)

    def _classify_spatial_cached(self, xs: Any, ys: Any, metadata: Optional[dict] = None) -> Dict[str, Any]:
        """Classify spatial map geometry with deterministic content-hash caching."""
        from spectroview.ai_features.utils.cache import coords_fingerprint
        from spectroview.model.spectra.heatmap import classify_spatial_map

        key = coords_fingerprint(xs, ys, metadata)
        cached = self._spatial_cache.get(key)
        if cached is not None:
            return cached
        cls = classify_spatial_map(xs, ys, metadata)
        self._spatial_cache.set(key, cls)
        return copy.deepcopy(cls)

    def get_dataset_info(self, dataset_id: str, include_metadata: bool = True) -> Dict[str, Any]:
        def read():
            kind, name = self._split_dataset_id(dataset_id)
            if kind == "dataframe":
                dataframe = self._graphs_vm.get_dataframe(name)
                if dataframe is None:
                    self._dataset_not_found(dataset_id)
                return {
                    "dataset_id": dataset_id,
                    "name": name,
                    "kind": kind,
                    "row_count": len(dataframe),
                    "column_count": len(dataframe.columns),
                    "columns": [
                        {"name": str(column), "dtype": str(dataframe[column].dtype)}
                        for column in dataframe.columns
                    ],
                    "source": self._graphs_vm.dataframe_sources.get(name),
                }

            vm = self._spectra_vm if kind == "spectra" else self._maps_vm
            md = vm.store.get_map_data(name)
            if md is None:
                self._dataset_not_found(dataset_id)
            x = md.x_axis
            subtracted = md.is_baseline_subtracted
            subtracted_count = (
                int(np.count_nonzero(subtracted))
                if isinstance(subtracted, np.ndarray)
                else (md.n_spectra if subtracted else 0)
            )
            active_count = (
                int(np.count_nonzero(md.is_active))
                if getattr(md, "is_active", None) is not None
                else md.n_spectra
            )
            spatial = None
            coords = getattr(md, "coords", None)
            if kind == "map" and coords is not None and len(coords) > 0:
                c_arr = np.asarray(coords, dtype=float)
                if c_arr.ndim == 2 and c_arr.shape[1] >= 2:
                    cls = self._classify_spatial_cached(
                        c_arr[:, 0], c_arr[:, 1], getattr(md, "map_metadata", None)
                    )
                    spatial = {
                        "x_range": [float(np.nanmin(c_arr[:, 0])), float(np.nanmax(c_arr[:, 0]))],
                        "y_range": [float(np.nanmin(c_arr[:, 1])), float(np.nanmax(c_arr[:, 1]))],
                        "unique_x": int(len(np.unique(c_arr[:, 0]))),
                        "unique_y": int(len(np.unique(c_arr[:, 1]))),
                        "max_radius": cls["max_radius"],
                        "geometry": cls["geometry"],
                        "confidence": cls["confidence"],
                        "grid_regular": cls["grid_regular"],
                        "grid_fill_ratio": cls["grid_fill_ratio"],
                        "x_step": cls["x_step"],
                        "y_step": cls["y_step"],
                        "coord_unit": cls["coord_unit"],
                        "inferred_wafer_diameter": cls["inferred_wafer_diameter"],
                        "suggested_map_type": cls["suggested_map_type"],
                        "suggested_plot_style": cls["suggested_plot_style"],
                    }
            payload = {
                "dataset_id": dataset_id,
                "name": name,
                "kind": kind,
                "spectrum_count": md.n_spectra,
                "active_spectrum_count": active_count,
                "point_count": len(x),
                "x_range": [float(np.min(x)), float(np.max(x))] if len(x) else None,
                "processed": md.x is not None or md.Y is not None,
                "crop_range": [md.range_min, md.range_max],
                "x_correction": float(getattr(md, "xcorrection_value", 0.0) or 0.0),
                "intensity_correction_factor": md.intensity_correction_factor,
                "baseline_configured": md.baseline_config is not None,
                "baseline_subtracted_count": subtracted_count,
                "fit_configured": bool(md.fit_model and md.fit_model.get("peak_models")),
                "fit_result_count": int(np.count_nonzero(md.fit_success))
                if md.fit_success is not None else 0,
                "spatial": spatial,
                "spectrum_names": list(md.fnames[:12]),
                "spectrum_names_truncated": len(md.fnames) > 12,
            }
            if include_metadata:
                from spectroview.ai_features.utils.security import sanitize_metadata_value

                raw_meta = copy.deepcopy(md.map_metadata) if md.map_metadata else {}
                payload["metadata"] = (
                    {
                        sanitize_metadata_value(k, max_len=80): (
                            sanitize_metadata_value(v) if isinstance(v, str) else v
                        )
                        for k, v in raw_meta.items()
                    }
                    if isinstance(raw_meta, dict)
                    else raw_meta
                )
            return _json_value(payload)

        return self._call(read)

    @staticmethod
    def _dataset_not_found(dataset_id: str) -> None:
        raise ApplicationAPIError(
            "DATASET_NOT_FOUND", f"Dataset {dataset_id!r} is not loaded."
        )

    def get_spectrum(
        self,
        dataset_id: str,
        spectrum: Optional[Union[int, str]] = None,
        processed: bool = True,
        max_points: int = 1000,
        include_fit: bool = True,
    ) -> Dict[str, Any]:
        def read():
            kind, name = self._split_dataset_id(dataset_id)
            if kind == "dataframe":
                raise ApplicationAPIError(
                    "INVALID_DATASET_KIND", "get_spectrum requires a spectra or map dataset."
                )
            if not 2 <= int(max_points) <= 10000:
                raise ApplicationAPIError(
                    "INVALID_MAX_POINTS", "max_points must be between 2 and 10000."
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
                    raise ApplicationAPIError(
                        "SPECTRUM_NOT_FOUND",
                        f"Spectrum {spectrum!r} is not in {dataset_id!r}.",
                    ) from exc
            if row < 0 or row >= md.n_spectra:
                raise ApplicationAPIError(
                    "SPECTRUM_NOT_FOUND",
                    f"Spectrum index {row} is outside 0..{md.n_spectra - 1}.",
                )

            x = md.x_axis if processed else md.x0
            matrix = md.y_matrix if processed else md.Y0
            y = matrix[row]
            total = len(x)
            target_pts = int(max_points)
            if total > target_pts:
                if target_pts <= 2:
                    indices = np.array([0, total - 1], dtype=int)
                else:
                    y_num = np.asarray(y, dtype=float)
                    finite_all = y_num[np.isfinite(y_num)]
                    global_base = float(np.median(finite_all)) if finite_all.size else 0.0
                    bins = np.array_split(np.arange(1, total - 1), target_pts - 2)
                    chosen = [0]
                    for b in bins:
                        if b.size == 0:
                            continue
                        yb = y_num[b]
                        finite_mask_b = np.isfinite(yb)
                        if not np.any(finite_mask_b):
                            chosen.append(int(b[0]))
                        else:
                            yb_max_arr = np.where(finite_mask_b, yb, -np.inf)
                            yb_min_arr = np.where(finite_mask_b, yb, np.inf)
                            i_max = int(np.argmax(yb_max_arr))
                            i_min = int(np.argmin(yb_min_arr))
                            if (yb[i_max] - global_base) >= (global_base - yb[i_min]):
                                chosen.append(int(b[i_max]))
                            else:
                                chosen.append(int(b[i_min]))
                    chosen.append(total - 1)
                    indices = np.sort(np.asarray(chosen, dtype=int))
                x_out, y_out = x[indices], y[indices]
            else:
                indices = None
                x_out, y_out = x, y

            def _round_list(arr) -> list:
                return np.round(np.asarray(arr, dtype=float), 4).tolist()

            y_summary = None
            prominent_peaks_x: List[float] = []
            if len(x) and len(y):
                finite_mask = np.isfinite(y)
                if np.any(finite_mask):
                    fy = np.asarray(y[finite_mask], dtype=float)
                    fx = np.asarray(x[finite_mask], dtype=float)
                    peak_idx = int(np.argmax(fy))
                    y_summary = {
                        "min": round(float(np.min(fy)), 4),
                        "max": round(float(np.max(fy)), 4),
                        "peak_x": round(float(fx[peak_idx]), 4),
                    }
                    if fy.size >= 5:
                        from scipy.signal import find_peaks

                        order_x = np.argsort(fx)
                        sx_arr, sy_arr = fx[order_x], fy[order_x]
                        d2 = np.diff(sy_arr, n=2)
                        noise_2d = (
                            float(np.median(np.abs(d2 - np.median(d2))) / (0.6745 * (6.0 ** 0.5)))
                            if d2.size > 0
                            else 0.0
                        )
                        pos_span = float(np.max(sy_arr) - np.percentile(sy_arr, 10))
                        prom_thr = max(5.0 * noise_2d, 0.02 * pos_span, 1e-12)
                        p_idx, p_props = find_peaks(sy_arr, prominence=prom_thr, distance=3)
                        if p_idx.size > 0:
                            top_order = np.argsort(p_props["prominences"])[::-1][:6]
                            prominent_peaks_x = sorted(
                                round(float(sx_arr[p_idx[k]]), 4) for k in top_order
                            )

            payload: Dict[str, Any] = {
                "dataset_id": dataset_id,
                "spectrum_index": row,
                "spectrum_name": md.fnames[row],
                "is_active": bool(md.is_active[row]) if getattr(md, "is_active", None) is not None and len(md.is_active) > row else True,
                "processed": bool(processed),
                "total_points": total,
                "returned_points": len(x_out),
                "downsampled": len(x_out) != total,
                "coordinates": _round_list(md.coords[row]) if len(md.coords) > row else None,
                "y_summary": y_summary,
                "prominent_peaks_x": prominent_peaks_x,
                "x": _round_list(x_out),
                "y": _round_list(y_out),
            }

            if include_fit and processed:
                if getattr(md, "Y_baseline", None) is not None and len(md.Y_baseline) > row:
                    bl = md.Y_baseline[row]
                    if len(bl) == total:
                        payload["y_baseline"] = _round_list(bl[indices] if indices is not None else bl)
                if getattr(md, "Y_bestfit", None) is not None and len(md.Y_bestfit) > row:
                    bf = md.Y_bestfit[row]
                    if len(bf) == total and np.any(bf != 0):
                        bf_out = bf[indices] if indices is not None else bf
                        payload["y_bestfit"] = _round_list(bf_out)
                        payload["residuals"] = _round_list(y_out - bf_out)
                if getattr(md, "Y_peaks", None):
                    peaks_out = []
                    for curve in md.Y_peaks:
                        if curve is not None and len(curve) > row and len(curve[row]) == total:
                            c = curve[row]
                            peaks_out.append(_round_list(c[indices] if indices is not None else c))
                    if peaks_out:
                        payload["y_peaks"] = peaks_out
                if getattr(md, "fit_success", None) is not None and len(md.fit_success) > row:
                    payload["fit_converged"] = bool(md.fit_success[row])
                if getattr(md, "fit_r2", None) is not None and len(md.fit_r2) > row:
                    payload["fit_r2"] = round(float(md.fit_r2[row]), 6)
                if getattr(md, "peak_params", None) is not None and getattr(md, "param_names", None):
                    if len(md.peak_params) > row:
                        payload["fitted_parameters"] = {
                            str(p): round(float(v), 4)
                            for p, v in zip(md.param_names, md.peak_params[row])
                        }

            return _json_value(payload)

        return self._call(read)

    def get_current_spectrum(
        self, processed: bool = True, max_points: int = 1000
    ) -> Dict[str, Any]:
        def read():
            workspace = self.get_active_workspace()["name"]
            if workspace == "spectra":
                selected = self._spectra_vm.selected_fnames
                if not selected:
                    raise ApplicationAPIError(
                        "NO_ACTIVE_SPECTRUM", "No spectrum is selected in Spectra."
                    )
                return self.get_spectrum(
                    self._dataset_id("spectra", selected[0]), 0, processed, max_points
                )
            if workspace == "maps":
                map_name = self._maps_vm.current_map_name
                selected = self._maps_vm.selected_fnames
                if not map_name or not selected:
                    raise ApplicationAPIError(
                        "NO_ACTIVE_SPECTRUM", "No map spectrum is selected."
                    )
                return self.get_spectrum(
                    self._dataset_id("map", map_name), selected[0], processed, max_points
                )
            raise ApplicationAPIError(
                "NO_ACTIVE_SPECTRUM", "The active Graphs workspace has no current spectrum."
            )

        return self._call(read)

    # ------------------------------------------------------------------
    # Basic processing kept on core class
    # ------------------------------------------------------------------

    def _processing_targets(self, workspace: str, apply_all: bool) -> List[str]:
        vm = self._workspace_vm(workspace)
        if workspace == "maps":
            if apply_all:
                return list(vm.store.map_names)
            return [vm.current_map_name] if vm.current_map_name else []
        return list(vm._get_active_spectra() if apply_all else vm._get_selected_spectra())

    def crop_spectrum(
        self, workspace: str, xmin: float, xmax: float, apply_all: bool = False
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace = self._require_workspace(workspace)
            if target_workspace == "graphs":
                raise ApplicationAPIError(
                    "UNSUPPORTED_WORKSPACE", "Cropping applies only to spectra or maps."
                )
            if not math.isfinite(xmin) or not math.isfinite(xmax) or xmin == xmax:
                raise ApplicationAPIError(
                    "INVALID_RANGE", "xmin and xmax must be finite, different numbers."
                )
            targets = self._processing_targets(target_workspace, apply_all)
            if not targets:
                raise ApplicationAPIError(
                    "NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}."
                )
            vm = self._workspace_vm(target_workspace)
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "Spectral data cannot be cropped while fitting is active."
                )
            vm.apply_spectral_range(float(xmin), float(xmax), bool(apply_all))
            return {
                "workspace": target_workspace,
                "targets": targets,
                "range": [min(xmin, xmax), max(xmin, xmax)],
            }

        return self._call(mutate)

    def subtract_baseline(
        self, workspace: str, apply_all: bool = False
    ) -> Dict[str, Any]:
        def mutate():
            target_workspace = self._require_workspace(workspace)
            if target_workspace == "graphs":
                raise ApplicationAPIError(
                    "UNSUPPORTED_WORKSPACE", "Baseline correction applies only to spectra or maps."
                )
            targets = self._processing_targets(target_workspace, apply_all)
            if not targets:
                raise ApplicationAPIError(
                    "NO_ACTIVE_DATASET", f"No target is selected in {target_workspace}."
                )
            vm = self._workspace_vm(target_workspace)
            if vm._is_fitting:
                raise ApplicationAPIError(
                    "FIT_IN_PROGRESS", "A baseline cannot be subtracted while fitting is active."
                )
            missing = [
                name for name in targets
                if (vm.store.get_map_data(name) is None
                    or vm.store.get_map_data(name).baseline_config is None)
            ]
            if missing:
                raise ApplicationAPIError(
                    "BASELINE_NOT_CONFIGURED",
                    "A baseline must be configured before it can be subtracted.",
                    {"datasets": missing},
                )
            vm.subtract_baseline(bool(apply_all))
            return {"workspace": target_workspace, "targets": targets}

        return self._call(mutate)

    def get_fit_configuration(self, dataset_id: str = "") -> Dict[str, Any]:
        def read():
            resolved = dataset_id or self._current_fit_dataset_id()
            kind, name = self._split_dataset_id(resolved)
            if kind not in ("spectra", "map"):
                raise ApplicationAPIError(
                    "INVALID_DATASET_KIND", "Fit configuration requires spectra or map data."
                )
            vm = self._spectra_vm if kind == "spectra" else self._maps_vm
            md = vm.store.get_map_data(name)
            if md is None:
                self._dataset_not_found(resolved)
            if not md.fit_model:
                raise ApplicationAPIError(
                    "FIT_NOT_CONFIGURED", f"No fit model is configured for {resolved!r}."
                )
            return _json_value({
                "dataset_id": resolved,
                "fitting": bool(vm._is_fitting),
                "configuration": copy.deepcopy(md.fit_model),
            })

        return self._call(read)

    def _current_fit_dataset_id(self) -> str:
        workspace = self.get_active_workspace()["name"]
        if workspace == "spectra" and self._spectra_vm.selected_fnames:
            return self._dataset_id("spectra", self._spectra_vm.selected_fnames[0])
        if workspace == "maps" and self._maps_vm.current_map_name:
            return self._dataset_id("map", self._maps_vm.current_map_name)
        raise ApplicationAPIError(
            "NO_ACTIVE_DATASET", "No spectra or map dataset is active."
        )

    def get_active_map(self) -> Dict[str, Any]:
        def read():
            name = self._maps_vm.current_map_name
            if not name:
                raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")
            info = self.get_dataset_info(self._dataset_id("map", name))
            info["selected_spectra"] = list(self._maps_vm.selected_fnames)
            info["map_type"] = self._maps_vm.map_type
            return info

        return self._call(read)
