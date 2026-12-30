"""Dataset, workspace, selection, persistence, and conversion mixin for SpectroviewApplicationAPI."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional

import numpy as np

from spectroview.application.errors import ApplicationAPIError


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _region_mask(coords: np.ndarray, region: Optional[Dict[str, Any]]) -> np.ndarray:
    """Return boolean mask over rows of ``coords`` matching an optional spatial region filter."""
    n = len(coords)
    mask = np.ones(n, dtype=bool)
    if not region or n == 0:
        return mask
    xs = coords[:, 0].astype(float)
    ys = coords[:, 1].astype(float) if coords.shape[1] >= 2 else np.zeros(n, dtype=float)

    xmin = region.get("xmin")
    xmax = region.get("xmax")
    ymin = region.get("ymin")
    ymax = region.get("ymax")
    if xmin is not None:
        mask &= xs >= float(xmin)
    if xmax is not None:
        mask &= xs <= float(xmax)
    if ymin is not None:
        mask &= ys >= float(ymin)
    if ymax is not None:
        mask &= ys <= float(ymax)

    zone = region.get("zone")
    if zone is not None:
        z = str(zone).strip().lower()
        r = np.hypot(xs, ys)
        rmax = float(np.max(r)) if r.size else 0.0
        if rmax > 0:
            if z == "center":
                mask &= r <= rmax / 3.0
            elif z == "mid":
                mask &= (r > rmax / 3.0) & (r <= 2.0 * rmax / 3.0)
            elif z == "edge":
                mask &= r > 2.0 * rmax / 3.0
            else:
                raise ApplicationAPIError(
                    "INVALID_REGION",
                    f"Unknown zone {zone!r}. Valid values: center, mid, edge.",
                )

    quadrant = region.get("quadrant")
    if quadrant is not None:
        q = str(quadrant).strip().upper()
        if q == "Q1":
            mask &= (xs >= 0) & (ys >= 0)
        elif q == "Q2":
            mask &= (xs < 0) & (ys >= 0)
        elif q == "Q3":
            mask &= (xs < 0) & (ys < 0)
        elif q == "Q4":
            mask &= (xs >= 0) & (ys < 0)
        else:
            raise ApplicationAPIError(
                "INVALID_REGION",
                f"Unknown quadrant {quadrant!r}. Valid values: Q1, Q2, Q3, Q4.",
            )

    return mask


class ApplicationDatasetsMixin:
    """Workspace switching, loading, selection, ROI filtering, persistence, and export."""

    def set_active_workspace(self, workspace: str) -> Dict[str, Any]:
        def mutate():
            target = self._require_workspace(workspace)
            widget_attr = {
                "spectra": "v_spectra_workspace",
                "maps": "v_maps_workspace",
                "graphs": "v_graphs_workspace",
            }[target]
            widget = getattr(self._application, widget_attr, None)
            if widget is None:
                raise ApplicationAPIError(
                    "UNSUPPORTED_WORKSPACE", f"Workspace {target!r} is not available."
                )
            tabs = self._application.tabWidget
            tabs.setCurrentWidget(widget)
            return {"name": target, "index": tabs.currentIndex()}

        return self._call(mutate)

    def load_files(self, workspace: str, file_paths: List[str]) -> Dict[str, Any]:
        def mutate():
            from spectroview.ai_features.utils.security import (
                ALLOWED_LOAD_EXTENSIONS,
                validate_safe_file_path,
            )

            target = self._require_workspace(workspace)
            if not file_paths:
                raise ApplicationAPIError("INVALID_FILE_PATHS", "At least one file path is required.")
            resolved_paths: List[str] = []
            for raw in file_paths:
                try:
                    p = validate_safe_file_path(
                        str(raw),
                        purpose="read",
                        allowed_extensions=ALLOWED_LOAD_EXTENSIONS,
                    )
                except ValueError as exc:
                    raise ApplicationAPIError(
                        "INVALID_FILE_PATH", str(exc), {"path": str(raw)}
                    ) from exc
                if not p.is_file():
                    raise ApplicationAPIError(
                        "FILE_NOT_FOUND", f"File does not exist: {raw}", {"path": str(raw)}
                    )
                resolved_paths.append(str(p))

            if target == "spectra":
                before = set(self._spectra_vm.store.map_names)
                if len(resolved_paths) == 1 and resolved_paths[0].lower().endswith(".spectra"):
                    self._spectra_vm.load_work(resolved_paths[0])
                else:
                    self._spectra_vm.load_files(resolved_paths)
                after = list(self._spectra_vm.store.map_names)
                loaded = [n for n in after if n not in before]
                return {
                    "workspace": "spectra",
                    "loaded": loaded,
                    "dataset_ids": [self._dataset_id("spectra", n) for n in loaded],
                    "total_datasets": len(after),
                }

            if target == "maps":
                from spectroview.model.spectra.heatmap import classify_spatial_map

                before = set(self._maps_vm.store.map_names)
                is_saved_work = (
                    len(resolved_paths) == 1 and resolved_paths[0].lower().endswith(".maps")
                )
                if is_saved_work:
                    self._maps_vm.load_work(resolved_paths[0])
                else:
                    self._maps_vm.load_map_files(resolved_paths)
                after = list(self._maps_vm.store.map_names)
                loaded = [n for n in after if n not in before]
                detected_geometry = None
                cur_name = self._maps_vm.current_map_name or (loaded[0] if loaded else None)
                if cur_name:
                    md = self._maps_vm.store.get_map_data(cur_name)
                    coords = getattr(md, "coords", None) if md is not None else None
                    if coords is not None and len(coords) > 0:
                        c_arr = np.asarray(coords, dtype=float)
                        if c_arr.ndim == 2 and c_arr.shape[1] >= 2:
                            cls = classify_spatial_map(
                                c_arr[:, 0], c_arr[:, 1], getattr(md, "map_metadata", None)
                            )
                            detected_geometry = cls["geometry"]
                            if not is_saved_work:
                                if (
                                    cls["geometry"] == "wafer"
                                    and cls["confidence"] == "high"
                                    and cls["suggested_map_type"]
                                ):
                                    self._sync_maps_workspace_map_type(cls["suggested_map_type"])
                                elif cls["geometry"] == "line_scan":
                                    if getattr(self._maps_vm, "map_type", "2Dmap") != "Line Profile":
                                        self._sync_maps_workspace_map_type("Line Profile")
                                elif (
                                    cls["geometry"] in ("2d_grid", "ambiguous")
                                    and getattr(self._maps_vm, "map_type", "2Dmap") != "2Dmap"
                                ):
                                    self._sync_maps_workspace_map_type("2Dmap")
                return {
                    "workspace": "maps",
                    "loaded": loaded,
                    "dataset_ids": [self._dataset_id("map", n) for n in loaded],
                    "total_datasets": len(after),
                    "detected_geometry": detected_geometry,
                    "map_type": getattr(self._maps_vm, "map_type", None),
                }

            # Graphs workspace
            before = set(self._graphs_vm.dataframes)
            if len(resolved_paths) == 1 and resolved_paths[0].lower().endswith(".graphs"):
                self._graphs_vm.load_workspace(resolved_paths[0])
            else:
                self._graphs_vm.load_dataframes(resolved_paths)
            after = list(self._graphs_vm.dataframes)
            loaded = [n for n in after if n not in before]
            return {
                "workspace": "graphs",
                "loaded": loaded,
                "dataset_ids": [self._dataset_id("dataframe", n) for n in loaded],
                "total_datasets": len(after),
                "total_graphs": len(self._graphs_vm.graphs),
            }

        return self._call(mutate)

    def select_spectra(
        self,
        workspace: str,
        spectrum_names: Optional[List[str]] = None,
        indices: Optional[List[int]] = None,
        select_all: bool = False,
        region: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        def mutate():
            target = self._require_workspace(workspace)
            if target == "graphs":
                raise ApplicationAPIError(
                    "UNSUPPORTED_WORKSPACE", "select_spectra applies only to spectra or maps."
                )
            vm = self._workspace_vm(target)
            chosen: List[str] = []

            if target == "spectra":
                available = list(vm.store.map_names)
                if select_all:
                    chosen = available
                elif indices is not None:
                    for idx in indices:
                        if 0 <= int(idx) < len(available):
                            chosen.append(available[int(idx)])
                        else:
                            raise ApplicationAPIError(
                                "SPECTRUM_NOT_FOUND",
                                f"Spectrum index {idx} is out of range 0..{len(available) - 1}.",
                            )
                elif spectrum_names is not None:
                    missing = [n for n in spectrum_names if n not in available]
                    if missing:
                        raise ApplicationAPIError(
                            "SPECTRUM_NOT_FOUND",
                            f"Unknown spectrum name(s): {missing}",
                            {"missing": missing},
                        )
                    chosen = list(spectrum_names)
                vm.set_selected_fnames(chosen)
                return {"workspace": "spectra", "selected": list(vm.selected_fnames)}

            # Maps workspace: selection is within current_map_name
            map_name = vm.current_map_name
            if not map_name:
                raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")
            md = vm.store.get_map_data(map_name)
            if md is None:
                raise ApplicationAPIError("NO_ACTIVE_MAP", f"Map {map_name!r} is not loaded.")

            if region:
                coords = np.asarray(md.coords, dtype=float) if md.coords is not None else np.zeros((md.n_spectra, 2))
                mask = _region_mask(coords, region)
                chosen = [md.fnames[i] for i in np.where(mask)[0]]
            elif select_all:
                chosen = list(md.fnames)
            elif indices is not None:
                for idx in indices:
                    if 0 <= int(idx) < md.n_spectra:
                        chosen.append(md.fnames[int(idx)])
                    else:
                        raise ApplicationAPIError(
                            "SPECTRUM_NOT_FOUND",
                            f"Spectrum index {idx} is out of range 0..{md.n_spectra - 1}.",
                        )
            elif spectrum_names is not None:
                fname_set = set(md.fnames)
                missing = [n for n in spectrum_names if n not in fname_set]
                if missing:
                    raise ApplicationAPIError(
                        "SPECTRUM_NOT_FOUND",
                        f"Unknown spectrum name(s) in map {map_name!r}: {missing}",
                        {"missing": missing},
                    )
                chosen = list(spectrum_names)

            vm.set_selected_fnames(chosen)
            return {
                "workspace": "maps",
                "map_name": map_name,
                "selected_count": len(vm.selected_fnames),
                "selected_preview": list(vm.selected_fnames[:50]),
            }

        return self._call(mutate)

    def select_map(
        self,
        map_name: str,
        map_type: Optional[str] = None,
        comparison_maps: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        def mutate():
            if self._maps_vm.store.get_map_data(map_name) is None:
                self._dataset_not_found(self._dataset_id("map", map_name))
            if comparison_maps:
                missing = [m for m in comparison_maps if self._maps_vm.store.get_map_data(m) is None]
                if missing:
                    raise ApplicationAPIError(
                        "DATASET_NOT_FOUND", f"Comparison map(s) not loaded: {missing}"
                    )
                names = [map_name] + [m for m in comparison_maps if m != map_name]
                self._maps_vm.select_maps(names, primary_name=map_name)
            else:
                self._maps_vm.select_map(map_name)
            if map_type is not None:
                from spectroview.model.spectra.heatmap import resolve_wafer_map_type

                md = self._maps_vm.store.get_map_data(map_name)
                cx = cy = None
                coords = getattr(md, "coords", None) if md is not None else None
                if coords is not None and len(coords) > 0:
                    c_arr = np.asarray(coords, dtype=float)
                    if c_arr.ndim == 2 and c_arr.shape[1] >= 2:
                        cx, cy = c_arr[:, 0], c_arr[:, 1]
                resolved = resolve_wafer_map_type(
                    map_type, cx, cy, metadata=getattr(md, "map_metadata", None)
                )
                if resolved is not None:
                    self._sync_maps_workspace_map_type(resolved)
            return {
                "map_name": self._maps_vm.current_map_name,
                "map_type": self._maps_vm.map_type,
                "selected_maps": list(self._maps_vm.get_selected_map_names()),
            }

        return self._call(mutate)

    def select_dataframe(self, df_name: str) -> Dict[str, Any]:
        def mutate():
            df = self._graphs_vm.get_dataframe(df_name)
            if df is None:
                self._dataset_not_found(self._dataset_id("dataframe", df_name))
            self._graphs_vm.select_dataframe(df_name)
            return {
                "df_name": df_name,
                "row_count": len(df),
                "columns": [str(c) for c in df.columns],
            }

        return self._call(mutate)

    def list_spectra(
        self,
        dataset_id: str,
        offset: int = 0,
        limit: int = 100,
        active_only: bool = False,
        region: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        def read():
            kind, name = self._split_dataset_id(dataset_id)
            if kind not in ("spectra", "map"):
                raise ApplicationAPIError(
                    "INVALID_DATASET_KIND", "list_spectra requires a spectra or map dataset."
                )
            if offset < 0:
                raise ApplicationAPIError("INVALID_OFFSET", "offset must be >= 0.")
            if not 1 <= int(limit) <= 2000:
                raise ApplicationAPIError("INVALID_LIMIT", "limit must be between 1 and 2000.")
            vm = self._spectra_vm if kind == "spectra" else self._maps_vm
            md = vm.store.get_map_data(name)
            if md is None:
                self._dataset_not_found(dataset_id)

            n = md.n_spectra
            mask = np.ones(n, dtype=bool)
            if active_only and md.is_active is not None:
                mask &= np.asarray(md.is_active, dtype=bool)
            if region:
                coords = np.asarray(md.coords, dtype=float) if md.coords is not None else np.zeros((n, 2))
                mask &= _region_mask(coords, region)

            matching_idx = np.where(mask)[0]
            page_idx = matching_idx[int(offset) : int(offset) + int(limit)]

            items = []
            for i in page_idx:
                idx = int(i)
                row_info: Dict[str, Any] = {
                    "index": idx,
                    "name": md.fnames[idx],
                    "is_active": bool(md.is_active[idx]) if md.is_active is not None and len(md.is_active) > idx else True,
                    "coordinates": _sanitize_for_json(md.coords[idx]) if md.coords is not None and len(md.coords) > idx else None,
                    "fit_converged": bool(md.fit_success[idx]) if md.fit_success is not None and len(md.fit_success) > idx else None,
                }
                if md.fit_r2 is not None and len(md.fit_r2) > idx:
                    r2_val = float(md.fit_r2[idx])
                    row_info["fit_r2"] = r2_val if math.isfinite(r2_val) else None
                items.append(row_info)

            return {
                "dataset_id": dataset_id,
                "total_spectra": n,
                "matched_spectra": len(matching_idx),
                "offset": int(offset),
                "returned": len(items),
                "spectra": items,
            }

        return self._call(read)

    def set_spectra_active(
        self,
        workspace: str,
        active: bool,
        spectrum_names: Optional[List[str]] = None,
        all_spectra: bool = False,
        region: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        def mutate():
            target = self._require_workspace(workspace)
            if target == "graphs":
                raise ApplicationAPIError(
                    "UNSUPPORTED_WORKSPACE", "set_spectra_active applies only to spectra or maps."
                )
            vm = self._workspace_vm(target)
            if target == "spectra":
                if all_spectra:
                    vm.set_all_spectra_active(bool(active))
                    return {"workspace": "spectra", "active": bool(active), "count": len(vm.store.map_names)}
                names = list(spectrum_names or vm.selected_fnames)
                if not names:
                    raise ApplicationAPIError("NO_ACTIVE_SPECTRUM", "No spectra specified or selected.")
                for name in names:
                    if vm.store.get_map_data(name) is None:
                        raise ApplicationAPIError("SPECTRUM_NOT_FOUND", f"Spectrum {name!r} is not loaded.")
                    vm.set_spectrum_active(name, bool(active))
                return {"workspace": "spectra", "active": bool(active), "count": len(names)}

            map_name = vm.current_map_name
            if not map_name:
                raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")
            md = vm.store.get_map_data(map_name)
            if md is None:
                raise ApplicationAPIError("NO_ACTIVE_MAP", f"Map {map_name!r} is not loaded.")
            if all_spectra:
                vm.set_all_current_map_spectra_active(bool(active))
                return {"workspace": "maps", "map_name": map_name, "active": bool(active), "count": md.n_spectra}
            if region:
                coords = np.asarray(md.coords, dtype=float) if md.coords is not None else np.zeros((md.n_spectra, 2))
                mask = _region_mask(coords, region)
                names = [md.fnames[i] for i in np.where(mask)[0]]
            else:
                names = list(spectrum_names or vm.selected_fnames)
            if not names:
                raise ApplicationAPIError("NO_ACTIVE_SPECTRUM", "No map spectra specified or selected.")
            for name in names:
                vm.set_spectrum_active(name, bool(active))
            return {"workspace": "maps", "map_name": map_name, "active": bool(active), "count": len(names)}

        return self._call(mutate)

    def extract_map_spectra(
        self,
        spectrum_names: Optional[List[str]] = None,
        region: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        def mutate():
            map_name = self._maps_vm.current_map_name
            if not map_name:
                raise ApplicationAPIError("NO_ACTIVE_MAP", "No map is active.")
            md = self._maps_vm.store.get_map_data(map_name)
            if md is None:
                raise ApplicationAPIError("NO_ACTIVE_MAP", f"Map {map_name!r} is not loaded.")
            if region:
                coords = np.asarray(md.coords, dtype=float) if md.coords is not None else np.zeros((md.n_spectra, 2))
                mask = _region_mask(coords, region)
                chosen = [md.fnames[i] for i in np.where(mask)[0]]
                if not chosen:
                    raise ApplicationAPIError("NO_ACTIVE_SPECTRUM", "Region matched 0 spectra.")
                self._maps_vm.set_selected_fnames(chosen)
            elif spectrum_names:
                self._maps_vm.set_selected_fnames(list(spectrum_names))
            elif not self._maps_vm.selected_fnames:
                raise ApplicationAPIError("NO_ACTIVE_SPECTRUM", "No map spectra selected.")

            before = set(self._spectra_vm.store.map_names)
            self._maps_vm.send_selected_spectra_to_spectra_workspace()
            after = list(self._spectra_vm.store.map_names)
            added = [n for n in after if n not in before]
            return {
                "source_map": map_name,
                "sent_count": len(self._maps_vm.selected_fnames),
                "added_datasets": [self._dataset_id("spectra", n) for n in added],
            }

        return self._call(mutate)

    def remove_dataset(self, dataset_id: str) -> Dict[str, Any]:
        def mutate():
            kind, name = self._split_dataset_id(dataset_id)
            if kind == "spectra":
                if self._spectra_vm.store.get_map_data(name) is None:
                    self._dataset_not_found(dataset_id)
                self._spectra_vm.set_selected_fnames([name])
                self._spectra_vm.remove_selected_spectra()
                return {"removed": dataset_id}
            if kind == "map":
                if self._maps_vm.store.get_map_data(name) is None:
                    self._dataset_not_found(dataset_id)
                self._maps_vm.remove_map(name)
                return {"removed": dataset_id}
            if self._graphs_vm.get_dataframe(name) is None:
                self._dataset_not_found(dataset_id)
            self._graphs_vm.remove_dataframe(name)
            return {"removed": dataset_id}

        return self._call(mutate)

    def clear_workspace(self, workspace: str) -> Dict[str, Any]:
        def mutate():
            target = self._require_workspace(workspace)
            if target == "spectra":
                self._spectra_vm.clear_workspace()
            elif target == "maps":
                self._maps_vm.clear_workspace()
            else:
                # Close open MDI windows too if present
                for gid in list(getattr(self._graphs_workspace, "graph_widgets", {})):
                    try:
                        self._graphs_workspace.graph_widgets[gid][2].close()
                    except Exception:
                        pass
                self._graphs_vm.clear_workspace()
            return {"workspace": target, "cleared": True}

        return self._call(mutate)

    def save_workspace(
        self, workspace: str, output_path: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        def write():
            from spectroview.ai_features.utils.security import validate_safe_file_path
            from spectroview.model.io.workspace_io import WorkspaceIO

            target = self._require_workspace(workspace)
            expected_ext = {"spectra": ".spectra", "maps": ".maps", "graphs": ".graphs"}[target]
            try:
                path = validate_safe_file_path(
                    output_path,
                    purpose="write",
                    allowed_extensions=(expected_ext,),
                )
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_EXPORT_PATH", str(exc)) from exc
            if path.suffix.lower() != expected_ext:
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH",
                    f"Workspace {target!r} must be saved with extension {expected_ext!r}.",
                )
            if not path.parent.exists():
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", f"Parent folder does not exist: {path.parent}"
                )
            if path.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {path}. Set overwrite=true explicitly.",
                )

            try:
                if target in ("spectra", "maps"):
                    vm = self._workspace_vm(target)
                    arrays: Dict[str, Any] = {}
                    store_meta: Dict[str, Any] = {}
                    for map_name in vm.store.map_names:
                        arrays.update(vm.store.to_npz_dict(map_name))
                        store_meta[map_name] = vm.store.to_metadata_dict(map_name)
                    metadata: Dict[str, Any] = {
                        "format_version": 2,
                        "store_meta": _sanitize_for_json(store_meta),
                    }
                    if getattr(vm.store, "mva_cls_references", None):
                        refs_meta, refs_arrays = vm.store.mva_cls_refs_to_npz_and_meta()
                        if refs_meta:
                            arrays.update(refs_arrays)
                            metadata["mva_cls_references"] = _sanitize_for_json(refs_meta)
                    if target == "maps":
                        metadata["maps_metadata"] = _sanitize_for_json(
                            getattr(vm, "maps_metadata", {})
                        )
                        metadata["map_type"] = getattr(vm, "map_type", "2Dmap")
                    dataframes = {}
                    if vm.df_fit_results is not None and not vm.df_fit_results.empty:
                        dataframes["df_fit_results"] = vm.df_fit_results
                    WorkspaceIO.save_workspace(str(path), metadata, arrays, dataframes)
                else:
                    plots_data = {
                        gid: copy.deepcopy(graph.save())
                        for gid, graph in self._graphs_vm.graphs.items()
                    }
                    metadata = {
                        "format_version": 4,
                        "plots": plots_data,
                        "dataframe_sources": copy.deepcopy(self._graphs_vm.dataframe_sources),
                    }
                    WorkspaceIO.save_workspace(
                        str(path), metadata, dataframes=self._graphs_vm.dataframes
                    )
            except Exception as exc:
                raise ApplicationAPIError("EXPORT_FAILED", str(exc)) from exc

            return {
                "workspace": target,
                "path": str(path),
                "bytes": path.stat().st_size,
            }

        return self._call(write)

    def export_spectral_data(
        self,
        dataset_id: str,
        output_path: str,
        processed: bool = True,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        def write():
            import pandas as pd

            kind, name = self._split_dataset_id(dataset_id)
            if kind not in ("spectra", "map"):
                raise ApplicationAPIError(
                    "INVALID_DATASET_KIND", "export_spectral_data requires a spectra or map dataset."
                )
            vm = self._spectra_vm if kind == "spectra" else self._maps_vm
            md = vm.store.get_map_data(name)
            if md is None:
                self._dataset_not_found(dataset_id)

            from spectroview.ai_features.utils.security import validate_safe_file_path

            try:
                path = validate_safe_file_path(
                    output_path,
                    purpose="write",
                    allowed_extensions=(".csv", ".txt", ".tsv"),
                )
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_EXPORT_PATH", str(exc)) from exc
            if path.suffix.lower() not in (".csv", ".txt", ".tsv"):
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", "Export path must end in .csv, .txt, or .tsv."
                )
            if not path.parent.exists():
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", f"Parent folder does not exist: {path.parent}"
                )
            if path.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {path}. Set overwrite=true explicitly.",
                )

            x = md.x_axis if processed else md.x0
            y = md.y_matrix if processed else md.Y0
            data: Dict[str, Any] = {"x": np.asarray(x, dtype=float)}
            for i, fname in enumerate(md.fnames):
                col = fname if fname not in data else f"{fname}_{i}"
                data[col] = np.asarray(y[i], dtype=float)
            df = pd.DataFrame(data)
            sep = "\t" if path.suffix.lower() in (".txt", ".tsv") else ","
            try:
                df.to_csv(path, sep=sep, index=False)
            except Exception as exc:
                raise ApplicationAPIError("EXPORT_FAILED", str(exc)) from exc
            return {
                "dataset_id": dataset_id,
                "path": str(path),
                "rows": len(df),
                "spectra": len(md.fnames),
                "bytes": path.stat().st_size,
            }

        return self._call(write)

    def convert_renishaw_map(
        self, input_path: str, output_path: str, overwrite: bool = False
    ) -> Dict[str, Any]:
        def write():
            from spectroview.ai_features.utils.security import (
                ALLOWED_LOAD_EXTENSIONS,
                validate_safe_file_path,
            )
            from spectroview.model.io.m_io import convert_action

            try:
                in_p = validate_safe_file_path(
                    input_path,
                    purpose="read",
                    allowed_extensions=ALLOWED_LOAD_EXTENSIONS,
                )
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_FILE_PATH", str(exc)) from exc
            if not in_p.is_file():
                raise ApplicationAPIError("FILE_NOT_FOUND", f"Input file does not exist: {input_path}")
            try:
                out_p = validate_safe_file_path(
                    output_path,
                    purpose="write",
                    allowed_extensions=(".txt", ".csv", ".tsv", ".dat"),
                )
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_EXPORT_PATH", str(exc)) from exc
            if not out_p.parent.exists():
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", f"Parent folder does not exist: {out_p.parent}"
                )
            if out_p.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {out_p}. Set overwrite=true explicitly.",
                )
            try:
                convert_action(in_p, out_p)
            except Exception as exc:
                raise ApplicationAPIError("CONVERT_FAILED", str(exc)) from exc
            return {
                "input_path": str(in_p),
                "output_path": str(out_p),
                "bytes": out_p.stat().st_size,
            }

        return self._call(write)
