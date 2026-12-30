"""ViewModel for Multivariate Analysis (MVA) — bridges UI signals to model computations.

Updated for the SpectraStore tensor-centric architecture and supports:
  • PCA (unsupervised, >= 2 active spectra)
  • NMF (unsupervised, >= 2 active spectra)
  • CLS / E-CLS (supervised, >= 1 active spectrum, selected/averaged viewer
    references + external files via m_io, live collinearity diagnostics,
    Map Viewer push, and non-destructive Sum / Subtract dataset synthesis)

Supports two workspace modes:
  • Spectra workspace  – each MapData holds 1 spectrum → MVA across active spectra.
  • Maps workspace     – a single MapData holds N spectra → MVA within the
                         currently selected map (set via set_current_map_name).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, Signal

from spectroview import DEFAULT_COLORS
from spectroview.i18n import tr, tr_plural
from spectroview.model.analysis.m_cls import (
    CLSConfig,
    CLSReference,
    CLSResult,
    MCLS,
)
from spectroview.model.analysis.m_mva import (
    MMVA,
    MVAResultEntry,
    MapMVAState,
    NMFResult,
    PCAResult,
    VALID_MVA_METHODS,
)
from spectroview.model.spectra.spectra_store import SpectraStore
from spectroview.viewmodel.analysis.vm_mva_thread import MVAThread
from spectroview.viewmodel.common.spectral_utils import (
    compute_average_spectrum,
    parse_coords_from_fname,
)


def _coords_from_fnames(fnames: list[str]) -> np.ndarray | None:
    """Parse ``(N, 2)`` coordinates from spectrum fnames if every entry encodes ``(x, y)``."""
    pts: list[tuple[float, float]] = []
    for fn in fnames:
        xy = parse_coords_from_fname(fn)
        if xy is None:
            return None
        pts.append(xy)
    return np.asarray(pts, dtype=np.float64) if pts else None


def _is_map_baseline_subtracted(md) -> bool:
    """Return True when all spectra in *md* are marked baseline-subtracted."""
    flag = getattr(md, "is_baseline_subtracted", False)
    if isinstance(flag, np.ndarray):
        return bool(np.any(flag))
    return bool(flag)


class VMMVA(QObject):
    """ViewModel for Multivariate Analysis (MVA) feature (PCA, NMF, CLS)."""

    ASYNC_ELEMENTS_THRESHOLD: int = 250_000

    # ───── ViewModel → View signals ─────
    pca_results_ready = Signal(object)         # payload dict
    nmf_results_ready = Signal(object)         # payload dict
    cls_results_ready = Signal(object)         # payload dict
    cls_references_changed = Signal(object)    # summary dict (refs, diagnostics, warnings)
    cls_fit_columns_ready = Signal(str, object)  # (map_name, pd.DataFrame)
    cls_derived_dataset_ready = Signal(object) # payload dict (name, x, Y, mode, source_map_name)
    results_cleared = Signal()                 # emitted when active display should reset (without deleting other maps)
    analysis_in_progress = Signal(bool)        # True while background MVAThread runs
    status_updated = Signal(str)               # silent status label update (no toast)
    notify = Signal(str)                       # floating notifications
    send_df_to_graphs = Signal(str, object)    # (df_name, pd.DataFrame)

    def __init__(self, m_settings=None):
        super().__init__()
        self.m_settings = m_settings
        self.model = MMVA()

        # Injected dependencies
        self._store: SpectraStore | None = None
        self._selected_fnames_provider: Callable[[], list[str]] | None = None
        self._plotted_spectra_provider: Callable[[], dict | None] | None = None

        # Workspace mode
        self._maps_mode: bool = False
        self._current_map_name: str | None = None

        # CLS reference library (snapshotted NumPy arrays — independent of store lifetime)
        self._cls_references: list[CLSReference] = []
        self._last_cls_config: CLSConfig = CLSConfig()

        # Background worker
        self._worker: MVAThread | None = None
        self._pending_worker_meta: dict | None = None

        # Cache last results for export / reconstruction / synthesis
        self._last_pca_result: PCAResult | None = None
        self._last_nmf_result: NMFResult | None = None
        self._last_cls_result: CLSResult | None = None
        self._last_x_axis: np.ndarray | None = None
        self._last_x_target_full: np.ndarray | None = None
        self._last_fnames: list[str] | None = None
        self._last_fname_to_idx: dict[str, int] = {}
        self._last_coords: np.ndarray | None = None
        self._last_data_matrix: np.ndarray | None = None
        self._last_source_map_name: str | None = None

        # Persistent per-method state for Spectra workspace + identity guard
        self._spectra_mva_state: MapMVAState = MapMVAState()
        self._spectra_data_matrices: dict[str, np.ndarray] = {}
        self._active_entry_ref: MVAResultEntry | None = None

    # ── Dependency injection ──────────────────────────────────────────

    def _sync_cls_refs_to_store(self) -> None:
        """Mirror workspace CLS references onto SpectraStore for .maps serialization."""
        if self._store is not None:
            self._store.mva_cls_references = list(self._cls_references)

    def _get_mva_state(
        self, map_name: str | None = None, *, create: bool = False
    ) -> MapMVAState | None:
        """Return the persistent :class:`MapMVAState` for the target map or Spectra workspace."""
        if not self._maps_mode:
            return self._spectra_mva_state
        target = map_name if map_name is not None else self._current_map_name
        if not target or self._store is None:
            return None
        md = self._store.get_map_data(target)
        if md is None:
            return None
        state = getattr(md, "mva_state", None)
        if state is None and create:
            state = MapMVAState()
            md.mva_state = state
        return state

    def _resolve_data_matrix(
        self, entry: MVAResultEntry, map_name: str | None
    ) -> np.ndarray | None:
        """Reconstruct ``(N, M)`` data matrix on the fly without duplicating it on disk."""
        if not self._maps_mode:
            return self._spectra_data_matrices.get(entry.method)
        if not map_name or self._store is None:
            return None
        md = self._store.get_map_data(map_name)
        if md is None or not entry.fnames:
            return None
        idx_map = md.fname_to_index_map()
        indices: list[int] = []
        for fn in entry.fnames:
            idx = idx_map.get(fn)
            if idx is None:
                return None
            indices.append(idx)
        expected_m = (
            int(entry.x_target_full.size)
            if entry.x_target_full is not None
            else int(entry.x_axis.size)
        )
        y_proc = md.y_matrix
        if y_proc is not None and y_proc.ndim == 2 and y_proc.shape[1] == expected_m:
            return y_proc[indices].astype(np.float64)
        y_raw = md.Y0
        if y_raw is not None and y_raw.ndim == 2 and y_raw.shape[1] == expected_m:
            return y_raw[indices].astype(np.float64)
        return None

    def _clear_active_cache(self, *, emit_signal: bool = True) -> None:
        """Clear active display cache without deleting persisted per-map results."""
        self._last_pca_result = None
        self._last_nmf_result = None
        self._last_cls_result = None
        self._last_x_axis = None
        self._last_x_target_full = None
        self._last_fnames = None
        self._last_fname_to_idx = {}
        self._last_coords = None
        self._last_data_matrix = None
        self._last_source_map_name = None
        self._active_entry_ref = None
        if emit_signal:
            self.results_cleared.emit()

    def _activate_entry(
        self,
        entry: MVAResultEntry,
        map_name: str | None,
        *,
        data_matrix: np.ndarray | None = None,
        emit_notify: bool = False,
    ) -> None:
        """Populate active cache from *entry* and emit the corresponding results signal."""
        resolved_mat = (
            data_matrix
            if data_matrix is not None
            else self._resolve_data_matrix(entry, map_name)
        )
        self._last_pca_result = entry.result if entry.method == "pca" else None
        self._last_nmf_result = entry.result if entry.method == "nmf" else None
        self._last_cls_result = entry.result if entry.method == "cls" else None
        self._last_x_axis = entry.x_axis
        self._last_x_target_full = (
            entry.x_target_full if entry.x_target_full is not None else entry.x_axis
        )
        self._last_fnames = list(entry.fnames)
        self._last_fname_to_idx = {fn: i for i, fn in enumerate(entry.fnames)}
        self._last_coords = entry.coords
        self._last_data_matrix = resolved_mat
        self._last_source_map_name = map_name
        self._active_entry_ref = entry

        if entry.method == "pca":
            payload = {
                "result": entry.result,
                "x_axis": entry.x_axis,
                "fnames": list(entry.fnames),
                "coords": entry.coords,
                "reconstruction_errors": entry.reconstruction_errors,
                "data_matrix": resolved_mat,
                "params": dict(entry.params),
                "restored": not emit_notify,
            }
            self.pca_results_ready.emit(payload)
        elif entry.method == "nmf":
            payload = {
                "result": entry.result,
                "x_axis": entry.x_axis,
                "fnames": list(entry.fnames),
                "coords": entry.coords,
                "reconstruction_errors": entry.reconstruction_errors,
                "data_matrix": resolved_mat,
                "params": dict(entry.params),
                "restored": not emit_notify,
            }
            self.nmf_results_ready.emit(payload)
        else:
            payload = {
                "result": entry.result,
                "x_axis": entry.result.x_axis,
                "x_target_full": self._last_x_target_full,
                "fnames": list(entry.fnames),
                "coords": entry.coords,
                "reconstruction_errors": (
                    entry.reconstruction_errors
                    if entry.reconstruction_errors is not None
                    else entry.result.residual_l2
                ),
                "data_matrix": resolved_mat,
                "source_map_name": map_name,
                "params": dict(entry.params),
                "restored": not emit_notify,
            }
            self.cls_results_ready.emit(payload)

        if entry.status_message:
            if emit_notify:
                self.notify.emit(entry.status_message)
            else:
                self.status_updated.emit(entry.status_message)

    def set_store(self, store: SpectraStore):
        """Inject the SpectraStore reference from VMWorkspaceSpectra."""
        is_same_store = store is self._store
        self._store = store
        if is_same_store:
            self._sync_cls_refs_to_store()

    def set_maps_mode(self, enabled: bool):
        """Enable Maps-workspace mode so MVA never falls back to all-maps mode."""
        self._maps_mode = bool(enabled)

    def set_current_map_name(self, name: str | None):
        """Set the active map for Maps-workspace MVA and restore its persisted results."""
        if not self._maps_mode:
            self._current_map_name = name
            return

        state = self._get_mva_state(name, create=False)
        desired = state.get_entry() if state is not None else None
        if name == self._current_map_name and desired is self._active_entry_ref:
            return

        map_changed = name != self._current_map_name
        self._current_map_name = name
        if desired is not None:
            self._activate_entry(desired, name, emit_notify=False)
        else:
            self._clear_active_cache(emit_signal=True)

        if map_changed and self._cls_references:
            self._emit_cls_references_changed()

    def set_active_method(self, method: str) -> None:
        """Switch displayed MVA method to *method*, restoring saved results if available.

        Never deletes or overwrites saved results for other methods.
        """
        if method not in VALID_MVA_METHODS:
            return
        state = self._get_mva_state(create=False)
        if state is not None and method in state.results:
            entry = state.results[method]
            state.active_method = method
            if entry is not self._active_entry_ref:
                src_map = self._current_map_name if self._maps_mode else None
                self._activate_entry(entry, src_map, emit_notify=False)
        else:
            self._clear_active_cache(emit_signal=True)

    def sync_from_store(
        self,
        store: SpectraStore,
        current_map_name: str | None = None,
        *,
        load_cls_refs: bool = False,
    ) -> None:
        """Rebind to *store* (e.g. after loading a workspace) and restore persisted MVA state."""
        store_changed = store is not self._store
        self._store = store

        if load_cls_refs:
            loaded_refs = list(getattr(store, "mva_cls_references", None) or [])
            self._cls_references = loaded_refs
            self._emit_cls_references_changed()
        else:
            self._sync_cls_refs_to_store()

        if self._maps_mode:
            if store_changed:
                self._active_entry_ref = None
                self._current_map_name = None
            self.set_current_map_name(current_map_name)
        else:
            self._spectra_mva_state.clear()
            self._spectra_data_matrices.clear()
            self._clear_active_cache(emit_signal=True)

    def set_selected_fnames_provider(self, provider: Callable[[], list[str]] | None):
        """Register callable returning currently highlighted spectrum fnames in the workspace."""
        self._selected_fnames_provider = provider

    def set_plotted_spectra_provider(
        self, provider: Callable[[], dict | None] | None
    ):
        """Register read-only provider returning the spectra currently plotted in VSpectraViewer."""
        self._plotted_spectra_provider = provider

    def shutdown(self) -> None:
        """Cancel and release any running background MVAThread."""
        worker = self._worker
        if worker is not None:
            worker.cancel()
            if worker.isRunning():
                worker.wait(2000)
            self._worker = None
            self._pending_worker_meta = None
            self.analysis_in_progress.emit(False)

    def clear_results(self, *, clear_persisted: bool = True) -> None:
        """Clear active MVA results (and persisted results for the current map only)."""
        self.shutdown()
        if clear_persisted:
            if self._maps_mode:
                if self._store is not None and self._current_map_name:
                    md = self._store.get_map_data(self._current_map_name)
                    if md is not None:
                        md.mva_state = None
            else:
                self._spectra_mva_state.clear()
                self._spectra_data_matrices.clear()
        self._clear_active_cache(emit_signal=True)

    def clear(self):
        """Clear cached results and active map reference (preserves user CLS references)."""
        self.shutdown()
        self._spectra_mva_state.clear()
        self._spectra_data_matrices.clear()
        self._clear_active_cache(emit_signal=False)
        self._current_map_name = None

    def has_results_for_current_context(self) -> bool:
        """Return True when cached MVA results match the active workspace/map context."""
        has_any = (
            self._last_cls_result is not None
            or self._last_pca_result is not None
            or self._last_nmf_result is not None
        )
        if not has_any:
            return False
        if self._maps_mode:
            return self._last_source_map_name == self._current_map_name
        return True

    def build_spectrum_overlay(
        self,
        fname: str,
        *,
        colors: list[str] | None = None,
        fill_area: bool = True,
        max_components: int = 6,
        decimals: int = 2,
    ) -> dict | None:
        """Build a per-spectrum MVA loading-contribution overlay payload for VSpectraViewer."""
        if not fname or not self.has_results_for_current_context():
            return None
        if self._last_data_matrix is None:
            return None
        idx = self._last_fname_to_idx.get(fname)
        if idx is None or not (0 <= idx < self._last_data_matrix.shape[0]):
            return None

        y_row = self._last_data_matrix[idx]
        palette = list(colors) if colors else list(DEFAULT_COLORS)
        components_out: list[dict] = []
        hidden_count = 0

        if self._last_cls_result is not None:
            res = self._last_cls_result
            method = "cls"
            rec = MCLS.reconstruct_spectrum(res, y_row, idx)
            suffix = "%" if res.config.normalize_scores else ""
            for k, ref_name in enumerate(res.ref_names):
                ref_c = res.ref_colors[k] if k < len(res.ref_colors) else None
                color = ref_c or palette[k % len(palette)]
                score_val = float(res.scores[idx, k])
                components_out.append({
                    "name": ref_name,
                    "color": color,
                    "y": rec["components"][k],
                    "score": score_val,
                    "score_text": f"{score_val:.{decimals}f}{suffix}",
                })
            r2 = float(res.r2[idx])
            error_pct = float(res.error_pct[idx])
            rmse = float(res.rmse[idx])
            baseline_offset_components = True
        elif self._last_nmf_result is not None:
            res = self._last_nmf_result
            method = "nmf"
            if self._last_x_axis is None:
                return None
            rec = self.model.reconstruct_nmf_spectrum(res, self._last_x_axis, y_row, idx)
            n_comp = int(res.W.shape[1])
            if max_components > 0 and n_comp > max_components:
                keep_n = max(1, max_components - 1)
                top_idx = sorted(
                    np.argsort(np.abs(res.W[idx]))[::-1][:keep_n].tolist()
                )
                hidden_count = n_comp - len(top_idx)
            else:
                top_idx = list(range(n_comp))
            for k in top_idx:
                score_val = float(res.W[idx, k])
                components_out.append({
                    "name": f"NMF{k + 1}",
                    "color": palette[k % len(palette)],
                    "y": rec["components"][k],
                    "score": score_val,
                    "score_text": f"{score_val:.{decimals}f}",
                })
            r2 = float(rec["r2"])
            error_pct = float(rec["error_pct"])
            rmse = float(rec["rmse"])
            baseline_offset_components = False
        elif self._last_pca_result is not None:
            res = self._last_pca_result
            method = "pca"
            if self._last_x_axis is None:
                return None
            rec = self.model.reconstruct_pca_spectrum(res, self._last_x_axis, y_row, idx)
            n_comp = int(res.scores.shape[1])
            if max_components > 0 and n_comp > max_components:
                keep_n = max(1, max_components - 1)
                top_idx = sorted(
                    np.argsort(np.abs(res.scores[idx]))[::-1][:keep_n].tolist()
                )
                hidden_count = n_comp - len(top_idx)
            else:
                top_idx = list(range(n_comp))
            for k in top_idx:
                score_val = float(res.scores[idx, k])
                components_out.append({
                    "name": f"PC{k + 1}",
                    "color": palette[k % len(palette)],
                    "y": rec["components"][k],
                    "score": score_val,
                    "score_text": f"{score_val:+.{decimals}f}",
                })
            r2 = float(rec["r2"])
            error_pct = float(rec["error_pct"])
            rmse = float(rec["rmse"])
            baseline_offset_components = False
        else:
            return None

        return {
            "method": method,
            "fname": fname,
            "x_axis": rec["x_axis"],
            "y_fit": rec["y_fit"],
            "y_baseline": rec.get("y_baseline"),
            "y_mean": rec.get("y_mean"),
            "y_residual": rec.get("y_residual"),
            "baseline_offset_components": baseline_offset_components,
            "components": components_out,
            "hidden_count": hidden_count,
            "r2": r2,
            "error_pct": error_pct,
            "rmse": rmse,
            "fill_area": bool(fill_area),
        }

    # ── Data matrix construction from SpectraStore ────────────────────

    def _build_data_matrix_with_coords(
        self, min_spectra: int = 2
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None, str | None]:
        """Build ``(X, x_axis, fnames, coords, source_map_name)`` from the store."""
        if self._store is None:
            raise ValueError(tr("No store available."))

        if self._current_map_name is not None:
            return self._build_from_single_map(
                self._current_map_name, min_spectra=min_spectra
            )
        if self._maps_mode:
            raise ValueError(tr("No map selected."))
        return self._build_from_all_maps(min_spectra=min_spectra)

    # ── Private builders ──────────────────────────────────────────────

    def _build_from_all_maps(
        self, min_spectra: int = 2
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None, str | None]:
        """Spectra-workspace mode: 1 spectrum per map, varying x-axes."""
        from scipy.interpolate import interp1d  # deferred: ~0.6 s of import time

        rows: list[np.ndarray] = []
        fnames: list[str] = []
        x_ref: np.ndarray | None = None

        for name in self._store.map_names:
            md = self._store.get_map_data(name)
            if md is None or not md.is_active[0]:
                continue

            x = (md.x if md.x is not None else md.x0).astype(np.float64)
            y = (md.Y[0] if md.Y is not None else md.Y0[0]).astype(np.float64)

            if x_ref is None:
                x_ref = x.copy()
                rows.append(y.copy())
            elif x.shape == x_ref.shape and np.allclose(x, x_ref, atol=0.01):
                rows.append(y.copy())
            else:
                f = interp1d(x, y, kind="linear", fill_value="extrapolate")
                rows.append(f(x_ref))

            fnames.append(name)

        if len(rows) < min_spectra:
            if min_spectra == 1:
                raise ValueError(tr("At least 1 active spectrum is required for CLS."))
            raise ValueError(tr("At least 2 active spectra are required for MVA."))

        coords = _coords_from_fnames(fnames)
        return np.vstack(rows).astype(np.float64), x_ref, fnames, coords, None

    def _build_from_single_map(
        self, map_name: str, min_spectra: int = 2
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None, str | None]:
        """Maps-workspace mode: all active spectra from one MapData."""
        md = self._store.get_map_data(map_name)
        if md is None:
            raise ValueError(tr("Map '{name}' not found in store.", name=map_name))

        active = md.is_active
        active_indices = np.where(active)[0]

        if len(active_indices) < min_spectra:
            if min_spectra == 1:
                raise ValueError(
                    tr(
                        "At least 1 active spectrum is required for CLS "
                        "(map '{name}' has {count} active).",
                        name=map_name,
                        count=len(active_indices),
                    )
                )
            raise ValueError(
                tr(
                    "At least 2 active spectra are required for MVA "
                    "(map '{name}' has {count} active).",
                    name=map_name,
                    count=len(active_indices),
                )
            )

        x = (md.x if md.x is not None else md.x0).astype(np.float64)
        y_mat = (md.Y if md.Y is not None else md.Y0)[active_indices].astype(
            np.float64
        )
        fnames = [md.fnames[i] for i in active_indices]
        coords = (
            md.coords[active_indices].astype(np.float64, copy=True)
            if md.coords is not None and len(md.coords) == len(md.fnames)
            else _coords_from_fnames(fnames)
        )

        return y_mat, x, fnames, coords, map_name

    # ── Async execution helper ────────────────────────────────────────

    def _run_or_dispatch(
        self,
        method: str,
        x_mat: np.ndarray,
        task_fn: Callable[[], object],
        on_success: Callable[[object], None],
        error_template: str,
    ) -> None:
        """Run synchronously for small matrices or on MVAThread above threshold."""
        if x_mat.size < self.ASYNC_ELEMENTS_THRESHOLD:
            try:
                result = task_fn()
            except Exception as exc:
                self.notify.emit(tr(error_template, error=exc))
                return
            on_success(result)
            return

        self.shutdown()
        worker = MVAThread(method, task_fn, parent=self)
        self._worker = worker
        self._pending_worker_meta = {
            "on_success": on_success,
            "error_template": error_template,
        }
        worker.finished_ok.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        self.analysis_in_progress.emit(True)
        worker.start()

    def _on_worker_finished(self, _method: str, result: object) -> None:
        meta = self._pending_worker_meta
        self._pending_worker_meta = None
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self.analysis_in_progress.emit(False)
        if meta is not None:
            meta["on_success"](result)

    def _on_worker_failed(self, _method: str, error_msg: str) -> None:
        meta = self._pending_worker_meta
        self._pending_worker_meta = None
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self.analysis_in_progress.emit(False)
        if meta is not None:
            self.notify.emit(tr(meta["error_template"], error=error_msg))

    # ── CLS reference management ──────────────────────────────────────

    def _next_ref_color(self) -> str:
        return DEFAULT_COLORS[len(self._cls_references) % len(DEFAULT_COLORS)]

    def _unique_ref_name(self, base_name: str) -> str:
        existing = {r.name for r in self._cls_references}
        candidate = str(base_name).strip() or "Ref"
        if candidate not in existing:
            return candidate
        idx = 2
        while f"{candidate}_{idx}" in existing:
            idx += 1
        return f"{candidate}_{idx}"

    def _append_reference(self, ref: CLSReference) -> None:
        ref.name = self._unique_ref_name(ref.name)
        if not ref.color:
            ref.color = self._next_ref_color()
        ref.x = np.asarray(ref.x, dtype=np.float64).copy()
        ref.y = np.asarray(ref.y, dtype=np.float64).copy()
        self._cls_references.append(ref)
        self._sync_cls_refs_to_store()

    def get_cls_references(self) -> list[CLSReference]:
        """Return shallow copy of configured CLS references."""
        return list(self._cls_references)

    def _fallback_selection_snapshot(self) -> dict | None:
        """Build a selection snapshot from the store when no viewer snapshot is available."""
        if self._store is None or self._selected_fnames_provider is None:
            return None
        selected = self._selected_fnames_provider() or []
        if not selected:
            return None

        if self._maps_mode:
            if not self._current_map_name:
                return None
            md = self._store.get_map_data(self._current_map_name)
            if md is None:
                return None
            idx_map = md.fname_to_index_map()
            indices = [
                idx_map[fn]
                for fn in selected
                if fn in idx_map and md.is_active[idx_map[fn]]
            ]
            if not indices:
                return None
            x_arr = md.x_axis.astype(np.float64, copy=True)
            y_mat = md.y_matrix[indices].astype(np.float64, copy=True)
            fnames = [md.fnames[i] for i in indices]
            labels = [
                md.labels[i] if md.labels and md.labels[i] else md.fnames[i]
                for i in indices
            ]
            colors = [
                md.colors[i] if md.colors and md.colors[i] else None
                for i in indices
            ]
            return {
                "type": "tensor",
                "x": x_arr,
                "y": y_mat,
                "fnames": fnames,
                "labels": labels,
                "colors": colors,
                "average_mode": False,
                "is_baseline_subtracted": _is_map_baseline_subtracted(md),
            }

        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        fnames = []
        labels = []
        colors = []
        bl_flags = []
        for fn in selected:
            md = self._store.get_map_data(fn)
            if md is None or not md.is_active[0]:
                continue
            xs.append(md.x_axis.astype(np.float64, copy=True))
            ys.append(md.y_matrix[0].astype(np.float64, copy=True))
            fnames.append(fn)
            labels.append(md.labels[0] if md.labels and md.labels[0] else fn)
            colors.append(md.colors[0] if md.colors and md.colors[0] else None)
            bl_flags.append(_is_map_baseline_subtracted(md))
        if not ys:
            return None
        return {
            "type": "tensor_list",
            "x": xs,
            "y": ys,
            "fnames": fnames,
            "labels": labels,
            "colors": colors,
            "average_mode": False,
            "is_baseline_subtracted": all(bl_flags),
        }

    def add_cls_references_from_selection(
        self, *, average: bool | None = None, custom_name: str = ""
    ) -> int:
        """Add currently plotted/selected spectra (or their average) as CLS references."""
        if self._store is None and self._plotted_spectra_provider is None:
            self.notify.emit(tr("No store available."))
            return 0

        snapshot = (
            self._plotted_spectra_provider()
            if self._plotted_spectra_provider is not None
            else None
        )
        if snapshot is None:
            snapshot = self._fallback_selection_snapshot()

        if snapshot is None:
            if self._store is None:
                self.notify.emit(tr("No store available."))
            elif self._maps_mode and not self._current_map_name:
                self.notify.emit(tr("No map selected."))
            else:
                self.notify.emit(tr("No spectrum selected."))
            return 0

        x_val = snapshot.get("x")
        y_val = snapshot.get("y")
        if x_val is None or y_val is None or len(y_val) == 0:
            self.notify.emit(tr("No spectrum selected."))
            return 0

        fnames = list(snapshot.get("fnames") or [])
        labels = list(snapshot.get("labels") or [])
        colors = list(snapshot.get("colors") or [])
        is_bl_sub = bool(snapshot.get("is_baseline_subtracted", False))
        use_average = (
            bool(snapshot.get("average_mode", False))
            if average is None
            else bool(average)
        )

        if use_average:
            x_avg, y_avg, n_used, err = compute_average_spectrum(x_val, y_val)
            if err in ("incompatible_axes", "incompatible_dimensions") and isinstance(
                x_val, list
            ):
                xs = [np.asarray(xa, dtype=np.float64) for xa in x_val]
                ys = [np.asarray(ya, dtype=np.float64) for ya in y_val]
                lo = max(float(np.min(xa)) for xa in xs)
                hi = min(float(np.max(xa)) for xa in xs)
                if lo >= hi:
                    self.notify.emit(
                        tr("Selected spectra have no overlapping spectral range.")
                    )
                    return 0
                x_ref = np.sort(xs[0])
                x_avg = x_ref[(x_ref >= lo) & (x_ref <= hi)]
                if x_avg.size < 2:
                    self.notify.emit(
                        tr("Selected spectra have no overlapping spectral range.")
                    )
                    return 0
                aligned = []
                for xa, ya in zip(xs, ys):
                    ord_i = np.argsort(xa, kind="mergesort")
                    aligned.append(np.interp(x_avg, xa[ord_i], ya[ord_i]))
                y_avg = np.mean(np.vstack(aligned), axis=0)
                n_used = len(aligned)
            elif err is not None or x_avg is None or y_avg is None:
                self.notify.emit(tr("Failed to average selected spectra."))
                return 0

            if custom_name.strip():
                ref_name = custom_name.strip()
            elif n_used == 1 and (labels or fnames):
                ref_name = (
                    labels[0]
                    if labels and labels[0]
                    else fnames[0]
                )
            elif self._maps_mode and self._current_map_name:
                ref_name = f"{self._current_map_name}_Avg_{n_used}"
            else:
                ref_name = f"Avg_{n_used}"

            self._append_reference(
                CLSReference(
                    name=ref_name,
                    x=x_avg,
                    y=y_avg,
                    source_kind="selection_avg",
                    source_id=ref_name,
                    is_baseline_subtracted=is_bl_sub,
                )
            )
            self._emit_cls_references_changed()
            self.notify.emit(
                tr(
                    "Added averaged CLS reference '{name}' ({count} spectra).",
                    name=self._cls_references[-1].name,
                    count=n_used,
                )
            )
            return 1

        added = 0
        for i in range(len(y_val)):
            x_i = x_val[i] if isinstance(x_val, list) else x_val
            y_i = y_val[i]
            fname_i = fnames[i] if i < len(fnames) else f"Spectrum_{i + 1}"
            label_i = labels[i] if (i < len(labels) and labels[i]) else fname_i
            color_i = colors[i] if (i < len(colors) and colors[i]) else None
            self._append_reference(
                CLSReference(
                    name=label_i,
                    x=x_i,
                    y=y_i,
                    color=color_i,
                    source_kind="selection",
                    source_id=fname_i,
                    is_baseline_subtracted=is_bl_sub,
                )
            )
            added += 1

        if added:
            self._emit_cls_references_changed()
            self.notify.emit(
                tr_plural(
                    "Added {count} CLS reference spectrum.",
                    "Added {count} CLS reference spectra.",
                    added,
                )
            )
        return added

    def load_cls_reference_files(self, paths: list[str]) -> int:
        """Load external spectrum files as CLS references via ``m_io`` without altering the store."""
        from spectroview.model.io.m_io import (
            load_TRPL_data,
            load_l6s_spectrum,
            load_ngs_spectrum,
            load_spc_spectrum,
            load_spectrum_file,
            load_wdf_spectrum,
        )

        added = 0
        for p in paths:
            path = Path(p)
            suffix = path.suffix.lower()
            try:
                if suffix == ".dat":
                    data_dict = load_TRPL_data(path)
                elif suffix == ".wdf":
                    data_dict = load_wdf_spectrum(path)
                elif suffix == ".spc":
                    data_dict = load_spc_spectrum(path)
                elif suffix == ".l6s":
                    data_dict = load_l6s_spectrum(path)
                elif suffix in (".ngs", ".ngc"):
                    data_dict = load_ngs_spectrum(path)
                else:
                    data_dict = load_spectrum_file(path)

                items = data_dict.get("items", []) if isinstance(data_dict, dict) else []
                for item in items:
                    self._append_reference(
                        CLSReference(
                            name=str(item.get("name", path.stem)),
                            x=item["x0"],
                            y=item["y0"],
                            source_kind="file",
                            source_id=str(path),
                        )
                    )
                    added += 1
            except Exception as exc:
                self.notify.emit(
                    tr("Error loading {name}: {error}", name=path.name, error=exc)
                )

        if added:
            self._emit_cls_references_changed()
            self.notify.emit(
                tr_plural(
                    "Loaded {count} CLS reference file.",
                    "Loaded {count} CLS reference files.",
                    added,
                )
            )
        return added

    def set_cls_reference_enabled(self, idx: int, enabled: bool) -> None:
        if 0 <= idx < len(self._cls_references):
            self._cls_references[idx].enabled = bool(enabled)
            self._sync_cls_refs_to_store()
            self._emit_cls_references_changed()

    def rename_cls_reference(self, idx: int, name: str) -> None:
        if 0 <= idx < len(self._cls_references):
            cleaned = str(name).strip()
            if cleaned:
                self._cls_references[idx].name = cleaned
                self._sync_cls_refs_to_store()
                self._emit_cls_references_changed()

    def set_cls_reference_color(self, idx: int, color: str) -> None:
        if 0 <= idx < len(self._cls_references) and color:
            self._cls_references[idx].color = str(color)
            self._sync_cls_refs_to_store()
            self._emit_cls_references_changed()

    def remove_cls_reference(self, idx: int) -> None:
        if 0 <= idx < len(self._cls_references):
            self._cls_references.pop(idx)
            self._sync_cls_refs_to_store()
            self._emit_cls_references_changed()

    def clear_cls_references(self) -> None:
        if self._cls_references:
            self._cls_references.clear()
            self._sync_cls_refs_to_store()
            self._emit_cls_references_changed()

    def preview_cls_diagnostics(self, config: CLSConfig | None = None) -> dict:
        """Compute lightweight overlap range, condition number, and VIF badge info."""
        cfg = config if config is not None else self._last_cls_config
        summary: dict = {
            "references": list(self._cls_references),
            "n_enabled": sum(1 for r in self._cls_references if r.enabled),
            "overlap": None,
            "condition_number": None,
            "max_vif": None,
            "warnings": [],
        }
        if summary["n_enabled"] == 0:
            return summary

        try:
            x_mat, x_axis, _fnames, _coords, _src = self._build_data_matrix_with_coords(
                min_spectra=1
            )
            x_fit, L_raw, _active, _mask, _order = MCLS.align_and_intersect(
                x_axis,
                x_mat[:1],
                self._cls_references,
                x_min=cfg.x_min,
                x_max=cfg.x_max,
                min_points=4,
            )
            L = MCLS.normalize_loadings(L_raw, x_fit, mode=cfg.ref_norm)
            bl_order = int(cfg.baseline_order) if cfg.add_baseline else None
            if bl_order is not None and bl_order >= x_fit.size - 1:
                bl_order = max(0, x_fit.size - 2)
            _G, _Q, _LP, cond, vif, warns = MCLS.compute_collinearity_diagnostics(
                L, baseline_order=bl_order, x_fit=x_fit
            )
            summary["overlap"] = (float(x_fit[0]), float(x_fit[-1]), int(x_fit.size))
            summary["condition_number"] = float(cond)
            summary["max_vif"] = float(np.max(vif)) if vif.size else 1.0
            summary["warnings"] = warns
        except Exception as exc:
            summary["warnings"] = [str(exc)]
        return summary

    def _emit_cls_references_changed(self, config: CLSConfig | None = None) -> None:
        self.cls_references_changed.emit(self.preview_cls_diagnostics(config))

    def refresh_cls_diagnostics(self, config: CLSConfig | None = None) -> None:
        """Public slot to refresh the overlap/VIF badge when options or map change."""
        if config is not None:
            self._last_cls_config = config
        self._emit_cls_references_changed(self._last_cls_config)

    # ── PCA ───────────────────────────────────────────────────────────

    def run_pca(self, n_components: int, center: bool = True):
        """Slot: build data matrix from active spectra and run PCA."""
        try:
            x_mat, x_axis, fnames, coords, src_map = self._build_data_matrix_with_coords(
                min_spectra=2
            )
        except ValueError as e:
            self.notify.emit(str(e))
            return

        def _compute():
            res = self.model.run_pca(x_mat, n_components, center=center)
            recon = self.model.reconstruction_error_per_spectrum(
                x_mat,
                res.scores,
                res.loadings,
                mean_spectrum=res.mean_spectrum if center else None,
            )
            return res, recon

        def _done(pair):
            result, recon_errors = pair
            status_msg = tr(
                "PCA complete — {n_components} components, "
                "{variance}% variance explained.",
                n_components=result.n_components,
                variance=f"{result.cumulative_variance[-1] * 100:.1f}",
            )
            entry = MVAResultEntry(
                method="pca",
                result=result,
                x_axis=x_axis,
                fnames=list(fnames),
                coords=coords,
                reconstruction_errors=recon_errors,
                x_target_full=x_axis,
                params={"n_components": int(n_components), "center": bool(center)},
                status_message=status_msg,
            )
            state = self._get_mva_state(src_map, create=True)
            if state is not None:
                state.set_entry(entry)
            if not self._maps_mode:
                self._spectra_data_matrices["pca"] = x_mat

            if (not self._maps_mode) or (self._current_map_name == src_map):
                self._activate_entry(
                    entry, src_map, data_matrix=x_mat, emit_notify=True
                )
            else:
                self.notify.emit(status_msg)

        self._run_or_dispatch("pca", x_mat, _compute, _done, "PCA failed: {error}")

    # ── NMF ───────────────────────────────────────────────────────────

    def run_nmf(
        self, n_components: int, max_iter: int = 500, tol: float = 1e-4, seed: int = 42
    ):
        """Slot: build data matrix from active spectra and run NMF."""
        try:
            x_mat, x_axis, fnames, coords, src_map = self._build_data_matrix_with_coords(
                min_spectra=2
            )
        except ValueError as e:
            self.notify.emit(str(e))
            return

        def _compute():
            res = self.model.run_nmf(
                x_mat, n_components, max_iter=max_iter, tol=tol, seed=seed
            )
            recon = self.model.reconstruction_error_per_spectrum(
                x_mat,
                res.W,
                res.H,
                mean_spectrum=None,
            )
            return res, recon

        def _done(pair):
            result, recon_errors = pair
            status_msg = tr(
                "NMF complete — {n_components} components, "
                "{n_iterations} iterations, "
                "reconstruction error = {error}.",
                n_components=result.H.shape[0],
                n_iterations=result.n_iterations,
                error=f"{result.reconstruction_error:.2f}",
            )
            entry = MVAResultEntry(
                method="nmf",
                result=result,
                x_axis=x_axis,
                fnames=list(fnames),
                coords=coords,
                reconstruction_errors=recon_errors,
                x_target_full=x_axis,
                params={
                    "n_components": int(n_components),
                    "max_iter": int(max_iter),
                    "tol": float(tol),
                    "seed": int(seed),
                },
                status_message=status_msg,
            )
            state = self._get_mva_state(src_map, create=True)
            if state is not None:
                state.set_entry(entry)
            if not self._maps_mode:
                self._spectra_data_matrices["nmf"] = x_mat

            if (not self._maps_mode) or (self._current_map_name == src_map):
                self._activate_entry(
                    entry, src_map, data_matrix=x_mat, emit_notify=True
                )
            else:
                self.notify.emit(status_msg)

        self._run_or_dispatch("nmf", x_mat, _compute, _done, "NMF failed: {error}")

    # ── CLS ───────────────────────────────────────────────────────────

    def run_cls(self, config_input: CLSConfig | dict | None = None):
        """Slot: run Classical Least Squares (CLS / E-CLS) on >= 1 active spectra."""
        if isinstance(config_input, CLSConfig):
            cfg = config_input
        elif isinstance(config_input, dict):
            cfg = CLSConfig(
                x_min=config_input.get("x_min"),
                x_max=config_input.get("x_max"),
                ref_norm=str(config_input.get("ref_norm", "max")),
                normalize_scores=bool(config_input.get("normalize_scores", False)),
                non_negative=bool(config_input.get("non_negative", True)),
                single_loading=bool(config_input.get("single_loading", False)),
                add_baseline=bool(config_input.get("add_baseline", True)),
                baseline_order=int(config_input.get("baseline_order", 1)),
                ridge_alpha=float(config_input.get("ridge_alpha", 0.0)),
            )
        else:
            cfg = self._last_cls_config
        self._last_cls_config = cfg

        refs_snapshot = [
            CLSReference(
                name=r.name,
                x=r.x.copy(),
                y=r.y.copy(),
                color=r.color,
                enabled=r.enabled,
                source_kind=r.source_kind,
                source_id=r.source_id,
                is_baseline_subtracted=r.is_baseline_subtracted,
            )
            for r in self._cls_references
        ]

        if not any(r.enabled for r in refs_snapshot):
            self.notify.emit(tr("Add at least one enabled reference spectrum for CLS."))
            return

        try:
            x_mat, x_axis, fnames, coords, src_map = self._build_data_matrix_with_coords(
                min_spectra=1
            )
        except ValueError as e:
            self.notify.emit(str(e))
            return

        def _compute():
            return MCLS.run_cls(x_mat, x_axis, refs_snapshot, config=cfg)

        def _done(result: CLSResult):
            finite_err = result.error_pct[np.isfinite(result.error_pct)]
            mean_err = float(np.mean(finite_err)) if finite_err.size else 0.0
            status_msg = tr(
                "CLS complete — {n_components} components, {n_spectra} spectra, "
                "mean error = {error}%.",
                n_components=result.n_components,
                n_spectra=result.n_spectra,
                error=f"{mean_err:.2f}",
            )
            entry = MVAResultEntry(
                method="cls",
                result=result,
                x_axis=result.x_axis,
                fnames=list(fnames),
                coords=coords,
                reconstruction_errors=result.residual_l2,
                x_target_full=x_axis,
                params={},
                status_message=status_msg,
            )
            state = self._get_mva_state(src_map, create=True)
            if state is not None:
                state.set_entry(entry)
            if not self._maps_mode:
                self._spectra_data_matrices["cls"] = x_mat

            if (not self._maps_mode) or (self._current_map_name == src_map):
                self._activate_entry(
                    entry, src_map, data_matrix=x_mat, emit_notify=True
                )
            else:
                self.notify.emit(status_msg)

        self._run_or_dispatch("cls", x_mat, _compute, _done, "CLS failed: {error}")

    # ── Export to Graphs workspace ────────────────────────────────────

    def send_to_graphs(self, df_name: str):
        """Convert cached results to a DataFrame and emit to Graphs workspace."""
        if self._last_pca_result is not None:
            self._export_pca(df_name)
        elif self._last_nmf_result is not None:
            self._export_nmf(df_name)
        elif self._last_cls_result is not None:
            self._export_cls(df_name)
        else:
            self.notify.emit(tr("No MVA results to export. Run an analysis first."))

    def _attach_coords_to_df(self, df: pd.DataFrame) -> pd.DataFrame:
        coords = self._last_coords
        if coords is not None and len(coords) == len(df) and coords.shape[1] >= 2:
            df.insert(1, "Y", coords[:, 1])
            df.insert(1, "X", coords[:, 0])
        return df

    def _export_pca(self, df_name: str):
        """Export PCA scores as a DataFrame (with X/Y coordinates when available)."""
        result = self._last_pca_result
        fnames = self._last_fnames or []

        cols = [f"PC{i + 1}" for i in range(result.scores.shape[1])]
        df = pd.DataFrame(result.scores, columns=cols)
        df.insert(0, "Spectrum", fnames)
        df = self._attach_coords_to_df(df)

        self.send_df_to_graphs.emit(df_name, df)
        self.notify.emit(tr("PCA scores sent to Graphs as '{name}'.", name=df_name))

    def _export_nmf(self, df_name: str):
        """Export NMF scores (W matrix) as a DataFrame (with X/Y coordinates when available)."""
        result = self._last_nmf_result
        fnames = self._last_fnames or []

        cols = [f"NMF{i + 1}" for i in range(result.W.shape[1])]
        df = pd.DataFrame(result.W, columns=cols)
        df.insert(0, "Spectrum", fnames)
        df = self._attach_coords_to_df(df)

        self.send_df_to_graphs.emit(df_name, df)
        self.notify.emit(tr("NMF scores sent to Graphs as '{name}'.", name=df_name))

    def _export_cls(self, df_name: str):
        """Export CLS component scores and fit-quality metrics as a DataFrame."""
        result = self._last_cls_result
        fnames = self._last_fnames or []

        data: dict[str, object] = {"Spectrum": fnames}
        for i, name in enumerate(result.ref_names):
            data[name] = result.scores[:, i]
        data["CLS_RMSE"] = result.rmse
        data["CLS_Error_Pct"] = result.error_pct
        data["CLS_R2"] = result.r2
        data["CLS_Dominant"] = np.where(
            result.dominant_idx >= 0, result.dominant_idx + 1, np.nan
        )
        df = pd.DataFrame(data)
        df = self._attach_coords_to_df(df)

        self.send_df_to_graphs.emit(df_name, df)
        self.notify.emit(tr("CLS scores sent to Graphs as '{name}'.", name=df_name))

    # ── Phase 3: Push to Map Viewer & Non-Destructive Synthesis ───────

    def push_cls_to_map_viewer(self) -> bool:
        """Emit CLS score and error columns for injection into Maps Fit Results / Map Viewer."""
        if not self._maps_mode or self._last_cls_result is None:
            self.notify.emit(tr("Run CLS on a map first to push results to Map Viewer."))
            return False
        map_name = self._last_source_map_name or self._current_map_name
        coords = self._last_coords
        if not map_name or coords is None or len(coords) != self._last_cls_result.n_spectra:
            self.notify.emit(tr("Spatial (X, Y) coordinates are required to push to Map Viewer."))
            return False

        result = self._last_cls_result
        data: dict[str, object] = {
            "Filename": [map_name] * result.n_spectra,
            "X": coords[:, 0],
            "Y": coords[:, 1],
        }
        for i, rname in enumerate(result.ref_names):
            safe_col = f"CLS_{rname}"
            data[safe_col] = result.scores[:, i]
        data["CLS_RMSE"] = result.rmse
        data["CLS_Error_Pct"] = result.error_pct
        data["CLS_R2"] = result.r2
        data["CLS_Dominant"] = np.where(
            result.dominant_idx >= 0, result.dominant_idx + 1, np.nan
        )
        cls_df = pd.DataFrame(data)
        self.cls_fit_columns_ready.emit(map_name, cls_df)
        self.notify.emit(
            tr("CLS results pushed to Map Viewer for '{name}'.", name=map_name)
        )
        return True

    def synthesize_cls_dataset(self, mode: str = "sum") -> bool:
        """Build a non-destructive derived dataset from checked CLS references."""
        if (
            self._last_cls_result is None
            or self._last_data_matrix is None
            or self._last_x_target_full is None
        ):
            self.notify.emit(tr("Run CLS first before synthesizing or subtracting components."))
            return False

        # Match currently checked references against the result's ref_names
        enabled_names = {r.name for r in self._cls_references if r.enabled}
        result = self._last_cls_result
        sel_indices = [i for i, n in enumerate(result.ref_names) if n in enabled_names]
        if not sel_indices:
            self.notify.emit(tr("Check at least one reference component to synthesize or subtract."))
            return False

        try:
            x_out, y_out = MCLS.synthesize_dataset(
                result,
                self._last_x_target_full,
                self._last_data_matrix,
                sel_indices,
                mode=mode,
            )
        except ValueError as exc:
            self.notify.emit(str(exc))
            return False

        base_name = self._last_source_map_name or "CLS"
        suffix = "CLS_sum" if mode == "sum" else "CLS_sub"
        derived_name = f"{base_name}_{suffix}"
        payload = {
            "name": derived_name,
            "x": x_out,
            "Y": y_out,
            "mode": mode,
            "source_map_name": self._last_source_map_name,
            "fnames": list(self._last_fnames or []),
            "coords": self._last_coords.copy() if self._last_coords is not None else None,
            "selected_components": [result.ref_names[i] for i in sel_indices],
        }
        self.cls_derived_dataset_ready.emit(payload)
        if mode == "sum":
            self.notify.emit(
                tr("Created synthesized CLS sum dataset '{name}'.", name=derived_name)
            )
        else:
            self.notify.emit(
                tr("Created CLS-subtracted dataset '{name}'.", name=derived_name)
            )
        return True
