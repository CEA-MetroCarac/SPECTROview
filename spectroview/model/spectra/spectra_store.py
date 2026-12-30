"""SpectraStore — tensor-centric data backbone for SPECTROview.

Owns all heavy numerical data for a collection of spectra (typically one or
more hyperspectral maps) as contiguous NumPy arrays per map.

"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from spectroview.fit_engine.baseline import (
    eval_baseline_batch,
    has_defined_baseline,
)


# ═══════════════════════════════════════════════════════════════════════════
# MapData — tensor block for a single hyperspectral map
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MapData:
    """A data container that encapsulates all numerical arrays, configurations, and state
    for a single hyperspectral map or single-spectrum session.
    
    Data is organized per map in a `MapData` structure:

    ┌────────────────────────────────────────────────────────┐
    │  MapData (per-map tensor block)                        │
    │  ─────────────────────────                             │
    │  x0        : float64[M]      wavenumber axis           │
    │  Y0        : float32[N, M]   raw intensities           │
    │  coords    : float64[N, 2]   spatial (X, Y)            │
    │  is_active : bool[N]         checkbox state            │
    │  fnames    : list[str]       unique identifiers        │
    │  colors    : list[str|None]                            │
    │  labels    : list[str|None]                            │
    │  peak_params: float64[N, K]  fitted parameters         │
    │  fit_success: bool[N]                                  │
    │  fit_r2    : float64[N]                                │
    │  param_names: list[str]      K param names             │
    │  fit_model  : dict           shared peak model def     │
    └────────────────────────────────────────────────────────┘

    Multiple maps can coexist in the same SpectraStore (each with independent
    x-axis length, enabling the Maps workspace to hold heterogeneous datasets).
    """
    """All numerical data for a single hyperspectral map."""
    name: str

    # Spectral arrays — shapes (N, M) / (M,)
    x0: np.ndarray            # float64[M]  wavenumber axis
    Y0: np.ndarray            # float32[N, M]  raw intensities
    coords: np.ndarray        # float64[N, 2]  spatial positions

    # Per-spectrum flags / metadata (lightweight)
    is_active: np.ndarray     # bool[N]
    fnames: list              # list[str][N]
    colors: list              # list[str|None][N]
    labels: list              # list[str|None][N]

    Y: Optional[np.ndarray] = None  # float32[N, M_proc] processed intensities
    x: Optional[np.ndarray] = None  # float64[M_proc] processed wavenumber axis

    # Fit results (filled after VBFengine.fit())
    peak_params: Optional[np.ndarray] = None   # float64[N, K]
    fit_success: Optional[np.ndarray] = None   # bool[N]
    fit_r2: Optional[np.ndarray] = None        # float64[N]
    param_names: list = field(default_factory=list)
    fit_model: Optional[dict] = None

    # ── NEW: Baseline configuration (shared) ──
    baseline_config: Optional[dict] = None  # {mode, sigma, attached, points, order_max, ...}
    
    # ── NEW: Preprocessing state ──
    is_baseline_subtracted: bool = False
    range_min: Optional[float] = None
    range_max: Optional[float] = None
    xcorrection_value: float = 0.0
    intensity_correction_factor: float = 1.0
    
    # ── NEW: Per-spectrum metadata ──
    map_metadata: dict = field(default_factory=dict)  # acquisition metadata (WDF, SPC)
    
    # ── NEW: Best-fit curves (for SpectraViewer) ──
    Y_bestfit: Optional[np.ndarray] = None    # float32[N, M_proc]  composite model
    Y_baseline: Optional[np.ndarray] = None   # float32[N, M_proc]  baseline curves
    Y_peaks: Optional[list] = None            # list of float32[N, M_proc] per-peak curves

    # ── Persistent per-map MVA state (MapMVAState; intentionally NOT in _VERSIONED_FIELDS) ──
    mva_state: Optional[object] = None

    # Monotonic version counter bumped on any spectral, active-mask, or fit mutation.
    data_version: int = field(default=0, repr=False, compare=False)

    _VERSIONED_FIELDS = frozenset({
        "x0", "Y0", "coords", "is_active", "Y", "x",
        "peak_params", "fit_success", "fit_r2", "param_names", "fit_model",
        "is_baseline_subtracted", "Y_bestfit", "Y_baseline", "Y_peaks",
    })

    def __setattr__(self, name: str, value):
        super().__setattr__(name, value)
        if name in self._VERSIONED_FIELDS and "data_version" in self.__dict__:
            super().__setattr__("data_version", self.__dict__["data_version"] + 1)

    def touch(self) -> None:
        """Increment data_version after an in-place NumPy array or mask mutation."""
        super().__setattr__("data_version", self.data_version + 1)

    @property
    def n_spectra(self) -> int:
        return len(self.fnames)

    @property
    def n_wavenumbers(self) -> int:
        return len(self.x0)

    def has_fit_results(self) -> bool:
        return self.peak_params is not None and len(self.param_names) > 0

    def fname_to_index_map(self) -> dict[str, int]:
        """Return a cached ``{fname: local_idx}`` lookup, rebuilding if ``fnames`` length changed."""
        cache = getattr(self, "_fname_to_idx", None)
        if cache is None or len(cache) != len(self.fnames):
            cache = {fn: i for i, fn in enumerate(self.fnames)}
            self._fname_to_idx = cache
        return cache

    def get_fname_index(self, fname: str) -> Optional[int]:
        """Return the 0-based row index of ``fname`` in ``self.fnames``, or ``None`` if absent."""
        idx = self.fname_to_index_map().get(fname)
        if idx is not None and idx < len(self.fnames) and self.fnames[idx] == fname:
            return idx
        # Rebuild cache in case fnames were mutated in place without length change
        self._fname_to_idx = {fn: i for i, fn in enumerate(self.fnames)}
        return self._fname_to_idx.get(fname)

    @property
    def x_axis(self) -> Optional[np.ndarray]:
        """Processed wavenumber axis if present, else the raw x0 axis."""
        return self.x if self.x is not None else self.x0

    @property
    def y_matrix(self) -> Optional[np.ndarray]:
        """Processed intensity matrix if present, else the raw Y0 matrix."""
        return self.Y if self.Y is not None else self.Y0


# ═══════════════════════════════════════════════════════════════════════════
# SpectraStore
# ═══════════════════════════════════════════════════════════════════════════

class SpectraStore:
    """Tensor-centric container for hyperspectral map data.

    Each map is stored independently as a `MapData` block containing all its
    numerical data in contiguous NumPy arrays. This supports:
    - Multiple maps with different x-axis lengths (heterogeneous datasets).
    - O(1) per-map access (no global index arithmetic needed).
    - Efficient save/load via per-map NPZ blocks.
    """
    def __init__(self):
        self.clear()

    def clear(self):
        """Reset store to empty state."""
        # Per-map data blocks
        self._maps: dict[str, MapData] = {}
        # Workspace-level CLS reference library (list[CLSReference])
        self.mva_cls_references: list = []

    @property
    def n_spectra(self) -> int:
        """Total number of spectra across all maps."""
        return sum(m.n_spectra for m in self._maps.values())

    @property
    def map_names(self) -> list[str]:
        return list(self._maps.keys())

    # ── Map registration ─────────────────────────────────────────────────

    def add_map(
        self,
        name: str,
        x0: np.ndarray,
        Y0: np.ndarray,
        coords: np.ndarray,
        fnames: list,
        is_active: Optional[np.ndarray] = None,
        colors: Optional[list] = None,
        labels: Optional[list] = None,
    ):
        """Register a new map into the store.

        Args:
            name:    Unique map name (typically the file stem).
            x0:      Wavenumber axis               float64[M].
            Y0:      Raw intensity matrix           float32[N, M].
            coords:  Spatial coordinates            float64[N, 2].
            fnames:  Unique fname strings           list[N].
            is_active: Initial checkbox state       bool[N].  Defaults to all True.
            colors:  Per-spectrum color             list[N].   Defaults to None.
            labels:  Per-spectrum label             list[N].   Defaults to None.
        """
        N, M = Y0.shape
        if is_active is None:
            is_active = np.ones(N, dtype=bool)
        if colors is None:
            colors = [None] * N
        if labels is None:
            labels = [None] * N

        self._maps[name] = MapData(
            name=name,
            x0=np.ascontiguousarray(x0, dtype=np.float64),
            Y0=np.ascontiguousarray(Y0, dtype=np.float32),
            coords=np.ascontiguousarray(coords, dtype=np.float64),
            is_active=is_active.copy(),
            fnames=list(fnames),
            colors=list(colors),
            labels=list(labels),
        )

    def remove_map(self, name: str):
        """Remove a map and its data from the store."""
        self._maps.pop(name, None)
        
    def reorder_maps(self, new_order: list[int]):
        """Reorder maps based on a list of indices."""
        keys = list(self._maps.keys())
        if len(keys) != len(new_order):
            return
        
        new_maps = {}
        for idx in new_order:
            if 0 <= idx < len(keys):
                key = keys[idx]
                new_maps[key] = self._maps[key]
        self._maps = new_maps

    # ── Map-level helpers ─────────────────────────────────────────────────

    def get_map_data(self, name: str) -> Optional[MapData]:
        """Return the raw MapData block for `name`."""
        return self._maps.get(name)

    def get_color(self, map_name: str, local_idx: int) -> Optional[str]:
        return self._maps[map_name].colors[local_idx]

    def set_color(self, map_name: str, local_idx: int, value: Optional[str]):
        self._maps[map_name].colors[local_idx] = value

    # ── Raw data accessors (per-map) ──────────────────────────────────────

    def get_xy_batch(self, map_name: str, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return X, Y arrays for a subset of spectra in a map.
        Returns processed (x, Y) if available, otherwise raw (x0, Y0).
        """
        md = self._maps[map_name]
        x = md.x if md.x is not None else md.x0
        Y = md.Y if md.Y is not None else md.Y0
        return x, Y[indices].astype(np.float64)

    # ── Preprocessing (Phase 5 Vectorized) ────────────────────────────────

    def clear_preprocess(self, map_name: str):
        """Clear preprocessed data (Y and x) for a map, reverting to raw Y0 and x0."""
        md = self._maps.get(map_name)
        if md:
            md.Y = None
            md.x = None

    def batch_preprocess(self, map_name: str, baseline_config: dict, range_min: float = None, range_max: float = None):
        """Apply range cropping and baseline subtraction to the entire map using matrix operations."""
        md = self._maps.get(map_name)
        if not md:
            return

        x = md.x0
        # 1. Apply range cropping
        if range_min is not None or range_max is not None:
            mask = np.logical_and(
                x >= (range_min if range_min is not None else -np.inf),
                x <= (range_max if range_max is not None else np.inf)
            )
            x_proc = x[mask]
            Y_proc = md.Y0[:, mask].copy()
        else:
            x_proc = x.copy()
            Y_proc = md.Y0.copy()

        if len(x_proc) == 0:
            return  # Empty range, abort preprocessing

        # 2. Vectorized Baseline Subtraction
        if has_defined_baseline(baseline_config):
            try:
                y_baseline = eval_baseline_batch(x_proc, Y_proc, baseline_config)
                Y_proc -= y_baseline
            except Exception:
                pass

        md.x = x_proc
        md.Y = np.ascontiguousarray(Y_proc, dtype=np.float32)

    # ── Fit result accessors ──────────────────────────────────────────────

    def set_fit_results(
        self,
        map_name: str,
        indices: np.ndarray,
        peak_params: np.ndarray,
        success: np.ndarray,
        r2: np.ndarray,
        param_names: list,
        fit_model: dict,
    ):
        """Write batch fit results into a specific map's data block.

        Called by VMWorkspaceMaps._writeback_fit_results_to_store() after
        VBFthread finishes.

        Args:
            map_name:    The target map name.
            indices:     Local row indices within the map (0..N-1).
            peak_params: (len(indices), K) fitted parameter values.
            success:     (len(indices),) convergence flags.
            r2:          (len(indices),) R² values.
            param_names: List of K parameter names.
            fit_model:   Fit model dict (for serialization).
        """
        md = self._maps[map_name]
        N = md.n_spectra
        K = len(param_names)

        if md.peak_params is None or md.peak_params.shape != (N, K):
            md.peak_params = np.zeros((N, K), dtype=np.float64)
            md.fit_success = np.zeros(N, dtype=bool)
            md.fit_r2 = np.zeros(N, dtype=np.float64)

        md.peak_params[indices] = peak_params
        md.fit_success[indices] = success
        md.fit_r2[indices] = r2
        md.param_names = param_names
        md.fit_model = fit_model
        md.touch()

    def has_fit_results(self, map_name: Optional[str] = None) -> bool:
        """Check if any fit results exist.

        If map_name is given, check only that map.
        """
        if map_name:
            md = self._maps.get(map_name)
            return md is not None and md.has_fit_results()
        return any(md.has_fit_results() for md in self._maps.values())

    # ── DataFrame construction ────────────────────────────────────────────

    def build_fit_results_df(
        self,
        name: str,
        map_type: str = '2Dmap',
        peak_labels: Optional[list] = None,
        only_converged: bool = True,
        decimals: int = 4,
    ) -> Optional[pd.DataFrame]:
        """Build the full fit results DataFrame for a map (vectorized).

        Columns: Filename, X, Y, [Zone, Quadrant for wafers], param0, param1, ...,
        and a trailing R2 (per-spectrum coefficient of determination) when the
        map carries fit R² values.

        `decimals` sets the rounding of every numeric fit column (parameters,
        areas, R²); the X/Y coordinate columns are left at full precision. It's
        the single rounding authority for the results table -- callers no longer
        round afterwards.

        This replaces the per-object Python loop in collect_fit_results().
        Returns None if no fit results are available.
        """
        md = self._maps.get(name)
        if md is None or not md.has_fit_results():
            return None

        # Filter to active spectra
        mask = md.is_active
        if only_converged and md.fit_success is not None:
            mask = mask & md.fit_success

        if not mask.any():
            return None

        coords = md.coords[mask]
        params = md.peak_params[mask]

        # Build column names (apply peak labels if available)
        col_names = list(md.param_names)
        if peak_labels:
            col_names = self._apply_peak_labels(col_names, peak_labels)

        # Add _area columns
        area_cols = self._compute_area_columns(params, md.param_names, col_names, md.fit_model, decimals)

        # Sort columns by parameter type, then by peak prefix order (P1, P2, ...)
        param_priority = {
            'x0': 0, 'fwhm': 1, 'ampli': 2, 'area': 3,
            'sigma': 4, 'gamma': 5, 'fraction': 6, 'height': 7,
        }

        # Build label → order mapping from peak_labels (index = prefix order)
        label_order = {}
        if peak_labels:
            for i, lbl in enumerate(peak_labels):
                label_order[lbl] = i

        def sort_key(cname):
            if '_' in cname:
                ptype, label = cname.split('_', 1)
                return (param_priority.get(ptype, 999), label_order.get(label, 999))
            return (999, 0)

        params_rounded = params.round(decimals)
        all_param_data = {c: params_rounded[:, i] for i, c in enumerate(col_names)}
        all_param_data.update(area_cols)
        sorted_param_cols = sorted(all_param_data.keys(), key=sort_key)

        data = {
            'Filename': [name] * int(mask.sum()),
            'X': coords[:, 0],
            'Y': coords[:, 1],
        }

        from spectroview.model.spectra.heatmap import is_wafer_map_type

        if is_wafer_map_type(map_type):
            radius = 150
            if '300' in map_type:
                radius = 150
            elif '200' in map_type:
                radius = 100
            elif '100' in map_type:
                radius = 50

            x, y = coords[:, 0], coords[:, 1]
            dist = np.sqrt(x**2 + y**2)

            zone_arr = np.full(len(x), np.nan, dtype=object)
            zone_arr[dist <= radius * 0.35] = 'Center'
            zone_arr[(dist > radius * 0.35) & (dist < radius * 0.8)] = 'Mid-Radius'
            zone_arr[dist >= radius * 0.8] = 'Edge'
            data['Zone'] = zone_arr

            quadrant_arr = np.full(len(x), np.nan, dtype=object)
            quadrant_arr[(x < 0) & (y < 0)] = 'Q1'
            quadrant_arr[(x < 0) & (y > 0)] = 'Q2'
            quadrant_arr[(x > 0) & (y > 0)] = 'Q3'
            quadrant_arr[(x > 0) & (y < 0)] = 'Q4'
            data['Quadrant'] = quadrant_arr

        for col in sorted_param_cols:
            data[col] = all_param_data[col]

        # Per-spectrum fit quality (coefficient of determination). A scalar per
        # spectrum, not a per-peak parameter, so it's a standalone 'R2' column
        # rather than one of the labelled peak columns above.
        if md.fit_r2 is not None:
            data['R2'] = md.fit_r2[mask].round(decimals)

        return pd.DataFrame(data)

    # ── Serialization (format v4) ─────────────────────────────────────────

    def to_npz_dict(self, map_name: str) -> dict:
        """Export per-map arrays as a dict for NPZ storage.

        Keys produced (prefix = 'store_{name}'):
            _coords      float64[N, 2]
            _x0          float64[M]
            _y0          float32[N, M]
            _is_active   bool[N]
            _peak_params float64[N, K]   (if fit results exist)
            _fit_success bool[N]         (if fit results exist)
            _fit_r2      float64[N]      (if fit results exist)
        """
        md = self._maps[map_name]
        pfx = f'store_{map_name}'

        result = {
            f'{pfx}_coords': md.coords,
            f'{pfx}_x0': md.x0,
            f'{pfx}_y0': md.Y0,
            f'{pfx}_is_active': md.is_active,
        }

        if md.peak_params is not None:
            result[f'{pfx}_peak_params'] = md.peak_params
            result[f'{pfx}_fit_success'] = md.fit_success
            result[f'{pfx}_fit_r2'] = md.fit_r2

        if md.Y_bestfit is not None:
            result[f'{pfx}_Y_bestfit'] = md.Y_bestfit
            if md.Y_baseline is not None:
                result[f'{pfx}_Y_baseline'] = md.Y_baseline
            if md.Y_peaks is not None and md.peak_params is None:
                for i, p_arr in enumerate(md.Y_peaks):
                    if isinstance(p_arr, np.ndarray):
                        result[f'{pfx}_Y_peak_{i}'] = p_arr

        if md.mva_state is not None and md.mva_state.has_any():
            from spectroview.model.analysis.m_mva import serialize_map_mva_state

            _mva_meta, mva_arrays = serialize_map_mva_state(md.mva_state, f'{pfx}_mva')
            result.update(mva_arrays)

        return result

    def to_metadata_dict(self, map_name: str) -> dict:
        """Export lightweight per-map metadata for JSON storage.

        Keys produced:
            fnames:      list[str]
            colors:      list[str|None]
            labels:      list[str|None]
            param_names: list[str]
            fit_model:   dict
        """
        md = self._maps[map_name]
        meta = {
            'fnames': md.fnames,
            'colors': md.colors,
            'labels': md.labels,
            'param_names': md.param_names,
            'fit_model': md.fit_model or {},
            'baseline_config': md.baseline_config,
            'range_min': md.range_min,
            'range_max': md.range_max,
            'is_baseline_subtracted': md.is_baseline_subtracted.tolist() if isinstance(md.is_baseline_subtracted, np.ndarray) else md.is_baseline_subtracted,
            'xcorrection_value': md.xcorrection_value,
            'intensity_correction_factor': md.intensity_correction_factor,
            'map_metadata': md.map_metadata,
        }
        if md.mva_state is not None and md.mva_state.has_any():
            from spectroview.model.analysis.m_mva import serialize_map_mva_state

            mva_meta, _mva_arrays = serialize_map_mva_state(
                md.mva_state, f'store_{map_name}_mva'
            )
            if mva_meta.get("results"):
                meta['mva_state'] = mva_meta
        return meta

    def mva_cls_refs_to_npz_and_meta(self) -> tuple[list[dict], dict[str, np.ndarray]]:
        """Serialize workspace-level CLS references into JSON metadata and NPZ arrays."""
        refs = getattr(self, "mva_cls_references", None) or []
        if not refs:
            return [], {}
        from spectroview.model.analysis.m_mva import serialize_cls_references

        return serialize_cls_references(refs, prefix="mva_cls_ref")

    def load_mva_cls_refs_from_npz(
        self, arrays: dict, refs_meta: Optional[list[dict]]
    ) -> None:
        """Restore workspace-level CLS references from archive metadata and NPZ arrays."""
        if not refs_meta:
            self.mva_cls_references = []
            return
        from spectroview.model.analysis.m_mva import deserialize_cls_references

        try:
            self.mva_cls_references = deserialize_cls_references(
                refs_meta, arrays, prefix="mva_cls_ref"
            )
        except Exception:
            self.mva_cls_references = []

    @classmethod
    def load_map_from_npz(
        cls,
        arrays: dict,
        meta: dict,
        map_name: str,
        store: Optional['SpectraStore'] = None,
    ) -> 'SpectraStore':
        """Restore a single map from NPZ arrays + metadata dict (format v4).

        If `store` is provided, the map is appended to it.
        Otherwise a new SpectraStore is created.
        """
        if store is None:
            store = cls()

        pfx = f'store_{map_name}'
        coords = arrays[f'{pfx}_coords']
        x0 = arrays[f'{pfx}_x0']
        Y0 = arrays[f'{pfx}_y0']
        N = len(coords)
        is_active = arrays.get(f'{pfx}_is_active', np.ones(N, dtype=bool))

        fnames = meta.get('fnames', [])
        colors = meta.get('colors', [None] * len(fnames))
        labels = meta.get('labels', [None] * len(fnames))

        store.add_map(
            name=map_name,
            x0=x0,
            Y0=Y0,
            coords=coords,
            fnames=fnames,
            is_active=is_active,
            colors=colors,
            labels=labels,
        )

        raw_fit_model = meta.get('fit_model')
        loaded_fit_model = raw_fit_model if isinstance(raw_fit_model, dict) and raw_fit_model else None

        # Restore fit results if present
        pk = f'{pfx}_peak_params'
        if pk in arrays:
            param_names = meta.get('param_names', [])
            indices = np.arange(N)

            store.set_fit_results(
                map_name=map_name,
                indices=indices,
                peak_params=arrays[pk],
                success=arrays.get(f'{pfx}_fit_success', np.zeros(N, dtype=bool)),
                r2=arrays.get(f'{pfx}_fit_r2', np.zeros(N, dtype=np.float64)),
                param_names=param_names,
                fit_model=loaded_fit_model,
            )

        md = store.get_map_data(map_name)
        if md:
            md.baseline_config = meta.get('baseline_config')
            md.range_min = meta.get('range_min')
            md.range_max = meta.get('range_max')
            is_sub_val = meta.get('is_baseline_subtracted', False)
            if isinstance(is_sub_val, list):
                md.is_baseline_subtracted = np.array(is_sub_val, dtype=bool)
            else:
                md.is_baseline_subtracted = is_sub_val
            md.xcorrection_value = meta.get('xcorrection_value', 0.0)
            md.intensity_correction_factor = float(
                meta.get('intensity_correction_factor', meta.get('intensity_norm_factor', 1.0))
            )
            md.map_metadata = meta.get('map_metadata', {})
            md.fit_model = loaded_fit_model
            
            if f'{pfx}_Y_bestfit' in arrays:
                md.Y_bestfit = arrays[f'{pfx}_Y_bestfit']
            if f'{pfx}_Y_baseline' in arrays:
                md.Y_baseline = arrays[f'{pfx}_Y_baseline']
            
            # Reconstruct Y_peaks (lazy on-demand for fitted maps to avoid huge 3D allocations)
            peak_arrays = []
            i = 0
            while f'{pfx}_Y_peak_{i}' in arrays:
                peak_arrays.append(arrays[f'{pfx}_Y_peak_{i}'])
                i += 1
            if peak_arrays:
                md.Y_peaks = peak_arrays
            elif md.fit_model and md.fit_model.get("peak_models"):
                md.Y_peaks = [
                    LazyPeakArray(md, idx)
                    for idx in range(len(md.fit_model["peak_models"]))
                ]

            # Restore persisted per-map MVA state if present (backward-compatible)
            mva_meta = meta.get('mva_state')
            if mva_meta:
                try:
                    from spectroview.model.analysis.m_mva import deserialize_map_mva_state

                    md.mva_state = deserialize_map_mva_state(
                        mva_meta, arrays, prefix=f'{pfx}_mva'
                    )
                except Exception:
                    md.mva_state = None

        return store

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    def _apply_peak_labels(param_names: list, peak_labels: list) -> list:
        """Replace numeric peak prefixes with user labels using legacy column format.

        Legacy format (``m01_x0`` -> ``x0_Si``, parameter first, then peak label):
            m01_x0 → x0_Si
            m01_fwhm → fwhm_Si

        This keeps column names consistent between the fast tensor path and
        the legacy per-object path.
        """
        result = []
        for name in param_names:
            if '_' in name:
                prefix, param_part = name.split('_', 1)
                # prefix is like 'm01', 'm02', ...
                try:
                    peak_index = int(prefix[1:]) - 1
                    if 0 <= peak_index < len(peak_labels):
                        label = peak_labels[peak_index]
                        result.append(f"{param_part}_{label}")
                        continue
                except (ValueError, IndexError):
                    pass
            result.append(name)
        return result

    @staticmethod
    def _compute_area_columns(
        params: np.ndarray,
        param_names: list,
        col_names: list,
        fit_model: dict = None,
        decimals: int = 4,
    ) -> dict:
        """Compute peak area columns for each peak based on its model shape.

        Uses the fit_model dict to identify each peak's shape and applies the
        correct analytical area formula. Fully vectorized.

        Returns a dict of {area_col_name: array}.
        """
        area_cols = {}
        SQRT_PI_4LN2 = np.sqrt(np.pi / (4 * np.log(2)))

        # Build a map from peak prefix (e.g. 'P1') to its model shape name.
        # The evaluator (evaluator.py) names params as P{peak_num}_{param}
        # e.g. P1_ampli, P1_fwhm_l, P2_x0 — so keys here must use the same format.
        prefix_to_shape = {}
        if fit_model and 'peak_models' in fit_model:
            for key, pdict in fit_model['peak_models'].items():
                # key is '0', '1', ... ; pdict is e.g. {'GaussianAsym': {...}}
                peak_idx = int(key) + 1
                prefix = f'P{peak_idx}'          # matches evaluator: f"P{peak_num}_"
                shape_name = list(pdict.keys())[0]
                prefix_to_shape[prefix] = shape_name


        # Group parameter indices by original prefix (e.g. 'P1', 'P2')
        orig_prefixes: dict[str, dict[str, int]] = {}
        for i, name in enumerate(param_names):
            if '_' in name:
                prefix, short = name.split('_', 1)
                orig_prefixes.setdefault(prefix, {})[short] = i


        for prefix, orig_idx in orig_prefixes.items():
            shape = prefix_to_shape.get(prefix, '')
            area = None

            if shape == 'Gaussian' and 'ampli' in orig_idx and 'fwhm' in orig_idx:
                ampli = params[:, orig_idx['ampli']]
                fwhm = params[:, orig_idx['fwhm']]
                area = ampli * fwhm * SQRT_PI_4LN2

            elif shape == 'Lorentzian' and 'ampli' in orig_idx and 'fwhm' in orig_idx:
                ampli = params[:, orig_idx['ampli']]
                fwhm = params[:, orig_idx['fwhm']]
                area = np.pi * ampli * fwhm / 2

            elif shape == 'PseudoVoigt' and 'ampli' in orig_idx and 'fwhm' in orig_idx:
                ampli = params[:, orig_idx['ampli']]
                fwhm = params[:, orig_idx['fwhm']]
                alpha = params[:, orig_idx['alpha']] if 'alpha' in orig_idx else 0.5
                gauss_area = ampli * fwhm * SQRT_PI_4LN2
                lorentz_area = np.pi * ampli * fwhm / 2
                area = alpha * gauss_area + (1 - alpha) * lorentz_area

            elif shape == 'GaussianAsym' and 'ampli' in orig_idx and 'fwhm_l' in orig_idx and 'fwhm_r' in orig_idx:
                ampli = params[:, orig_idx['ampli']]
                fwhm_l = params[:, orig_idx['fwhm_l']]
                fwhm_r = params[:, orig_idx['fwhm_r']]
                area = (ampli * fwhm_l * SQRT_PI_4LN2) / 2 + (ampli * fwhm_r * SQRT_PI_4LN2) / 2

            elif shape == 'LorentzianAsym' and 'ampli' in orig_idx and 'fwhm_l' in orig_idx and 'fwhm_r' in orig_idx:
                ampli = params[:, orig_idx['ampli']]
                fwhm_l = params[:, orig_idx['fwhm_l']]
                fwhm_r = params[:, orig_idx['fwhm_r']]
                area = (np.pi * ampli * fwhm_l / 2) / 2 + (np.pi * ampli * fwhm_r / 2) / 2

            elif shape == 'Fano' and 'ampli' in orig_idx and 'fwhm' in orig_idx:
                ampli = params[:, orig_idx['ampli']]
                fwhm = params[:, orig_idx['fwhm']]
                q = params[:, orig_idx['q']] if 'q' in orig_idx else 1.0
                area = ampli * np.pi * (fwhm / 2) * (1 + q ** 2)

            elif shape == 'DecaySingleExp' and 'A' in orig_idx and 'tau' in orig_idx:
                A = params[:, orig_idx['A']]
                tau = params[:, orig_idx['tau']]
                area = A * tau

            elif shape == 'DecayBiExp' and 'A1' in orig_idx and 'tau1' in orig_idx and 'A2' in orig_idx and 'tau2' in orig_idx:
                A1 = params[:, orig_idx['A1']]
                tau1 = params[:, orig_idx['tau1']]
                A2 = params[:, orig_idx['A2']]
                tau2 = params[:, orig_idx['tau2']]
                area = A1 * tau1 + A2 * tau2

            elif 'ampli' in orig_idx and 'fwhm' in orig_idx:
                # Fallback for unknown shapes with ampli + fwhm
                ampli = params[:, orig_idx['ampli']]
                fwhm = params[:, orig_idx['fwhm']]
                area = ampli * fwhm * np.pi / 2

            if area is None:
                continue

            # Derive the column name from the display name of 'ampli' (or 'A' for decay)
            ref_key = 'ampli' if 'ampli' in orig_idx else 'A' if 'A' in orig_idx else 'A1'
            disp_ref = col_names[orig_idx[ref_key]]
            if '_' in disp_ref:
                _, label = disp_ref.split('_', 1)
                area_name = f'area_{label}'
            else:
                area_name = f'area_{prefix}'

            area_cols[area_name] = area.round(decimals)

        return area_cols


class LazyPeakArray:
    """On-demand 2D view representing a single peak's (N, M) fitted/seed curves.

    Avoids materializing full (N, P, M) tensors for large hyperspectral maps while
    preserving ``p[idx]`` and ``p[indices]`` slicing and ``np.asarray(p)`` conversion.
    """

    def __init__(self, md: MapData, peak_idx: int):
        self._md = md
        self._peak_idx = peak_idx

    @property
    def shape(self) -> tuple[int, int]:
        x_axis = self._md.x_axis
        m_cols = len(x_axis) if x_axis is not None else 0
        return (self._md.n_spectra, m_cols)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float32)

    @property
    def ndim(self) -> int:
        return 2

    def __len__(self) -> int:
        return self._md.n_spectra

    def __setitem__(self, key, value):
        # No-op: lazy evaluation reads directly from md.peak_params / md.fit_model.
        return

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self[:]
        if dtype is not None and arr.dtype != np.dtype(dtype):
            return arr.astype(dtype)
        return arr

    def _get_cached_evaluator(self):
        fm = self._md.fit_model
        if not fm or not fm.get("peak_models"):
            return None
        from spectroview.fit_engine.evaluator import VBFevaluator

        cache = getattr(self._md, "_lazy_peak_eval_cache", None)
        sig = (id(fm), len(fm.get("peak_models", {})), tuple(self._md.param_names or ()))
        if cache is not None and cache[0] == sig:
            return cache[1]
        ev = VBFevaluator.from_fit_model(fm)
        object.__setattr__(self._md, "_lazy_peak_eval_cache", (sig, ev))
        return ev

    def __getitem__(self, key) -> np.ndarray:
        from spectroview.fit_engine.evaluator import eval_peak_initial

        x_axis = self._md.x_axis
        if x_axis is None or len(x_axis) == 0:
            return np.empty(0, dtype=np.float32)
        m_cols = len(x_axis)
        is_scalar = isinstance(key, (int, np.integer))

        fm = self._md.fit_model
        peak_models_dict = fm.get("peak_models") if isinstance(fm, dict) else None
        if not peak_models_dict or self._peak_idx >= len(peak_models_dict):
            if is_scalar:
                return np.zeros(m_cols, dtype=np.float32)
            n_sel = np.empty(self._md.n_spectra, dtype=np.int8)[key].shape[0]
            return np.zeros((n_sel, m_cols), dtype=np.float32)

        peak_models_list = list(peak_models_dict.values())
        peak_model = peak_models_list[self._peak_idx]

        pp = self._md.peak_params
        if pp is not None and self._md.has_fit_results():
            ev = self._get_cached_evaluator()
            if (
                ev is not None
                and self._peak_idx < len(ev._peaks)
                and pp.shape[1] == ev._n_total
            ):
                _, slc, eval_fn, _, _ = ev._peaks[self._peak_idx]
                sub_params = pp[key]
                if sub_params.ndim == 1:
                    if np.any(sub_params != 0.0):
                        return eval_fn(x_axis, sub_params[None, slc])[0].astype(np.float32)
                    return eval_peak_initial(x_axis, peak_model).astype(np.float32)
                out = eval_fn(x_axis, sub_params[:, slc]).astype(np.float32)
                zero_rows = ~np.any(sub_params != 0.0, axis=1)
                if np.any(zero_rows):
                    out[zero_rows] = eval_peak_initial(x_axis, peak_model).astype(np.float32)
                return out

        y_curve = eval_peak_initial(x_axis, peak_model).astype(np.float32)
        if is_scalar:
            return y_curve
        n_sel = np.empty(self._md.n_spectra, dtype=np.int8)[key].shape[0]
        return np.tile(y_curve, (n_sel, 1))


class BaselineProxy:
    """A lightweight read-only proxy exposing the baseline status and configuration of a single spectrum.

    This proxy facilitates decoupling between the visual/rendering layers (such as VSpectraViewer)
    and the core tensor structures in SpectraStore.
    """
    def __init__(self, config, is_subtracted):
        self.mode = config.get("mode", "") if config else ""
        self.coef = config.get("coef", 5) if config else 5
        self.points = config.get("points", [[], []]) if config else [[], []]
        self.is_subtracted = is_subtracted


class SpectrumProxy:
    """A read-write proxy that presents a single spectrum view out of a MapData tensor block.

    Acts as a bridge to retrieve or update metadata, labels, colors, and x-correction values
    for individual spatial coordinates or list items without duplicating raw tensor data.
    """
    def __init__(self, md, idx=0, fname=""):
        self.md = md
        self.idx = idx
        self.fname = fname
        self.metadata = md.map_metadata or {}
        self.xcorrection_value = getattr(md, "xcorrection_value", 0.0)
        self.source_path = md.map_metadata.get("filepath", md.map_metadata.get("source_path", fname))
        self.intensity_correction_factor = getattr(md, "intensity_correction_factor", 1.0)
        is_sub = getattr(md, "is_baseline_subtracted", False)
        if isinstance(is_sub, np.ndarray):
            is_sub_val = bool(is_sub[idx])
        else:
            is_sub_val = bool(is_sub)
        self.baseline = BaselineProxy(md.baseline_config, is_sub_val)

    @property
    def label(self):
        idx = self.idx
        if self.md.labels and idx < len(self.md.labels):
            return self.md.labels[idx]
        return self.fname

    @label.setter
    def label(self, val):
        idx = self.idx
        # Ensure labels list is long enough
        if self.md.labels is None:
            self.md.labels = []
        while len(self.md.labels) <= idx:
            self.md.labels.append(None)
        self.md.labels[idx] = val

    @property
    def color(self):
        idx = self.idx
        if self.md.colors and idx < len(self.md.colors):
            return self.md.colors[idx]
        return ""

    @color.setter
    def color(self, val):
        idx = self.idx
        # Ensure colors list is long enough
        if self.md.colors is None:
            self.md.colors = []
        while len(self.md.colors) <= idx:
            self.md.colors.append(None)
        self.md.colors[idx] = val