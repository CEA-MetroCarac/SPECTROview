"""Pure-function 2D heatmap grid construction.

Extracted so both the GUI's map viewer (spectroview/view/components/
map_viewer/) and the headless API (spectroview.api.workspace.MapsWorkspace)
can build the exact same grid from scattered (x, y, z) samples without
depending on Qt.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


MAP_TYPE_2DMAP = "2Dmap"
MAP_TYPE_LINE_PROFILE = "Line Profile"
METADATA_KEY_MAP_TYPE = "Map Type"
STANDARD_WAFER_DIAMETERS: Tuple[float, ...] = (100.0, 200.0, 300.0)
_WAFER_RIM_TOLERANCE_RATIO: float = 0.04
_GENERIC_WAFER_MAP_TYPES = frozenset({"wafer", "wafer_auto", "auto_wafer"})
_GENERIC_2DMAP_TYPES = frozenset({"2dmap", "2d_map", "2d", "grid"})
_GENERIC_LINE_PROFILE_TYPES = frozenset({
    "line profile",
    "line_profile",
    "lineprofile",
    "line_scan",
    "linescan",
    "profile",
    "1d",
    "1d_profile",
    "1dmap",
})
_AUTO_MAP_TYPES = frozenset({"auto", "auto_detect"})


def is_line_profile_map_type(map_type: Optional[str]) -> bool:
    """Return True if *map_type* denotes the 1D Line Profile visualization mode."""
    if not map_type:
        return False
    return str(map_type).strip().lower() in _GENERIC_LINE_PROFILE_TYPES


def is_wafer_map_type(map_type: Optional[str]) -> bool:
    """Return True if *map_type* denotes a circular wafer map (e.g. ``'Wafer_200mm'``)."""
    if not map_type:
        return False
    raw = str(map_type).strip()
    low = raw.lower()
    if not raw or low in _GENERIC_2DMAP_TYPES or low in _GENERIC_LINE_PROFILE_TYPES:
        return False
    return "wafer" in low or wafer_diameter_from_map_type(raw) is not None
_WAFER_MM_RE = re.compile(r"wafer[_-]?(\d+)\s*mm", re.IGNORECASE)
_SPATIAL_SUBSET_COLS = frozenset({"zone", "quadrant"})
_SPATIAL_META_KEY_RE = re.compile(
    r"^(?:x|y|stage[\s_]*x|stage[\s_]*y|x[\s_]*step|y[\s_]*step|"
    r"x[\s_]*range|y[\s_]*range|map[\s_]*size|scan[\s_]*size|step[\s_]*size)\b",
    re.IGNORECASE,
)
_UM_UNIT_RE = re.compile(r"(?:µm|μm|\bum\b|microm|micron)", re.IGNORECASE)
_MM_UNIT_RE = re.compile(r"(?:\bmm\b|millim)", re.IGNORECASE)


def infer_wafer_diameter(
    x: Any,
    y: Any,
    *,
    default: Optional[float] = None,
) -> Optional[float]:
    """Infer standard wafer diameter (100, 200, or 300 mm) from spatial X/Y coordinates.

    Uses the maximum Euclidean radius from ``(0, 0)`` with a 4% rim tolerance
    so slight stage jitter near the wafer edge does not promote a 100 mm wafer
    to 200 mm or a 200 mm wafer to 300 mm.
    """
    if x is None or y is None:
        return default
    x_arr = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=np.float64)
    y_arr = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=np.float64)
    if x_arr.size == 0 or y_arr.size == 0 or x_arr.size != y_arr.size:
        return default

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(valid):
        return default

    max_r = float(np.max(np.hypot(x_arr[valid], y_arr[valid])))
    if max_r <= 0.0:
        return default
    if max_r <= 50.0 * (1.0 + _WAFER_RIM_TOLERANCE_RATIO) + 1e-9:
        return 100.0
    if max_r <= 100.0 * (1.0 + _WAFER_RIM_TOLERANCE_RATIO) + 1e-9:
        return 200.0
    return 300.0


def wafer_map_type_for_diameter(diameter: float) -> str:
    """Return canonical map_type label (e.g. ``'Wafer_200mm'``) for a diameter in mm."""
    return f"Wafer_{int(round(float(diameter)))}mm"


def wafer_diameter_from_map_type(map_type: Optional[str]) -> Optional[float]:
    """Extract wafer diameter in mm encoded in a ``map_type`` string, or ``None``."""
    if not map_type:
        return None
    raw = str(map_type).strip()
    if not raw or raw.lower() == "2dmap" or is_line_profile_map_type(raw):
        return None
    match = _WAFER_MM_RE.search(raw)
    if match:
        val = float(match.group(1))
        return val if val > 0 else None
    if "wafer" in raw.lower():
        for diam in STANDARD_WAFER_DIAMETERS:
            if str(int(diam)) in raw:
                return diam
    return None


def _parse_spatial_metadata_cues(
    metadata: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], bool]:
    """Extract spatial coordinate unit (``'µm'``/``'mm'``) and wafer mention from metadata.

    Only coordinate/stage/step/range keys are inspected for units so optical
    parameters such as ``'Slit Opening (µm)'`` never masquerade as map scale.
    """
    if not isinstance(metadata, dict) or not metadata:
        return None, False
    coord_unit: Optional[str] = None
    has_wafer_meta = False
    for raw_k, raw_v in metadata.items():
        k_str = str(raw_k).strip()
        if k_str.lower() in ("map type", "map_type"):
            continue
        v_str = str(raw_v).strip() if raw_v is not None else ""
        if "wafer" in k_str.lower() or "wafer" in v_str.lower():
            has_wafer_meta = True
        if coord_unit is None and _SPATIAL_META_KEY_RE.match(k_str):
            combined = f"{k_str} {v_str}"
            if _UM_UNIT_RE.search(combined):
                coord_unit = "µm"
            elif _MM_UNIT_RE.search(combined):
                coord_unit = "mm"
    return coord_unit, has_wafer_meta


def _axis_regularity(u: np.ndarray) -> Tuple[bool, Optional[float]]:
    """Return ``(is_regular, median_step)`` for sorted unique 1D coordinates."""
    if u.size < 2:
        return False, None
    diffs = np.diff(u)
    med = float(np.median(diffs))
    if med <= 1e-12:
        return False, None
    rel_err = np.abs(diffs - med) / med
    is_reg = bool(float(np.percentile(rel_err, 95)) <= 0.08 and float(np.max(rel_err)) <= 0.15)
    return is_reg, round(med, 6)


def classify_spatial_map(
    x: Any,
    y: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify spatial map coordinates as wafer, 2D grid, 1D line scan, or ambiguous.

    Uses actual deduplicated coordinate geometry (regularity, grid fill ratio,
    inscribed-circle vs bounding-box ratios) and spatial metadata cues without
    relying on filenames or workspace names.
    """
    from spectroview.model.spectra.spectral_parameters import analyze_map_geometry

    coord_unit, has_wafer_meta = _parse_spatial_metadata_cues(metadata)
    empty_result: Dict[str, Any] = {
        "geometry": "ambiguous",
        "confidence": "low",
        "unique_x": 0,
        "unique_y": 0,
        "site_count": 0,
        "grid_regular": False,
        "grid_fill_ratio": 0.0,
        "x_step": None,
        "y_step": None,
        "max_radius": None,
        "coord_unit": coord_unit,
        "inferred_wafer_diameter": None,
        "suggested_map_type": None,
        "suggested_plot_style": None,
    }
    if x is None or y is None:
        return empty_result
    x_arr = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=np.float64)
    y_arr = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=np.float64)
    if x_arr.size == 0 or y_arr.size == 0 or x_arr.size != y_arr.size:
        return empty_result

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(valid):
        return empty_result

    xv = x_arr[valid]
    yv = y_arr[valid]
    sites = np.unique(np.round(np.column_stack([xv, yv]), 6), axis=0)
    sx = sites[:, 0]
    sy = sites[:, 1]
    n_sites = int(len(sites))
    max_r = float(np.max(np.hypot(sx, sy)))
    ux = np.unique(np.round(sx, 5))
    uy = np.unique(np.round(sy, 5))
    nx = int(len(ux))
    ny = int(len(uy))

    base: Dict[str, Any] = {
        "unique_x": nx,
        "unique_y": ny,
        "site_count": n_sites,
        "grid_regular": False,
        "grid_fill_ratio": round(float(n_sites) / float(max(nx * ny, 1)), 4),
        "x_step": None,
        "y_step": None,
        "max_radius": round(max_r, 3),
        "coord_unit": coord_unit,
        "inferred_wafer_diameter": None,
        "suggested_map_type": None,
        "suggested_plot_style": None,
    }
    if n_sites < 2:
        return {"geometry": "ambiguous", "confidence": "low", **base}

    geom_1d = analyze_map_geometry(sites)
    if geom_1d.ndim == 1:
        return {
            "geometry": "line_scan",
            "confidence": "high",
            **base,
            "suggested_map_type": MAP_TYPE_LINE_PROFILE,
            "suggested_plot_style": "line",
        }

    x_reg, x_step = _axis_regularity(ux)
    y_reg, y_step = _axis_regularity(uy)
    grid_regular = bool(x_reg and y_reg and nx >= 2 and ny >= 2)
    grid_fill_ratio = float(n_sites) / float(max(nx * ny, 1))
    base["grid_regular"] = grid_regular
    base["grid_fill_ratio"] = round(grid_fill_ratio, 4)
    base["x_step"] = x_step
    base["y_step"] = y_step

    xmin, xmax = float(np.min(sx)), float(np.max(sx))
    ymin, ymax = float(np.min(sy)), float(np.max(sy))
    x_span = xmax - xmin
    y_span = ymax - ymin
    max_span = max(x_span, y_span, 1e-12)
    cx_mid = 0.5 * (xmin + xmax)
    cy_mid = 0.5 * (ymin + ymax)
    hx = max(0.5 * x_span, 1e-12)
    hy = max(0.5 * y_span, 1e-12)
    max_norm_r = float(np.max(np.hypot((sx - cx_mid) / hx, (sy - cy_mid) / hy)))
    box_corner_r = float(np.hypot(np.max(np.abs(sx)), np.max(np.abs(sy))))
    origin_radial_ratio = (max_r / box_corner_r) if box_corner_r > 1e-12 else 1.0
    center_offset_ratio = float(np.hypot(cx_mid, cy_mid)) / (0.5 * max_span)

    if has_wafer_meta and coord_unit != "µm":
        diam = infer_wafer_diameter(sx, sy) or 200.0
        return {
            "geometry": "wafer",
            "confidence": "high",
            **base,
            "inferred_wafer_diameter": diam,
            "suggested_map_type": wafer_map_type_for_diameter(diam),
            "suggested_plot_style": "wafer",
        }
    if coord_unit == "µm" and not has_wafer_meta:
        return {
            "geometry": "2d_grid",
            "confidence": "high",
            **base,
            "suggested_map_type": "2Dmap",
            "suggested_plot_style": "2Dmap",
        }
    if grid_regular and grid_fill_ratio >= 0.90 and max_norm_r >= 1.20 and not has_wafer_meta:
        if nx >= 3 and ny >= 3:
            return {
                "geometry": "2d_grid",
                "confidence": "high",
                **base,
                "suggested_map_type": "2Dmap",
                "suggested_plot_style": "2Dmap",
            }
        if max_r < 20.0 or center_offset_ratio > 1.2:
            return {
                "geometry": "2d_grid",
                "confidence": "medium",
                **base,
                "suggested_map_type": "2Dmap",
                "suggested_plot_style": "2Dmap",
            }
        return {"geometry": "ambiguous", "confidence": "low", **base}
    if grid_regular and grid_fill_ratio >= 0.75 and (max_r < 20.0 or center_offset_ratio > 1.2) and not has_wafer_meta:
        return {
            "geometry": "2d_grid",
            "confidence": "medium",
            **base,
            "suggested_map_type": "2Dmap",
            "suggested_plot_style": "2Dmap",
        }
    if (
        20.0 <= max_r <= 165.0
        and max_r <= 2.2 * max_span
        and grid_fill_ratio < 0.88
        and (max_norm_r <= 1.12 or origin_radial_ratio <= 0.88 or not grid_regular)
    ):
        diam = infer_wafer_diameter(sx, sy)
        return {
            "geometry": "wafer",
            "confidence": "high" if n_sites >= 8 else "medium",
            **base,
            "inferred_wafer_diameter": diam,
            "suggested_map_type": wafer_map_type_for_diameter(diam) if diam is not None else None,
            "suggested_plot_style": "wafer",
        }
    return {"geometry": "ambiguous", "confidence": "low", **base}


def resolve_wafer_map_type(
    map_type: Optional[str],
    x: Any = None,
    y: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Resolve generic wafer or ``'auto'`` ``map_type`` aliases from coordinates and metadata."""
    if map_type is None:
        return None
    raw = str(map_type).strip()
    low = raw.lower()
    if low in _GENERIC_2DMAP_TYPES:
        return "2Dmap"
    if low in _GENERIC_LINE_PROFILE_TYPES:
        return MAP_TYPE_LINE_PROFILE
    if low in _AUTO_MAP_TYPES:
        if x is not None and y is not None:
            cls = classify_spatial_map(x, y, metadata)
            return cls["suggested_map_type"] or "2Dmap"
        return "2Dmap"
    if low in _GENERIC_WAFER_MAP_TYPES:
        if x is not None and y is not None:
            diam = infer_wafer_diameter(x, y)
            if diam is not None:
                return wafer_map_type_for_diameter(diam)
        return "Wafer_300mm"
    return raw


def _expression_references_columns(expr: str, cols: set[str]) -> bool:
    """Return True if a pandas query expression references any identifier in ``cols``."""
    if not cols or not expr:
        return False
    # Strip quoted string literals so values like "Filename == 'Zone_A'" don't trigger.
    stripped = re.sub(r"""(['"])(?:\\.|(?!\1).)*\1""", "", expr)
    tokens = set(re.findall(r"`([^`]+)`", stripped))
    unbackticked = re.sub(r"`[^`]+`", " ", stripped)
    tokens.update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", unbackticked))
    lower_tokens = {t.lower() for t in tokens}
    return any(c.lower() in lower_tokens for c in cols if c)


def infer_wafer_diameter_from_dataframe(
    df: Optional[pd.DataFrame],
    x_col: Optional[str],
    y_col: Optional[str],
    *,
    filters: Optional[Sequence[Any]] = None,
    map_type: Optional[str] = None,
    default: Optional[float] = None,
) -> Optional[float]:
    """Infer wafer diameter from a DataFrame while ignoring spatial-subset filters.

    Filters on wafer-identity columns (e.g. ``Filename == 'wafer4'`` or
    ``Slot == 2``) are applied so multi-wafer tables resolve each wafer's own
    diameter, while filters referencing ``Zone``, ``Quadrant``, ``x_col``, or
    ``y_col`` are skipped so e.g. ``Zone == 'Center'`` does not shrink ``max_r``
    and misclassify a 200 mm wafer as 100 mm.
    """
    if df is not None and x_col and y_col and x_col in df.columns and y_col in df.columns:
        sub = df
        if filters and hasattr(df, "query"):
            spatial_cols = set(_SPATIAL_SUBSET_COLS)
            spatial_cols.add(str(x_col))
            spatial_cols.add(str(y_col))
            for item in filters:
                if isinstance(item, dict):
                    if not item.get("state", True):
                        continue
                    expr = str(item.get("expression", "")).strip()
                elif isinstance(item, str):
                    expr = item.strip()
                else:
                    continue
                if not expr or _expression_references_columns(expr, spatial_cols):
                    continue
                try:
                    from spectroview.ai_features.utils.safe_eval import safe_dataframe_query

                    filtered = safe_dataframe_query(sub, expr)
                except Exception:
                    continue
                if filtered is not None and len(filtered) > 0:
                    sub = filtered

        diam = infer_wafer_diameter(sub[x_col], sub[y_col])
        if diam is not None:
            return diam

    if map_type:
        mtype_diam = wafer_diameter_from_map_type(map_type)
        if mtype_diam is not None:
            return mtype_diam

    return default


def get_wafer_radius(map_type: str) -> float:
    """Wafer radius in mm implied by a map_type string (e.g. 'wafer_300mm')."""
    if "300" in map_type:
        return 150.0
    if "200" in map_type:
        return 100.0
    if "100" in map_type:
        return 50.0
    return 150.0


def build_heatmap_grid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    map_type: str = "2Dmap",
    method: str = "linear",
    grid_size: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D grid from scattered (x, y, z) samples.

    Args:
        x, y, z: 1D arrays of equal length — scattered sample coordinates and values.
        map_type: '2Dmap' uses a fast pivot on the regular grid implied by the
            unique x/y values (no interpolation, matches how raster/2D-map
            acquisitions are naturally laid out). Any other value ('wafer_300mm',
            'wafer_200mm', 'wafer_100mm', ...) is treated as a wafer map: scattered
            points are interpolated onto a `grid_size` x `grid_size` mesh spanning
            the wafer radius implied by `map_type` (see `get_wafer_radius`).
        method: interpolation method passed to `scipy.interpolate.griddata`
            for wafer maps (ignored for '2Dmap').
        grid_size: mesh resolution per axis for wafer maps (ignored for '2Dmap').

    Returns:
        (xi, yi, zi):
          - '2Dmap': xi, yi are 1D arrays of sorted unique coordinates; zi is a
            2D array of shape (len(yi), len(xi)) (NaN where no sample exists).
          - wafer: xi, yi are 1D arrays of length grid_size spanning [-r, r];
            zi is a 2D array of shape (grid_size, grid_size) (NaN outside the
            convex hull of the samples).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    if not is_wafer_map_type(map_type):
        df = pd.DataFrame({"X": x, "Y": y, "Z": z})
        pivot = df.pivot_table(index="Y", columns="X", values="Z", aggfunc="mean")
        xi = pivot.columns.to_numpy(dtype=np.float64)
        yi = pivot.index.to_numpy(dtype=np.float64)
        zi = pivot.to_numpy(dtype=np.float64)
        return xi, yi, zi

    from scipy.interpolate import griddata   # deferred: ~0.6 s of import time
    r = get_wafer_radius(map_type)
    xi = np.linspace(-r, r, grid_size)
    yi = np.linspace(-r, r, grid_size)
    grid_x, grid_y = np.meshgrid(xi, yi)

    valid = ~np.isnan(z)
    if not valid.any():
        zi = np.full_like(grid_x, np.nan)
    else:
        zi = griddata((x[valid], y[valid]), z[valid], (grid_x, grid_y), method=method)

    return xi, yi, zi
