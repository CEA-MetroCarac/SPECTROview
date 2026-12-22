"""Pure-function 2D heatmap grid construction.

Extracted so both the GUI's map viewer (spectroview/view/components/
map_viewer/) and the headless API (spectroview.api.workspace.MapsWorkspace)
can build the exact same grid from scattered (x, y, z) samples without
depending on Qt.
"""
from __future__ import annotations

import re
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


STANDARD_WAFER_DIAMETERS: Tuple[float, ...] = (100.0, 200.0, 300.0)
_WAFER_RIM_TOLERANCE_RATIO: float = 0.04
_GENERIC_WAFER_MAP_TYPES = frozenset({"wafer", "wafer_auto", "auto_wafer"})
_WAFER_MM_RE = re.compile(r"wafer[_-]?(\d+)\s*mm", re.IGNORECASE)
_SPATIAL_SUBSET_COLS = frozenset({"zone", "quadrant"})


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
    if not raw or raw.lower() == "2dmap":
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


def resolve_wafer_map_type(
    map_type: Optional[str],
    x: Any = None,
    y: Any = None,
) -> Optional[str]:
    """Resolve generic wafer ``map_type`` aliases (e.g. ``'wafer'``) from coordinates."""
    if map_type is None:
        return None
    raw = str(map_type).strip()
    if raw.lower() in _GENERIC_WAFER_MAP_TYPES:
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
                    filtered = sub.query(expr)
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

    if map_type == "2Dmap":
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
