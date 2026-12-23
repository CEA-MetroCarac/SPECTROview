"""Shared helpers for the spectroview-spectroscopy skill CLI scripts."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def ensure_repo_on_sys_path() -> Optional[Path]:
    """Prepend enclosing SPECTROview repo root to sys.path when run from a checkout."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "spectroview" / "__init__.py").is_file():
            repo_str = str(parent)
            if not sys.path or sys.path[0] != repo_str:
                sys.path[:] = [p for p in sys.path if p != repo_str]
                sys.path.insert(0, repo_str)
            return parent
    return None


ensure_repo_on_sys_path()


def json_sanitize(obj: Any) -> Any:
    """Recursively convert numpy/Path/non-finite values into strict JSON-safe types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [json_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_sanitize(v) for v in obj]
    return str(obj)


def emit_ok(payload: Dict[str, Any]) -> None:
    """Write a success JSON envelope to stdout and exit 0."""
    out = {"ok": True, **payload}
    print(json.dumps(json_sanitize(out), indent=2, allow_nan=False))


def emit_error(error_type: str, message: str, exit_code: int = 1, details: Optional[Dict[str, Any]] = None) -> None:
    """Write a structured error JSON envelope to stdout and exit non-zero."""
    err: Dict[str, Any] = {"type": error_type, "message": message}
    if details:
        err["details"] = details
    out = {"ok": False, "error": err}
    print(json.dumps(json_sanitize(out), indent=2, allow_nan=False))
    sys.exit(exit_code)


def ensure_parent(path: Path) -> Path:
    """Create parent directories for an explicit output path if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def summary_stats(arr: np.ndarray) -> Dict[str, Any]:
    """Compute finite summary statistics for a 1D/ND numeric array."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    finite_mask = np.isfinite(a)
    n_finite = int(np.count_nonzero(finite_mask))
    n_nan = int(a.size - n_finite)
    if n_finite == 0:
        return {
            "n_finite": 0,
            "n_non_finite": n_nan,
            "min": None,
            "p5": None,
            "median": None,
            "mean": None,
            "std": None,
            "p95": None,
            "max": None,
        }
    vals = a[finite_mask]
    return {
        "n_finite": n_finite,
        "n_non_finite": n_nan,
        "min": float(np.min(vals)),
        "p5": float(np.percentile(vals, 5)),
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
    }


def detect_input_kind(path: Path) -> str:
    """Detect whether *path* is spectra, map, workspace, or tabular dataset."""
    from spectroview.model.io.m_io import detect_file_type

    ext = path.suffix.lower()
    if ext == ".spectra":
        return "spectra_workspace"
    if ext == ".maps":
        return "maps_workspace"
    if ext in (".xlsx", ".xls"):
        return "dataset"
    detected = detect_file_type(path)
    if detected == "dataframe":
        return "dataset"
    return detected


def load_any_spectral(
    paths: List[Path],
    force_kind: Optional[str] = None,
    map_type: str = "2Dmap",
) -> Tuple[str, Any]:
    """Load one or more files or a workspace into SpectraWorkspace or MapsWorkspace."""
    from spectroview.api import workspace

    if not paths:
        raise ValueError("No input paths provided.")

    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")

    if force_kind in (None, "auto"):
        first_kind = detect_input_kind(paths[0])
    elif force_kind == "map":
        first_kind = "maps_workspace" if paths[0].suffix.lower() == ".maps" else "map"
    elif force_kind == "spectra":
        first_kind = "spectra_workspace" if paths[0].suffix.lower() == ".spectra" else "spectra"
    else:
        raise ValueError(f"Unsupported --kind '{force_kind}'.")

    if first_kind == "spectra_workspace":
        if len(paths) > 1:
            raise ValueError("Pass only one .spectra workspace file at a time.")
        return "spectra", workspace.SpectraWorkspace.load(paths[0])

    if first_kind == "maps_workspace":
        if len(paths) > 1:
            raise ValueError("Pass only one .maps workspace file at a time.")
        ws = workspace.MapsWorkspace.load(paths[0])
        if map_type and map_type != "2Dmap":
            ws.map_type = map_type
        return "maps", ws

    if first_kind == "map":
        ws = workspace.MapsWorkspace(map_type=map_type)
        ws.load_files(paths)
        return "maps", ws

    if first_kind == "spectra":
        ws = workspace.SpectraWorkspace()
        ws.load_files(paths)
        return "spectra", ws

    raise ValueError(f"Input '{paths[0]}' was detected as '{first_kind}', not spectral/map data.")


def build_baseline_config(
    mode: Optional[str],
    coef: float = 5.0,
    order: int = 3,
    points_arg: Optional[str] = None,
    attached: bool = False,
    sigma: float = 4.0,
    is_subtracted: bool = True,
) -> Optional[Dict[str, Any]]:
    """Construct a SPECTROview-compatible baseline configuration dictionary."""
    if not mode:
        return None

    cfg: Dict[str, Any] = {
        "mode": mode,
        "coef": float(coef),
        "order_max": int(order),
        "sigma": float(sigma),
        "attached": bool(attached),
        "is_subtracted": bool(is_subtracted),
    }

    if points_arg is not None:
        raw = points_arg.strip()
        if raw.startswith("["):
            parsed = json.loads(raw)
            if (
                not isinstance(parsed, list)
                or len(parsed) != 2
                or not isinstance(parsed[0], list)
                or not isinstance(parsed[1], list)
            ):
                raise ValueError("--baseline-points JSON must be [[x1, ...], [y1, ...]].")
            cfg["points"] = [[float(v) for v in parsed[0]], [float(v) for v in parsed[1]]]
        else:
            xs = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
            cfg["points"] = [xs, [0.0] * len(xs)]
            cfg["attached"] = True
    elif mode in ("Linear", "Polynomial"):
        raise ValueError(f"Manual baseline mode '{mode}' requires --baseline-points.")

    return cfg


def ensure_peak_labels(fit_model: Dict[str, Any], labels: Optional[List[str]] = None) -> List[str]:
    """Ensure fit_model['peak_labels'] is populated with one label per peak."""
    n_peaks = len(fit_model.get("peak_models", {}))
    if labels:
        cleaned = [lbl.strip() for lbl in labels if lbl.strip()]
        if len(cleaned) != n_peaks:
            raise ValueError(
                f"Provided {len(cleaned)} peak label(s) for {n_peaks} peak(s); counts must match."
            )
        fit_model["peak_labels"] = cleaned
        return cleaned

    existing = fit_model.get("peak_labels")
    if isinstance(existing, list) and len(existing) == n_peaks and all(existing):
        return [str(v) for v in existing]

    default_labels = [f"P{i + 1}" for i in range(n_peaks)]
    fit_model["peak_labels"] = default_labels
    return default_labels


def merge_existing_preprocessing(
    md: Any,
    fit_model: Dict[str, Any],
    range_min: Optional[float] = None,
    range_max: Optional[float] = None,
    baseline_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Embed range crop and baseline into fit_model without wiping existing workspace preprocessing."""
    from copy import deepcopy

    merged = deepcopy(fit_model)

    if range_min is not None:
        merged["range_min"] = float(range_min)
    elif merged.get("range_min") is None and getattr(md, "range_min", None) is not None:
        merged["range_min"] = float(md.range_min)

    if range_max is not None:
        merged["range_max"] = float(range_max)
    elif merged.get("range_max") is None and getattr(md, "range_max", None) is not None:
        merged["range_max"] = float(md.range_max)

    if baseline_cfg is not None:
        bl = deepcopy(baseline_cfg)
        bl.setdefault("is_subtracted", True)
        merged["baseline"] = bl
    elif not merged.get("baseline") and getattr(md, "baseline_config", None):
        is_sub = getattr(md, "is_baseline_subtracted", False)
        sub_flag = bool(is_sub.any()) if isinstance(is_sub, np.ndarray) else bool(is_sub)
        if sub_flag:
            bl = deepcopy(md.baseline_config)
            bl["is_subtracted"] = True
            merged["baseline"] = bl

    return merged
