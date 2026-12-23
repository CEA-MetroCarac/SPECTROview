"""Shared helpers for SPECTROview skill CLI scripts."""
from __future__ import annotations

import argparse
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional, Tuple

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

ALLOWED_MAP_TYPES: Tuple[str, ...] = (
    "auto",
    "2Dmap",
    "Line Profile",
    "wafer",
    "Wafer_100mm",
    "Wafer_200mm",
    "Wafer_300mm",
    "wafer_100",
    "wafer_200",
    "wafer_300",
)

_LEGACY_MAP_TYPE_ALIASES: Dict[str, str] = {
    "wafer_100": "Wafer_100mm",
    "wafer_200": "Wafer_200mm",
    "wafer_300": "Wafer_300mm",
}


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


def emit_error(
    error_type: str,
    message: str,
    exit_code: int = 1,
    details: Optional[Dict[str, Any]] = None,
) -> NoReturn:
    """Write a structured error JSON envelope to stdout and exit non-zero."""
    err: Dict[str, Any] = {"type": error_type, "message": message}
    if details:
        err["details"] = details
    out = {"ok": False, "error": err}
    print(json.dumps(json_sanitize(out), indent=2, allow_nan=False))
    sys.exit(exit_code)


class SkillArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass emitting structured JSON error envelopes on CLI parse errors."""

    def error(self, message: str) -> NoReturn:
        emit_error("ArgumentError", message, exit_code=2)


def ensure_parent(path: Path) -> Path:
    """Create parent directories for an explicit output path if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def summary_stats(arr: np.ndarray, decimals: Optional[int] = 6) -> Dict[str, Any]:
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

    def _fmt(v: float) -> float:
        f = float(v)
        return round(f, decimals) if decimals is not None else f

    return {
        "n_finite": n_finite,
        "n_non_finite": n_nan,
        "min": _fmt(np.min(vals)),
        "p5": _fmt(np.percentile(vals, 5)),
        "median": _fmt(np.median(vals)),
        "mean": _fmt(np.mean(vals)),
        "std": _fmt(np.std(vals)),
        "p95": _fmt(np.percentile(vals, 95)),
        "max": _fmt(np.max(vals)),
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


def normalize_and_resolve_map_type(
    requested: Optional[str],
    md: Any = None,
    *,
    existing_ws_map_type: Optional[str] = None,
    preserve_existing_on_auto: bool = False,
) -> str:
    """Resolve canonical SPECTROview map_type ('2Dmap', 'Line Profile', 'Wafer_*mm')."""
    from spectroview.model.spectra.heatmap import (
        METADATA_KEY_MAP_TYPE,
        classify_spatial_map,
        resolve_wafer_map_type,
    )

    raw = (requested or "auto").strip()
    norm = _LEGACY_MAP_TYPE_ALIASES.get(raw.lower(), raw)

    cx = cy = None
    meta = getattr(md, "map_metadata", None) if md is not None else None
    coords = getattr(md, "coords", None) if md is not None else None
    if coords is not None and len(coords) > 0:
        c_arr = np.asarray(coords, dtype=np.float64)
        if c_arr.ndim == 2 and c_arr.shape[1] >= 2:
            cx, cy = c_arr[:, 0], c_arr[:, 1]

    if norm.lower() == "auto":
        if isinstance(meta, dict) and meta.get(METADATA_KEY_MAP_TYPE):
            persisted = str(meta[METADATA_KEY_MAP_TYPE]).strip()
            persisted = _LEGACY_MAP_TYPE_ALIASES.get(persisted.lower(), persisted)
            return resolve_wafer_map_type(persisted, cx, cy, metadata=meta) or "2Dmap"
        if preserve_existing_on_auto and existing_ws_map_type:
            ex = _LEGACY_MAP_TYPE_ALIASES.get(existing_ws_map_type.lower(), existing_ws_map_type)
            if ex != "2Dmap":
                return resolve_wafer_map_type(ex, cx, cy, metadata=meta) or ex
        if cx is not None and cy is not None:
            cls = classify_spatial_map(cx, cy, meta)
            return cls.get("suggested_map_type") or "2Dmap"
        return existing_ws_map_type or "2Dmap"

    return resolve_wafer_map_type(norm, cx, cy, metadata=meta) or "2Dmap"


def load_any_spectral(
    paths: List[Path],
    force_kind: Optional[str] = None,
    map_type: str = "auto",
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
        first_md = ws.store.get_map_data(ws.names[0]) if ws.names else None
        ws.map_type = normalize_and_resolve_map_type(
            map_type,
            first_md,
            existing_ws_map_type=ws.map_type,
            preserve_existing_on_auto=True,
        )
        return "maps", ws

    if first_kind == "map":
        ws = workspace.MapsWorkspace(map_type="2Dmap")
        ws.load_files(paths)
        first_md = ws.store.get_map_data(ws.names[0]) if ws.names else None
        ws.map_type = normalize_and_resolve_map_type(map_type, first_md)
        return "maps", ws

    if first_kind == "spectra":
        ws = workspace.SpectraWorkspace()
        ws.load_files(paths)
        return "spectra", ws

    raise ValueError(f"Input '{paths[0]}' was detected as '{first_kind}', not spectral/map data.")


def auto_linear_baseline_points(x: np.ndarray, y: np.ndarray) -> List[List[float]]:
    """Compute robust endpoint anchor points for a Linear baseline."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim == 2:
        y_arr = np.nanmean(y_arr, axis=0)
    if len(x_arr) < 2 or len(y_arr) < 2:
        raise ValueError("Cannot auto-anchor Linear baseline with fewer than 2 spectral points.")
    order = np.argsort(x_arr)
    xs = x_arr[order]
    ys = y_arr[order]
    edge = min(5, max(1, len(xs) // 20))
    y_left = float(np.nanmedian(ys[:edge]))
    y_right = float(np.nanmedian(ys[-edge:]))
    if not math.isfinite(y_left):
        y_left = float(ys[0]) if math.isfinite(float(ys[0])) else 0.0
    if not math.isfinite(y_right):
        y_right = float(ys[-1]) if math.isfinite(float(ys[-1])) else 0.0
    return [[float(xs[0]), float(xs[-1])], [y_left, y_right]]


def build_baseline_config(
    mode: Optional[str],
    coef: float = 5.0,
    order: int = 3,
    points_arg: Optional[str] = None,
    attached: bool = False,
    sigma: float = 4.0,
    is_subtracted: bool = True,
    x_ref: Optional[np.ndarray] = None,
    y_ref: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Construct a SPECTROview-compatible baseline configuration dictionary.

    When ``mode == 'Linear'`` and *points_arg* is omitted, endpoints are
    auto-anchored immediately if *x_ref*/*y_ref* are supplied, or on demand via
    :func:`materialize_baseline_config`.
    """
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
                or len(parsed[0]) < 2
                or len(parsed[0]) != len(parsed[1])
            ):
                raise ValueError("--baseline-points JSON must be [[x1, x2, ...], [y1, y2, ...]] with >=2 points.")
            cfg["points"] = [[float(v) for v in parsed[0]], [float(v) for v in parsed[1]]]
        else:
            xs = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
            if len(xs) < 2:
                raise ValueError("--baseline-points requires at least 2 anchor X positions.")
            cfg["points"] = [xs, [0.0] * len(xs)]
            cfg["attached"] = True
    elif mode == "Linear":
        cfg["attached"] = True
        if x_ref is not None and y_ref is not None:
            cfg["points"] = auto_linear_baseline_points(x_ref, y_ref)
    elif mode == "Polynomial":
        raise ValueError("Manual baseline mode 'Polynomial' requires --baseline-points.")

    return cfg


def materialize_baseline_config(
    cfg: Optional[Dict[str, Any]],
    x: np.ndarray,
    y: np.ndarray,
    *,
    range_min: Optional[float] = None,
    range_max: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Populate auto-anchored endpoint ``points`` on a ``Linear`` baseline when omitted."""
    if not cfg:
        return None
    out = deepcopy(cfg)
    if out.get("mode") == "Linear" and not out.get("points"):
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        mask = np.ones(len(x_arr), dtype=bool)
        if range_min is not None:
            mask &= x_arr >= float(range_min)
        if range_max is not None:
            mask &= x_arr <= float(range_max)
        if int(np.count_nonzero(mask)) >= 2:
            x_arr = x_arr[mask]
            y_arr = y_arr[..., mask]
        out["points"] = auto_linear_baseline_points(x_arr, y_arr)
        out["attached"] = True
    return out


def apply_x_shift_to_mapdata(md: Any, delta_x: float) -> None:
    """Shift both raw ``x0`` and processed ``x`` consistently with VMWorkspaceSpectra.

    WorkspaceIO persists ``x0`` + ``xcorrection_value`` and reconstructs ``x``
    from ``x0`` on load (and ``set_fit_model`` resets ``x`` from ``x0``), so
    both arrays must shift together to preserve calibration across saves/fits.
    """
    shift = float(delta_x)
    if shift == 0.0:
        return
    md.x0 = md.x0 + shift
    if md.x is not None:
        md.x = md.x + shift
    else:
        md.x = md.x0.copy()
    if md.Y is None and md.Y0 is not None:
        md.Y = md.Y0.copy()
    if getattr(md, "range_min", None) is not None:
        md.range_min = float(md.range_min) + shift
    if getattr(md, "range_max", None) is not None:
        md.range_max = float(md.range_max) + shift
    md.xcorrection_value = float(getattr(md, "xcorrection_value", 0.0) or 0.0) + shift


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


def load_fit_model_any(arg: str, labels: Optional[List[str]] = None) -> Dict[str, Any]:
    """Load a fit_model from GUI {'0': {...}}, MCP {'peak_models': ...}, or peak-list JSON."""
    from spectroview.api import fitting
    from spectroview.fit_engine.models import BATCHED_MODELS

    p = Path(arg)
    raw = p.read_text(encoding="utf-8") if p.is_file() else arg
    parsed = json.loads(raw)

    if isinstance(parsed, dict) and "0" in parsed and isinstance(parsed["0"], dict) and "peak_models" in parsed["0"]:
        fm = deepcopy(parsed["0"])
    elif isinstance(parsed, dict) and "peak_models" in parsed:
        fm = deepcopy(parsed)
    elif isinstance(parsed, list):
        for i, pk in enumerate(parsed):
            m_name = pk.get("model") if isinstance(pk, dict) else None
            if m_name not in BATCHED_MODELS:
                raise ValueError(
                    f"Peak {i} has unsupported model '{m_name}'. Allowed: {sorted(BATCHED_MODELS)}."
                )
        fm = fitting.build_fit_model(parsed)
    else:
        raise ValueError(
            "Fit model input must be a GUI template ({'0': ...}), a fit_model dict ({'peak_models': ...}), "
            "a JSON list of peak dicts, or a valid JSON file path."
        )

    if not fm.get("peak_models"):
        raise ValueError("Fit model contains 0 peak_models.")

    for idx_key, entry in fm.get("peak_models", {}).items():
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"Peak '{idx_key}' has an empty model specification.")
        for m_name in entry.keys():
            if m_name not in BATCHED_MODELS:
                raise ValueError(
                    f"Peak '{idx_key}' uses unsupported model '{m_name}'. Allowed: {sorted(BATCHED_MODELS)}."
                )

    ensure_peak_labels(fm, labels)
    return fm


def detect_si_calibration_hint(
    peaks: List[Dict[str, Any]],
    x_min: float,
    x_max: float,
    xcorrection_value: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """Return a calibration hint when an uncalibrated Si peak (~520.7 cm^-1) appears shifted."""
    if abs(float(xcorrection_value or 0.0)) > 1e-9 or x_min > 508.0 or x_max < 533.0:
        return None
    candidates = []
    for p in peaks:
        x0 = float(p.get("x0", p.get("x", 0.0)))
        fwhm = float(p.get("fwhm_est", p.get("suggested_fwhm", 0.0)))
        snr = p.get("snr", p.get("snr_estimate"))
        if 508.0 <= x0 <= 533.0 and fwhm <= 25.0 and (snr is None or float(snr) >= 15.0):
            candidates.append(p)
    if not candidates:
        return None
    best = max(candidates, key=lambda item: float(item.get("prominence", 0.0)))
    x_det = round(float(best.get("x0", best.get("x"))), 4)
    shift = round(x_det - 520.7, 4)
    if 1.0 <= abs(shift) <= 12.5:
        return {
            "detected_si_x0": x_det,
            "reference_si_x0": 520.7,
            "shift_cm1": shift,
            "recommended_x_shift": round(-shift, 4),
            "note": (
                "Possible uncalibrated Si Raman peak (~520.7 cm^-1); "
                "apply Si calibration if the sample is on a Si substrate."
            ),
        }
    return None


def merge_existing_preprocessing(
    md: Any,
    fit_model: Dict[str, Any],
    range_min: Optional[float] = None,
    range_max: Optional[float] = None,
    baseline_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Embed range crop and baseline into fit_model without wiping existing workspace preprocessing."""
    merged = deepcopy(fit_model)

    eff_min = float(range_min) if range_min is not None else merged.get("range_min")
    if eff_min is None and getattr(md, "range_min", None) is not None:
        eff_min = float(md.range_min)
    if eff_min is not None:
        merged["range_min"] = float(eff_min)

    eff_max = float(range_max) if range_max is not None else merged.get("range_max")
    if eff_max is None and getattr(md, "range_max", None) is not None:
        eff_max = float(md.range_max)
    if eff_max is not None:
        merged["range_max"] = float(eff_max)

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

    if merged.get("baseline") and md is not None:
        merged["baseline"] = materialize_baseline_config(
            merged["baseline"],
            md.x0,
            md.Y0,
            range_min=merged.get("range_min"),
            range_max=merged.get("range_max"),
        )

    return merged
