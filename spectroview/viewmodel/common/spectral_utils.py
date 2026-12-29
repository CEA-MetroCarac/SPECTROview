"""Pure spectral, coordinate, fit-model, and metadata helpers for ViewModels."""

from __future__ import annotations

from copy import deepcopy
import warnings

import numpy as np

from spectroview.i18n import tr


def closest_index(array, value):
    """Return index of the element in *array* closest to *value* (NaN-safe)."""
    diff = np.abs(array - value)
    if np.isnan(diff).any():
        try:
            return int(np.nanargmin(diff))
        except ValueError:
            return 0
    return int(diff.argmin())


def interp_monotonic_1d(x_target, x_src, y_src):
    """1D linear interpolation supporting both ascending and descending x_src."""
    x_s = np.asarray(x_src, dtype=float)
    y_s = np.asarray(y_src, dtype=float)
    if len(x_s) > 1 and x_s[0] > x_s[-1]:
        return np.interp(x_target, x_s[::-1], y_s[::-1])
    return np.interp(x_target, x_s, y_s)


def _align_spectra_matrix(
    x, Y
) -> tuple[np.ndarray | None, np.ndarray | None, int, str | None]:
    """Validate and align uniform 2D tensors or lists of 1D spectra into a matrix.

    Handles reversed X-axis storage order without mutating input arrays.
    Returns ``(x_ref, Y_mat, count, error_code)``.
    """
    if x is None or Y is None:
        return None, None, 0, "empty"

    if not isinstance(x, (list, tuple)) and not isinstance(Y, (list, tuple)):
        x_arr = np.asarray(x, dtype=np.float64)
        Y_arr = np.asarray(Y)
        if (Y_arr.ndim == 1 and Y_arr.size == 0) or (
            Y_arr.ndim == 2 and Y_arr.shape[0] == 0
        ):
            return None, None, 0, "empty"
        if (
            x_arr.ndim != 1
            or x_arr.size == 0
            or Y_arr.ndim != 2
            or Y_arr.shape[1] != x_arr.size
        ):
            n = int(Y_arr.shape[0]) if Y_arr.ndim >= 1 else 0
            return None, None, n, "incompatible_dimensions"
        if not np.all(np.isfinite(x_arr)):
            return None, None, int(Y_arr.shape[0]), "incompatible_axes"
        return x_arr.copy(), np.asarray(Y_arr, dtype=np.float64), int(Y_arr.shape[0]), None

    y_seq = list(Y) if isinstance(Y, (list, tuple)) else list(np.asarray(Y))
    n_specs = len(y_seq)
    if n_specs == 0:
        return None, None, 0, "empty"
    if isinstance(x, (list, tuple)) and len(x) != n_specs:
        return None, None, n_specs, "incompatible_dimensions"

    x_ref = np.asarray(x[0] if isinstance(x, (list, tuple)) else x, dtype=np.float64)
    y0 = np.asarray(y_seq[0], dtype=np.float64)
    if x_ref.ndim != 1 or y0.ndim != 1 or x_ref.size == 0 or x_ref.size != y0.size:
        return None, None, n_specs, "incompatible_dimensions"
    if not np.all(np.isfinite(x_ref)):
        return None, None, n_specs, "incompatible_axes"
    if n_specs == 1:
        if not np.any(np.isfinite(y0)):
            return None, None, 1, "incompatible_dimensions"
        return x_ref.copy(), y0.reshape(1, -1).copy(), 1, None

    if x_ref.size >= 2:
        diffs = np.abs(np.diff(x_ref))
        pos_diffs = diffs[diffs > 0]
        med_step = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
        atol = max(1e-7, 0.05 * med_step)
    else:
        atol = 1e-5
    rtol = 1e-5

    aligned_ys = [y0]
    for i in range(1, n_specs):
        xi = np.asarray(x[i] if isinstance(x, (list, tuple)) else x, dtype=np.float64)
        yi = np.asarray(y_seq[i], dtype=np.float64)
        if xi.ndim != 1 or yi.ndim != 1 or xi.size != yi.size or xi.size != x_ref.size:
            return None, None, n_specs, "incompatible_dimensions"
        if not np.all(np.isfinite(xi)):
            return None, None, n_specs, "incompatible_axes"
        if np.allclose(xi, x_ref, rtol=rtol, atol=atol):
            aligned_ys.append(yi)
        elif x_ref.size >= 2 and np.allclose(xi[::-1], x_ref, rtol=rtol, atol=atol):
            aligned_ys.append(yi[::-1])
        else:
            return None, None, n_specs, "incompatible_axes"

    return x_ref.copy(), np.vstack(aligned_ys), n_specs, None


def _nan_safe_reduce_mean(
    Y_mat: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Return ``(y_avg, had_nan)`` across axis 0 with RuntimeWarnings suppressed."""
    y_avg = np.mean(Y_mat, axis=0, dtype=np.float64)
    had_nan = bool(np.isnan(y_avg).any())
    if had_nan:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            y_avg = np.nanmean(Y_mat, axis=0, dtype=np.float64)
    return np.asarray(y_avg, dtype=np.float64), had_nan


def compute_average_spectrum_minmax(
    x, Y
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    int,
    str | None,
]:
    """Compute point-by-point arithmetic mean, min, and max of selected spectra.

    Supports both uniform 2D tensors (``Maps`` workspace) and lists of 1D
    spectra (``Spectra`` workspace), including reversed X-axis storage order.
    Always returns fresh float64 copies so source arrays are never mutated.

    Returns ``(x_avg, y_avg, y_min, y_max, count, error_code)`` where
    ``error_code`` is ``None`` on success or one of ``"empty"``,
    ``"incompatible_dimensions"``, or ``"incompatible_axes"``.
    """
    x_ref, Y_mat, n_specs, err = _align_spectra_matrix(x, Y)
    if err is not None or x_ref is None or Y_mat is None:
        return None, None, None, None, n_specs, err

    y_avg, had_nan = _nan_safe_reduce_mean(Y_mat)
    if not np.any(np.isfinite(y_avg)):
        return None, None, None, None, n_specs, "incompatible_dimensions"
    if had_nan:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            y_min = np.nanmin(Y_mat, axis=0)
            y_max = np.nanmax(Y_mat, axis=0)
    else:
        y_min = np.min(Y_mat, axis=0)
        y_max = np.max(Y_mat, axis=0)
    y_min = np.asarray(y_min, dtype=np.float64)
    y_max = np.asarray(y_max, dtype=np.float64)
    y_min = np.where(np.isfinite(y_avg) & ~np.isfinite(y_min), y_avg, y_min)
    y_max = np.where(np.isfinite(y_avg) & ~np.isfinite(y_max), y_avg, y_max)
    return x_ref, y_avg, y_min, y_max, n_specs, None


def compute_average_spectrum_stats(
    x, Y
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int, str | None]:
    """Compute point-by-point arithmetic mean and std (ddof=0) of selected spectra.

    Supports both uniform 2D tensors (``Maps`` workspace) and lists of 1D
    spectra (``Spectra`` workspace), including reversed X-axis storage order.
    Always returns fresh float64 copies so source arrays are never mutated.

    Returns ``(x_avg, y_avg, y_std, count, error_code)`` where ``error_code`` is
    ``None`` on success or one of ``"empty"``, ``"incompatible_dimensions"``,
    or ``"incompatible_axes"``.
    """
    x_ref, Y_mat, n_specs, err = _align_spectra_matrix(x, Y)
    if err is not None or x_ref is None or Y_mat is None:
        return None, None, None, n_specs, err

    y_avg, had_nan = _nan_safe_reduce_mean(Y_mat)
    if not np.any(np.isfinite(y_avg)):
        return None, None, None, n_specs, "incompatible_dimensions"
    if had_nan:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            y_std = np.nanstd(Y_mat, axis=0, dtype=np.float64)
    else:
        y_std = np.std(Y_mat, axis=0, dtype=np.float64)
    y_std = np.asarray(y_std, dtype=np.float64)
    y_std = np.where(np.isfinite(y_avg) & ~np.isfinite(y_std), 0.0, y_std)
    return x_ref, y_avg, y_std, n_specs, None


def compute_average_spectrum(
    x, Y
) -> tuple[np.ndarray | None, np.ndarray | None, int, str | None]:
    """Compute the point-by-point arithmetic mean of selected spectra."""
    x_ref, Y_mat, n_specs, err = _align_spectra_matrix(x, Y)
    if err is not None or x_ref is None or Y_mat is None:
        return None, None, n_specs, err

    y_avg, _had_nan = _nan_safe_reduce_mean(Y_mat)
    if not np.any(np.isfinite(y_avg)):
        return None, None, n_specs, "incompatible_dimensions"
    return x_ref, y_avg, n_specs, None


def erase_cosmic_ray_region(
    x_arr,
    y_arr,
    x0: float,
    x1: float,
    *,
    log_positive: bool = False,
    rng=None,
) -> np.ndarray | None:
    """Interpolate across a cosmic-ray spike in ``[x0, x1]`` with baseline noise matching.

    Handles interior spikes (linear interpolation between the nearest unmasked
    left/right neighbors), boundary spikes touching index ``0`` or ``N - 1``
    (clamped to the nearest clean interior neighbor rather than the spike),
    and sub-sample narrow clicks inside the spectral domain.

    Returns a modified float64 copy of ``y_arr``, or ``None`` if ``[x0, x1]``
    falls outside the spectral range or masks the entire spectrum.
    """
    x = np.asarray(x_arr, dtype=float)
    y_src = np.asarray(y_arr, dtype=float)
    if x.ndim != 1 or y_src.ndim != 1 or len(x) < 2 or len(x) != len(y_src):
        return None

    lo, hi = (float(x0), float(x1)) if x0 <= x1 else (float(x1), float(x0))
    x_min, x_max = float(np.min(x)), float(np.max(x))
    if hi < x_min or lo > x_max:
        return None

    mask = (x >= lo) & (x <= hi)
    if not mask.any():
        idx = closest_index(x, 0.5 * (lo + hi))
        mask[idx] = True

    if mask.all():
        return None

    valid_indices = np.where(~mask)[0]
    erase_indices = np.where(mask)[0]
    left_candidates = valid_indices[valid_indices < erase_indices[0]]
    right_candidates = valid_indices[valid_indices > erase_indices[-1]]

    if len(left_candidates) > 0 and len(right_candidates) > 0:
        i_left = int(left_candidates[-1])
        i_right = int(right_candidates[0])
        x_left, y_left = x[i_left], y_src[i_left]
        x_right, y_right = x[i_right], y_src[i_right]
        if x_right != x_left:
            slope = (y_right - y_left) / (x_right - x_left)
            y_interp = y_left + slope * (x[mask] - x_left)
        else:
            y_interp = np.full(int(mask.sum()), 0.5 * (y_left + y_right), dtype=float)
    elif len(right_candidates) > 0:
        i_right = int(right_candidates[0])
        y_interp = np.full(int(mask.sum()), y_src[i_right], dtype=float)
    else:
        i_left = int(left_candidates[-1])
        y_interp = np.full(int(mask.sum()), y_src[i_left], dtype=float)

    y_out = y_src.copy()
    y_out[mask] = y_interp

    # Estimate baseline shot noise from 2nd differences (cancels linear slopes & spikes)
    if int(valid_indices.size) >= 10 and len(y_out) >= 3:
        diffs2 = np.diff(y_out, n=2)
        valid_d2 = (~mask[:-2]) & (~mask[1:-1]) & (~mask[2:])
        sample_d2 = diffs2[valid_d2] if int(valid_d2.sum()) >= 6 else diffs2
        med_diff = np.median(sample_d2)
        mad = np.median(np.abs(sample_d2 - med_diff))
        noise_sigma = float(mad / (0.6745 * np.sqrt(6.0)))
    else:
        noise_sigma = 0.0

    if noise_sigma > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        y_noisy = y_interp + gen.normal(0.0, noise_sigma, size=y_interp.shape)
        if log_positive:
            pos_mask = y_interp > 0.0
            if np.any(pos_mask):
                floor = np.maximum(0.1 * y_interp[pos_mask], 1e-12)
                y_noisy[pos_mask] = np.maximum(y_noisy[pos_mask], floor)
        y_out[mask] = y_noisy

    return y_out


def parse_coords_from_fname(fname: str) -> tuple[float, float] | None:
    """Parse (x, y) spatial coordinates from a map spectrum fname.

    Spectra are named ``"{map_name}_({x}, {y})"`` (see
    ``VMWorkspaceMaps._extract_spectra_from_map``). Returns the coordinates as a
    float tuple, or None if the fname carries no parseable ``(x, y)`` suffix.
    """
    if "(" not in fname or ")" not in fname:
        return None
    coords_str = fname[fname.rfind("(") + 1 : fname.rfind(")")]
    try:
        x_str, y_str = coords_str.split(",")
        return (float(x_str.strip()), float(y_str.strip()))
    except (ValueError, AttributeError):
        return None


def fano_display_amplitude(internal_ampli, q):
    """Convert a Fano peak's internal fit amplitude to its displayed peak height.

    The Fano lineshape's 'ampli' fit parameter scales the whole curve rather
    than the peak height directly (see fit_engine/models.py's batched_fano);
    the actual maximum intensity is ampli * (q**2 + 1). Used wherever the UI
    shows or edits a Fano peak's amplitude as an intuitive peak height
    instead of the raw fit parameter.
    """
    return internal_ampli * (q ** 2 + 1)


def fano_internal_amplitude(display_ampli, q):
    """Inverse of fano_display_amplitude(): displayed peak height -> internal fit amplitude."""
    return display_ampli / (q ** 2 + 1)


def build_clean_fit_model(fit_model):
    """Build a clean, consistently ordered fit model dict for serialization.

    Key order: fit_params, range_min, range_max, baseline, peak_labels, peak_models.
    Also rounds float values in fit_params to avoid QSettings float32 precision artifacts
    (e.g. 9.999999747378752e-06 -> 1e-05).
    """
    fit_params = fit_model.get("fit_params", {})
    if fit_params:
        cleaned_params = {}
        for k, v in fit_params.items():
            cleaned_params[k] = float(f"{v:.6g}") if isinstance(v, float) else v
        fit_params = cleaned_params

    baseline = fit_model.get("baseline")
    if baseline and isinstance(baseline, dict):
        baseline = deepcopy(baseline)
        baseline.pop("y_eval", None)
        if baseline.get("mode") == "Linear":
            baseline.pop("coef", None)
            baseline.pop("order_max", None)

    return {
        "fit_params": fit_params,
        "range_min": fit_model.get("range_min"),
        "range_max": fit_model.get("range_max"),
        "baseline": baseline,
        "peak_labels": fit_model.get("peak_labels", []),
        "peak_models": fit_model.get("peak_models", {}),
    }


def _clean_metadata_value(val):
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in ("", "unknown", "none", "nan", "n/a", "null"):
        return None
    return s


def extract_primary_metadata(metadata: dict | object | None) -> dict[str, str]:
    """Extract standard acquisition metadata fields from a dictionary or spectrum object.

    Returns a dict with keys:
    - 'Laser Wavelength'
    - 'Laser Power'
    - 'Exposure Time'
    - 'Accumulation'
    - 'Objective'

    Missing or unavailable values are gracefully represented as 'N/A'.
    """
    if metadata is None:
        raw_meta = {}
    elif isinstance(metadata, dict):
        raw_meta = metadata
    elif hasattr(metadata, "metadata") and isinstance(metadata.metadata, dict):
        raw_meta = metadata.metadata
    elif hasattr(metadata, "map_metadata") and isinstance(metadata.map_metadata, dict):
        raw_meta = metadata.map_metadata
    else:
        raw_meta = {}

    def get_first_match(candidate_keys):
        for k in candidate_keys:
            if k in raw_meta:
                v = _clean_metadata_value(raw_meta[k])
                if v is not None:
                    return k, v
        lower_map = {k.lower(): (k, v) for k, v in raw_meta.items()}
        for k in candidate_keys:
            lk = k.lower()
            if lk in lower_map:
                orig_k, orig_v = lower_map[lk]
                v = _clean_metadata_value(orig_v)
                if v is not None:
                    return orig_k, v
        return None, None

    # 1. Laser Wavelength
    k, v = get_first_match([
        "Laser Wavelength (nm)", "Laser Wavelength", "laser_wavelength",
        "EXCIT_LINE", "EXCIT LINE", "Wavelength (nm)", "Wavelength",
    ])
    if v:
        wavelength = v if v.lower().endswith("nm") else f"{v} nm"
    else:
        wavelength = "N/A"

    # 2. Laser Power
    k, v = get_first_match([
        "Laser Power (%)", "Laser Power (mW)", "Laser Power", "laser_power",
        "ND FILTER", "Power (%)", "Power (mW)", "Power", "POWER",
    ])
    if v:
        has_unit = "%" in v or "mw" in v.lower() or "w" in v.lower()
        if ("(%)" in (k or "") or "%" in (k or "")) and not has_unit:
            power = f"{v} %"
        elif "(mw)" in (k or "").lower() and not has_unit:
            power = f"{v} mW"
        else:
            power = v
    else:
        power = "N/A"

    # 3. Exposure Time
    k, v = get_first_match([
        "Exposure Time (s)", "Exposure Time", "exposure_time",
        "ACQ. TIME (S)", "Acquisition Time (s)", "Acquisition Time",
        "TIME", "TIME (S)", "ACQ. TIME", "ACQ TIME", "EXP TIME", "EXPOSURE TIME",
    ])
    if v:
        exposure = v if (v.lower().endswith("s") or v.lower().endswith("sec")) else f"{v} s"
    else:
        exposure = "N/A"

    # 4. Accumulation
    k, v = get_first_match([
        "Accumulations", "Accumulation", "accumulation_count", "ACCUMULATIONS",
        "ACCUM", "ACC", "NB ACCUM",
    ])
    accum = v if v else "N/A"

    # 5. Objective
    k, v = get_first_match([
        "Objective Used", "Objective", "objective_name", "OBJECTIV", "OBJECTIVE",
    ])
    obj = v if v else "N/A"

    return {
        "Laser Wavelength": wavelength,
        "Laser Power": power,
        "Exposure Time": exposure,
        "Accumulation": accum,
        "Objective": obj,
    }


def format_metadata_tooltip(metadata: dict | object | None) -> str:
    """Format primary metadata into a compact HTML tooltip."""
    fields = extract_primary_metadata(metadata)
    lines = [
        f"<b>{tr('Metadata')}</b>",
        f"• {tr('Laser Wavelength')}: {fields['Laser Wavelength']}",
        f"• {tr('Laser Power')}: {fields['Laser Power']}",
        f"• {tr('Exposure Time')}: {fields['Exposure Time']}",
        f"• {tr('Accumulation')}: {fields['Accumulation']}",
        f"• {tr('Objective')}: {fields['Objective']}",
    ]
    return "<br>".join(lines)
