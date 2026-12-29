import numpy as np


class BaselineEvaluationError(RuntimeError):
    """Raised when an automatic baseline method cannot be evaluated."""


def _evaluation_error(mode: str, exc: Exception) -> BaselineEvaluationError:
    if isinstance(exc, ImportError):
        detail = (
            "the required 'pybaselines' package is not installed correctly"
        )
    else:
        detail = str(exc) or exc.__class__.__name__
    return BaselineEvaluationError(
        f"Automatic baseline method '{mode}' failed: {detail}."
    )


_INTERNAL_METHODS = {
    None: {'label': 'None', 'use_points': False}, 
    'Linear': {'label': 'Linear Interpolation', 'use_points': True, 'sigma_kwarg': 'sigma', 'category': 'Manual'}, 
    'Polynomial': {'label': 'Polynomial Fit', 'use_points': True, 'order_kwarg': 'order_max', 'sigma_kwarg': 'sigma', 'category': 'Manual'},
    'arpls': {'label': 'arPLS ⭐', 'coef_kwarg': 'smoothing_factor', 'use_points': False, 'category': 'Whittaker', 'help': 'Asymmetrically Reweighted PLS.'}
}

_PYBASELINES_WHITELIST = {
    'airpls': {'label': 'airPLS', 'category': 'Whittaker', 'coef_kwarg': 'lam', 'help': 'Adaptive Iterative PLS. Excellent for varying noise levels.'}, 
    'asls': {'label': 'AsLS', 'category': 'Whittaker', 'coef_kwarg': 'lam', 'help': 'Asymmetric Least Squares. The classic algorithm.'}, 
    'modpoly': {'label': 'ModPoly', 'category': 'Polynomial', 'order_kwarg': 'poly_order', 'help': 'Modified Polynomial. Good for simple baselines.'}
}

def get_baseline_method_meta(mode: str) -> dict:
    if mode in _INTERNAL_METHODS:
        return _INTERNAL_METHODS[mode]
    if mode in _PYBASELINES_WHITELIST:
        return _PYBASELINES_WHITELIST[mode]
    return {}

def eval_baseline(x: np.ndarray, y: np.ndarray, config: dict) -> np.ndarray:
    """Evaluate baseline curve for a single spectrum."""
    mode = config.get("mode")
    if not mode:
        return np.zeros_like(x)
        
    attached = config.get("attached", False)
    points = config.get("points", [[], []])
    
    if mode == "Linear":
        bl_points_x = np.array(points[0])
        if len(bl_points_x) == 0:
            return np.zeros_like(x)
            
        bl_point_indices = np.array([np.argmin(np.abs(x - xp)) for xp in bl_points_x])
        
        if attached:
            y_at_points = y[bl_point_indices]
            sigma = config.get("sigma", 4)
            if sigma > 0:
                from scipy.ndimage import gaussian_filter1d
                y_smooth = gaussian_filter1d(y, sigma=sigma)
                y_at_points = y_smooth[bl_point_indices]
        else:
            y_at_points = np.array(points[1])
            
        if len(bl_point_indices) == 1:
            return y_at_points[0] * np.ones_like(x)
        else:
            pts_x = x[bl_point_indices]
            if len(pts_x) == len(x) and set(pts_x.tolist()).issubset(set(x.tolist())):
                d = dict(zip(pts_x, y_at_points))
                return np.array([d[xi] for xi in x])
            else:
                return _interp_linear_extrap(x, pts_x, y_at_points)


                
    elif mode == "Polynomial":
        bl_points_x = np.array(points[0])
        if len(bl_points_x) == 0:
            return np.zeros_like(x)
            
        bl_point_indices = np.array([np.argmin(np.abs(x - xp)) for xp in bl_points_x])
        
        if attached:
            y_at_points = y[bl_point_indices]
            sigma = config.get("sigma", 4)
            if sigma > 0:
                from scipy.ndimage import gaussian_filter1d
                y_smooth = gaussian_filter1d(y, sigma=sigma)
                y_at_points = y_smooth[bl_point_indices]
        else:
            y_at_points = np.array(points[1])
            
        pts_x = x[bl_point_indices]
        order_max = config.get("order_max", 3)
        order = min(order_max, len(pts_x) - 1)
        if order < 0:
            return np.zeros_like(x)
        coefs = np.polyfit(pts_x, y_at_points, order)
        return np.polyval(coefs, x)
        
    elif mode == 'arpls':
        try:
            from pybaselines import Baseline
            baseline_fitter = Baseline(x_data=x)
            lam = 10 ** config.get("coef", 5.0)
            b, _ = baseline_fitter.arpls(y, lam=lam)
            return b
        except Exception as exc:
            raise _evaluation_error(mode, exc) from exc
    elif mode == 'sonneveld_vesser':
        try:
            from pybaselines.classification import Classification
            baseline_fitter = Classification(x_data=x)
            niter = config.get("coef", 100)
            b, _ = baseline_fitter.dietrich(y, num_iter=int(niter)) # Just an approximation for Sonneveld-Vesser
            return b
        except Exception as exc:
            raise _evaluation_error(mode, exc) from exc
    else:
        try:
            from pybaselines import Baseline
            baseline_fitter = Baseline(x_data=x)
            meta = get_baseline_method_meta(mode)
            kwargs = {}
            if meta.get("coef_kwarg"):
                val = config.get("coef", 5.0)
                if meta.get("coef_kwarg") == "lam":
                    val = 10 ** val
                kwargs[meta["coef_kwarg"]] = val
            if meta.get("order_kwarg"):
                kwargs[meta["order_kwarg"]] = config.get("order_max", 3)
            if meta.get("sigma_kwarg"):
                kwargs[meta["sigma_kwarg"]] = config.get("sigma", 3)
                
            func = getattr(baseline_fitter, mode, None)
            if func:
                b, _ = func(y, **kwargs)
                return b
            else:
                raise ValueError(f"unsupported automatic baseline method '{mode}'")
        except Exception as exc:
            raise _evaluation_error(mode, exc) from exc

def _interp_linear_extrap(x: np.ndarray, pts_x: np.ndarray, y_pts: np.ndarray) -> np.ndarray:
    """Piecewise linear interpolation with linear tail extrapolation for 1D or (N, K) anchor values."""
    x_arr = np.asarray(x, dtype=np.float64)
    px = np.asarray(pts_x, dtype=np.float64)
    py = np.asarray(y_pts, dtype=np.float64)

    if px.size == 2:
        dx = px[1] - px[0]
        if dx == 0.0:
            fill = py[:, 0:1] if py.ndim == 2 else py[0]
            shape = (py.shape[0], x_arr.size) if py.ndim == 2 else x_arr.shape
            return np.broadcast_to(fill, shape).copy()
        if py.ndim == 1:
            slope = (py[1] - py[0]) / dx
            return py[0] + slope * (x_arr - px[0])
        slope = (py[:, 1:2] - py[:, 0:1]) / dx
        return py[:, 0:1] + slope * (x_arr[None, :] - px[0])

    # General >= 3 points: sort anchor coordinates, then interpolate/extrapolate per segment.
    order = np.argsort(px, kind="mergesort")
    px = px[order]
    py = py[..., order]

    seg = np.clip(np.searchsorted(px, x_arr, side="right") - 1, 0, px.size - 2)
    dx_seg = np.diff(px)
    step = dx_seg[seg]
    safe_step = np.where(step != 0.0, step, 1.0)
    t = np.where(step != 0.0, (x_arr - px[seg]) / safe_step, 0.0)
    if py.ndim == 1:
        return py[seg] + t * (py[seg + 1] - py[seg])
    return py[:, seg] + t[None, :] * (py[:, seg + 1] - py[:, seg])


def eval_baseline_batch(x: np.ndarray, Y: np.ndarray, config: dict) -> np.ndarray:
    """Evaluate baseline for a batch of spectra (N, M)."""
    mode = config.get("mode")
    out_dtype = np.float32 if Y.dtype == np.float32 else np.float64
    if not mode:
        return np.zeros_like(Y, dtype=out_dtype)

    attached = config.get("attached", False)
    points = config.get("points", [[], []])

    # Fully vectorize Linear and Polynomial modes across the entire map
    if mode in ["Linear", "Polynomial"]:
        bl_points_x = np.array(points[0])
        if len(bl_points_x) == 0:
            return np.zeros_like(Y, dtype=out_dtype)

        bl_point_indices = np.array([np.argmin(np.abs(x - xp)) for xp in bl_points_x])

        if attached:
            sigma = config.get("sigma", 4)
            if sigma > 0:
                # gaussian_filter1d vectorizes natively along axis=-1 (M dimension)
                from scipy.ndimage import gaussian_filter1d
                y_smooth = gaussian_filter1d(Y, sigma=sigma, axis=-1)
                y_at_points = y_smooth[:, bl_point_indices]
            else:
                y_at_points = Y[:, bl_point_indices]
        else:
            y_at_points = np.array(points[1])
            # Broadcast to match batch shape (N, K)
            y_at_points = np.tile(y_at_points, (Y.shape[0], 1))

        if mode == "Linear":
            if len(bl_point_indices) == 1:
                return np.tile(y_at_points[:, 0:1], (1, len(x))).astype(out_dtype, copy=False)
            else:
                pts_x = x[bl_point_indices]
                if len(pts_x) == len(x) and set(pts_x.tolist()).issubset(set(x.tolist())):
                    return y_at_points.astype(out_dtype, copy=False)
                else:
                    return _interp_linear_extrap(x, pts_x, y_at_points).astype(out_dtype, copy=False)




        elif mode == "Polynomial":
            pts_x = x[bl_point_indices]
            order_max = config.get("order_max", 3)
            order = min(order_max, len(pts_x) - 1)
            if order < 0:
                return np.zeros_like(Y, dtype=out_dtype)
            
            # np.polyfit can fit N polynomials simultaneously if y is shape (K, N)
            coefs = np.polyfit(pts_x, y_at_points.T, order) # shape: (order + 1, N)
            
            # Evaluate optimally via Vandermonde matrix dot product
            V = np.vander(x, order + 1) # shape: (M, order + 1)
            Y_baseline = (V @ coefs).T # output shape: (N, M)
            return Y_baseline.astype(out_dtype, copy=False)

    # For iterative solvers like pybaselines (arpls, airpls) which strictly require 1D arrays,
    # we must fall back to evaluating them sequentially per spectrum.
    N = Y.shape[0]
    Y_baseline = np.empty_like(Y, dtype=out_dtype)
    for i in range(N):
        Y_baseline[i] = eval_baseline(x, Y[i], config)
    return Y_baseline


def has_defined_baseline(config: dict | None) -> bool:
    """Return True if *config* defines an active baseline (manual modes require >= 1 anchor point)."""
    if not isinstance(config, dict):
        return False
    mode = config.get("mode")
    if not mode:
        return False
    if mode in ("Linear", "Polynomial"):
        pts = config.get("points")
        return (
            isinstance(pts, (list, tuple))
            and len(pts) >= 2
            and len(pts[0]) > 0
        )
    return True


def get_active_baseline(md, indices=None) -> np.ndarray | None:
    """Return the active *unsubtracted* baseline array for ``md``, or ``None``.

    When ``indices`` is:
      - ``int`` (or ``np.integer``): returns shape ``(M,)`` or ``None``.
      - array/slice: returns shape ``(K, M)`` or ``None``.
      - ``None``: returns shape ``(N, M)`` or ``None``.

    Returns ``None`` when no baseline is defined or when all targeted rows
    already have ``is_baseline_subtracted == True``.
    """
    if md is None:
        return None
    config = getattr(md, "baseline_config", None)
    if not has_defined_baseline(config):
        return None

    is_sub = getattr(md, "is_baseline_subtracted", False)
    sub_is_array = isinstance(is_sub, np.ndarray)
    is_scalar_idx = isinstance(indices, (int, np.integer))

    if sub_is_array:
        sub_sel = is_sub[indices] if indices is not None else is_sub
        if is_scalar_idx:
            if bool(sub_sel):
                return None
        elif bool(np.all(sub_sel)):
            return None
    else:
        if bool(is_sub):
            return None

    x_arr = md.x_axis
    y_mat = md.y_matrix
    if x_arr is None or y_mat is None or len(x_arr) == 0:
        return None

    cached = getattr(md, "Y_baseline", None)
    if cached is not None and cached.shape == y_mat.shape:
        bl = cached[indices] if indices is not None else cached
    else:
        if indices is not None:
            y_sel = y_mat[indices]
            if is_scalar_idx:
                bl = eval_baseline_batch(x_arr, y_sel[None, :], config)[0]
            else:
                bl = eval_baseline_batch(x_arr, y_sel, config)
        else:
            bl = eval_baseline_batch(x_arr, y_mat, config)
            if sub_is_array and np.any(is_sub):
                bl = bl.copy()
                bl[is_sub] = 0.0
            md.Y_baseline = bl

    if sub_is_array and not is_scalar_idx:
        sub_sel = is_sub[indices] if indices is not None else is_sub
        if np.any(sub_sel):
            bl = np.where(sub_sel[:, None], 0.0, bl)

    return bl
