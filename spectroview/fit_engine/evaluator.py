"""Tensor Evaluator — maps a fit_model dict to the batched tensor API.

Handles:
  - Parsing peak_models dict → flat (K,) parameter layout
  - Routing to the correct batched model + Jacobian functions
  - Mixed model types (e.g. peak 1 = Lorentzian, peak 2 = Gaussian)
  - Fixed vs free parameters
  - Building batched fit results (parameters, R², best fits, per-peak curves)
"""

import inspect

import numpy as np

from spectroview.fit_engine.models import BATCHED_MODELS, numerical_jacobian
from spectroview.fit_engine.noise import mad_noise, moving_average_5
from spectroview.fit_engine.scalar_models import PEAK_MODEL_REGISTRY


_EXPR_GLOBALS = {
    "__builtins__": None,
    "np": np,
    "pi": np.pi,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
}


class _DualVar:
    """Vectorized forward-mode dual number for analytical expression Jacobians."""

    __slots__ = ("val", "grad")

    def __init__(self, val: np.ndarray, grad: np.ndarray):
        self.val = val
        self.grad = grad

    @staticmethod
    def _broadcast_scalar_or_1d(arr):
        return arr[:, None] if isinstance(arr, np.ndarray) and arr.ndim == 1 else arr

    def __add__(self, other):
        if isinstance(other, _DualVar):
            return _DualVar(self.val + other.val, self.grad + other.grad)
        return _DualVar(self.val + other, self.grad.copy())

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, _DualVar):
            return _DualVar(self.val - other.val, self.grad - other.grad)
        return _DualVar(self.val - other, self.grad.copy())

    def __rsub__(self, other):
        if isinstance(other, _DualVar):
            return _DualVar(other.val - self.val, other.grad - self.grad)
        return _DualVar(other - self.val, -self.grad)

    def __neg__(self):
        return _DualVar(-self.val, -self.grad)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if isinstance(other, _DualVar):
            return _DualVar(
                self.val * other.val,
                self.grad * other.val[:, None] + other.grad * self.val[:, None],
            )
        ob = self._broadcast_scalar_or_1d(other)
        return _DualVar(self.val * other, self.grad * ob)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, _DualVar):
            denom = other.val * other.val
            return _DualVar(
                self.val / other.val,
                (self.grad * other.val[:, None] - other.grad * self.val[:, None]) / denom[:, None],
            )
        ob = self._broadcast_scalar_or_1d(other)
        return _DualVar(self.val / other, self.grad / ob)

    def __rtruediv__(self, other):
        if isinstance(other, _DualVar):
            return other.__truediv__(self)
        ob = self._broadcast_scalar_or_1d(other)
        denom = self.val * self.val
        return _DualVar(other / self.val, (-ob * self.grad) / denom[:, None])

    def __pow__(self, power):
        if isinstance(power, _DualVar):
            v = self.val ** power.val
            safe_val = np.maximum(self.val, 1e-300)
            d_base = power.val * (self.val ** (power.val - 1.0))
            d_exp = v * np.log(safe_val)
            return _DualVar(v, self.grad * d_base[:, None] + power.grad * d_exp[:, None])
        v = self.val ** power
        dv = power * (self.val ** (power - 1.0))
        return _DualVar(v, self.grad * self._broadcast_scalar_or_1d(dv))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc is np.add:
            a, b = inputs
            return a.__add__(b) if isinstance(a, _DualVar) else b.__radd__(a)
        if ufunc is np.subtract:
            a, b = inputs
            return a.__sub__(b) if isinstance(a, _DualVar) else b.__rsub__(a)
        if ufunc is np.multiply:
            a, b = inputs
            return a.__mul__(b) if isinstance(a, _DualVar) else b.__rmul__(a)
        if ufunc is np.true_divide:
            a, b = inputs
            return a.__truediv__(b) if isinstance(a, _DualVar) else b.__rtruediv__(a)
        if ufunc is np.power:
            a, b = inputs
            return a.__pow__(b) if isinstance(a, _DualVar) else NotImplemented
        if ufunc is np.negative:
            return -inputs[0]
        if ufunc is np.positive:
            return +inputs[0]
        if len(inputs) == 1 and isinstance(inputs[0], _DualVar):
            x = inputs[0]
            if ufunc is np.sqrt:
                v = np.sqrt(x.val)
                return _DualVar(v, x.grad * (0.5 / np.maximum(v, 1e-300))[:, None])
            if ufunc is np.exp:
                v = np.exp(x.val)
                return _DualVar(v, x.grad * v[:, None])
            if ufunc is np.log:
                return _DualVar(np.log(x.val), x.grad / np.maximum(x.val, 1e-300)[:, None])
            if ufunc is np.sin:
                return _DualVar(np.sin(x.val), x.grad * np.cos(x.val)[:, None])
            if ufunc is np.cos:
                return _DualVar(np.cos(x.val), x.grad * (-np.sin(x.val))[:, None])
        return NotImplemented


class VBFevaluator:
    """Manages the mapping between a fit_model dict and tensor parameter matrices.

    After construction, provides:
        evaluate(x, p)   → (N, M)  predicted spectra
        jacobian(x, p)   → (N, M, K_free)  Jacobian
        initial_params   → (K_free,)  initial values
        lower / upper    → (K_free,)  bounds
    """

    def __init__(self):
        self._peaks = []            # list of (model_name, param_slice, eval_fn, jac_fn, has_jac)
        self._peak_out_flags = []   # parallel list of (eval_supports_out, jac_supports_out)
        self._peak_jac_routes = []  # parallel list of selective free-param Jacobian routes
        self._max_partial_k = 0
        self._jac_partial_scratch = None
        self._p_full_buf = None
        self._homogeneous_all_free = False
        self._homo_eval_scratch = None
        self._param_names = []      # full prefixed names e.g. "m01_ampli"
        self._param_values = []     # initial values (all params)
        self._param_lower = []      # lower bounds
        self._param_upper = []      # upper bounds
        self._param_vary = []       # bool: free or fixed
        self._exprs = []            # list of (idx, expr_str) for parameters with expressions
        self._compiled_exprs = []   # topologically sorted list of (idx, expr_str, code_obj)
        self._eval_scratch = None   # reusable (N_cap, M) scratch buffer for multi-peak evaluate()

        self._n_total = 0           # total number of params (free + fixed)
        self._free_idx = None       # indices of free params in the full vector
        self._fixed_idx = None
        self._fixed_values = None
        self._all_free_identity = False

    @classmethod
    def from_fit_model(cls, fit_model_dict):
        """Build evaluator from a fit model dictionary (spectrum.save() or JSON)."""
        ev = cls()

        peak_models_dict = fit_model_dict.get("peak_models", {})
        sorted_keys = sorted(peak_models_dict.keys(), key=lambda k: int(k))

        for peak_key in sorted_keys:
            peak_def = peak_models_dict[peak_key]
            for model_name, param_hints in peak_def.items():
                peak_num = int(peak_key) + 1
                prefix = f"P{peak_num}_"

                # Look up batched model
                if model_name in BATCHED_MODELS:
                    eval_fn, jac_fn, canonical_params = BATCHED_MODELS[model_name]
                    has_analytical_jac = True
                else:
                    # Fallback: use scalar model from core, wrap it
                    if model_name not in PEAK_MODEL_REGISTRY:
                        raise ValueError(f"Unknown peak model: {model_name}")
                    scalar_fn, canonical_params = PEAK_MODEL_REGISTRY[model_name]
                    eval_fn = _make_batched_scalar(scalar_fn, len(canonical_params))
                    jac_fn = None
                    has_analytical_jac = False

                start = len(ev._param_names)

                for pname in canonical_params:
                    hints = param_hints.get(pname, {})
                    value = hints.get("value", 1.0)
                    pmin = hints.get("min", -np.inf)
                    pmax = hints.get("max", np.inf)
                    vary = hints.get("vary", True)
                    
                    expr = hints.get("expr", "")
                    if expr is None:
                        expr = ""
                    expr = str(expr).strip()

                    if pmin is None:
                        pmin = -np.inf
                    if pmax is None:
                        pmax = np.inf
                        
                    if expr and expr.lower() != "none":
                        vary = False
                        ev._exprs.append((len(ev._param_names), expr))

                    value = float(max(pmin, min(pmax, value)))

                    ev._param_names.append(prefix + pname)
                    ev._param_values.append(value)
                    ev._param_lower.append(float(pmin))
                    ev._param_upper.append(float(pmax))
                    ev._param_vary.append(bool(vary))

                end = len(ev._param_names)
                if model_name in BATCHED_MODELS:
                    eval_out = True
                    jac_out = True
                else:
                    eval_out = "out" in inspect.signature(eval_fn).parameters
                    jac_out = jac_fn is not None and "out" in inspect.signature(jac_fn).parameters
                ev._peaks.append((model_name, slice(start, end), eval_fn, jac_fn, has_analytical_jac))
                ev._peak_out_flags.append((eval_out, jac_out))

        # Finalise indexing
        ev._n_total = len(ev._param_names)
        vary_arr = np.array(ev._param_vary, dtype=bool)
        ev._free_idx = np.where(vary_arr)[0]
        ev._fixed_idx = np.where(~vary_arr)[0]
        ev._fixed_values = np.array(ev._param_values)[ev._fixed_idx]
        ev._all_free_identity = (
            len(ev._fixed_idx) == 0
            and not ev._exprs
            and np.array_equal(ev._free_idx, np.arange(ev._n_total))
        )

        # Precompute per-peak Jacobian routing for partially-fixed models
        free_pos = {int(g): f for f, g in enumerate(ev._free_idx)}
        for _, slc, _, _, _ in ev._peaks:
            k_p = slc.stop - slc.start
            local_free = [j for j in range(k_p) if (slc.start + j) in free_pos]
            if not local_free:
                ev._peak_jac_routes.append(("none_free", None))
            elif len(local_free) == k_p:
                targets = [free_pos[slc.start + j] for j in range(k_p)]
                ev._peak_jac_routes.append(("all_free", slice(targets[0], targets[-1] + 1)))
            else:
                targets = [free_pos[slc.start + j] for j in local_free]
                ev._max_partial_k = max(ev._max_partial_k, k_p)
                ev._peak_jac_routes.append(
                    ("partial_free", (np.array(local_free, dtype=np.intp), np.array(targets, dtype=np.intp), k_p))
                )

        ev._homogeneous_all_free = (
            ev._all_free_identity
            and len(ev._peaks) >= 2
            and len({m for m, *_ in ev._peaks}) == 1
            and ev._peaks[0][0] in BATCHED_MODELS
        )
        if ev._exprs:
            ev._compile_exprs()

        return ev

    def _compile_exprs(self):
        """Topologically sort and bytecode-compile parameter expressions."""
        expr_indices = {idx for idx, _ in self._exprs}
        resolved = {
            name for i, name in enumerate(self._param_names) if i not in expr_indices
        } | set(_EXPR_GLOBALS.keys())
        pending = []
        for idx, expr in self._exprs:
            try:
                code_obj = compile(expr, "<expr>", "eval")
            except SyntaxError:
                code_obj = None
            pending.append((idx, expr, code_obj))

        ordered = []
        for _ in range(len(pending)):
            if not pending:
                break
            next_pending = []
            for idx, expr, code_obj in pending:
                if code_obj is not None and all(name in resolved for name in code_obj.co_names):
                    ordered.append((idx, expr, code_obj))
                    resolved.add(self._param_names[idx])
                else:
                    next_pending.append((idx, expr, code_obj))
            if len(next_pending) == len(pending):
                ordered.extend(next_pending)
                break
            pending = next_pending
        self._compiled_exprs = ordered

    # ── Public properties ────────────────────────────────────────────────

    @property
    def n_params_free(self):
        return len(self._free_idx)

    @property
    def n_params_total(self):
        return self._n_total

    @property
    def initial_params(self):
        """(K_free,) initial values for free parameters only."""
        return np.array(self._param_values)[self._free_idx]

    @property
    def lower_bounds(self):
        return np.array(self._param_lower)[self._free_idx]

    @property
    def upper_bounds(self):
        return np.array(self._param_upper)[self._free_idx]

    # ── Reconstruction: free → full ──────────────────────────────────────

    def _to_full(self, p_free):
        """Expand (N, K_free) or (K_free,) to (..., K_total)."""
        if p_free.ndim == 1:
            p_full = np.empty(self._n_total)
            p_full[self._free_idx] = p_free
            p_full[self._fixed_idx] = self._fixed_values
        else:
            N = p_free.shape[0]
            p_full = np.empty((N, self._n_total))
            p_full[:, self._free_idx] = p_free
            p_full[:, self._fixed_idx] = self._fixed_values
            
        if self._exprs:
            if len(getattr(self, "_compiled_exprs", ())) != len(self._exprs):
                self._compile_exprs()
            loc = {name: p_full[..., i] for i, name in enumerate(self._param_names)}
            for idx, expr, code_obj in self._compiled_exprs:
                try:
                    val = eval(code_obj if code_obj is not None else expr, _EXPR_GLOBALS, loc)
                    if p_full.ndim == 1:
                        p_full[idx] = val
                    else:
                        p_full[:, idx] = val
                    loc[self._param_names[idx]] = p_full[..., idx]
                except Exception:
                    pass

        return p_full

    def _compute_expr_jacobian(self, p_free_2d: np.ndarray, p_full_2d: np.ndarray) -> np.ndarray:
        """Compute d(p_full)/d(p_free) of shape (N, K_total, K_free) via forward dual numbers."""
        N_batch, K_free = p_free_2d.shape
        J_expr = np.zeros((N_batch, self._n_total, K_free), dtype=np.float64)
        for f, k_idx in enumerate(self._free_idx):
            J_expr[:, k_idx, f] = 1.0

        if len(getattr(self, "_compiled_exprs", ())) != len(self._exprs):
            self._compile_exprs()

        try:
            loc = {name: p_full_2d[:, i] for i, name in enumerate(self._param_names)}
            for f, k_idx in enumerate(self._free_idx):
                loc[self._param_names[k_idx]] = _DualVar(p_free_2d[:, f], J_expr[:, k_idx, :])

            for idx, expr, code_obj in self._compiled_exprs:
                if code_obj is None:
                    raise ValueError("Uncompiled expression")
                res = eval(code_obj, _EXPR_GLOBALS, loc)
                if isinstance(res, _DualVar):
                    J_expr[:, idx, :] = res.grad
                    loc[self._param_names[idx]] = res
                else:
                    val_arr = np.broadcast_to(np.asarray(res, dtype=np.float64), (N_batch,))
                    loc[self._param_names[idx]] = val_arr
            return J_expr
        except Exception:
            # Fallback to finite differences if an expression uses a non-dual construct
            J_expr.fill(0.0)
            eps = 1e-8
            for f in range(K_free):
                p_free_plus = p_free_2d.copy()
                step = np.maximum(np.abs(p_free_2d[:, f]) * 1e-6, eps)
                p_free_plus[:, f] += step
                p_full_plus = self._to_full(p_free_plus)
                J_expr[:, :, f] = (p_full_plus - p_full_2d) / step[:, None]
            return J_expr

    # ── Model evaluation ─────────────────────────────────────────────────

    def evaluate(self, x, p_free, out=None):
        """Evaluate the composite model for all spectra.

        Args:
            x: (M,) or (N, M)  — shared or per-spectrum x-axis
            p_free: (N, K_free) or (K_free,)  free parameters
            out: optional preallocated (N, M) output buffer

        Returns: (N, M)
        """
        is_all_free_2d = self._all_free_identity and p_free.ndim == 2
        if is_all_free_2d:
            p_full = p_free
        else:
            p_full = self._to_full(p_free)
            if p_full.ndim == 1:
                p_full = p_full[None, :]
        N = p_full.shape[0]
        M = x.shape[-1] if hasattr(x, 'shape') else len(x)

        n_peaks = len(self._peaks)
        if n_peaks == 0:
            if out is not None:
                out.fill(0.0)
                return out
            return np.zeros((N, M))

        if n_peaks == 1:
            _, slc, eval_fn, _, _ = self._peaks[0]
            eval_out, _ = self._peak_out_flags[0]
            p_slice = p_full if is_all_free_2d else p_full[:, slc]
            if out is not None and eval_out:
                return eval_fn(x, p_slice, out=out)
            res = eval_fn(x, p_slice)
            if out is not None:
                out[:] = res
                return out
            return res

        # Fuse small-batch homogeneous all-free multi-peak evaluations into one kernel call
        if (
            self._homogeneous_all_free
            and is_all_free_2d
            and hasattr(x, "ndim")
            and x.ndim == 1
            and N > 0
            and N * M * n_peaks <= 32_768
        ):
            k_p = self._n_total // n_peaks
            n_np = N * n_peaks
            buf = self._homo_eval_scratch
            if buf is None or buf.shape[0] < n_np or buf.shape[1] != M:
                buf = np.empty((n_np, M), dtype=np.float64)
                self._homo_eval_scratch = buf
            scratch_np = buf[:n_np]
            _, _, eval_fn0, _, _ = self._peaks[0]
            p_flat = np.ascontiguousarray(p_free).reshape(n_np, k_p)
            eval_fn0(x, p_flat, out=scratch_np)
            if out is not None:
                np.sum(scratch_np.reshape(N, n_peaks, M), axis=1, out=out)
                return out
            return np.sum(scratch_np.reshape(N, n_peaks, M), axis=1)

        _, slc0, eval_fn0, _, _ = self._peaks[0]
        eval_out0, _ = self._peak_out_flags[0]
        if out is not None:
            Y = out
            if eval_out0:
                eval_fn0(x, p_full[:, slc0], out=Y)
            else:
                Y[:] = eval_fn0(x, p_full[:, slc0])
        else:
            Y = eval_fn0(x, p_full[:, slc0])

        scratch = None
        for idx_p in range(1, n_peaks):
            _, slc, eval_fn, _, _ = self._peaks[idx_p]
            eval_out, _ = self._peak_out_flags[idx_p]
            p_slice = p_full[:, slc]
            if eval_out:
                if scratch is None:
                    buf = getattr(self, "_eval_scratch", None)
                    if buf is None or buf.shape[0] < N or buf.shape[1] != M:
                        buf = np.empty((N, M), dtype=np.float64)
                        self._eval_scratch = buf
                    scratch = buf[:N]
                Y += eval_fn(x, p_slice, out=scratch)
            else:
                Y += eval_fn(x, p_slice)

        return Y

    evaluate._supports_out = True

    def jacobian(self, x, p_free, out=None):
        """Compute Jacobian w.r.t. free parameters.

        Returns: (N, M, K_free)
        """
        M = x.shape[-1] if hasattr(x, 'shape') else len(x)

        if self._all_free_identity and p_free.ndim == 2:
            N = p_free.shape[0]
            J = (
                np.empty((self._n_total, N, M), dtype=np.float64).transpose(1, 2, 0)
                if out is None
                else out
            )
            for (_, slc, eval_fn, jac_fn, has_jac), (_, jac_out) in zip(self._peaks, self._peak_out_flags):
                p_peak = p_free[:, slc]
                if has_jac and jac_fn is not None:
                    if jac_out:
                        jac_fn(x, p_peak, out=J[:, :, slc])
                    else:
                        J[:, :, slc] = jac_fn(x, p_peak)
                else:
                    J[:, :, slc] = numerical_jacobian(eval_fn, x, p_peak)
            return J

        # Selective fixed-parameter routing (no expressions, 2D batch): skips
        # all-fixed peaks and writes all-free peaks directly into `out`.
        if not getattr(self, '_exprs', []) and p_free.ndim == 2:
            N = p_free.shape[0]
            n_free = self.n_params_free
            J_out = (
                np.empty((n_free, N, M), dtype=np.float64).transpose(1, 2, 0)
                if out is None
                else out
            )
            if N == 0 or n_free == 0:
                return J_out

            p_buf = self._p_full_buf
            if p_buf is None or p_buf.shape[0] < N:
                p_buf = np.empty((N, self._n_total), dtype=np.float64)
                p_buf[:, self._fixed_idx] = self._fixed_values
                self._p_full_buf = p_buf
            p_full = p_buf[:N]
            p_full[:, self._free_idx] = p_free

            for (
                (_, slc, eval_fn, jac_fn, has_jac),
                (_, jac_out),
                (route_mode, route_info),
            ) in zip(self._peaks, self._peak_out_flags, self._peak_jac_routes):
                if route_mode == "none_free":
                    continue
                p_peak = p_full[:, slc]
                if route_mode == "all_free":
                    target_view = J_out[:, :, route_info]
                    if has_jac and jac_fn is not None:
                        if jac_out:
                            jac_fn(x, p_peak, out=target_view)
                        else:
                            target_view[:] = jac_fn(x, p_peak)
                    else:
                        target_view[:] = numerical_jacobian(eval_fn, x, p_peak)
                else:
                    local_free, free_targets, k_p = route_info
                    sc = self._jac_partial_scratch
                    if sc is None or sc.shape[1] < N or sc.shape[2] != M:
                        sc = np.empty((self._max_partial_k, N, M), dtype=np.float64)
                        self._jac_partial_scratch = sc
                    j_sc = sc[:k_p, :N, :].transpose(1, 2, 0)
                    if has_jac and jac_fn is not None:
                        if jac_out:
                            jac_fn(x, p_peak, out=j_sc)
                        else:
                            j_sc[:] = jac_fn(x, p_peak)
                    else:
                        j_sc[:] = numerical_jacobian(eval_fn, x, p_peak)
                    for loc_j, tgt_j in zip(local_free, free_targets):
                        J_out[:, :, tgt_j] = j_sc[:, :, loc_j]
            return J_out

        p_full = self._to_full(p_free)
        N = p_full.shape[0]
        J_full = np.empty((self._n_total, N, M), dtype=np.float64).transpose(1, 2, 0)

        for (_, slc, eval_fn, jac_fn, has_jac), (_, jac_out) in zip(self._peaks, self._peak_out_flags):
            p_peak = p_full[:, slc]
            if has_jac and jac_fn is not None:
                if jac_out:
                    jac_fn(x, p_peak, out=J_full[:, :, slc])
                else:
                    J_full[:, :, slc] = jac_fn(x, p_peak)
            else:
                J_full[:, :, slc] = numerical_jacobian(eval_fn, x, p_peak)

        if not getattr(self, '_exprs', []):
            # Return only columns for free parameters
            if out is not None:
                if self._free_idx.size > 0:
                    out[:] = J_full[:, :, self._free_idx]
                return out
            return J_full[:, :, self._free_idx]

        # Chain rule via J_expr: J_true = J_full @ J_expr
        is_1d = p_free.ndim == 1
        p_free_2d = p_free[None, :] if is_1d else p_free
        p_full_2d = p_full[None, :] if is_1d else p_full
        J_expr = self._compute_expr_jacobian(p_free_2d, p_full_2d)

        if is_1d:
            J_true = (J_full[None, :, :] @ J_expr)[0]
            if out is not None:
                out[:] = J_true
                return out
            return J_true

        J_true = J_full @ J_expr
        if out is not None:
            out[:] = J_true
            return out
        return J_true

    jacobian._supports_out = True

    # ── Result construction ──────────────────────────────────────────────

    def build_results_batch(
        self,
        p_opt,
        x,
        Y_data,
        success,
        weights,
        shared_x,
        return_peaks: bool = True,
    ):
        """Build FitResults for all spectra in one vectorized pass.

        Args:
            p_opt: (N, K_free) optimised parameters
            x: (M,) or (N, M) x-axis
            Y_data: (N, M) measured data
            success: (N,) bool
            weights: (N, M) or None
            shared_x: bool — whether all spectra share the same x-axis
            return_peaks: If False, accumulate best_fits in-place via a single
                reused scratch buffer and return an empty Y_peaks list to avoid
                allocating (N, P, M) tensors for large maps.
            
        Returns:
            p_full: (N, K_total) full parameters
            success: (N,) bool array
            rsquared: (N,) r2 array
            best_fits: (N, M) best fit array
            Y_peaks: list of (N, M) for each peak model (or [] when return_peaks=False)
        """
        N = p_opt.shape[0]

        # ── Build full parameter matrix once ──
        p_full = self._to_full(p_opt)  # (N, K_total)

        # ── Evaluate each peak once and compute scale-invariant R² in L3-sized chunks ──
        M = x.shape[-1] if hasattr(x, "shape") else len(x)
        n_peaks = len(self._peaks)
        w_is_ones = weights is None or bool(np.all(weights == 1.0))
        if return_peaks:
            Y_peaks = [eval_fn(x, p_full[:, slc]) for _, slc, eval_fn, _, _ in self._peaks]
            if not Y_peaks:
                best_fits = np.zeros((N, M), dtype=np.float64)
            elif len(Y_peaks) == 1:
                best_fits = Y_peaks[0].copy()
            else:
                best_fits = Y_peaks[0].copy()
                for Y_p in Y_peaks[1:]:
                    best_fits += Y_p
        else:
            Y_peaks = []
            best_fits = (
                np.empty((N, M), dtype=np.float64)
                if n_peaks > 0
                else np.zeros((N, M), dtype=np.float64)
            )

        ss_res = np.empty(N, dtype=np.float64)
        ss_tot = np.empty(N, dtype=np.float64)
        if N > 0:
            chunk = 1024 if N * M > 524_288 else N
            buf_n = min(N, chunk)
            diff_buf = np.empty((buf_n, M), dtype=np.float64)
            peak_buf = (
                np.empty((buf_n, M), dtype=np.float64)
                if (not return_peaks and n_peaks > 1)
                else None
            )
            x_is_2d = hasattr(x, "ndim") and x.ndim == 2

            for s in range(0, N, chunk):
                e = min(s + chunk, N)
                nc = e - s
                xs = x[s:e] if x_is_2d else x
                Ys = Y_data[s:e]
                bf_s = best_fits[s:e]

                if not return_peaks and n_peaks > 0:
                    _, slc0, eval_fn0, _, _ = self._peaks[0]
                    eval_out0, _ = self._peak_out_flags[0]
                    if eval_out0:
                        eval_fn0(xs, p_full[s:e, slc0], out=bf_s)
                    else:
                        bf_s[:] = eval_fn0(xs, p_full[s:e, slc0])
                    for idx_p in range(1, n_peaks):
                        _, slc, eval_fn, _, _ = self._peaks[idx_p]
                        eval_out, _ = self._peak_out_flags[idx_p]
                        if eval_out:
                            pb = peak_buf[:nc]
                            eval_fn(xs, p_full[s:e, slc], out=pb)
                            bf_s += pb
                        else:
                            bf_s += eval_fn(xs, p_full[s:e, slc])

                diff = diff_buf[:nc]
                np.subtract(Ys, bf_s, out=diff)
                if not w_is_ones:
                    ws = weights[s:e]
                    diff *= ws
                    np.vecdot(diff, diff, axis=-1, out=ss_res[s:e])
                    # Use variance weights W = w^2 consistently so R^2 is scale-invariant.
                    w_sum = np.vecdot(ws, ws, axis=-1)
                    np.multiply(ws, Ys, out=diff)
                    wy_sum = np.vecdot(ws, diff, axis=-1)
                    y_mean = np.where(
                        w_sum > 0,
                        wy_sum / np.maximum(w_sum, 1e-30),
                        0.0,
                    )
                    np.subtract(Ys, y_mean[:, None], out=diff)
                    diff *= ws
                    np.vecdot(diff, diff, axis=-1, out=ss_tot[s:e])
                else:
                    np.vecdot(diff, diff, axis=-1, out=ss_res[s:e])
                    y_mean = Ys.mean(axis=1)
                    np.subtract(Ys, y_mean[:, None], out=diff)
                    np.vecdot(diff, diff, axis=-1, out=ss_tot[s:e])

        rsquared = np.where(ss_tot > 0, 1.0 - ss_res / np.maximum(ss_tot, 1e-30), 0.0)

        return p_full, success, rsquared, best_fits, Y_peaks

    def build_p0_matrix(self, x: np.ndarray, Y: np.ndarray):
        """Build (N, K_free) initial guess matrix with per-spectrum amplitude scaling."""
        N = Y.shape[0]
        p0_base = self.initial_params.copy()
        p0_matrix = np.tile(p0_base, (N, 1))  # (N, K)

        for model_name, slc, eval_fn, jac_fn, has_jac in self._peaks:
            peak_pnames = self._param_names[slc]
            for local_i, pname in enumerate(peak_pnames):
                global_i = slc.start + local_i
                if "ampli" in pname and global_i in self._free_idx:
                    free_i = np.searchsorted(self._free_idx, global_i)
                    x0_val = None
                    for local_j, pname_j in enumerate(peak_pnames):
                        if "x0" in pname_j:
                            x0_val = self._param_values[slc.start + local_j]
                            break

                    fano_factor = 1.0
                    if model_name == "Fano":
                        for local_q, pname_q in enumerate(peak_pnames):
                            if pname_q.endswith("_q"):
                                q_val = float(self._param_values[slc.start + local_q])
                                fano_factor = q_val * q_val + 1.0
                                break

                    if x.ndim == 1:
                        # [NORMAL CASE - 99% of datasets] 
                        # All spectra share the exact same X-axis. This means the index `closest` 
                        # for `x0` is identical for all spectra. We can compute the window bounds 
                        # once and slice the entire 2D Y matrix in a single, highly vectorized 
                        # Numpy operation, making this practically instantaneous.
                        x_lo, x_hi = (x[0], x[-1]) if x[0] <= x[-1] else (x[-1], x[0])
                        if x0_val is None or x0_val < x_lo or x0_val > x_hi:
                            continue
                        
                        closest = np.argmin(np.abs(x - x0_val))
                        low = max(0, closest - 1)
                        high = min(len(x), closest + 2)
                        
                        if Y.shape[1] > closest:
                            window = np.maximum(np.abs(Y[:, low:high]), 1e-6)
                            data_amp = np.max(window, axis=1) # shape: (N,)
                            target_amp = data_amp / fano_factor
                            model_amp = max(abs(p0_base[free_i]), 1e-6)
                            ratio = target_amp / model_amp
                            
                            mask = (ratio > 0.01) & (ratio < 100)
                            p0_matrix[mask, free_i] = target_amp[mask]
                    else:
                        # [EDGE CASE - Uncalibrated/Raw datasets]
                        # Every single spectrum has its own unique X-axis calibration (x is a 2D matrix).
                        # Because the X-axis varies per row, `x0` might land at index 150 for Spectrum 1, 
                        # but index 154 for Spectrum 2. Since the window slice boundaries (`low:high`) vary 
                        # per row, we cannot easily vector-slice the 2D matrix. We fall back to a safe 
                        # sequential loop to guarantee correct initial guesses without crashing.
                        for n in range(N):
                            x_n = x[n]
                            y = Y[n]
                            x_lo, x_hi = (x_n[0], x_n[-1]) if x_n[0] <= x_n[-1] else (x_n[-1], x_n[0])
                            if x0_val is None or x0_val < x_lo or x0_val > x_hi:
                                continue
                                
                            closest = np.argmin(np.abs(x_n - x0_val))
                            low = max(0, closest - 1)
                            high = min(len(x_n), closest + 2)
                            
                            if len(y) > closest:
                                window = np.maximum(np.abs(y[low:high]), 1e-6)
                                data_amp = float(np.max(window))
                                target_amp = data_amp / fano_factor
                                model_amp = max(abs(p0_base[free_i]), 1e-6)
                                ratio = target_amp / model_amp
                                if 0.01 < ratio < 100:
                                    p0_matrix[n, free_i] = target_amp

        return p0_matrix

    @staticmethod
    def compute_noise_stats(Y: np.ndarray, coef_noise: float):
        """Return (ymean, noise_level) used to flag noisy x-positions.

        This depends only on the raw data and coef_noise (not on the current
        parameter matrix), so callers that need to invoke
        apply_noise_threshold() more than once on the same Y (e.g. once
        before fitting, once after) can compute it a single time and pass
        it in via the `noise_stats` argument instead of paying for the
        median/smoothing pass twice.
        """
        ymean = moving_average_5(Y)
        return ymean, coef_noise * mad_noise(Y)  # noise_level: (N,) or scalar

    def apply_noise_threshold(self, x: np.ndarray, Y: np.ndarray, p_matrix: np.ndarray, fit_params: dict, p0_matrix=None, noise_stats=None):
        """Force ampli=0 and fwhm=0 for peaks located in noisy areas (highly vectorized)."""
        if fit_params is None:
            return
        coef_noise = float(fit_params.get("coef_noise", 0))
        if coef_noise <= 0:
            return

        N = Y.shape[0]

        if noise_stats is not None:
            ymean, noise_level = noise_stats
        else:
            ymean, noise_level = self.compute_noise_stats(Y, coef_noise)

        for model_name, slc, eval_fn, jac_fn, has_jac in self._peaks:
            peak_pnames = self._param_names[slc]
            x0_global_idx = None
            for local_j, pname_j in enumerate(peak_pnames):
                if "x0" in pname_j:
                    x0_global_idx = slc.start + local_j
                    break
            
            if x0_global_idx is None:
                continue
                
            if x0_global_idx in self._free_idx:
                free_idx = np.searchsorted(self._free_idx, x0_global_idx)
                x0_vals = (p0_matrix if p0_matrix is not None else p_matrix)[:, free_idx] # (N,)
            else:
                x0_vals = np.full(N, self._param_values[x0_global_idx]) # (N,)

            # Find closest index in x without materializing an (N, M) distance matrix.
            if x.ndim == 1:
                if N == 0:
                    inds = np.empty(0, dtype=np.intp)
                elif x0_vals.size > 0 and np.all(x0_vals == x0_vals[0]):
                    inds = int(np.argmin(np.abs(x - x0_vals[0])))
                elif x.size > 1 and np.all(x[1:] > x[:-1]):
                    hi = np.minimum(np.searchsorted(x, x0_vals, side="left"), x.size - 1)
                    lo = np.maximum(hi - 1, 0)
                    inds = np.where(
                        np.abs(x0_vals - x[lo]) <= np.abs(x[hi] - x0_vals),
                        lo,
                        hi,
                    )
                else:
                    inds = np.empty(N, dtype=np.intp)
                    for s in range(0, N, 256):
                        e = min(s + 256, N)
                        inds[s:e] = np.argmin(np.abs(x[None, :] - x0_vals[s:e, None]), axis=1)
            else:
                inds = np.empty(N, dtype=np.intp)
                for s in range(0, N, 256):
                    e = min(s + 256, N)
                    inds[s:e] = np.argmin(np.abs(x[s:e] - x0_vals[s:e, None]), axis=1)

            if isinstance(inds, int):
                ymean_at_x0 = ymean[:, inds] if Y.ndim == 2 else np.full(N, ymean[inds])
            else:
                ymean_at_x0 = ymean[np.arange(N), inds] if Y.ndim == 2 else ymean[inds]
            below_noise = ymean_at_x0 < noise_level # (N,) bool array

            for local_j, pname_j in enumerate(peak_pnames):
                global_idx = slc.start + local_j
                if global_idx in self._free_idx:
                    free_idx = np.searchsorted(self._free_idx, global_idx)
                    if "ampli" in pname_j or "fwhm" in pname_j:
                        p_matrix[below_noise, free_idx] = 0.0
                    elif p0_matrix is not None:
                        p_matrix[below_noise, free_idx] = p0_matrix[below_noise, free_idx]


# ── Helpers ──────────────────────────────────────────────────────────────

def _make_batched_scalar(scalar_fn, n_params):
    """Wrap a scalar model function as a batched function.

    Handles both 1D x (shared axis) and 2D x (per-spectrum axis).
    """
    def batched_fn(x, params):
        N = params.shape[0]
        M = x.shape[-1] if hasattr(x, 'shape') else len(x)
        Y = np.empty((N, M))
        for i in range(N):
            args = [params[i, j] for j in range(n_params)]
            xi = x[i] if (hasattr(x, 'ndim') and x.ndim == 2) else x
            Y[i] = scalar_fn(xi, *args)
        return Y
    return batched_fn


def eval_peak_initial(x, p_model):
    """Evaluate a peak model dictionary (from fit_model['peak_models']) on x.
    
    p_model is of format: {shape_name: {param_name: {'value': float, ...}}}
    """
    shape_name = list(p_model.keys())[0]
    param_hints = p_model[shape_name]
    
    if shape_name not in PEAK_MODEL_REGISTRY:
        return np.zeros_like(x)
        
    func, param_names = PEAK_MODEL_REGISTRY[shape_name]
    args = []
    for pname in param_names:
        hints = param_hints.get(pname, {})
        val = hints.get("value", 1.0)
        args.append(val)
        
    return func(x, *args)

