"""Batched Levenberg-Marquardt optimizer.

Solves N independent least-squares problems simultaneously using
NumPy tensor operations.  Normal-equation systems are assembled via
batched matrix multiplication and solved with batched LAPACK
(``np.linalg.solve``), falling back to per-matrix Cholesky/solve on
singular cases.

Bound handling uses simple projection (clipping) after each step.
"""

import inspect
import math

import numpy as np


def _finite_or_clean(arr):
    """Zero out any NaN/Inf in-place, but only pay for it when needed.

    `np.isfinite(...).all()` is a single fused pass, whereas
    `np.nan_to_num` internally runs separate isnan/isposinf/isneginf
    passes plus fancy-index assignments. Since analytical Jacobians are
    finite in the overwhelming majority of iterations, checking first
    avoids that extra cost on the common path.
    """
    if not np.isfinite(arr).all():
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _batched_solve(A, b):
    """Solve A @ x = b for each spectrum.

    Uses NumPy's batched ``np.linalg.solve`` (vectorized LAPACK across all
    ``Na`` systems) as the primary path for every batch size and parameter
    count, falling back to per-matrix SciPy Cholesky / ``np.linalg.solve`` /
    zeros only when a matrix in the batch is singular.

    Args:
        A: (Na, K, K) symmetric positive-definite matrices
        b: (Na, K) right-hand-side vectors

    Returns:
        x: (Na, K) solution vectors
    """
    Na, K = b.shape
    if Na == 0 or K == 0:
        return np.empty_like(b)

    # Batched C/LAPACK solve outperforms the Python cho_factor/cho_solve loop
    # across all realistic Na and K ranges (including small Na tails).
    try:
        return np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        pass

    # Per-matrix fallback when one or more systems in the batch are singular.
    # scipy.linalg is imported here so it stays off the app's startup path.
    from scipy.linalg import cho_factor, cho_solve
    x = np.empty_like(b)
    for i in range(Na):
        try:
            c, low = cho_factor(A[i])
            x[i] = cho_solve((c, low), b[i])
        except np.linalg.LinAlgError:
            try:
                x[i] = np.linalg.solve(A[i], b[i])
            except np.linalg.LinAlgError:
                x[i] = 0.0
    return x



def _vec_cholesky_solve_inplace(A, b, out_x):
    """Solve SPD systems A @ x = b in-place via vectorized Cholesky (L Lᵀ).

    Overwrites the lower triangle of ``A`` (storing ``1 / L_jj`` on the
    diagonal and ``L_ij`` strictly below it) and writes the solution into
    ``out_x``. Returns ``False`` if any pivot is ``<= 1e-30`` or non-finite so
    the caller can restore ``A`` and fall back to ``_batched_solve``.
    """
    _, K = b.shape
    for j in range(K):
        d = A[:, j, j]
        for k in range(j):
            Ljk = A[:, j, k]
            d = d - Ljk * Ljk
        if np.any(d <= 1e-30) or not np.isfinite(d).all():
            return False
        inv_ljj = 1.0 / np.sqrt(d)
        A[:, j, j] = inv_ljj
        for i in range(j + 1, K):
            val = A[:, i, j]
            for k in range(j):
                val = val - A[:, i, k] * A[:, j, k]
            A[:, i, j] = val * inv_ljj
    for i in range(K):
        val = b[:, i]
        for k in range(i):
            val = val - A[:, i, k] * out_x[:, k]
        out_x[:, i] = val * A[:, i, i]
    for i in range(K - 1, -1, -1):
        val = out_x[:, i]
        for k in range(i + 1, K):
            val = val - A[:, k, i] * out_x[:, k]
        out_x[:, i] = val * A[:, i, i]
    return True


def _normal_eq_sym_vecdot(J_knm, scaled_r, JTJ_out, JTr_out):
    """Assemble symmetric JᵀJ and Jᵀr from C-contiguous (K, Nr, M) slices.

    Computes only the upper triangle of JᵀJ and mirrors it, avoiding NumPy's
    non-BLAS fallback for small-K batched ``matmul`` (K <= 7).
    """
    K = J_knm.shape[0]
    for i in range(K):
        Ji = J_knm[i]
        np.vecdot(Ji, scaled_r, axis=-1, out=JTr_out[:, i])
        np.vecdot(Ji, Ji, axis=-1, out=JTJ_out[:, i, i])
        for j in range(i + 1, K):
            np.vecdot(Ji, J_knm[j], axis=-1, out=JTJ_out[:, i, j])
            JTJ_out[:, j, i] = JTJ_out[:, i, j]


def _robust_scale_factor(r, loss="linear", f_scale=1.0):
    """Compute IRLS residual scaling factor sqrt(rho'( (r / f_scale)^2 )).

    Args:
        r: Residuals array of any shape.
        loss: 'linear', 'soft_l1', or 'huber'.
        f_scale: Inlier/outlier margin scale (default 1.0).

    Returns:
        Scaling factor array (or scalar 1.0 for linear) matching r's shape.
    """
    if loss == "linear":
        return 1.0
    u = np.abs(r / f_scale)
    if loss == "soft_l1":
        scale = np.where(
            u > 1e150,
            1.0 / np.sqrt(np.maximum(u, 1e-30)),
            (1.0 + np.minimum(u, 1e150) ** 2) ** (-0.25),
        )
    elif loss == "huber":
        scale = np.where(
            u > 1.0,
            1.0 / np.sqrt(np.maximum(u, 1.0)),
            1.0,
        )
    else:
        raise ValueError(f"Unknown loss '{loss}'. Expected 'linear', 'soft_l1', or 'huber'.")
    if not np.isfinite(scale).all():
        np.nan_to_num(scale, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
    return scale


def _robust_cost(r, loss="linear", f_scale=1.0):
    """Compute the total loss cost sum(rho((r / f_scale)^2) * f_scale^2) per spectrum.

    For 'linear': sum(r^2)
    For 'soft_l1': sum(2 * f_scale^2 * (sqrt(1 + (r / f_scale)^2) - 1))
    For 'huber': sum(r^2 if |r| <= f_scale else 2 * f_scale * |r| - f_scale^2)

    Args:
        r: Residuals array of shape (..., M).
        loss: 'linear', 'soft_l1', or 'huber'.
        f_scale: Inlier/outlier margin scale (default 1.0).

    Returns:
        Cost per spectrum of shape (...).
    """
    if loss == "linear":
        return np.vecdot(r, r, axis=-1)
    u = np.abs(r / f_scale)
    if loss == "soft_l1":
        # 2 * r^2 / (sqrt(1 + u^2) + 1) avoids catastrophic cancellation for small u
        # and avoids overflow for large u.
        r_small = np.where(u > 1e150, 0.0, r)
        rho_scaled = np.where(
            u > 1e150,
            2.0 * f_scale * np.abs(r),
            2.0 * (r_small ** 2) / (np.sqrt(1.0 + np.minimum(u, 1e150) ** 2) + 1.0),
        )
    elif loss == "huber":
        r_inlier = np.where(u > 1.0, 0.0, r)
        rho_scaled = np.where(
            u <= 1.0,
            r_inlier ** 2,
            2.0 * f_scale * np.abs(r) - (f_scale ** 2),
        )
    else:
        raise ValueError(f"Unknown loss '{loss}'. Expected 'linear', 'soft_l1', or 'huber'.")
    if not np.isfinite(rho_scaled).all():
        np.nan_to_num(rho_scaled, copy=False, nan=0.0, posinf=1e30, neginf=0.0)
    return np.sum(rho_scaled, axis=-1)


def _lm_batch_core(
    x,
    Y_data,
    evaluate_fn,
    jacobian_fn,
    p,
    lo,
    hi,
    weights,
    weights_is_ones,
    max_iter,
    xtol,
    ftol,
    loss,
    f_scale,
    eval_buf,
    J_buf_base,
    progress_callback=None,
    cancel_check=None,
    progress_offset=0,
    progress_total=None,
    A_buf=None,
    dp_buf=None,
):
    """Run batched Levenberg-Marquardt on a single batch/chunk in-place on `p`."""
    N, M = Y_data.shape
    K = len(lo)
    if progress_total is None:
        progress_total = N

    # Initial residuals and cost
    Y_pred = evaluate_fn(x, p, out=eval_buf[:N]) if eval_buf is not None else evaluate_fn(x, p)
    if weights_is_ones:
        residuals = Y_pred - Y_data            # (N, M), distinct buffer from eval_buf
    else:
        residuals = weights * (Y_pred - Y_data)  # (N, M)
    cost = _robust_cost(residuals, loss, f_scale)  # (N,)
    cost_floor = np.maximum(cost * 1e-20, 1e-24)

    # Per-spectrum damping factor and status masks
    lam = np.full(N, 1e-2)
    converged = np.zeros(N, dtype=bool)
    invalid_init = ~np.isfinite(cost)
    if weights_is_ones:
        if M == 0:
            converged[~invalid_init] = True
    else:
        converged |= (weights.sum(axis=1) == 0) & ~invalid_init
    done = converged | invalid_init

    # Track consecutive rejections to detect stuck spectra
    consecutive_rejects = np.zeros(N, dtype=int)
    MAX_REJECTS = 15  # mark as converged (stuck) after this many

    # Taylor-consistent companion xtol guard for ftol, while preserving exact
    # xtol behavior for zero-cost / pure-xtol (ftol <= 0) fits.
    effective_xtol = max(xtol, min(1e-3, 10.0 * np.sqrt(max(ftol, 0.0))))
    xtol_floor = max(xtol, 1e-15)

    def _check_conv(old_c, new_c, p_old, p_new, lam_s, floor_s):
        dp_actual = p_new - p_old
        rel_cost_change = np.abs(old_c - new_c) / (new_c + 1e-30)
        if K > 0:
            dp_abs = np.abs(dp_actual)
            p_old_abs = np.abs(p_old)
            dp_rel = np.mean(dp_abs / np.maximum(p_old_abs, 1.0), axis=1)
        else:
            dp_rel = np.zeros_like(new_c)
        conv = ((rel_cost_change < ftol) & (dp_rel < effective_xtol)) | (dp_rel == 0.0)
        if K > 0:
            need_xtol = (~conv) & (lam_s <= 1.0) & ((ftol <= 0.0) | (new_c <= floor_s))
            if need_xtol.any():
                dp_max_rel = np.max(
                    dp_abs[need_xtol] / (xtol_floor + p_old_abs[need_xtol]), axis=1
                )
                conv[need_xtol] = dp_max_rel < xtol
        return conv

    # Cache of the normal-equation terms (JᵀJ, Jᵀr) per spectrum.
    JTJ_cache = np.empty((N, K, K), dtype=np.float64)
    JTr_cache = np.empty((N, K), dtype=np.float64)
    dirty = np.ones(N, dtype=bool)
    cancelled = False

    for iteration in range(max_iter):
        if cancel_check and cancel_check():
            cancelled = True
            break

        active = ~done
        n_active = int(active.sum())
        if n_active == 0:
            break

        all_active = (n_active == N)
        if all_active:
            active_idx = None
            p_active = p
            x_active = x
            all_recompute = bool(dirty.all())
            recompute_idx = None if all_recompute else np.where(dirty)[0]
            n_recompute = N if all_recompute else recompute_idx.size
        else:
            active_idx = np.where(active)[0]
            p_active = p[active_idx]
            x_active = x[active_idx] if x.ndim == 2 else x
            all_recompute = False
            recompute_idx = active_idx[dirty[active_idx]]
            n_recompute = recompute_idx.size

        # ── Recompute the Jacobian/normal-equations only where stale ──
        if n_recompute:
            if all_recompute:
                p_r = p
                x_r = x
                res_r = residuals
                w_r_hard = None if weights_is_ones else weights
            else:
                p_r = p[recompute_idx]
                x_r = x[recompute_idx] if x.ndim == 2 else x
                res_r = residuals[recompute_idx]
                w_r_hard = None if weights_is_ones else weights[recompute_idx]

            if J_buf_base is not None:
                J_knm_r = J_buf_base[:, :n_recompute, :]
                J_r = J_knm_r.transpose(1, 2, 0)
                jacobian_fn(x_r, p_r, out=J_r)
                _finite_or_clean(J_knm_r)
            else:
                J_knm_r = None
                J_r = jacobian_fn(x_r, p_r)          # (Nr, M, K)
                _finite_or_clean(J_r)

            # ── Normal equations: (JᵀJ + λ·diag(JᵀJ)) δp = -Jᵀr ──
            if loss != "linear":
                w_r = _robust_scale_factor(res_r, loss, f_scale)
                scale_r = w_r if weights_is_ones else (w_r_hard * w_r)
                J_r *= scale_r[:, :, None]
                scaled_r_r = w_r * res_r
            else:
                if not weights_is_ones:
                    J_r *= w_r_hard[:, :, None]
                scaled_r_r = res_r

            if J_knm_r is not None and 1 <= K <= 7 and n_recompute >= 16:
                if all_recompute:
                    _normal_eq_sym_vecdot(J_knm_r, scaled_r_r, JTJ_cache, JTr_cache)
                    dirty.fill(False)
                else:
                    JTJ_sub = (
                        A_buf[:n_recompute]
                        if A_buf is not None
                        else np.empty((n_recompute, K, K), dtype=np.float64)
                    )
                    JTr_sub = (
                        dp_buf[:n_recompute]
                        if dp_buf is not None
                        else np.empty((n_recompute, K), dtype=np.float64)
                    )
                    _normal_eq_sym_vecdot(J_knm_r, scaled_r_r, JTJ_sub, JTr_sub)
                    JTJ_cache[recompute_idx] = JTJ_sub
                    JTr_cache[recompute_idx] = JTr_sub
                    dirty[recompute_idx] = False
            else:
                JT_r = J_r.transpose(0, 2, 1)
                # np.matmul dispatches to batched BLAS gemm for larger K; when J_r is
                # backed by (K, Nr, M), the contraction axis M is stride-8 contiguous.
                if all_recompute:
                    np.matmul(JT_r, J_r, out=JTJ_cache)
                    np.matmul(JT_r, scaled_r_r[:, :, None], out=JTr_cache[:, :, None])
                    dirty.fill(False)
                else:
                    JTJ_cache[recompute_idx] = JT_r @ J_r
                    JTr_cache[recompute_idx] = (JT_r @ scaled_r_r[:, :, None])[:, :, 0]
                    dirty[recompute_idx] = False

        if all_active:
            JTJ = JTJ_cache
            JTr = JTr_cache
            lam_a = lam
        else:
            JTJ = JTJ_cache[active_idx]
            JTr = JTr_cache[active_idx]
            lam_a = lam[active_idx]

        # Damping: add λ·max(diag(JᵀJ), 1e-12) via flat strided diagonal view
        if A_buf is not None:
            A = A_buf[:n_active]
            np.copyto(A, JTJ)
        else:
            A = JTJ.copy()
        if K > 0:
            A_diag = A.reshape(n_active, K * K)[:, ::K + 1]
            A_diag += lam_a[:, None] * np.maximum(A_diag, 1e-12)

        # Solve normal equations via vectorized SPD Cholesky, falling back to LAPACK
        neg_JTr = -JTr
        if dp_buf is not None:
            dp = dp_buf[:n_active]
            if 1 <= K <= 9 and n_active >= 6 * K * K:
                if not _vec_cholesky_solve_inplace(A, neg_JTr, dp):
                    np.copyto(A, JTJ)
                    A_diag = A.reshape(n_active, K * K)[:, ::K + 1]
                    A_diag += lam_a[:, None] * np.maximum(A_diag, 1e-12)
                    dp[:] = _batched_solve(A, neg_JTr)
            else:
                dp[:] = _batched_solve(A, neg_JTr)
        else:
            if 1 <= K <= 9 and n_active >= 6 * K * K:
                dp = np.empty_like(neg_JTr)
                if not _vec_cholesky_solve_inplace(A, neg_JTr, dp):
                    np.copyto(A, JTJ)
                    A_diag = A.reshape(n_active, K * K)[:, ::K + 1]
                    A_diag += lam_a[:, None] * np.maximum(A_diag, 1e-12)
                    dp = _batched_solve(A, neg_JTr)
            else:
                dp = _batched_solve(A, neg_JTr)

        # Replace NaN steps with zero
        _finite_or_clean(dp)

        # ── Trial step with projection ──
        p_trial_active = np.clip(p_active + dp, lo, hi)

        # Evaluate only the active spectra
        Y_active = Y_data if all_active else Y_data[active_idx]
        w_active = None if weights_is_ones else (weights if all_active else weights[active_idx])
        if eval_buf is not None:
            r_trial_active = evaluate_fn(x_active, p_trial_active, out=eval_buf[:n_active])
            r_trial_active -= Y_active
            if not weights_is_ones:
                r_trial_active *= w_active
        else:
            Y_trial_active = evaluate_fn(x_active, p_trial_active)
            r_trial_active = (
                Y_trial_active - Y_active
                if weights_is_ones
                else w_active * (Y_trial_active - Y_active)
            )
        cost_trial_active = _robust_cost(r_trial_active, loss, f_scale)

        cost_active = cost if all_active else cost[active_idx]
        # Guard against IEEE-754 (+inf <= +inf) accepting overflowed trial steps
        improved_active = np.isfinite(cost_trial_active) & (cost_trial_active <= cost_active)
        worsened_active = ~improved_active

        if all_active:
            if improved_active.any():
                if improved_active.all():
                    old_cost_improved = cost.copy()
                    newly_conv = _check_conv(
                        old_cost_improved, cost_trial_active, p, p_trial_active, lam, cost_floor
                    )
                    p[:] = p_trial_active
                    residuals[:] = r_trial_active
                    cost[:] = cost_trial_active
                    dirty.fill(True)
                    converged |= newly_conv
                    done |= newly_conv
                    lam[:] = np.maximum(lam / 3.0, 1e-10)
                    consecutive_rejects.fill(0)
                else:
                    improved_idx = np.where(improved_active)[0]
                    worsened_idx = np.where(worsened_active)[0]
                    old_cost_improved = cost[improved_idx].copy()
                    newly_conv = _check_conv(
                        old_cost_improved,
                        cost_trial_active[improved_idx],
                        p[improved_idx],
                        p_trial_active[improved_idx],
                        lam[improved_idx],
                        cost_floor[improved_idx],
                    )
                    p[improved_idx] = p_trial_active[improved_idx]
                    residuals[improved_idx] = r_trial_active[improved_idx]
                    cost[improved_idx] = cost_trial_active[improved_idx]
                    dirty[improved_idx] = True
                    converged[improved_idx[newly_conv]] = True
                    done[improved_idx[newly_conv]] = True

                    lam[improved_idx] = np.maximum(lam[improved_idx] / 3.0, 1e-10)
                    lam[worsened_idx] = np.minimum(lam[worsened_idx] * 2.5, 1e10)
                    consecutive_rejects[improved_idx] = 0
                    consecutive_rejects[worsened_idx] += 1
            else:
                lam[:] = np.minimum(lam * 2.5, 1e10)
                consecutive_rejects += 1
        else:
            improved_idx = active_idx[improved_active]
            worsened_idx = active_idx[worsened_active]

            if improved_active.any():
                old_cost_improved = cost[improved_idx].copy()
                newly_conv = _check_conv(
                    old_cost_improved,
                    cost_trial_active[improved_active],
                    p_active[improved_active],
                    p_trial_active[improved_active],
                    lam[improved_idx],
                    cost_floor[improved_idx],
                )
                p[improved_idx] = p_trial_active[improved_active]
                residuals[improved_idx] = r_trial_active[improved_active]
                cost[improved_idx] = cost_trial_active[improved_active]
                dirty[improved_idx] = True
                converged[improved_idx[newly_conv]] = True
                done[improved_idx[newly_conv]] = True

            lam[improved_idx] = np.maximum(lam[improved_idx] / 3.0, 1e-10)
            lam[worsened_idx] = np.minimum(lam[worsened_idx] * 2.5, 1e10)
            consecutive_rejects[improved_idx] = 0
            consecutive_rejects[worsened_idx] += 1

        # Mark stuck valid spectra as converged
        stuck = (consecutive_rejects >= MAX_REJECTS) & ~invalid_init
        converged |= stuck
        done |= stuck

        # ── Progress ──
        if progress_callback:
            progress_callback(progress_offset + int(done.sum()), progress_total)

    return p, converged.copy(), cost, cancelled


def _lm_single_core(
    x,
    Y_data,
    evaluate_fn,
    jacobian_fn,
    p,
    lo,
    hi,
    weights,
    weights_is_ones,
    max_iter,
    xtol,
    ftol,
    loss,
    f_scale,
    eval_buf,
    J_buf_base,
    progress_callback=None,
    cancel_check=None,
    progress_offset=0,
    progress_total=None,
    A_buf=None,
    dp_buf=None,
):
    """Scalar-bookkeeping fast path of Levenberg-Marquardt for N == 1."""
    M = Y_data.shape[1]
    K = len(lo)
    if progress_total is None:
        progress_total = 1

    y_data0 = Y_data[0]
    w0 = None if weights_is_ones else weights[0]
    Y_pred = evaluate_fn(x, p, out=eval_buf[:1]) if eval_buf is not None else evaluate_fn(x, p)
    res0 = (Y_pred[0] - y_data0) if weights_is_ones else (w0 * (Y_pred[0] - y_data0))
    cost0 = float(_robust_cost(res0, loss, f_scale))
    cost_floor0 = max(cost0 * 1e-20, 1e-24)

    lam0 = 1e-2
    converged0 = False
    invalid_init0 = not math.isfinite(cost0)
    if not invalid_init0:
        if weights_is_ones:
            if M == 0:
                converged0 = True
        elif float(w0.sum()) == 0.0:
            converged0 = True
    done0 = converged0 or invalid_init0

    rej0 = 0
    MAX_REJECTS = 15
    effective_xtol = max(xtol, min(1e-3, 10.0 * math.sqrt(max(ftol, 0.0))))
    xtol_floor = max(xtol, 1e-15)

    p0 = p[0]
    p_trial = np.empty((1, K), dtype=np.float64) if K > 0 else p
    p_trial0 = p_trial[0]
    JTJ0 = np.empty((K, K), dtype=np.float64)
    JTr0 = np.empty(K, dtype=np.float64)
    A0 = A_buf[0] if A_buf is not None else np.empty((K, K), dtype=np.float64)
    J_knm = J_buf_base[:, :1, :] if (J_buf_base is not None and K > 0) else None
    J_r_buf = J_knm.transpose(1, 2, 0) if J_knm is not None else None
    J_km_buf = J_knm[:, 0, :] if J_knm is not None else None

    dirty0 = True
    cancelled = False
    is_linear = (loss == "linear")

    for _ in range(max_iter):
        if cancel_check and cancel_check():
            cancelled = True
            break
        if done0:
            break

        if dirty0 and K > 0:
            if J_knm is not None:
                jacobian_fn(x, p, out=J_r_buf)
                _finite_or_clean(J_knm)
                J_km = J_km_buf
            else:
                J_r = jacobian_fn(x, p)
                _finite_or_clean(J_r)
                J_km = J_r[0].T

            if not is_linear:
                w_r = _robust_scale_factor(res0, loss, f_scale)
                scale_r = w_r if weights_is_ones else (w0 * w_r)
                J_km *= scale_r[None, :]
                scaled_r0 = w_r * res0
            else:
                if not weights_is_ones:
                    J_km *= w0[None, :]
                scaled_r0 = res0

            np.dot(J_km, J_km.T, out=JTJ0)
            np.dot(J_km, scaled_r0, out=JTr0)
            dirty0 = False

        if K > 0:
            np.copyto(A0, JTJ0)
            A0_diag = A0.reshape(K * K)[::K + 1]
            A0_diag += lam0 * np.maximum(A0_diag, 1e-12)
            neg_JTr0 = -JTr0
            try:
                dp0 = np.linalg.solve(A0, neg_JTr0)
            except np.linalg.LinAlgError:
                np.copyto(A0, JTJ0)
                A0_diag = A0.reshape(K * K)[::K + 1]
                A0_diag += lam0 * np.maximum(A0_diag, 1e-12)
                dp0 = _batched_solve(A0[None, :, :], neg_JTr0[None, :])[0]
            _finite_or_clean(dp0)
            np.add(p0, dp0, out=p_trial0)
            np.clip(p_trial0, lo, hi, out=p_trial0)

        if eval_buf is not None:
            r_trial0 = evaluate_fn(x, p_trial, out=eval_buf[:1])[0]
            r_trial0 -= y_data0
            if not weights_is_ones:
                r_trial0 *= w0
        else:
            Y_trial = evaluate_fn(x, p_trial)
            r_trial0 = (
                (Y_trial[0] - y_data0)
                if weights_is_ones
                else (w0 * (Y_trial[0] - y_data0))
            )
        cost_trial0 = float(_robust_cost(r_trial0, loss, f_scale))

        if math.isfinite(cost_trial0) and cost_trial0 <= cost0:
            rel_cost_change = abs(cost0 - cost_trial0) / (cost_trial0 + 1e-30)
            if K > 0:
                dp_abs = np.abs(p_trial0 - p0)
                p_old_abs = np.abs(p0)
                dp_rel = float(np.mean(dp_abs / np.maximum(p_old_abs, 1.0)))
            else:
                dp_rel = 0.0
            newly_conv = (
                (rel_cost_change < ftol and dp_rel < effective_xtol)
                or dp_rel == 0.0
            )
            if (
                not newly_conv
                and K > 0
                and lam0 <= 1.0
                and (ftol <= 0.0 or cost_trial0 <= cost_floor0)
            ):
                dp_max_rel = float(np.max(dp_abs / (xtol_floor + p_old_abs)))
                newly_conv = dp_max_rel < xtol
            if K > 0:
                p0[:] = p_trial0
            res0[:] = r_trial0
            cost0 = cost_trial0
            dirty0 = True
            if newly_conv:
                converged0 = True
                done0 = True
            lam0 = max(lam0 / 3.0, 1e-10)
            rej0 = 0
        else:
            lam0 = min(lam0 * 2.5, 1e10)
            rej0 += 1

        if rej0 >= MAX_REJECTS and not invalid_init0:
            converged0 = True
            done0 = True

        if progress_callback:
            progress_callback(progress_offset + (1 if done0 else 0), progress_total)

    return p, np.array([converged0], dtype=bool), np.array([cost0], dtype=np.float64), cancelled


def batched_levenberg_marquardt(
    x,                  # (M,)
    Y_data,             # (N, M)
    evaluate_fn,        # callable(x, p) → (N, M)
    jacobian_fn,        # callable(x, p) → (N, M, K)
    p0,                 # (N, K) or (K,)
    lower_bounds,       # (K,)
    upper_bounds,       # (K,)
    weights=None,       # (N, M) or (M,)
    max_iter=200,
    xtol=1e-4,
    ftol=1e-4,
    loss="linear",
    f_scale=1.0,
    progress_callback=None,
    cancel_check=None,
):
    """Fit N spectra simultaneously using batched Levenberg-Marquardt.

    Supports standard least squares ('linear') and robust loss functions
    ('soft_l1', 'huber') via Iteratively Reweighted Least Squares (IRLS)
    residual and Jacobian scaling.

    Args:
        x: (M,) or (N, M) wavenumber axis
        Y_data: (N, M) intensity matrix
        evaluate_fn: callable(x, p) -> (N, M)
        jacobian_fn: callable(x, p) -> (N, M, K)
        p0: (N, K) or (K,) initial parameter guess
        lower_bounds: (K,) lower bounds
        upper_bounds: (K,) upper bounds
        weights: (N, M) or (M,) hard weights (e.g. from noise/exclusion mask)
        max_iter: int, maximum iterations
        xtol: float, relative parameter tolerance
        ftol: float, relative cost tolerance
        loss: str, 'linear' (default), 'soft_l1', or 'huber'
        f_scale: float, inlier/outlier margin scale (default 1.0)
        progress_callback: callable(current, total)
        cancel_check: callable() -> bool

    Returns
    -------
    p_opt : (N, K) optimised parameters
    success : (N,) bool array
    cost : (N,) final sum-of-squared-residuals
    """
    if loss not in ("linear", "soft_l1", "huber"):
        raise ValueError(f"Unknown loss '{loss}'. Expected 'linear', 'soft_l1', or 'huber'.")
    if f_scale <= 0:
        raise ValueError(f"f_scale must be positive, got {f_scale}")
    N, M = Y_data.shape
    K = len(lower_bounds)
    lo = np.asarray(lower_bounds, dtype=np.float64)
    hi = np.asarray(upper_bounds, dtype=np.float64)

    weights_is_ones = False
    if weights is None:
        weights_is_ones = True
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim == 1:
            weights = np.tile(weights, (N, 1))
        if weights.shape != (N, M):
            raise ValueError(f"weights must have shape ({N}, {M}), got {weights.shape}")
        weights_is_ones = bool(np.all(weights == 1.0))

    # Broadcast p0 if 1-D
    if p0.ndim == 1:
        p = np.tile(p0, (N, 1)).astype(np.float64)
    else:
        p = p0.astype(np.float64).copy()

    # Clip initial guess to bounds
    p = np.clip(p, lo, hi)

    # Guard against masked NaNs (0.0 * NaN = NaN) and pre-filter zero-weight or
    # unmasked non-finite rows before sizing optimizer buffers.
    Y_work = Y_data
    invalid_rows = np.zeros(N, dtype=bool)
    if N > 0 and M > 0 and not np.isfinite(Y_data).all():
        Y_work = Y_data.copy()
        if not weights_is_ones:
            zero_bad = (weights == 0.0) & ~np.isfinite(Y_work)
            if zero_bad.any():
                Y_work[zero_bad] = 0.0
        invalid_rows = ~np.all(np.isfinite(Y_work), axis=1)

    zero_w_rows = (
        (weights.sum(axis=1) == 0)
        if (not weights_is_ones and N > 0 and M > 0)
        else np.zeros(N, dtype=bool)
    )
    run_mask = ~invalid_rows & ~zero_w_rows

    if getattr(evaluate_fn, "_supports_out", False):
        _eval_supports_out = True
    else:
        try:
            _eval_supports_out = "out" in inspect.signature(evaluate_fn).parameters
        except (TypeError, ValueError):
            _eval_supports_out = False
    if getattr(jacobian_fn, "_supports_out", False):
        _jac_supports_out = True
    else:
        try:
            _jac_supports_out = "out" in inspect.signature(jacobian_fn).parameters
        except (TypeError, ValueError):
            _jac_supports_out = False

    def _run_active(x_run, Y_run, p_run, w_run, w_run_ones, progress_offset):
        N_r = Y_run.shape[0]
        mk = max(M * max(K, 1), 1)
        if N_r * mk > 2_097_152 or (N_r >= 2048 and N_r * mk > 1_048_576):
            raw_chunk = max(512, min(1024, 524_288 // mk))
            chunk_size = ((raw_chunk + 255) // 256) * 256
        else:
            chunk_size = N_r

        buf_n = min(N_r, max(chunk_size, 1))
        eval_buf = np.empty((buf_n, M), dtype=np.float64) if _eval_supports_out and N_r > 0 else None
        J_buf_base = np.empty((K, buf_n, M), dtype=np.float64) if _jac_supports_out and N_r > 0 and K > 0 else None
        A_buf = np.empty((buf_n, K, K), dtype=np.float64) if N_r > 0 and K > 0 else None
        dp_buf = np.empty((buf_n, K), dtype=np.float64) if N_r > 0 and K > 0 else None

        if chunk_size >= N_r:
            core_fn = _lm_single_core if N_r == 1 else _lm_batch_core
            p_opt, s_opt, c_opt, _ = core_fn(
                x=x_run,
                Y_data=Y_run,
                evaluate_fn=evaluate_fn,
                jacobian_fn=jacobian_fn,
                p=p_run,
                lo=lo,
                hi=hi,
                weights=w_run,
                weights_is_ones=w_run_ones,
                max_iter=max_iter,
                xtol=xtol,
                ftol=ftol,
                loss=loss,
                f_scale=f_scale,
                eval_buf=eval_buf,
                J_buf_base=J_buf_base,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                progress_offset=progress_offset,
                progress_total=N,
                A_buf=A_buf,
                dp_buf=dp_buf,
            )
            return p_opt, s_opt, c_opt

        s_out = np.zeros(N_r, dtype=bool)
        c_out = np.empty(N_r, dtype=np.float64)
        completed_conv = progress_offset

        for start in range(0, N_r, chunk_size):
            end = min(start + chunk_size, N_r)
            x_c = x_run[start:end] if x_run.ndim == 2 else x_run
            Y_c = Y_run[start:end]
            w_c = None if w_run_ones else w_run[start:end]
            w_c_ones = True if w_run_ones else bool(np.all(w_c == 1.0))

            _, s_c, c_c, cancelled = _lm_batch_core(
                x=x_c,
                Y_data=Y_c,
                evaluate_fn=evaluate_fn,
                jacobian_fn=jacobian_fn,
                p=p_run[start:end],
                lo=lo,
                hi=hi,
                weights=w_c,
                weights_is_ones=w_c_ones,
                max_iter=max_iter,
                xtol=xtol,
                ftol=ftol,
                loss=loss,
                f_scale=f_scale,
                eval_buf=eval_buf,
                J_buf_base=J_buf_base,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                progress_offset=completed_conv,
                progress_total=N,
                A_buf=A_buf,
                dp_buf=dp_buf,
            )
            s_out[start:end] = s_c
            c_out[start:end] = c_c
            completed_conv += int(s_c.sum())
            if cancelled:
                if end < N_r:
                    x_rem = x_run[end:] if x_run.ndim == 2 else x_run
                    Y_rem_pred = evaluate_fn(x_rem, p_run[end:])
                    r_rem = (
                        Y_rem_pred - Y_run[end:]
                        if w_run_ones
                        else w_run[end:] * (Y_rem_pred - Y_run[end:])
                    )
                    c_out[end:] = _robust_cost(r_rem, loss, f_scale)
                break

        return p_run, s_out, c_out

    if run_mask.all():
        return _run_active(x, Y_work, p, weights, weights_is_ones, progress_offset=0)

    success = np.zeros(N, dtype=bool)
    cost = np.zeros(N, dtype=np.float64)
    success[zero_w_rows & ~invalid_rows] = True
    cost[invalid_rows] = np.nan
    initial_done = int((~run_mask).sum())

    if run_mask.any():
        run_idx = np.where(run_mask)[0]
        x_run = x[run_idx] if x.ndim == 2 else x
        w_run = None if weights_is_ones else weights[run_idx]
        w_run_ones = True if weights_is_ones else bool(np.all(w_run == 1.0))
        p_sub, s_sub, c_sub = _run_active(
            x_run, Y_work[run_idx], p[run_idx], w_run, w_run_ones, progress_offset=initial_done
        )
        p[run_idx] = p_sub
        success[run_idx] = s_sub
        cost[run_idx] = c_sub
    elif progress_callback:
        progress_callback(N, N)

    return p, success, cost
