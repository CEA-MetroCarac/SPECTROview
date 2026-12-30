"""Classical Least Squares (CLS) fitting engine — pure NumPy computation, no Qt dependencies.

Implements supervised linear unmixing with optional simultaneous polynomial
baseline fitting using discrete-orthonormalized Legendre polynomials and exact
Schur-complement projection onto the component Gram matrix:

    Y = C @ L + Gamma @ Q_P.T + E

Because baseline coefficients Gamma are unconstrained while component scores C
may be constrained non-negative (NNLS), minimizing over Gamma analytically
reduces the joint optimization to an exact K-variable problem on projected Gram
matrices without ever materializing (N, M) projected or residual arrays.

Heavy third-party imports (``scipy.optimize.nnls``) remain strictly deferred
inside the rare ill-conditioned fallback branch to preserve fast startup time.

References
----------
.. [1] C. L. Lawson and R. J. Hanson, *Solving Least Squares Problems*,
       SIAM, 1995.
.. [2] A. Cichocki, R. Zdunek, and S. Amari, "Hierarchical ALS algorithms for
       nonnegative matrix and 3D tensor factorization," *LNCS*, vol. 4666,
       pp. 169-176, 2007.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

_EPS = 1e-15
_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")

VALID_REF_NORMS: tuple[str, ...] = ("none", "max", "l2", "area")


# ═══════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════


@dataclass
class CLSReference:
    """A single pure-component reference spectrum (loading) for CLS fitting."""

    name: str
    x: np.ndarray
    y: np.ndarray
    color: str | None = None
    enabled: bool = True
    source_kind: str = ""  # "workspace", "cross_workspace", "roi_avg", "file", "api"
    source_id: str = ""
    is_baseline_subtracted: bool | None = None


@dataclass
class CLSConfig:
    """Configuration parameters for Classical Least Squares (CLS) fitting."""

    x_min: float | None = None
    x_max: float | None = None
    ref_norm: str = "max"          # "none", "max", "l2", "area"
    normalize_scores: bool = False
    non_negative: bool = True
    single_loading: bool = False
    add_baseline: bool = True
    baseline_order: int = 1        # 0..4
    ridge_alpha: float = 0.0
    chunk_size: int = 8192


@dataclass
class CLSResult:
    """Container for CLS fitting results and quality/collinearity diagnostics."""

    scores: np.ndarray                     # (N, K) displayed scores (raw or %)
    raw_scores: np.ndarray                 # (N, K) physical multipliers for reconstruction
    loadings_aligned: np.ndarray           # (K, M) aligned & normalized loadings
    x_axis: np.ndarray                     # (M,) ascending fitting axis
    ref_names: list[str]
    ref_colors: list[str | None]
    baseline_coeffs: np.ndarray | None     # (N, d+1) in orthonormal Q_P basis
    baseline_basis: np.ndarray | None      # (M, d+1) orthonormal Legendre Q_P
    residual_l2: np.ndarray                # (N,) L2 residual norm ||e_i||_2
    rmse: np.ndarray                       # (N,) RMSE adjusted by effective DOF
    error_pct: np.ndarray                  # (N,) 100 * ||e_i||_2 / ||y_i - b_i||_2
    r2: np.ndarray                         # (N,) R² vs baseline-corrected signal variance
    dominant_idx: np.ndarray               # (N,) int64 (0..K-1, or -1 for invalid/zero)
    condition_number: float
    vif: np.ndarray                        # (K,) Variance Inflation Factors
    coeff_se: np.ndarray                   # (N, K) OLS / active-set SE estimates
    fit_mask: np.ndarray                   # (M_target,) bool mask on sorted target axis
    target_sort_order: np.ndarray          # (M_target,) permutation sorting original x_target
    config: CLSConfig = field(default_factory=CLSConfig)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_components(self) -> int:
        return int(self.loadings_aligned.shape[0])

    @property
    def n_spectra(self) -> int:
        return int(self.scores.shape[0])


# ═══════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════


def _sort_dedup_1d(x: np.ndarray, y: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Validate finite 1D spectral pair, sort X ascending, and merge duplicate X values."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size:
        raise ValueError(f"Reference '{label}' must have matching 1D x and y arrays.")
    if xa.size < 2:
        raise ValueError(f"Reference '{label}' requires at least 2 spectral points.")
    finite = np.isfinite(xa) & np.isfinite(ya)
    if not np.all(finite):
        xa = xa[finite]
        ya = ya[finite]
        if xa.size < 2:
            raise ValueError(
                f"Reference '{label}' has fewer than 2 finite spectral points."
            )

    order = np.argsort(xa, kind="mergesort")
    xs = xa[order]
    ys = ya[order]
    if xs.size > 1 and np.any(np.diff(xs) == 0.0):
        uniq_x, inv = np.unique(xs, return_inverse=True)
        sums = np.zeros(uniq_x.size, dtype=np.float64)
        counts = np.zeros(uniq_x.size, dtype=np.float64)
        np.add.at(sums, inv, ys)
        np.add.at(counts, inv, 1.0)
        xs = uniq_x
        ys = sums / counts
        if xs.size < 2:
            raise ValueError(
                f"Reference '{label}' must span at least 2 distinct x values."
            )
    return xs, ys


def _canonical_sort_order(x_target: np.ndarray) -> np.ndarray:
    """Return index permutation sorting 1D finite ``x_target`` ascending."""
    xt = np.asarray(x_target, dtype=np.float64)
    if xt.ndim != 1 or xt.size < 2:
        raise ValueError("Target x_axis must be a 1D array with at least 2 points.")
    if not np.all(np.isfinite(xt)):
        raise ValueError("Target x_axis contains non-finite values.")
    diffs = np.diff(xt)
    if np.all(diffs >= 0.0):
        return np.arange(xt.size, dtype=np.int64)
    if np.all(diffs <= 0.0):
        return np.arange(xt.size - 1, -1, -1, dtype=np.int64)
    return np.argsort(xt, kind="mergesort").astype(np.int64)


def _solve_gram_nnls_chunk(
    G_reg: np.ndarray,
    B_tilde: np.ndarray,
    G_pinv: np.ndarray,
    *,
    tol: float = 1e-10,
    max_sweeps: int = 150,
) -> np.ndarray:
    """Solve ``min_{c >= 0} 0.5 c^T G_reg c - b^T c`` vectorized over rows of ``B_tilde``.

    Strategy:
      1. Warm-start by clamping the unconstrained Gram solution ``B_tilde @ G_pinv.T``.
      2. Check KKT optimality conditions across all rows simultaneously.
      3. Run vectorized Projected Coordinate Descent (HALS) only on rows that violate KKT.
      4. If rare severely ill-conditioned rows remain unconverged, invoke exact active-set
         ``scipy.optimize.nnls`` on a symmetric square-root factor of ``G_reg`` for *only*
         those rows.
    """
    n_rows, K = B_tilde.shape
    if n_rows == 0 or K == 0:
        return np.zeros((n_rows, K), dtype=np.float64)

    C = np.maximum(0.0, B_tilde @ G_pinv.T)

    # Scale tolerance relative to gradient magnitude for numerical invariance across units
    b_scale = np.maximum(np.max(np.abs(B_tilde), axis=1), 1.0)
    row_tol = tol * b_scale

    def _kkt_violation(C_sub: np.ndarray, B_sub: np.ndarray) -> np.ndarray:
        grad = C_sub @ G_reg - B_sub
        pos_mask = C_sub > 0.0
        # KKT: grad >= 0 everywhere and grad == 0 wherever c_k > 0
        return np.max(np.maximum(-grad, np.where(pos_mask, np.abs(grad), 0.0)), axis=1)

    if K == 1:
        g00 = float(G_reg[0, 0])
        if g00 > _EPS:
            return np.maximum(0.0, B_tilde / g00)
        return np.zeros_like(B_tilde)

    viol = _kkt_violation(C, B_tilde)
    active = np.nonzero(viol > row_tol)[0]
    if active.size == 0:
        return C

    diag_G = np.diag(G_reg)
    safe_diag = np.where(diag_G > _EPS, diag_G, 1.0)
    C_act = C[active].copy()
    B_act = B_tilde[active]
    tol_act = row_tol[active]

    for sweep in range(max_sweeps):
        for k in range(K):
            if diag_G[k] <= _EPS:
                C_act[:, k] = 0.0
                continue
            r_k = B_act[:, k] - C_act @ G_reg[:, k] + C_act[:, k] * diag_G[k]
            C_act[:, k] = np.maximum(0.0, r_k / safe_diag[k])
        if (sweep + 1) % 10 == 0:
            if np.all(_kkt_violation(C_act, B_act) <= tol_act):
                break

    C[active] = C_act

    # Exact active-set fallback strictly for any stubborn ill-conditioned rows
    rem_local = np.nonzero(_kkt_violation(C_act, B_act) > tol_act)[0]
    if rem_local.size > 0:
        from scipy.optimize import nnls as scipy_nnls

        eigvals, eigvecs = np.linalg.eigh(0.5 * (G_reg + G_reg.T))
        pos = eigvals > 1e-14 * max(float(np.max(eigvals)), 1.0)
        if np.any(pos):
            s = np.sqrt(eigvals[pos])
            V = eigvecs[:, pos]
            # R_G^T R_G = G_reg_psd, RHS = diag(1/s) @ V^T @ b
            R_G = s[:, None] * V.T
            inv_s_Vt = (1.0 / s)[:, None] * V.T
            B_rem = B_act[rem_local]
            RHS_rem = B_rem @ inv_s_Vt.T
            C_rem = np.empty((rem_local.size, K), dtype=np.float64)
            for idx in range(rem_local.size):
                C_rem[idx], _ = scipy_nnls(R_G, RHS_rem[idx])
            C[active[rem_local]] = C_rem

    return C


# ═══════════════════════════════════════════════════════════════════════
# Core CLS engine
# ═══════════════════════════════════════════════════════════════════════


class MCLS:
    """Classical Least Squares (CLS) and Extended CLS (E-CLS) solver."""

    @staticmethod
    def align_and_intersect(
        x_target: np.ndarray,
        Y_target: np.ndarray,
        references: Sequence[CLSReference],
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        min_points: int = 4,
    ) -> tuple[np.ndarray, np.ndarray, list[CLSReference], np.ndarray, np.ndarray]:
        """Strictly intersect target & active reference X ranges and interpolate loadings.

        Never extrapolates beyond any spectrum's measured domain.

        Returns:
            ``(x_fit, L_raw, active_refs, fit_mask, target_sort_order)``
        """
        active_refs = [r for r in references if r.enabled]
        if not active_refs:
            raise ValueError("At least one enabled reference spectrum is required for CLS.")

        order = _canonical_sort_order(x_target)
        x_t = np.asarray(x_target, dtype=np.float64)[order]

        y_arr = np.asarray(Y_target)
        if y_arr.ndim == 1:
            if y_arr.size != x_t.size:
                raise ValueError(
                    f"Target spectrum length ({y_arr.size}) does not match x_axis length ({x_t.size})."
                )
        elif y_arr.ndim == 2:
            if y_arr.shape[0] < 1:
                raise ValueError("At least 1 spectrum is required for CLS.")
            if y_arr.shape[1] != x_t.size:
                raise ValueError(
                    f"Target matrix columns ({y_arr.shape[1]}) do not match x_axis length ({x_t.size})."
                )
        else:
            raise ValueError("Target Y must be a 1D spectrum or 2D (n_spectra, n_points) matrix.")

        sorted_refs: list[tuple[np.ndarray, np.ndarray]] = []
        lo = float(x_t[0])
        hi = float(x_t[-1])

        for ref in active_refs:
            rx, ry = _sort_dedup_1d(ref.x, ref.y, ref.name)
            sorted_refs.append((rx, ry))
            lo = max(lo, float(rx[0]))
            hi = min(hi, float(rx[-1]))

        if x_min is not None or x_max is not None:
            u_lo = float(x_min) if x_min is not None else lo
            u_hi = float(x_max) if x_max is not None else hi
            if u_lo > u_hi:
                u_lo, u_hi = u_hi, u_lo
            lo = max(lo, u_lo)
            hi = min(hi, u_hi)

        if lo >= hi:
            raise ValueError(
                "No overlapping spectral range between target data, references, and fitting bounds."
            )

        span_tol = max(1e-9, 1e-12 * max(abs(lo), abs(hi), 1.0))
        fit_mask = (x_t >= lo - span_tol) & (x_t <= hi + span_tol)
        x_fit = x_t[fit_mask]
        if x_fit.size < max(2, int(min_points)):
            raise ValueError(
                f"Overlapping fitting range contains only {x_fit.size} points "
                f"(at least {max(2, int(min_points))} required)."
            )

        L_raw = np.vstack([np.interp(x_fit, rx, ry) for rx, ry in sorted_refs])
        return x_fit, L_raw, active_refs, fit_mask, order

    @staticmethod
    def normalize_loadings(
        L_raw: np.ndarray, x_fit: np.ndarray, mode: str = "max"
    ) -> np.ndarray:
        """Normalize reference loadings row-wise inside the fitting range."""
        norm_mode = str(mode or "none").strip().lower()
        if norm_mode not in VALID_REF_NORMS:
            raise ValueError(
                f"Unsupported reference normalization mode {mode!r}. "
                f"Valid modes: {list(VALID_REF_NORMS)}."
            )

        L = np.asarray(L_raw, dtype=np.float64).copy()
        if norm_mode == "none":
            scales = np.max(np.abs(L), axis=1)
        elif norm_mode == "max":
            scales = np.max(np.abs(L), axis=1)
        elif norm_mode == "l2":
            scales = np.linalg.norm(L, axis=1)
        else:  # "area"
            scales = np.abs(_TRAPEZOID(np.abs(L), x_fit, axis=1))

        zero_idx = np.nonzero(~np.isfinite(scales) | (scales <= _EPS))[0]
        if zero_idx.size > 0:
            raise ValueError(
                f"Reference spectrum #{int(zero_idx[0]) + 1} has zero or non-finite intensity "
                "inside the selected fitting range."
            )

        if norm_mode != "none":
            L /= scales[:, None]
        return L

    @staticmethod
    def build_legendre_basis(x_fit: np.ndarray, order: int) -> np.ndarray:
        """Build a discrete-orthonormalized Legendre polynomial basis ``Q_P``."""
        d = max(0, min(int(order), int(x_fit.size) - 1))
        x_lo = float(x_fit[0])
        x_hi = float(x_fit[-1])
        span = x_hi - x_lo
        if span <= _EPS:
            u = np.zeros_like(x_fit, dtype=np.float64)
        else:
            u = (2.0 * x_fit - (x_hi + x_lo)) / span
        P = np.polynomial.legendre.legvander(u, d)
        Q_P, _ = np.linalg.qr(P, mode="reduced")
        return np.ascontiguousarray(Q_P, dtype=np.float64)

    @staticmethod
    def compute_collinearity_diagnostics(
        L: np.ndarray,
        *,
        baseline_order: int | None = None,
        x_fit: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        float,
        np.ndarray,
        list[str],
    ]:
        """Compute projected Gram matrix, condition number, and VIF diagnostics.

        Returns:
            ``(G_tilde, Q_P, L_P, condition_number, vif, warnings)``
        """
        K, M = L.shape
        warnings_list: list[str] = []

        if baseline_order is not None and x_fit is not None and baseline_order >= 0:
            Q_P = MCLS.build_legendre_basis(x_fit, baseline_order)
            L_P = L @ Q_P
            G_tilde = (L @ L.T) - (L_P @ L_P.T)
        else:
            Q_P = None
            L_P = None
            G_tilde = L @ L.T

        # Enforce exact symmetry
        G_tilde = 0.5 * (G_tilde + G_tilde.T)
        eigvals = np.linalg.eigvalsh(G_tilde)
        lam_max = float(np.max(eigvals)) if eigvals.size else 0.0
        lam_min = float(np.min(eigvals)) if eigvals.size else 0.0

        if lam_max <= _EPS:
            cond = float("inf")
            warnings_list.append(
                "Reference spectra are completely absorbed by the baseline model."
            )
        elif lam_min <= 1e-12 * lam_max:
            cond = float("inf")
            warnings_list.append(
                "Rank-deficient reference set detected (condition number > 1e6)."
            )
        else:
            cond = float(np.sqrt(lam_max / lam_min))
            if cond > 1e4:
                warnings_list.append(
                    f"Severe collinearity detected (κ = {cond:.2e}). Consider removing overlapping references or adding ridge regularization."
                )
            elif cond > 1e2:
                warnings_list.append(
                    f"Moderate spectral overlap detected (κ = {cond:.1f})."
                )

        # Correlation-matrix VIF: diagonal of G_corr^{-1}
        diag = np.diag(G_tilde)
        diag_tol = 1e-12 * max(float(np.max(diag)) if diag.size else 0.0, 1.0)
        safe_sqrt = np.sqrt(np.where(diag > diag_tol, diag, 1.0))
        G_corr = G_tilde / np.outer(safe_sqrt, safe_sqrt)
        G_corr = np.where(np.isfinite(G_corr), G_corr, 0.0)
        for k in range(K):
            if diag[k] <= diag_tol:
                G_corr[k, :] = 0.0
                G_corr[:, k] = 0.0
                G_corr[k, k] = 1.0
                warnings_list.append(
                    f"Component #{k + 1} is collinear with the polynomial baseline."
                )

        if K == 1:
            vif = np.array([1.0 if diag[0] > diag_tol else float("inf")], dtype=np.float64)
        else:
            try:
                G_corr_inv = np.linalg.pinv(G_corr, rcond=1e-12)
                vif = np.maximum(np.diag(G_corr_inv), 1.0)
                for k in range(K):
                    if diag[k] <= diag_tol:
                        vif[k] = float("inf")
            except np.linalg.LinAlgError:
                vif = np.full(K, float("inf"), dtype=np.float64)

        max_vif = float(np.max(vif[np.isfinite(vif)])) if np.any(np.isfinite(vif)) else float("inf")
        if max_vif > 50.0:
            warnings_list.append(
                f"Very high VIF ({max_vif:.1f}): strong spectral overlap may cause unstable score splitting."
            )
        elif max_vif > 10.0:
            warnings_list.append(
                f"Elevated VIF ({max_vif:.1f}): moderate overlap between reference components."
            )

        return G_tilde, Q_P, L_P, cond, vif, warnings_list

    @staticmethod
    def run_cls(
        Y_target: np.ndarray,
        x_target: np.ndarray,
        references: Sequence[CLSReference],
        config: CLSConfig | None = None,
    ) -> CLSResult:
        """Fit Classical Least Squares (or Extended CLS with simultaneous baseline).

        Processes spectra in bounded-memory chunks using BLAS ``dgemm`` against the
        stacked loading/Legendre basis matrix and evaluates exact per-spectrum residual
        norms, RMSE, relative error ``Δ(%)``, ``R²``, and parameter standard errors via
        ``O(K²)`` trace identities.
        """
        cfg = config if config is not None else CLSConfig()
        if cfg.add_baseline:
            if cfg.baseline_order < 0 or cfg.baseline_order > 4:
                raise ValueError("baseline_order must be between 0 and 4.")
        if cfg.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative.")

        y_in = np.asarray(Y_target)
        Y_2d = y_in.reshape(1, -1) if y_in.ndim == 1 else y_in
        if Y_2d.ndim != 2:
            raise ValueError("Target Y must be a 1D spectrum or 2D (n_spectra, n_points) matrix.")

        x_fit, L_raw, active_refs, fit_mask, sort_order = MCLS.align_and_intersect(
            x_target,
            Y_2d,
            references,
            x_min=cfg.x_min,
            x_max=cfg.x_max,
            min_points=4,
        )
        L = MCLS.normalize_loadings(L_raw, x_fit, mode=cfg.ref_norm)

        K, M = L.shape
        N = Y_2d.shape[0]
        bl_order = int(cfg.baseline_order) if cfg.add_baseline else None
        if bl_order is not None and bl_order >= M - 1:
            bl_order = max(0, M - 2)

        G_tilde, Q_P, L_P, cond, vif, warnings_list = MCLS.compute_collinearity_diagnostics(
            L, baseline_order=bl_order, x_fit=x_fit
        )

        # Ensure positive-semidefinite projected Gram and optional Tikhonov ridge
        G_reg = G_tilde.copy()
        if cfg.ridge_alpha > 0.0:
            G_reg += float(cfg.ridge_alpha) * np.eye(K, dtype=np.float64)
        G_pinv = np.linalg.pinv(G_reg, rcond=1e-12)
        diag_G_pinv = np.maximum(np.diag(G_pinv), 0.0)

        has_bl = Q_P is not None and L_P is not None
        d_cols = Q_P.shape[1] if has_bl else 0
        k_eff = K + d_cols
        dof = max(1, M - k_eff)

        if has_bl:
            # Constant basis vector projection lets us compute exact baseline-corrected mean
            ones = np.ones(M, dtype=np.float64)
            q_ones = Q_P.T @ ones        # (d+1,)
            L_aug = np.vstack([L, Q_P.T])  # (K + d + 1, M)
        else:
            q_ones = None
            L_aug = L

        # Preallocate compact result arrays (no (N, M) residual/reconstructed tensors!)
        raw_scores = np.full((N, K), np.nan, dtype=np.float64)
        baseline_coeffs = np.full((N, d_cols), np.nan, dtype=np.float64) if has_bl else None
        residual_l2 = np.full(N, np.nan, dtype=np.float64)
        rmse = np.full(N, np.nan, dtype=np.float64)
        error_pct = np.full(N, np.nan, dtype=np.float64)
        r2 = np.full(N, np.nan, dtype=np.float64)
        coeff_se = np.full((N, K), np.nan, dtype=np.float64)
        dominant_idx = np.full(N, -1, dtype=np.int64)

        diag_G = np.diag(G_tilde)
        safe_diag_G = np.where(diag_G > _EPS, diag_G, 1.0)

        chunk_sz = max(1, int(cfg.chunk_size))
        use_identity_order = (
            sort_order.size == Y_2d.shape[1]
            and sort_order[0] == 0
            and sort_order[-1] == sort_order.size - 1
            and np.all(np.diff(sort_order) == 1)
        )
        all_fit_cols = bool(np.all(fit_mask))
        col_indices = None if (use_identity_order and all_fit_cols) else sort_order[fit_mask]

        for start in range(0, N, chunk_sz):
            end = min(start + chunk_sz, N)
            if col_indices is None:
                Y_c = np.asarray(Y_2d[start:end], dtype=np.float64)
            else:
                Y_c = np.asarray(Y_2d[start:end][:, col_indices], dtype=np.float64)

            valid = np.all(np.isfinite(Y_c), axis=1)
            if not np.any(valid):
                continue

            if not np.all(valid):
                Y_v = Y_c[valid]
                v_idx = start + np.nonzero(valid)[0]
            else:
                Y_v = Y_c
                v_idx = slice(start, end)

            # Single BLAS dgemm against stacked [L; Q_P^T]
            proj = Y_v @ L_aug.T
            Y_L = proj[:, :K]
            if has_bl:
                Y_P = proj[:, K:]
                B_tilde = Y_L - Y_P @ L_P.T
            else:
                Y_P = None
                B_tilde = Y_L

            y_sq = np.einsum("ij,ij->i", Y_v, Y_v)
            if has_bl:
                y_p_sq = np.einsum("ij,ij->i", Y_P, Y_P)
                y_perp_sq = np.maximum(0.0, y_sq - y_p_sq)
            else:
                y_perp_sq = y_sq

            # Solve for component scores C_v
            if cfg.single_loading:
                # Exact minimum-residual single-component winner-take-all
                c_single = B_tilde / safe_diag_G[None, :]
                if cfg.non_negative:
                    c_single = np.maximum(0.0, c_single)
                # Suppress degenerate components absorbed by baseline
                zero_diag = diag_G <= _EPS
                if np.any(zero_diag):
                    c_single[:, zero_diag] = 0.0
                rss_single = (
                    y_perp_sq[:, None]
                    - 2.0 * B_tilde * c_single
                    + (c_single ** 2) * diag_G[None, :]
                )
                rss_single = np.where(zero_diag[None, :], np.inf, rss_single)
                best_k = np.argmin(rss_single, axis=1)
                C_v = np.zeros_like(B_tilde)
                row_arange = np.arange(Y_v.shape[0])
                C_v[row_arange, best_k] = c_single[row_arange, best_k]
            elif not cfg.non_negative:
                C_v = B_tilde @ G_pinv.T
            else:
                C_v = _solve_gram_nnls_chunk(G_reg, B_tilde, G_pinv)

            # Exact residual norm: direct for tiny batches (avoids sqrt(eps) * ||y||
            # cancellation on high-offset single spectra); O(K²) trace identity for large maps.
            if has_bl:
                Gamma_v = Y_P - C_v @ L_P
            else:
                Gamma_v = None

            if Y_v.shape[0] <= 16:
                y_fit_v = C_v @ L + (Gamma_v @ Q_P.T if has_bl else 0.0)
                res_l2_v = np.linalg.norm(Y_v - y_fit_v, axis=1)
                rss = res_l2_v ** 2
            else:
                c_g = C_v @ G_tilde
                rss = np.maximum(
                    0.0,
                    y_perp_sq
                    - 2.0 * np.einsum("ij,ij->i", B_tilde, C_v)
                    + np.einsum("ij,ij->i", C_v, c_g),
                )
                res_l2_v = np.sqrt(rss)
            rmse_v = res_l2_v / np.sqrt(dof)

            if has_bl:
                # Baseline-corrected signal energy: ||y - b||^2 = ||y||^2 - 2<y_p, gamma> + ||gamma||^2
                sig_sq = np.maximum(
                    0.0,
                    y_sq
                    - 2.0 * np.einsum("ij,ij->i", Y_P, Gamma_v)
                    + np.einsum("ij,ij->i", Gamma_v, Gamma_v),
                )
                sum_corr = Y_v.sum(axis=1) - Gamma_v @ q_ones
                baseline_coeffs[v_idx] = Gamma_v
            else:
                sig_sq = y_sq
                sum_corr = Y_v.sum(axis=1)

            sig_norm = np.sqrt(sig_sq)
            err_pct_v = np.where(
                sig_norm > _EPS,
                100.0 * res_l2_v / np.maximum(sig_norm, _EPS),
                np.where(res_l2_v <= _EPS, 0.0, np.nan),
            )

            tss = np.maximum(0.0, sig_sq - (sum_corr ** 2) / M)
            r2_v = np.where(
                tss > _EPS,
                1.0 - rss / np.maximum(tss, _EPS),
                np.where(rss <= _EPS, 1.0, 0.0),
            )

            se_v = rmse_v[:, None] * np.sqrt(diag_G_pinv)[None, :]

            # Dominant component index
            if cfg.single_loading:
                dom_v = np.argmax(np.abs(C_v), axis=1)
                dom_v = np.where(np.max(np.abs(C_v), axis=1) > _EPS, dom_v, -1)
            else:
                score_mag = C_v if cfg.non_negative else np.abs(C_v)
                dom_v = np.argmax(score_mag, axis=1)
                dom_v = np.where(np.max(np.abs(C_v), axis=1) > _EPS, dom_v, -1)

            raw_scores[v_idx] = C_v
            residual_l2[v_idx] = res_l2_v
            rmse[v_idx] = rmse_v
            error_pct[v_idx] = err_pct_v
            r2[v_idx] = r2_v
            coeff_se[v_idx] = se_v
            dominant_idx[v_idx] = dom_v

        # Displayed scores: optionally post-fit percentage closure summing to 100%
        if cfg.normalize_scores:
            pos_scores = np.maximum(raw_scores, 0.0) if cfg.non_negative else np.abs(raw_scores)
            row_sum = np.sum(pos_scores, axis=1, keepdims=True)
            scores = np.where(
                np.isfinite(row_sum) & (row_sum > _EPS),
                100.0 * pos_scores / np.maximum(row_sum, _EPS),
                np.where(np.isfinite(row_sum), 0.0, np.nan),
            )
        else:
            scores = raw_scores.copy()

        # Subtle warning if baseline looks already subtracted on all refs vs enabled
        if cfg.add_baseline and active_refs:
            sub_flags = [r.is_baseline_subtracted for r in active_refs if r.is_baseline_subtracted is not None]
            if sub_flags and len(sub_flags) == len(active_refs):
                if len(set(sub_flags)) > 1:
                    warnings_list.append(
                        "Mixed baseline-subtracted and raw reference spectra detected."
                    )

        return CLSResult(
            scores=scores,
            raw_scores=raw_scores,
            loadings_aligned=L,
            x_axis=x_fit,
            ref_names=[r.name for r in active_refs],
            ref_colors=[r.color for r in active_refs],
            baseline_coeffs=baseline_coeffs,
            baseline_basis=Q_P,
            residual_l2=residual_l2,
            rmse=rmse,
            error_pct=error_pct,
            r2=r2,
            dominant_idx=dominant_idx,
            condition_number=cond,
            vif=vif,
            coeff_se=coeff_se,
            fit_mask=fit_mask,
            target_sort_order=sort_order,
            config=cfg,
            warnings=warnings_list,
        )

    @staticmethod
    def reconstruct_spectrum(
        result: CLSResult,
        y_target_1d: np.ndarray | None,
        index: int,
    ) -> dict[str, np.ndarray | None]:
        """Reconstruct a single spectrum's scaled components, baseline, sum, and residual."""
        i = int(index)
        c_i = result.raw_scores[i]
        components = c_i[:, None] * result.loadings_aligned  # (K, M)
        y_comp_sum = np.sum(components, axis=0)

        if result.baseline_coeffs is not None and result.baseline_basis is not None:
            gamma_i = result.baseline_coeffs[i]
            if np.all(np.isfinite(gamma_i)):
                y_baseline = result.baseline_basis @ gamma_i
            else:
                y_baseline = np.full(result.x_axis.size, np.nan, dtype=np.float64)
        else:
            y_baseline = None

        y_fit = y_comp_sum + y_baseline if y_baseline is not None else y_comp_sum

        y_obs: np.ndarray | None = None
        y_residual: np.ndarray | None = None
        if y_target_1d is not None:
            yt = np.asarray(y_target_1d, dtype=np.float64)
            if yt.size == result.target_sort_order.size:
                y_obs = yt[result.target_sort_order][result.fit_mask]
            elif yt.size == result.x_axis.size:
                y_obs = yt.copy()
            else:
                raise ValueError(
                    f"Spectrum length ({yt.size}) matches neither target axis "
                    f"({result.target_sort_order.size}) nor fit axis ({result.x_axis.size})."
                )
            y_residual = y_obs - y_fit

        return {
            "x_axis": result.x_axis,
            "y_obs": y_obs,
            "y_fit": y_fit,
            "y_comp_sum": y_comp_sum,
            "y_baseline": y_baseline,
            "y_residual": y_residual,
            "components": components,
        }

    @staticmethod
    def synthesize_dataset(
        result: CLSResult,
        x_target: np.ndarray,
        Y_target: np.ndarray,
        selected_ref_indices: Sequence[int],
        *,
        mode: str = "sum",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create a derived dataset from selected CLS components (non-destructive).

        Args:
            result: Completed ``CLSResult``.
            x_target: Original target X axis (used to preserve descending orientation).
            Y_target: Original target intensity matrix ``(N, M_target)`` or 1D array.
            selected_ref_indices: Component indices ``0..K-1`` to sum or subtract.
            mode: ``"sum"`` builds ``sum_{k in sel} c_k L_k``;
                  ``"subtract"`` builds ``Y - sum_{k in sel} c_k L_k``.

        Returns:
            ``(x_out, Y_out)`` where ``Y_out`` is contiguous ``float32[N, M_fit]``.
        """
        if mode not in ("sum", "subtract"):
            raise ValueError(f"Unsupported synthesis mode {mode!r}; expected 'sum' or 'subtract'.")

        K = result.n_components
        sel = sorted({int(k) for k in selected_ref_indices if 0 <= int(k) < K})
        if not sel:
            raise ValueError("Select at least one component to synthesize or subtract.")

        y_in = np.asarray(Y_target)
        Y_2d = y_in.reshape(1, -1) if y_in.ndim == 1 else y_in
        N = Y_2d.shape[0]
        if N != result.n_spectra:
            raise ValueError(
                f"Target spectrum count ({N}) does not match CLSResult ({result.n_spectra})."
            )

        M = result.x_axis.size
        L_sel = result.loadings_aligned[sel]              # (|sel|, M)
        col_indices = result.target_sort_order[result.fit_mask]
        Y_out = np.empty((N, M), dtype=np.float32)

        chunk_sz = max(1, int(result.config.chunk_size))
        for start in range(0, N, chunk_sz):
            end = min(start + chunk_sz, N)
            C_sel = result.raw_scores[start:end][:, sel]  # (n_c, |sel|)
            model_c = C_sel @ L_sel
            if mode == "sum":
                Y_out[start:end] = model_c.astype(np.float32, copy=False)
            else:
                Y_c = np.asarray(Y_2d[start:end][:, col_indices], dtype=np.float64)
                Y_out[start:end] = (Y_c - model_c).astype(np.float32, copy=False)

        x_in = np.asarray(x_target, dtype=np.float64)
        is_descending = x_in.ndim == 1 and x_in.size >= 2 and x_in[0] > x_in[-1]
        if is_descending:
            return result.x_axis[::-1].copy(), np.ascontiguousarray(Y_out[:, ::-1])
        return result.x_axis.copy(), np.ascontiguousarray(Y_out)
