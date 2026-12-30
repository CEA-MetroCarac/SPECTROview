"""Model for Multivariate Analysis (MVA) — pure computation, no Qt dependencies.

Provides PCA (via numpy SVD) and NMF (multiplicative update rules) for
Raman / PL spectroscopic datasets.

The PCA implementation follows the standard covariance-based SVD approach,
which is mathematically equivalent to the sklearn.decomposition.PCA used by
PyFASMA (E. Pavlou & N. Kourkoumelis, *Analyst*, 2025,
DOI: https://doi.org/10.1039/D5AN00452G).

References
----------
.. [1] S. Wold, K. Esbensen, and P. Geladi, "Principal component analysis,"
       *Chemometrics and intelligent laboratory systems*, vol. 2, no. 1-3,
       pp. 37-52, 1987.
.. [2] D. D. Lee and H. S. Seung, "Learning the parts of objects by
       non-negative matrix factorization," *Nature*, vol. 401, no. 6755,
       pp. 788-791, 1999.
"""
from dataclasses import dataclass, field
from typing import Sequence
import math

import numpy as np

from spectroview.model.analysis.m_cls import (
    CLSConfig,
    CLSReference,
    CLSResult,
    MCLS,
)


# ═══════════════════════════════════════════════════════════════════════
# Result dataclasses
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class PCAResult:
    """Container for PCA results.

    Follows the same conventions as sklearn.decomposition.PCA and
    PyFASMA's ``modeling.PCA`` class [1]_.
    """
    scores: np.ndarray              # (n_spectra, n_components)
    loadings: np.ndarray            # (n_components, n_wavenumbers)
    explained_variance: np.ndarray  # (n_components,)
    explained_variance_ratio: np.ndarray  # (n_components,) — fraction 0..1
    cumulative_variance: np.ndarray       # (n_components,) — cumulative sum
    mean_spectrum: np.ndarray       # (n_wavenumbers,) — subtracted mean
    eigenvalues: np.ndarray         # (min(n,p),) — all singular values squared / (n-1)
    n_components: int               # number of components retained


@dataclass
class NMFResult:
    """Container for NMF results."""
    W: np.ndarray                   # (n_spectra, n_components) — scores / concentrations
    H: np.ndarray                   # (n_components, n_wavenumbers) — loadings / endmembers
    reconstruction_error: float     # Frobenius norm of (X - W·H)
    n_iterations: int               # actual iterations performed


VALID_MVA_METHODS: tuple[str, ...] = ("cls", "pca", "nmf")


@dataclass
class MVAResultEntry:
    """Persistent result container for a single MVA method run on a map/workspace."""

    method: str                                     # "cls" | "pca" | "nmf"
    result: PCAResult | NMFResult | CLSResult
    x_axis: np.ndarray
    fnames: list[str]
    coords: np.ndarray | None = None
    reconstruction_errors: np.ndarray | None = None
    x_target_full: np.ndarray | None = None
    params: dict = field(default_factory=dict)
    status_message: str = ""


@dataclass
class MapMVAState:
    """Per-map (or Spectra-workspace) collection of persisted MVA method results."""

    results: dict[str, MVAResultEntry] = field(default_factory=dict)
    active_method: str | None = None

    def has_any(self) -> bool:
        """Return True when at least one method result is stored."""
        return bool(self.results)

    def get_entry(self, method: str | None = None) -> MVAResultEntry | None:
        """Return the requested method entry, or the active entry when *method* is None."""
        key = method if method is not None else self.active_method
        if key is not None and key in self.results:
            return self.results[key]
        if method is None and self.results:
            return next(iter(self.results.values()))
        return None

    def set_entry(self, entry: MVAResultEntry) -> None:
        """Store *entry* under its method key and mark it active without removing other methods."""
        self.results[entry.method] = entry
        self.active_method = entry.method

    def clear(self, method: str | None = None) -> None:
        """Clear one method entry or all stored MVA results."""
        if method is None:
            self.results.clear()
            self.active_method = None
            return
        self.results.pop(method, None)
        if self.active_method == method:
            self.active_method = next(iter(self.results), None)


# ═══════════════════════════════════════════════════════════════════════
# Pure-NumPy / JSON serialization helpers (allow_pickle=False)
# ═══════════════════════════════════════════════════════════════════════


def _encode_json_float(val: float) -> float | str:
    """Encode a Python float into a strict-JSON-safe representation preserving inf/nan."""
    f = float(val)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return f


def _decode_json_float(val: float | int | str | None, default: float = 0.0) -> float:
    """Decode a JSON-serialized float including ``'NaN'`` / ``'Infinity'`` / ``'-Infinity'``."""
    if val is None:
        return default
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "nan":
            return float("nan")
        if low in ("inf", "infinity", "+inf", "+infinity"):
            return float("inf")
        if low in ("-inf", "-infinity"):
            return float("-inf")
    return float(val)


def serialize_map_mva_state(
    state: MapMVAState, prefix: str
) -> tuple[dict, dict[str, np.ndarray]]:
    """Serialize a :class:`MapMVAState` into JSON-safe metadata and flat NumPy arrays."""
    arrays: dict[str, np.ndarray] = {}
    results_meta: dict[str, dict] = {}

    for method, entry in state.results.items():
        if method not in VALID_MVA_METHODS:
            continue
        mpfx = f"{prefix}_{method}"
        res = entry.result
        emeta: dict = {
            "method": method,
            "fnames": list(entry.fnames),
            "params": dict(entry.params or {}),
            "status_message": str(entry.status_message or ""),
        }

        arrays[f"{mpfx}_x_axis"] = np.asarray(entry.x_axis, dtype=np.float64)
        if entry.coords is not None:
            arrays[f"{mpfx}_coords"] = np.asarray(entry.coords, dtype=np.float64)
            emeta["has_coords"] = True
        if entry.reconstruction_errors is not None:
            arrays[f"{mpfx}_recon_err"] = np.asarray(
                entry.reconstruction_errors, dtype=np.float64
            )
            emeta["has_recon_err"] = True
        if entry.x_target_full is not None and not (
            entry.x_target_full.shape == entry.x_axis.shape
            and np.array_equal(entry.x_target_full, entry.x_axis)
        ):
            arrays[f"{mpfx}_x_target_full"] = np.asarray(
                entry.x_target_full, dtype=np.float64
            )
            emeta["has_x_target_full"] = True

        if method == "pca" and isinstance(res, PCAResult):
            emeta["n_components"] = int(res.n_components)
            arrays[f"{mpfx}_scores"] = np.asarray(res.scores, dtype=np.float64)
            arrays[f"{mpfx}_loadings"] = np.asarray(res.loadings, dtype=np.float64)
            arrays[f"{mpfx}_explained_variance"] = np.asarray(
                res.explained_variance, dtype=np.float64
            )
            arrays[f"{mpfx}_explained_variance_ratio"] = np.asarray(
                res.explained_variance_ratio, dtype=np.float64
            )
            arrays[f"{mpfx}_cumulative_variance"] = np.asarray(
                res.cumulative_variance, dtype=np.float64
            )
            arrays[f"{mpfx}_mean_spectrum"] = np.asarray(
                res.mean_spectrum, dtype=np.float64
            )
            arrays[f"{mpfx}_eigenvalues"] = np.asarray(
                res.eigenvalues, dtype=np.float64
            )
        elif method == "nmf" and isinstance(res, NMFResult):
            emeta["reconstruction_error"] = _encode_json_float(res.reconstruction_error)
            emeta["n_iterations"] = int(res.n_iterations)
            arrays[f"{mpfx}_W"] = np.asarray(res.W, dtype=np.float64)
            arrays[f"{mpfx}_H"] = np.asarray(res.H, dtype=np.float64)
        elif method == "cls" and isinstance(res, CLSResult):
            has_baseline = (
                res.baseline_coeffs is not None and res.baseline_basis is not None
            )
            cfg = res.config
            emeta.update({
                "ref_names": list(res.ref_names),
                "ref_colors": [c for c in res.ref_colors],
                "condition_number": _encode_json_float(res.condition_number),
                "warnings": list(res.warnings),
                "has_baseline": has_baseline,
                "config": {
                    "x_min": float(cfg.x_min) if cfg.x_min is not None else None,
                    "x_max": float(cfg.x_max) if cfg.x_max is not None else None,
                    "ref_norm": str(cfg.ref_norm),
                    "normalize_scores": bool(cfg.normalize_scores),
                    "non_negative": bool(cfg.non_negative),
                    "single_loading": bool(cfg.single_loading),
                    "add_baseline": bool(cfg.add_baseline),
                    "baseline_order": int(cfg.baseline_order),
                    "ridge_alpha": float(cfg.ridge_alpha),
                    "chunk_size": int(cfg.chunk_size),
                },
            })
            arrays[f"{mpfx}_scores"] = np.asarray(res.scores, dtype=np.float64)
            arrays[f"{mpfx}_raw_scores"] = np.asarray(res.raw_scores, dtype=np.float64)
            arrays[f"{mpfx}_loadings_aligned"] = np.asarray(
                res.loadings_aligned, dtype=np.float64
            )
            if has_baseline:
                arrays[f"{mpfx}_baseline_coeffs"] = np.asarray(
                    res.baseline_coeffs, dtype=np.float64
                )
                arrays[f"{mpfx}_baseline_basis"] = np.asarray(
                    res.baseline_basis, dtype=np.float64
                )
            arrays[f"{mpfx}_residual_l2"] = np.asarray(res.residual_l2, dtype=np.float64)
            arrays[f"{mpfx}_rmse"] = np.asarray(res.rmse, dtype=np.float64)
            arrays[f"{mpfx}_error_pct"] = np.asarray(res.error_pct, dtype=np.float64)
            arrays[f"{mpfx}_r2"] = np.asarray(res.r2, dtype=np.float64)
            arrays[f"{mpfx}_dominant_idx"] = np.asarray(res.dominant_idx, dtype=np.int64)
            arrays[f"{mpfx}_vif"] = np.asarray(res.vif, dtype=np.float64)
            arrays[f"{mpfx}_coeff_se"] = np.asarray(res.coeff_se, dtype=np.float64)
            arrays[f"{mpfx}_fit_mask"] = np.asarray(res.fit_mask, dtype=bool)
            arrays[f"{mpfx}_target_sort_order"] = np.asarray(
                res.target_sort_order, dtype=np.int64
            )
        else:
            continue

        results_meta[method] = emeta

    meta = {
        "active_method": state.active_method if state.active_method in results_meta else next(iter(results_meta), None),
        "results": results_meta,
    }
    return meta, arrays


def deserialize_map_mva_state(
    meta: dict | None, arrays: dict, prefix: str
) -> MapMVAState | None:
    """Restore a :class:`MapMVAState` from metadata + NPZ arrays, skipping corrupt entries."""
    if not isinstance(meta, dict):
        return None
    results_meta = meta.get("results")
    if not isinstance(results_meta, dict) or not results_meta:
        return None

    state = MapMVAState()
    for method, emeta in results_meta.items():
        if method not in VALID_MVA_METHODS or not isinstance(emeta, dict):
            continue
        mpfx = f"{prefix}_{method}"
        try:
            x_axis = np.asarray(arrays[f"{mpfx}_x_axis"], dtype=np.float64)
            fnames = [str(f) for f in emeta.get("fnames", [])]
            coords = (
                np.asarray(arrays[f"{mpfx}_coords"], dtype=np.float64)
                if emeta.get("has_coords") and f"{mpfx}_coords" in arrays
                else None
            )
            recon_err = (
                np.asarray(arrays[f"{mpfx}_recon_err"], dtype=np.float64)
                if emeta.get("has_recon_err") and f"{mpfx}_recon_err" in arrays
                else None
            )
            x_target_full = (
                np.asarray(arrays[f"{mpfx}_x_target_full"], dtype=np.float64)
                if emeta.get("has_x_target_full") and f"{mpfx}_x_target_full" in arrays
                else x_axis
            )
            params = dict(emeta.get("params") or {})
            status_message = str(emeta.get("status_message") or "")

            if method == "pca":
                result: PCAResult | NMFResult | CLSResult = PCAResult(
                    scores=np.asarray(arrays[f"{mpfx}_scores"], dtype=np.float64),
                    loadings=np.asarray(arrays[f"{mpfx}_loadings"], dtype=np.float64),
                    explained_variance=np.asarray(
                        arrays[f"{mpfx}_explained_variance"], dtype=np.float64
                    ),
                    explained_variance_ratio=np.asarray(
                        arrays[f"{mpfx}_explained_variance_ratio"], dtype=np.float64
                    ),
                    cumulative_variance=np.asarray(
                        arrays[f"{mpfx}_cumulative_variance"], dtype=np.float64
                    ),
                    mean_spectrum=np.asarray(
                        arrays[f"{mpfx}_mean_spectrum"], dtype=np.float64
                    ),
                    eigenvalues=np.asarray(
                        arrays[f"{mpfx}_eigenvalues"], dtype=np.float64
                    ),
                    n_components=int(emeta["n_components"]),
                )
            elif method == "nmf":
                result = NMFResult(
                    W=np.asarray(arrays[f"{mpfx}_W"], dtype=np.float64),
                    H=np.asarray(arrays[f"{mpfx}_H"], dtype=np.float64),
                    reconstruction_error=_decode_json_float(
                        emeta.get("reconstruction_error"), 0.0
                    ),
                    n_iterations=int(emeta.get("n_iterations", 0)),
                )
            else:  # "cls"
                cfg_meta = emeta.get("config") or {}
                cfg = CLSConfig(
                    x_min=cfg_meta.get("x_min"),
                    x_max=cfg_meta.get("x_max"),
                    ref_norm=str(cfg_meta.get("ref_norm", "max")),
                    normalize_scores=bool(cfg_meta.get("normalize_scores", False)),
                    non_negative=bool(cfg_meta.get("non_negative", True)),
                    single_loading=bool(cfg_meta.get("single_loading", False)),
                    add_baseline=bool(cfg_meta.get("add_baseline", True)),
                    baseline_order=int(cfg_meta.get("baseline_order", 1)),
                    ridge_alpha=float(cfg_meta.get("ridge_alpha", 0.0)),
                    chunk_size=int(cfg_meta.get("chunk_size", 8192)),
                )
                has_bl = bool(emeta.get("has_baseline", False))
                bl_coeffs = (
                    np.asarray(arrays[f"{mpfx}_baseline_coeffs"], dtype=np.float64)
                    if has_bl and f"{mpfx}_baseline_coeffs" in arrays
                    else None
                )
                bl_basis = (
                    np.asarray(arrays[f"{mpfx}_baseline_basis"], dtype=np.float64)
                    if has_bl and f"{mpfx}_baseline_basis" in arrays
                    else None
                )
                if bl_coeffs is None or bl_basis is None:
                    bl_coeffs = None
                    bl_basis = None
                result = CLSResult(
                    scores=np.asarray(arrays[f"{mpfx}_scores"], dtype=np.float64),
                    raw_scores=np.asarray(arrays[f"{mpfx}_raw_scores"], dtype=np.float64),
                    loadings_aligned=np.asarray(
                        arrays[f"{mpfx}_loadings_aligned"], dtype=np.float64
                    ),
                    x_axis=x_axis,
                    ref_names=[str(n) for n in emeta.get("ref_names", [])],
                    ref_colors=list(emeta.get("ref_colors", [])),
                    baseline_coeffs=bl_coeffs,
                    baseline_basis=bl_basis,
                    residual_l2=np.asarray(
                        arrays[f"{mpfx}_residual_l2"], dtype=np.float64
                    ),
                    rmse=np.asarray(arrays[f"{mpfx}_rmse"], dtype=np.float64),
                    error_pct=np.asarray(arrays[f"{mpfx}_error_pct"], dtype=np.float64),
                    r2=np.asarray(arrays[f"{mpfx}_r2"], dtype=np.float64),
                    dominant_idx=np.asarray(
                        arrays[f"{mpfx}_dominant_idx"], dtype=np.int64
                    ),
                    condition_number=_decode_json_float(
                        emeta.get("condition_number"), float("inf")
                    ),
                    vif=np.asarray(arrays[f"{mpfx}_vif"], dtype=np.float64),
                    coeff_se=np.asarray(arrays[f"{mpfx}_coeff_se"], dtype=np.float64),
                    fit_mask=np.asarray(arrays[f"{mpfx}_fit_mask"], dtype=bool),
                    target_sort_order=np.asarray(
                        arrays[f"{mpfx}_target_sort_order"], dtype=np.int64
                    ),
                    config=cfg,
                    warnings=[str(w) for w in emeta.get("warnings", [])],
                )
        except (KeyError, ValueError, TypeError):
            continue

        state.results[method] = MVAResultEntry(
            method=method,
            result=result,
            x_axis=x_axis,
            fnames=fnames,
            coords=coords,
            reconstruction_errors=recon_err,
            x_target_full=x_target_full,
            params=params,
            status_message=status_message,
        )

    if not state.results:
        return None

    desired_active = meta.get("active_method")
    state.active_method = (
        desired_active if desired_active in state.results else next(iter(state.results))
    )
    return state


def serialize_cls_references(
    refs: Sequence[CLSReference], prefix: str = "mva_cls_ref"
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Serialize CLS reference spectra into JSON-safe metadata list and NumPy arrays."""
    meta_list: list[dict] = []
    arrays: dict[str, np.ndarray] = {}
    for i, ref in enumerate(refs):
        arrays[f"{prefix}_{i}_x"] = np.asarray(ref.x, dtype=np.float64)
        arrays[f"{prefix}_{i}_y"] = np.asarray(ref.y, dtype=np.float64)
        meta_list.append({
            "index": i,
            "name": str(ref.name),
            "color": ref.color,
            "enabled": bool(ref.enabled),
            "source_kind": str(ref.source_kind or ""),
            "source_id": str(ref.source_id or ""),
            "is_baseline_subtracted": ref.is_baseline_subtracted,
        })
    return meta_list, arrays


def deserialize_cls_references(
    meta_list: list[dict] | None, arrays: dict, prefix: str = "mva_cls_ref"
) -> list[CLSReference]:
    """Restore CLS reference spectra from metadata list and NPZ arrays."""
    if not isinstance(meta_list, list):
        return []
    refs: list[CLSReference] = []
    for pos, rmeta in enumerate(meta_list):
        if not isinstance(rmeta, dict):
            continue
        idx = rmeta.get("index", pos)
        try:
            x_arr = np.asarray(arrays[f"{prefix}_{idx}_x"], dtype=np.float64).copy()
            y_arr = np.asarray(arrays[f"{prefix}_{idx}_y"], dtype=np.float64).copy()
            refs.append(
                CLSReference(
                    name=str(rmeta["name"]),
                    x=x_arr,
                    y=y_arr,
                    color=rmeta.get("color"),
                    enabled=bool(rmeta.get("enabled", True)),
                    source_kind=str(rmeta.get("source_kind", "")),
                    source_id=str(rmeta.get("source_id", "")),
                    is_baseline_subtracted=rmeta.get("is_baseline_subtracted"),
                )
            )
        except (KeyError, ValueError, TypeError):
            continue
    return refs


# ═══════════════════════════════════════════════════════════════════════
# Core MVA engine
# ═══════════════════════════════════════════════════════════════════════

class MMVA:
    """Model for Multivariate Analysis (MVA) feature.

    The PCA method is based on SVD decomposition of mean-centred data,
    equivalent to the approach used in PyFASMA [1]_ (which wraps
    ``sklearn.decomposition.PCA``).

    References
    ----------
    .. [1] E. Pavlou and N. Kourkoumelis, *Analyst*, 2025,
           DOI: 10.1039/D5AN00452G
    """

    # ── PCA ───────────────────────────────────────────────────────────

    @staticmethod
    def run_pca(X: np.ndarray, n_components: int, center: bool = True) -> PCAResult:
        """Principal Component Analysis via truncated SVD on mean-centred data.

        This implementation is mathematically equivalent to
        ``sklearn.decomposition.PCA`` used by PyFASMA [1]_.

        Args:
            X: (n, p) data matrix — rows are spectra, columns are wavenumbers.
            n_components: number of components to retain (≤ min(n, p)).
            center: if True (default), subtract the mean spectrum before SVD.
                    This is standard practice for PCA on spectral data.

        Returns:
            PCAResult dataclass.

        References
        ----------
        .. [1] E. Pavlou and N. Kourkoumelis, *Analyst*, 2025,
               DOI: 10.1039/D5AN00452G
        """
        n, p = X.shape
        n_components = min(n_components, n, p)

        # Mean-centre (standard PCA preprocessing, as in PyFASMA/sklearn)
        if center:
            mean_spectrum = X.mean(axis=0)
            X_centered = X - mean_spectrum
        else:
            mean_spectrum = np.zeros(p, dtype=np.float64)
            X_centered = X.copy()

        # Full SVD (thin)
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Truncate
        U_k = U[:, :n_components]
        S_k = S[:n_components]
        Vt_k = Vt[:n_components, :]

        # Explained variance (proportional to singular values squared)
        all_eigenvalues = (S ** 2) / (n - 1)
        total_var = np.sum(all_eigenvalues)
        explained_var = (S_k ** 2) / (n - 1)
        explained_var_ratio = explained_var / total_var if total_var > 0 else np.zeros_like(explained_var)
        cumulative = np.cumsum(explained_var_ratio)

        scores = U_k * S_k  # (n, k)
        loadings = Vt_k      # (k, p)

        return PCAResult(
            scores=scores,
            loadings=loadings,
            explained_variance=explained_var,
            explained_variance_ratio=explained_var_ratio,
            cumulative_variance=cumulative,
            mean_spectrum=mean_spectrum,
            eigenvalues=all_eigenvalues,
            n_components=n_components,
        )

    # ── NMF ───────────────────────────────────────────────────────────

    @staticmethod
    def run_nmf(
        X: np.ndarray,
        n_components: int,
        max_iter: int = 500,
        tol: float = 1e-4,
        seed: int = 42,
    ) -> NMFResult:
        """Non-negative Matrix Factorisation via multiplicative update rules
        (Lee & Seung, 2001).

        Args:
            X: (n, p) **non-negative** data matrix.
            n_components: number of components.
            max_iter: maximum iterations.
            tol: convergence tolerance on relative change of reconstruction error.
            seed: random seed for reproducibility.

        Returns:
            NMFResult dataclass.
        """
        # Ensure non-negativity — clip small negatives (e.g. from baseline noise)
        X = np.maximum(X, 0.0)
        n, p = X.shape
        n_components = min(n_components, n, p)

        eps = 1e-12  # numerical stability

        # Random initialisation (NNDSVD-style seed for stability)
        rng = np.random.default_rng(seed)
        W = np.abs(rng.normal(scale=np.sqrt(X.mean() / n_components), size=(n, n_components))) + eps
        H = np.abs(rng.normal(scale=np.sqrt(X.mean() / n_components), size=(n_components, p))) + eps

        prev_error = np.inf
        actual_iter = 0

        for i in range(max_iter):
            # Update H
            numerator_H = W.T @ X
            denominator_H = W.T @ W @ H + eps
            H *= numerator_H / denominator_H

            # Update W
            numerator_W = X @ H.T
            denominator_W = W @ H @ H.T + eps
            W *= numerator_W / denominator_W

            # Check convergence every 10 iterations
            actual_iter = i + 1
            if (i + 1) % 10 == 0:
                error = np.linalg.norm(X - W @ H, "fro")
                if prev_error < np.inf:
                    rel_change = abs(prev_error - error) / (prev_error + eps)
                    if rel_change < tol:
                        break
                prev_error = error

        reconstruction_error = float(np.linalg.norm(X - W @ H, "fro"))

        return NMFResult(
            W=W,
            H=H,
            reconstruction_error=reconstruction_error,
            n_iterations=actual_iter,
        )

    # ── Reconstruction helpers ────────────────────────────────────────

    @staticmethod
    def reconstruction_error_per_spectrum(
        X: np.ndarray,
        scores: np.ndarray,
        loadings: np.ndarray,
        mean_spectrum: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute per-spectrum reconstruction error (L2 norm).

        Args:
            X: (n, p) original data matrix.
            scores: (n, k) score matrix.
            loadings: (k, p) loading matrix.
            mean_spectrum: (p,) mean to add back for PCA reconstruction.
                           Pass None for NMF.

        Returns:
            (n,) array of per-spectrum L2 reconstruction errors.
        """
        X_reconstructed = scores @ loadings
        if mean_spectrum is not None:
            X_reconstructed += mean_spectrum
        residuals = X - X_reconstructed
        return np.linalg.norm(residuals, axis=1)

    @staticmethod
    def _reconstruction_metrics(
        y_obs: np.ndarray, y_fit: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """Return ``(y_residual, r2, error_pct, rmse)`` for a single reconstructed spectrum."""
        y_residual = y_obs - y_fit
        res_l2 = float(np.linalg.norm(y_residual))
        obs_l2 = float(np.linalg.norm(y_obs))
        if obs_l2 > 1e-15:
            error_pct = 100.0 * res_l2 / obs_l2
        else:
            error_pct = 0.0 if res_l2 <= 1e-15 else float("nan")
        tss = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
        if tss > 1e-15:
            r2 = 1.0 - (res_l2 ** 2) / tss
        else:
            r2 = 1.0 if res_l2 <= 1e-15 else 0.0
        rmse = res_l2 / np.sqrt(max(1, y_obs.size))
        return y_residual, r2, error_pct, rmse

    @staticmethod
    def reconstruct_pca_spectrum(
        result: PCAResult,
        x_axis: np.ndarray,
        y_target_1d: np.ndarray | None,
        index: int,
    ) -> dict[str, np.ndarray | float | None]:
        """Reconstruct a single spectrum's PCA mean, signed components, sum, and residual.

        Mathematical model: ``y_i(x) ≈ mean(x) + sum_k scores[i, k] * loadings[k, x]``.
        """
        i = int(index)
        t_i = result.scores[i]
        components = t_i[:, None] * result.loadings  # (K, M)
        has_mean = result.mean_spectrum is not None and bool(
            np.any(result.mean_spectrum != 0.0)
        )
        y_mean = np.asarray(result.mean_spectrum, dtype=np.float64) if has_mean else None
        y_comp_sum = np.sum(components, axis=0)
        y_fit = y_comp_sum + y_mean if y_mean is not None else y_comp_sum

        y_obs: np.ndarray | None = None
        y_residual: np.ndarray | None = None
        r2 = float("nan")
        error_pct = float("nan")
        rmse = float("nan")
        if y_target_1d is not None:
            y_obs = np.asarray(y_target_1d, dtype=np.float64)
            y_residual, r2, error_pct, rmse = MMVA._reconstruction_metrics(y_obs, y_fit)

        return {
            "x_axis": np.asarray(x_axis, dtype=np.float64),
            "y_obs": y_obs,
            "y_fit": y_fit,
            "y_comp_sum": y_comp_sum,
            "y_baseline": None,
            "y_mean": y_mean,
            "y_residual": y_residual,
            "components": components,
            "r2": r2,
            "error_pct": error_pct,
            "rmse": rmse,
        }

    @staticmethod
    def reconstruct_nmf_spectrum(
        result: NMFResult,
        x_axis: np.ndarray,
        y_target_1d: np.ndarray | None,
        index: int,
    ) -> dict[str, np.ndarray | float | None]:
        """Reconstruct a single spectrum's additive NMF components, sum, and residual.

        Mathematical model: ``y_i(x) ≈ sum_k W[i, k] * H[k, x]``.
        """
        i = int(index)
        w_i = result.W[i]
        components = w_i[:, None] * result.H  # (K, M)
        y_fit = np.sum(components, axis=0)

        y_obs: np.ndarray | None = None
        y_residual: np.ndarray | None = None
        r2 = float("nan")
        error_pct = float("nan")
        rmse = float("nan")
        if y_target_1d is not None:
            y_obs = np.asarray(y_target_1d, dtype=np.float64)
            y_residual, r2, error_pct, rmse = MMVA._reconstruction_metrics(y_obs, y_fit)

        return {
            "x_axis": np.asarray(x_axis, dtype=np.float64),
            "y_obs": y_obs,
            "y_fit": y_fit,
            "y_comp_sum": y_fit,
            "y_baseline": None,
            "y_mean": None,
            "y_residual": y_residual,
            "components": components,
            "r2": r2,
            "error_pct": error_pct,
            "rmse": rmse,
        }

    # ── CLS ───────────────────────────────────────────────────────────

    @staticmethod
    def run_cls(
        Y: np.ndarray,
        x_axis: np.ndarray,
        references: Sequence[CLSReference],
        config: CLSConfig | None = None,
    ) -> CLSResult:
        """Classical Least Squares (CLS / E-CLS) fitting via :class:`MCLS`."""
        return MCLS.run_cls(Y, x_axis, references, config=config)
