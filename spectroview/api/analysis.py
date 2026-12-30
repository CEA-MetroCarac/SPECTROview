"""Multivariate analysis functions (PCA, NMF, CLS) for spectral data matrices."""
from typing import Mapping, Optional, Sequence, Union

import numpy as np

from spectroview.api.exceptions import FitError
from spectroview.model.analysis.m_cls import (
    CLSConfig,
    CLSReference,
    CLSResult,
    MCLS,
)
from spectroview.model.analysis.m_mva import MMVA, PCAResult, NMFResult

_RefInput = Union[
    CLSReference,
    tuple[str, np.ndarray, np.ndarray],
    tuple[str, np.ndarray],
    Mapping[str, object],
]


def _coerce_cls_reference(item: _RefInput, default_x: np.ndarray) -> CLSReference:
    """Normalize API reference inputs into a ``CLSReference`` dataclass."""
    if isinstance(item, CLSReference):
        return item
    if isinstance(item, Mapping):
        name = str(item.get("name", ""))
        if not name:
            raise ValueError("CLS reference dictionary must contain a non-empty 'name'.")
        if "y" not in item:
            raise ValueError(f"CLS reference '{name}' dictionary must contain 'y'.")
        x = item["x"] if item.get("x") is not None else default_x
        return CLSReference(
            name=name,
            x=np.asarray(x, dtype=np.float64),
            y=np.asarray(item["y"], dtype=np.float64),
            color=item.get("color"),  # type: ignore[arg-type]
            enabled=bool(item.get("enabled", True)),
            source_kind="api",
        )
    if isinstance(item, tuple):
        if len(item) == 3:
            name, x, y = item
            return CLSReference(
                name=str(name),
                x=np.asarray(x, dtype=np.float64),
                y=np.asarray(y, dtype=np.float64),
                source_kind="api",
            )
        if len(item) == 2:
            name, y = item
            return CLSReference(
                name=str(name),
                x=np.asarray(default_x, dtype=np.float64),
                y=np.asarray(y, dtype=np.float64),
                source_kind="api",
            )
    raise TypeError(
        "Each CLS reference must be a CLSReference, (name, y), (name, x, y), or dict."
    )


def pca(X: np.ndarray, n_components: int = 5, center: bool = True) -> PCAResult:
    """Run Principal Component Analysis (PCA) on a spectral data matrix.

    Args:
        X: (n_spectra, n_wavenumbers) intensity matrix.
        n_components: number of components to retain.
        center: subtract mean spectrum before SVD (default True).

    Returns:
        PCAResult object with scores, loadings, explained_variance, etc.
    """
    return MMVA.run_pca(X, n_components, center)


def nmf(X: np.ndarray, n_components: int = 3, max_iter: int = 500) -> NMFResult:
    """Run Non-negative Matrix Factorization (NMF) on a spectral data matrix.

    Args:
        X: (n_spectra, n_wavenumbers) non-negative intensity matrix.
        n_components: number of components to retain.
        max_iter: maximum iterations.

    Returns:
        NMFResult object with W (scores) and H (loadings).
    """
    return MMVA.run_nmf(X, n_components, max_iter)


def cls(
    Y: np.ndarray,
    x_axis: np.ndarray,
    references: Sequence[_RefInput],
    *,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    ref_norm: str = "max",
    normalize_scores: bool = False,
    non_negative: bool = True,
    single_loading: bool = False,
    add_baseline: bool = True,
    baseline_order: int = 1,
    ridge_alpha: float = 0.0,
) -> CLSResult:
    """Run Classical Least Squares (CLS / E-CLS) fitting on spectra or maps.

    Args:
        Y: 1D spectrum ``(n_points,)`` or 2D matrix ``(n_spectra, n_points)``.
        x_axis: 1D wavenumber/energy axis matching the last dimension of ``Y``.
        references: Sequence of pure-component references as ``CLSReference``,
            ``(name, y)``, ``(name, x, y)``, or ``{"name": ..., "x": ..., "y": ...}``.
        x_min: Optional lower bound of the fitting interval.
        x_max: Optional upper bound of the fitting interval.
        ref_norm: Reference normalization (``"none"``, ``"max"``, ``"l2"``, ``"area"``).
        normalize_scores: If True, report post-fit percentage scores summing to 100%.
        non_negative: Enforce non-negative component scores (NNLS).
        single_loading: Minimum-residual single-component winner-take-all assignment.
        add_baseline: Fit a simultaneous orthonormal Legendre baseline per spectrum.
        baseline_order: Polynomial degree of the simultaneous baseline (0..4).
        ridge_alpha: Optional Tikhonov ridge regularization on the projected Gram matrix.

    Returns:
        ``CLSResult`` containing scores, raw_scores, residuals, R², error %, and VIF diagnostics.

    Raises:
        FitError: If inputs are malformed, non-overlapping, or numerically invalid.
    """
    try:
        x_arr = np.asarray(x_axis, dtype=np.float64)
        coerced = [_coerce_cls_reference(ref, x_arr) for ref in references]
        config = CLSConfig(
            x_min=x_min,
            x_max=x_max,
            ref_norm=ref_norm,
            normalize_scores=normalize_scores,
            non_negative=non_negative,
            single_loading=single_loading,
            add_baseline=add_baseline,
            baseline_order=baseline_order,
            ridge_alpha=ridge_alpha,
        )
        return MCLS.run_cls(Y, x_arr, coerced, config=config)
    except (ValueError, TypeError) as exc:
        raise FitError(str(exc)) from exc


def reconstruction_error(
    X: np.ndarray,
    scores: np.ndarray,
    loadings: np.ndarray,
    mean_spectrum: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-spectrum reconstruction error (L2 norm) for a PCA or NMF result.

    Args:
        X: (n_spectra, n_wavenumbers) original data matrix.
        scores: (n_spectra, n_components) score matrix (PCAResult.scores or NMFResult.W).
        loadings: (n_components, n_wavenumbers) loading matrix (PCAResult.loadings or NMFResult.H).
        mean_spectrum: (n_wavenumbers,) mean to add back for PCA reconstruction.
            Pass None (default) for NMF, or PCAResult.mean_spectrum for PCA.

    Returns:
        (n_spectra,) array of per-spectrum L2 reconstruction errors.
    """
    return MMVA.reconstruction_error_per_spectrum(X, scores, loadings, mean_spectrum)
