"""Vectorized Batch Fitting Engine.

Fits all spectra in a hyperspectral map simultaneously using a custom
batched Levenberg-Marquardt optimizer.

Usage:
    engine = VBFengine()
    results = engine.fit_spectra(x, Y, fit_model, ...)
"""

import time
import numpy as np

from spectroview.fit_engine.evaluator import VBFevaluator
from spectroview.fit_engine.optimizer import batched_levenberg_marquardt


class VBFengine:
    """High-performance batch fitting engine for hyperspectral data."""
    
    def __init__(self):
        self.timings = {}

    def fit_spectra(
        self,
        x: np.ndarray,
        Y: np.ndarray,
        fit_model: dict,
        weights: np.ndarray = None,
        fit_params: dict = None,
        progress_callback=None,
        cancel_check=None,
        print_benchmark: bool = False,  # Set to True for debugging/benchmarking
        return_peaks: bool = True,
        Y_baseline: np.ndarray = None,
    ):
        """Fit all spectra simultaneously using the VBF engine.

        Args:
            x: (M,) or (N, M) wavenumber axis
            Y: (N, M) intensity matrix (already preprocessed or raw with Y_baseline)
            fit_model: fit model dict
            weights: (N, M) fit weights (optional)
            fit_params: dict with 'method', 'xtol', 'max_ite', etc.
            progress_callback: callable(current, total)
            cancel_check: callable() → bool
            print_benchmark: if True, print the benchmark fitting times.
            return_peaks: if True, also return individual peak arrays.
            Y_baseline: optional (N, M) or (M,) active unsubtracted baseline
                component. When provided, fits ``Y = Y_baseline + sum(peaks)``
                without mutating ``Y`` and returns ``best_fits = sum(peaks) + Y_baseline``.

        Returns:
            p_full: (N, K) fitted parameters
            success: (N,) bool array
            rsquared: (N,) array
            best_fits: (N, M) array
            Y_peaks: list of (N, M) arrays for individual peaks
            param_names: list of str
        """
        N = Y.shape[0]
        t_total = time.perf_counter()

        # Optional fixed baseline component: fit Y_fit = Y - Y_baseline so
        # (Y_baseline + sum(peaks)) - Y == sum(peaks) - Y_fit with identical Jacobian.
        if Y_baseline is not None:
            Y_bl = np.asarray(Y_baseline, dtype=np.float64)
            if Y_bl.ndim == 1:
                Y_bl = Y_bl[None, :]
            Y_fit = np.asarray(Y, dtype=np.float64) - Y_bl
        else:
            Y_bl = None
            Y_fit = Y

        # ─── 1. Build evaluator ───
        evaluator = VBFevaluator.from_fit_model(fit_model)
        param_names = evaluator._param_names

        if evaluator.n_params_free == 0:
            if progress_callback:
                progress_callback(N, N)
            empty_bestfit = (
                np.broadcast_to(Y_bl, Y.shape).astype(np.float64, copy=True)
                if Y_bl is not None
                else np.zeros_like(Y)
            )
            return (
                np.zeros((N, evaluator._n_total)),
                np.ones(N, dtype=bool),
                np.zeros(N),
                empty_bestfit,
                [],
                param_names
            )

        # Detect shared x-axis
        shared_x = x.ndim == 1

        if fit_params is None:
            fit_params = fit_model.get("fit_params", {}) if fit_model else {}

        # ─── 2. Build initial parameter matrix ───
        t0 = time.perf_counter()
        p0 = evaluator.build_p0_matrix(x, Y_fit)

        # Noise-floor stats only depend on the raw data, not on the current
        # parameter matrix, but apply_noise_threshold() runs once before the
        # fit and once after. Compute them a single time and share both calls.
        coef_noise = float(fit_params.get("coef_noise", 0))
        noise_stats = evaluator.compute_noise_stats(Y_fit, coef_noise) if coef_noise > 0 else None

        evaluator.apply_noise_threshold(x, Y_fit, p0, fit_params, noise_stats=noise_stats)
        t_step3 = time.perf_counter() - t0
        self.timings["Step 3 - build p0"] = f"{t_step3:.3f}s"
        if print_benchmark:
            print(f"[VBFengine] Step 3 - build p0: {t_step3:.3f}s")

        # ─── 3. Parse fit parameters ───
        xtol = float(fit_params.get("xtol", 1e-4))
        ftol = float(fit_params.get("ftol", 1e-4))
        max_ite = int(fit_params.get("max_ite", 200))
        loss = str(fit_params.get("loss", "linear"))
        f_scale = float(fit_params.get("f_scale", 1.0))

        # ─── 4. TENSOR FIT ───
        t0 = time.perf_counter()
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x,
            Y_data=Y_fit,
            evaluate_fn=evaluator.evaluate,
            jacobian_fn=evaluator.jacobian,
            p0=p0,
            lower_bounds=evaluator.lower_bounds,
            upper_bounds=evaluator.upper_bounds,
            weights=weights,
            max_iter=max_ite,
            xtol=xtol,
            ftol=ftol,
            loss=loss,
            f_scale=f_scale,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        fit_time = time.perf_counter() - t0
        self.timings["Step 4 - batch fit"] = f"{fit_time:.3f}s ({fit_time/N*1000:.3f} ms/spectrum, {success.sum()}/{N} converged)"
        if print_benchmark:
            print(f"[VBFengine] Step 4 - batch fit: {fit_time:.3f}s ({fit_time/N*1000:.1f} ms/spectrum, {success.sum()}/{N} converged)")

        evaluator.apply_noise_threshold(x, Y_fit, p_opt, fit_params, p0_matrix=p0, noise_stats=noise_stats)
        
        # ─── 5. Write back results (batch-optimized) ───
        t0 = time.perf_counter()
        p_full, success, rsquared, best_fits, Y_peaks = evaluator.build_results_batch(
            p_opt, x, Y_fit, success, weights, shared_x, return_peaks=return_peaks
        )
        if Y_bl is not None:
            best_fits = best_fits + Y_bl
        t_step5 = time.perf_counter() - t0
        self.timings["Step 5 - write_back"] = f"{t_step5:.3f}s"
        if print_benchmark:
            print(f"[VBFengine] Step 5 - write_back: {t_step5:.3f}s")
            print(f"[VBFengine] TOTAL: {time.perf_counter()-t_total:.3f}s")
        
        return p_full, success, rsquared, best_fits, Y_peaks, param_names
