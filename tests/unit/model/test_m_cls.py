"""Unit tests for the pure NumPy Schur-complement Classical Least Squares (CLS) engine."""

from __future__ import annotations

import time

import numpy as np
import pytest

from spectroview.model.analysis.m_cls import (
    CLSConfig,
    CLSReference,
    MCLS,
)
from spectroview.model.analysis.m_mva import MMVA


def _lorentzian(x: np.ndarray, x0: float, gamma: float, amp: float = 1.0) -> np.ndarray:
    return amp / (1.0 + ((x - x0) / gamma) ** 2)


class TestMCLSCoreAccuracy:
    def test_ols_and_nnls_parity_with_scipy_nnls(self):
        from scipy.optimize import nnls as scipy_nnls

        rng = np.random.default_rng(123)
        x = np.linspace(100.0, 900.0, 250)
        refs = [
            CLSReference("A", x, _lorentzian(x, 300.0, 18.0)),
            CLSReference("B", x, _lorentzian(x, 330.0, 20.0)),
            CLSReference("C", x, _lorentzian(x, 520.0, 12.0)),
            CLSReference("D", x, _lorentzian(x, 700.0, 25.0)),
        ]
        L = np.vstack([r.y for r in refs])
        # Mix positive and negative true coeffs so active constraints engage
        C_true = np.maximum(rng.normal(loc=0.4, scale=0.8, size=(120, 4)), 0.0)
        Y = C_true @ L + 0.08 * rng.normal(size=(120, x.size))

        cfg_nnls = CLSConfig(ref_norm="none", non_negative=True, add_baseline=False)
        res_nnls = MCLS.run_cls(Y, x, refs, cfg_nnls)

        C_ref = np.empty_like(C_true)
        err_ref = np.empty(Y.shape[0])
        for i in range(Y.shape[0]):
            C_ref[i], err_ref[i] = scipy_nnls(L.T, Y[i])

        assert np.allclose(res_nnls.scores, C_ref, atol=1e-9, rtol=1e-9)
        assert np.allclose(res_nnls.residual_l2, err_ref, atol=1e-9, rtol=1e-9)
        assert np.all(res_nnls.scores >= 0.0)

        # Unconstrained OLS matches np.linalg.lstsq
        cfg_ols = CLSConfig(ref_norm="none", non_negative=False, add_baseline=False)
        res_ols = MCLS.run_cls(Y, x, refs, cfg_ols)
        C_lstsq, *_ = np.linalg.lstsq(L.T, Y.T, rcond=None)
        assert np.allclose(res_ols.scores, C_lstsq.T, atol=1e-10)

    def test_simultaneous_legendre_baseline_schur_complement_exactness(self):
        from scipy.optimize import nnls as scipy_nnls

        x = np.linspace(200.0, 1000.0, 300)
        refs = [
            CLSReference("Si", x, _lorentzian(x, 520.0, 6.0)),
            CLSReference("MoS2", x, _lorentzian(x, 385.0, 5.0) + 1.2 * _lorentzian(x, 405.0, 6.0)),
        ]
        # True linear combination + quadratic fluorescence baseline
        u = (2.0 * x - (x[-1] + x[0])) / (x[-1] - x[0])
        bl_true = 150.0 + 40.0 * u + 25.0 * (u ** 2)
        c_true = np.array([2.5, 1.3])
        y = c_true[0] * refs[0].y + c_true[1] * refs[1].y + bl_true

        cfg = CLSConfig(ref_norm="none", non_negative=True, add_baseline=True, baseline_order=2)
        res = MCLS.run_cls(y, x, refs, cfg)

        assert res.n_spectra == 1
        assert np.allclose(res.scores[0], c_true, atol=1e-10)
        assert res.residual_l2[0] < 1e-9
        assert res.error_pct[0] < 1e-7
        assert res.r2[0] > 0.999999

        rec = MCLS.reconstruct_spectrum(res, y, 0)
        assert np.allclose(rec["y_baseline"], bl_true, atol=1e-9)
        assert np.allclose(rec["y_fit"], y, atol=1e-9)
        assert np.allclose(rec["y_residual"], 0.0, atol=1e-9)

        # Verify Schur-complement matches explicit joint OLS with QR basis on mixed batch
        rng = np.random.default_rng(7)
        Y_batch = (
            np.array([[3.0, 0.0], [0.0, 2.0], [1.0, 1.5]]) @ np.vstack([r.y for r in refs])
            + np.vstack([bl_true, 0.5 * bl_true, -0.3 * bl_true])
            + 0.05 * rng.normal(size=(3, x.size))
        )
        res_b = MCLS.run_cls(Y_batch, x, refs, cfg)
        Q_P = MCLS.build_legendre_basis(x, 2)
        P_perp_L = np.vstack([r.y for r in refs]).T - Q_P @ (Q_P.T @ np.vstack([r.y for r in refs]).T)
        P_perp_Y = Y_batch.T - Q_P @ (Q_P.T @ Y_batch.T)
        for i in range(3):
            c_exp, _ = scipy_nnls(P_perp_L, P_perp_Y[:, i])
            assert np.allclose(res_b.scores[i], c_exp, atol=1e-9)

    def test_single_loading_minimum_residual_assignment(self):
        x = np.linspace(300.0, 600.0, 200)
        # Deliberately scale ref A much lower than ref B to verify scale-invariant assignment
        refs = [
            CLSReference("A_weak", x, 0.1 * _lorentzian(x, 400.0, 10.0)),
            CLSReference("B_strong", x, 10.0 * _lorentzian(x, 500.0, 10.0)),
        ]
        Y = np.vstack([
            5.0 * refs[0].y + 20.0,
            2.0 * refs[1].y + 5.0,
        ])
        cfg = CLSConfig(
            ref_norm="none",
            non_negative=True,
            single_loading=True,
            add_baseline=True,
            baseline_order=0,
        )
        res = MCLS.run_cls(Y, x, refs, cfg)
        assert list(res.dominant_idx) == [0, 1]
        assert res.scores[0, 0] > 0.0 and res.scores[0, 1] == 0.0
        assert res.scores[1, 0] == 0.0 and res.scores[1, 1] > 0.0


class TestMCLSAlignmentNormalizationAndEdgeCases:
    def test_strict_overlap_and_descending_axes_no_extrapolation(self):
        x_target = np.linspace(600.0, 200.0, 201)  # descending!
        refs = [
            CLSReference("R1", np.linspace(100.0, 500.0, 100), _lorentzian(np.linspace(100.0, 500.0, 100), 350.0, 15.0)),
            CLSReference("R2", np.linspace(550.0, 250.0, 120), _lorentzian(np.linspace(550.0, 250.0, 120), 420.0, 12.0)),
        ]
        y = 2.0 * np.interp(x_target[::-1], refs[0].x, refs[0].y)[::-1] + 1.5 * np.interp(
            x_target[::-1], refs[1].x[::-1], refs[1].y[::-1]
        )[::-1]

        res = MCLS.run_cls(y, x_target, refs, CLSConfig(ref_norm="none", add_baseline=False))
        assert res.x_axis[0] >= 250.0 - 1e-6
        assert res.x_axis[-1] <= 500.0 + 1e-6
        assert np.all(np.diff(res.x_axis) > 0)
        assert np.allclose(res.scores[0], [2.0, 1.5], atol=1e-2)

        # Disjoint range must raise (never extrapolate)
        bad_ref = CLSReference("Disjoint", np.linspace(900.0, 1100.0, 50), np.ones(50))
        with pytest.raises(ValueError, match="No overlapping spectral range"):
            MCLS.run_cls(y, x_target, [bad_ref])

        # User x_min > x_max is swapped gracefully
        res_swap = MCLS.run_cls(
            y, x_target, refs, CLSConfig(x_min=460.0, x_max=300.0, ref_norm="none", add_baseline=False)
        )
        assert res_swap.x_axis[0] >= 300.0 - 1e-6
        assert res_swap.x_axis[-1] <= 460.0 + 1e-6

    @pytest.mark.parametrize("norm_mode", ["none", "max", "l2", "area"])
    def test_ref_norms_and_post_fit_percentage_closure(self, norm_mode):
        x = np.linspace(200.0, 600.0, 150)
        r1 = CLSReference("A", x, 50.0 * _lorentzian(x, 320.0, 10.0))
        r2 = CLSReference("B", x, 10.0 * _lorentzian(x, 480.0, 20.0))
        y = 0.6 * r1.y + 0.4 * r2.y

        res = MCLS.run_cls(
            y, x, [r1, r2], CLSConfig(ref_norm=norm_mode, normalize_scores=True, add_baseline=False)
        )
        assert np.isclose(np.sum(res.scores[0]), 100.0, atol=1e-8)
        # Reconstruction always uses raw_scores, so y_fit matches original counts exactly
        rec = MCLS.reconstruct_spectrum(res, y, 0)
        assert np.allclose(rec["y_fit"], y, atol=1e-9)

        if norm_mode == "max":
            assert np.allclose(np.max(np.abs(res.loadings_aligned), axis=1), 1.0)
        elif norm_mode == "l2":
            assert np.allclose(np.linalg.norm(res.loadings_aligned, axis=1), 1.0)
        elif norm_mode == "area":
            trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
            assert np.allclose(trap(np.abs(res.loadings_aligned), res.x_axis, axis=1), 1.0)

    def test_collinearity_flat_ref_and_nan_zero_pixels(self):
        x = np.linspace(100.0, 500.0, 120)
        flat = CLSReference("Flat", x, np.ones_like(x))
        peak = CLSReference("Peak", x, _lorentzian(x, 300.0, 15.0))
        Y = np.vstack([
            2.0 * peak.y + 5.0,
            np.zeros_like(x),
            np.full_like(x, np.nan),
        ])
        res = MCLS.run_cls(Y, x, [flat, peak], CLSConfig(add_baseline=True, baseline_order=0))
        assert not np.isfinite(res.condition_number)
        assert any("baseline" in w.lower() or "collinear" in w.lower() or "rank" in w.lower() for w in res.warnings)
        # Zero pixel should give finite 0 scores & 0% error (no NaN divide-by-zero)
        assert np.isfinite(res.scores[1]).all()
        assert res.error_pct[1] == 0.0
        # Non-finite pixel cleanly masked as NaN / -1
        assert np.isnan(res.scores[2]).all()
        assert res.dominant_idx[2] == -1

        # High VIF warning on nearly identical references
        r_dup = CLSReference("Peak_shifted_tiny", x, _lorentzian(x, 300.2, 15.0))
        _, _, _, _, vif, warns = MCLS.compute_collinearity_diagnostics(
            np.vstack([peak.y, r_dup.y])
        )
        assert np.all(vif > 50.0)
        assert any("VIF" in w for w in warns)

    def test_synthesize_dataset_sum_and_subtract(self):
        x = np.linspace(500.0, 200.0, 150)  # descending orientation preserved
        substrate = CLSReference("Substrate", x, _lorentzian(x, 300.0, 12.0))
        sample = CLSReference("Sample", x, _lorentzian(x, 420.0, 10.0))
        Y = np.vstack([
            3.0 * np.interp(x, substrate.x[::-1], substrate.y[::-1])
            + 2.0 * np.interp(x, sample.x[::-1], sample.y[::-1])
        ]).astype(np.float32)
        Y_orig = Y.copy()

        res = MMVA.run_cls(Y, x, [substrate, sample], CLSConfig(ref_norm="none", add_baseline=False))
        x_sum, Y_sum = MCLS.synthesize_dataset(res, x, Y, [0], mode="sum")
        x_sub, Y_sub = MCLS.synthesize_dataset(res, x, Y, [0], mode="subtract")

        assert np.array_equal(Y, Y_orig)  # never mutated
        assert x_sum[0] > x_sum[-1]       # descending orientation preserved
        assert np.allclose(x_sum, x)
        assert np.allclose(Y_sum[0], 3.0 * substrate.y, atol=1e-4)
        assert np.allclose(Y_sub[0], 2.0 * sample.y, atol=1e-4)
        assert np.allclose(x_sub, x)

    def test_large_batch_performance_and_chunking(self):
        rng = np.random.default_rng(9)
        x = np.linspace(100.0, 1100.0, 512)
        refs = [CLSReference(f"C{k}", x, _lorentzian(x, 200.0 + 180.0 * k, 18.0)) for k in range(5)]
        L = np.vstack([r.y for r in refs])
        C_true = np.abs(rng.normal(size=(5000, 5)))
        Y = (C_true @ L + 0.05 * rng.normal(size=(5000, x.size))).astype(np.float32)

        t0 = time.perf_counter()
        res = MCLS.run_cls(
            Y, x, refs, CLSConfig(ref_norm="none", add_baseline=True, baseline_order=1, chunk_size=1024)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.scores.shape == (5000, 5)
        assert float(np.mean(np.abs(res.scores - C_true))) < 0.02
        assert elapsed_ms < 500.0
