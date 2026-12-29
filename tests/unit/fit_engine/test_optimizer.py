"""Unit tests for fit_engine/optimizer.py - batched_levenberg_marquardt.

Uses small synthetic evaluate_fn/jacobian_fn closures (not real peak models)
so the optimizer's convergence/bounds/caching behavior can be tested in
isolation from the rest of the fit_engine stack.
"""
import numpy as np
import pytest

from spectroview.fit_engine.optimizer import (
    _robust_cost,
    _robust_scale_factor,
    batched_levenberg_marquardt,
)


def _linear_problem():
    """y = m*x + b, perfectly linear -> LM should converge in a handful of
    iterations to the exact least-squares solution."""
    x = np.linspace(0, 10, 50)

    def evaluate_fn(x, p):
        m = p[:, 0:1]
        b = p[:, 1:2]
        return m * x[None, :] + b

    def jacobian_fn(x, p):
        N, M = p.shape[0], x.shape[-1]
        J = np.empty((N, M, 2))
        J[:, :, 0] = x[None, :]
        J[:, :, 1] = 1.0
        return J

    return x, evaluate_fn, jacobian_fn


class TestConvergenceOnExactData:
    def test_recovers_exact_linear_params(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)

        p0 = np.array([[1.0, 1.0]])
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]),
        )
        assert success[0]
        np.testing.assert_allclose(p_opt[0], true_p[0], atol=1e-4)
        assert cost[0] < 1e-8

    def test_batched_n_spectra_all_converge(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        rng = np.random.default_rng(0)
        N = 20
        true_p = np.column_stack([
            rng.uniform(1, 5, N), rng.uniform(-5, 5, N),
        ])
        Y = evaluate_fn(x, true_p)
        p0 = np.tile([1.0, 1.0], (N, 1))

        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]),
        )
        assert success.all()
        np.testing.assert_allclose(p_opt, true_p, atol=1e-3)

    def test_deterministic_across_repeated_runs(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        p0 = np.array([[0.5, 0.5]])
        kwargs = dict(x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                       p0=p0, lower_bounds=np.array([-100.0, -100.0]),
                       upper_bounds=np.array([100.0, 100.0]))

        p1, s1, c1 = batched_levenberg_marquardt(**kwargs)
        p2, s2, c2 = batched_levenberg_marquardt(**kwargs)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(c1, c2)


class TestBounds:
    def test_solution_respects_tight_bounds(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        p0 = np.array([[1.0, 1.0]])

        # Force slope to stay below the true optimum.
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([2.0, 100.0]),
        )
        assert p_opt[0, 0] <= 2.0 + 1e-9

    def test_initial_guess_outside_bounds_is_clipped(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        # p0 starts far outside bounds; optimizer must clip before evaluating.
        p0 = np.array([[1000.0, 1000.0]])
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-5.0, -5.0]),
            upper_bounds=np.array([5.0, 5.0]),
        )
        assert np.isfinite(p_opt).all()
        assert (p_opt >= -5.0).all() and (p_opt <= 5.0).all()


class TestWeights:
    def test_zero_weight_row_marked_converged_without_moving(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        Y = np.zeros((2, len(x)))
        Y[0] = evaluate_fn(x, np.array([[3.0, -2.0]]))[0]
        weights = np.ones((2, len(x)))
        weights[1] = 0.0  # second spectrum entirely masked out
        p0 = np.tile([0.0, 0.0], (2, 1))

        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]), weights=weights,
        )
        assert success[1]  # zero-weight rows are marked converged immediately
        np.testing.assert_array_equal(p_opt[1], p0[1])  # never moved

    def test_weighted_points_excluded_from_fit(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        Y_corrupted = Y.copy()
        Y_corrupted[0, :5] += 1000.0  # corrupt first 5 points badly

        weights = np.ones((1, len(x)))
        weights[0, :5] = 0.0  # mask the corrupted points out
        p0 = np.array([[0.0, 0.0]])

        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y_corrupted, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]), weights=weights,
        )
        np.testing.assert_allclose(p_opt[0], true_p[0], atol=1e-3)

    def test_wrong_shape_weights_raises(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        Y = evaluate_fn(x, np.array([[1.0, 1.0]]))
        bad_weights = np.ones((3, len(x) + 1))
        with pytest.raises(ValueError):
            batched_levenberg_marquardt(
                x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                p0=np.array([[1.0, 1.0]]), lower_bounds=np.array([-1.0, -1.0]),
                upper_bounds=np.array([1.0, 1.0]), weights=bad_weights,
            )


class TestStuckSpectraGiveUp:
    def test_non_improving_function_still_terminates_and_returns_finite(self):
        """A function whose Jacobian is always zero can never improve; the
        optimizer must still terminate (via MAX_REJECTS) rather than loop
        forever or crash, and must return the untouched initial guess."""
        x = np.linspace(0, 10, 20)

        def evaluate_fn(x, p):
            return np.tile(p[:, 0:1], (1, len(x)))

        def jacobian_fn(x, p):
            return np.zeros((p.shape[0], len(x), 1))

        Y = np.ones((1, len(x))) * 999.0  # unreachable target given zero Jacobian
        p0 = np.array([[0.0]])

        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-10.0]), upper_bounds=np.array([10.0]),
            max_iter=200,
        )
        assert success[0]  # gives up after MAX_REJECTS, marked converged (stuck)
        assert np.isfinite(p_opt).all()

    def test_nan_jacobian_is_sanitized_not_propagated(self):
        x = np.linspace(0, 10, 20)

        def evaluate_fn(x, p):
            m = p[:, 0:1]
            return m * x[None, :]

        def jacobian_fn(x, p):
            J = np.empty((p.shape[0], len(x), 1))
            J[:, :, 0] = np.nan
            return J

        Y = 2.0 * x[None, :]
        p0 = np.array([[1.0]])
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-10.0]), upper_bounds=np.array([10.0]),
            max_iter=50,
        )
        assert np.isfinite(p_opt).all()
        assert np.isfinite(cost).all()


class TestCancellation:
    def test_cancel_check_stops_iteration_early(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        p0 = np.array([[0.0, 0.0]])

        calls = {"n": 0}

        def cancel_after_one():
            calls["n"] += 1
            return calls["n"] > 1

        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]), max_iter=200,
            cancel_check=cancel_after_one,
        )
        # Cancelled almost immediately: should not have fully converged to
        # the exact optimum (still far from true_p) yet must return finite.
        assert np.isfinite(p_opt).all()
        assert calls["n"] == 2

    def test_progress_callback_invoked(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        p0 = np.array([[0.0, 0.0]])

        progress_calls = []
        batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]),
            progress_callback=lambda cur, tot: progress_calls.append((cur, tot)),
        )
        assert len(progress_calls) > 0
        assert all(tot == 1 for _, tot in progress_calls)


class TestRobustLosses:
    def test_linear_loss_is_bit_identical_to_default(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        p0 = np.array([[0.5, 0.5]])
        kwargs = dict(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([-100.0, -100.0]),
            upper_bounds=np.array([100.0, 100.0]),
        )
        p_def, s_def, c_def = batched_levenberg_marquardt(**kwargs)
        p_lin, s_lin, c_lin = batched_levenberg_marquardt(**kwargs, loss="linear")

        np.testing.assert_array_equal(p_def, p_lin)
        np.testing.assert_array_equal(s_def, s_lin)
        np.testing.assert_array_equal(c_def, c_lin)

    def test_invalid_loss_raises(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        Y = evaluate_fn(x, np.array([[1.0, 1.0]]))
        with pytest.raises(ValueError, match="Unknown loss"):
            batched_levenberg_marquardt(
                x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                p0=np.array([[1.0, 1.0]]), lower_bounds=np.array([-10.0, -10.0]),
                upper_bounds=np.array([10.0, 10.0]), loss="cauchy",
            )

    def test_invalid_f_scale_raises(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        Y = evaluate_fn(x, np.array([[1.0, 1.0]]))
        with pytest.raises(ValueError, match="f_scale must be positive"):
            batched_levenberg_marquardt(
                x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                p0=np.array([[1.0, 1.0]]), lower_bounds=np.array([-10.0, -10.0]),
                upper_bounds=np.array([10.0, 10.0]), loss="soft_l1", f_scale=0.0,
            )

    @pytest.mark.parametrize("loss_name", ["soft_l1", "huber"])
    def test_robust_loss_outperforms_linear_with_outliers(self, loss_name):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        # Inject large spike outliers
        Y_spikes = Y.copy()
        Y_spikes[0, 10] += 50.0
        Y_spikes[0, 25] += 80.0
        Y_spikes[0, 40] -= 60.0

        p0 = np.array([[1.0, 1.0]])
        bounds = (np.array([-100.0, -100.0]), np.array([100.0, 100.0]))

        p_lin, _, _ = batched_levenberg_marquardt(
            x=x, Y_data=Y_spikes, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=bounds[0], upper_bounds=bounds[1], loss="linear",
        )
        p_rob, s_rob, _ = batched_levenberg_marquardt(
            x=x, Y_data=Y_spikes, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=bounds[0], upper_bounds=bounds[1], loss=loss_name, f_scale=1.0,
        )

        err_lin = np.linalg.norm(p_lin[0] - true_p[0])
        err_rob = np.linalg.norm(p_rob[0] - true_p[0])

        assert s_rob[0]
        # robust loss should be substantially closer to true parameters than linear
        assert err_rob < err_lin / 3.0

    def test_clean_data_inliers_converge_accurately(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0]])
        Y = evaluate_fn(x, true_p)
        p0 = np.array([[1.0, 1.0]])
        bounds = (np.array([-100.0, -100.0]), np.array([100.0, 100.0]))

        for loss_name in ("soft_l1", "huber"):
            p_opt, success, _ = batched_levenberg_marquardt(
                x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                p0=p0, lower_bounds=bounds[0], upper_bounds=bounds[1],
                loss=loss_name, f_scale=1.0,
            )
            assert success[0]
            np.testing.assert_allclose(p_opt[0], true_p[0], atol=1e-3)

    def test_robust_scale_factor_and_cost_numerical_stability(self):
        # Extreme values: very large (1e200) and very small (1e-10)
        r = np.array([[1e200, 1e-10, 0.0, 5.0, -10.0]])
        f_scale = 2.0

        for loss in ("soft_l1", "huber"):
            w = _robust_scale_factor(r, loss=loss, f_scale=f_scale)
            assert np.isfinite(w).all()
            assert (w > 0).all()
            assert w[0, 2] == pytest.approx(1.0)  # zero residual has scale 1.0

            cost = _robust_cost(r, loss=loss, f_scale=f_scale)
            assert np.isfinite(cost).all()
            assert (cost >= 0).all()

        # Cost for linear should be exact sum of squares
        r_clean = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(_robust_cost(r_clean, loss="linear"), 14.0)

        # Cost for huber at small residuals (inliers) should match linear exactly
        r_inlier = np.array([[0.5, -0.2, 0.1]])
        np.testing.assert_allclose(
            _robust_cost(r_inlier, loss="huber", f_scale=1.0),
            _robust_cost(r_inlier, loss="linear"),
        )


class TestPriority1Optimizations:
    def test_bound_pinned_parameter_exits_early_before_max_iter(self):
        """Post-clip dp check must allow bound-pinned fits to converge cleanly."""
        x = np.linspace(-20.0, 20.0, 80)
        # Model: y = a1 / (1 + x^2) + a2 * 1/(1 + (x-10)^2) where a2 >= 0 is active at boundary.
        b1 = 1.0 / (1.0 + x ** 2)
        b2 = 1.0 / (1.0 + (x - 10.0) ** 2)
        Y = np.tile(50.0 * b1, (4, 1))
        eval_calls = {"n": 0}

        def evaluate_fn(x_in, p):
            eval_calls["n"] += 1
            return p[:, 0:1] * b1[None, :] + p[:, 1:2] * b2[None, :]

        def jacobian_fn(x_in, p):
            N = p.shape[0]
            J = np.empty((N, len(x_in), 2))
            J[:, :, 0] = b1[None, :]
            J[:, :, 1] = b2[None, :]
            return J

        # Seed slightly positive amplitude on absent second peak: optimal unconstrained
        # step tries to drive p[:, 1] negative (clipped to 0.0), which pre-clip dp
        # previously treated as non-converged until max_iter.
        p0 = np.tile([45.0, 1e-4], (4, 1))
        p_opt, success, _ = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=np.array([0.0, 0.0]), upper_bounds=np.array([1e4, 1e4]),
            max_iter=200, xtol=1e-3, ftol=1e-4,
        )
        assert success.all()
        assert eval_calls["n"] < 20
        np.testing.assert_allclose(p_opt[:, 0], 50.0, atol=1e-3)
        np.testing.assert_allclose(p_opt[:, 1], 0.0, atol=1e-6)

    def test_uniform_ones_weights_bit_identical_to_none(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        Y = evaluate_fn(x, np.array([[3.0, -2.0], [1.5, 4.0]]))
        p0 = np.array([[0.5, 0.5], [0.5, 0.5]])
        lo, hi = np.array([-100.0, -100.0]), np.array([100.0, 100.0])

        for loss_name in ("linear", "soft_l1"):
            p_none, s_none, c_none = batched_levenberg_marquardt(
                x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                p0=p0, lower_bounds=lo, upper_bounds=hi, loss=loss_name,
            )
            p_ones, s_ones, c_ones = batched_levenberg_marquardt(
                x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
                p0=p0, lower_bounds=lo, upper_bounds=hi,
                weights=np.ones_like(Y), loss=loss_name,
            )
            np.testing.assert_array_equal(p_none, p_ones)
            np.testing.assert_array_equal(s_none, s_ones)
            np.testing.assert_array_equal(c_none, c_ones)

    def test_batched_solve_small_large_and_singular_fallback(self):
        from spectroview.fit_engine.optimizer import _batched_solve

        rng = np.random.default_rng(42)
        for Na, K in ((25, 12), (600, 18), (1, 1)):
            M_rand = rng.normal(size=(Na, K, K))
            A = np.matmul(M_rand.transpose(0, 2, 1), M_rand) + 0.5 * np.eye(K)[None, :, :]
            b = rng.normal(size=(Na, K))
            expected = np.linalg.solve(A, b[..., None])[..., 0]
            np.testing.assert_allclose(_batched_solve(A, b), expected, rtol=1e-12, atol=1e-12)

        # Empty shapes return safely without error
        assert _batched_solve(np.empty((0, 3, 3)), np.empty((0, 3))).shape == (0, 3)

        # Singular row in mixed batch must fall back without poisoning healthy rows
        A_mix = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
        A_mix[1] = 0.0  # singular
        b_mix = np.array([[1.0, 2.0, 3.0, 4.0], [9.0, 9.0, 9.0, 9.0], [-1.0, 0.5, 2.0, 3.0]])
        out = _batched_solve(A_mix, b_mix)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out[0], b_mix[0])
        np.testing.assert_array_equal(out[1], np.zeros(4))
        np.testing.assert_allclose(out[2], b_mix[2])

    def test_large_batch_chunking_matches_unchunked_and_supports_progress_and_cancel(self):
        from spectroview.fit_engine.optimizer import _lm_batch_core

        rng = np.random.default_rng(77)
        N, M, K = 2200, 300, 2  # N >= 2048 and N * M * K = 1,320,000 > 1,048,576 triggers chunking
        x = np.linspace(0.0, 10.0, M)

        def evaluate_fn(x_in, p, out=None):
            res = p[:, 0:1] * x_in[None, :] + p[:, 1:2]
            if out is not None:
                out[:] = res
                return out
            return res

        def jacobian_fn(x_in, p, out=None):
            n_r = p.shape[0]
            J = np.empty((n_r, len(x_in), 2)) if out is None else out
            J[:, :, 0] = x_in[None, :]
            J[:, :, 1] = 1.0
            return J

        true_p = np.column_stack([rng.uniform(1.0, 5.0, N), rng.uniform(-3.0, 3.0, N)])
        Y = evaluate_fn(x, true_p)
        p0 = np.tile([0.5, 0.0], (N, 1))
        lo = np.array([-50.0, -50.0])
        hi = np.array([50.0, 50.0])

        progress = []
        p_chunked, s_chunked, c_chunked = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=lo, upper_bounds=hi,
            progress_callback=lambda cur, tot: progress.append((cur, tot)),
        )
        assert s_chunked.all()
        assert progress[-1] == (N, N)

        # Compare against direct unchunked _lm_batch_core
        p_unchunked, s_unchunked, c_unchunked, _ = _lm_batch_core(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p=p0.copy(), lo=lo, hi=hi, weights=None, weights_is_ones=True,
            max_iter=200, xtol=1e-4, ftol=1e-4, loss="linear", f_scale=1.0,
            eval_buf=np.empty((N, M)), J_buf_base=np.empty((K, N, M)),
        )
        np.testing.assert_allclose(p_chunked, p_unchunked, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(s_chunked, s_unchunked)
        np.testing.assert_allclose(c_chunked, c_unchunked, rtol=1e-12, atol=1e-12)

        # Verify early cancellation across chunk boundaries populates remaining costs finitely
        calls = {"n": 0}
        p_canc, s_canc, c_canc = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=lo, upper_bounds=hi,
            cancel_check=lambda: (calls.__setitem__("n", calls["n"] + 1) or calls["n"] > 1),
        )
        assert np.isfinite(p_canc).all()
        assert np.isfinite(c_canc).all()


class TestNumericalHardeningAndSciPyParity:
    @pytest.mark.parametrize("xtol", [1e-3, 1e-4, 1e-6, 1e-8])
    def test_pure_xtol_convergence_matches_scipy_least_squares(self, xtol):
        from scipy.optimize import least_squares
        from spectroview.fit_engine.models import BATCHED_MODELS

        rng = np.random.default_rng(123)
        x = np.linspace(450.0, 550.0, 200)
        efn, jfn, _ = BATCHED_MODELS["Lorentzian"]

        def eval2(x_in, p, out=None):
            y = efn(x_in, p[:, :3]) + efn(x_in, p[:, 3:])
            if out is not None:
                out[:] = y
                return out
            return y

        def jac2(x_in, p, out=None):
            J = np.empty((p.shape[0], len(x_in), 6)) if out is None else out
            jfn(x_in, p[:, :3], out=J[:, :, :3])
            jfn(x_in, p[:, 3:], out=J[:, :, 3:])
            return J

        true_p = np.array([[100.0, 7.0, 497.0, 65.0, 8.0, 504.0]])
        Y = eval2(x, true_p) + rng.normal(0.0, 1.5, size=(1, len(x)))
        p0 = np.array([[85.0, 9.0, 495.0, 75.0, 9.5, 506.0]])
        lo = np.array([0.0, 0.5, 470.0, 0.0, 0.5, 480.0])
        hi = np.array([1e4, 50.0, 520.0, 1e4, 50.0, 530.0])

        res_sp = least_squares(
            lambda p: eval2(x, p[None, :])[0] - Y[0],
            p0[0], jac=lambda p: jac2(x, p[None, :])[0],
            bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12,
        )
        p_vbf, s_vbf, c_vbf = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=eval2, jacobian_fn=jac2,
            p0=p0, lower_bounds=lo, upper_bounds=hi,
            max_iter=300, xtol=xtol, ftol=0.0,
        )
        assert s_vbf[0]
        # Relative error against exact optimum should track requested xtol tightly
        rel_err = np.max(np.abs(p_vbf[0] - res_sp.x) / np.maximum(np.abs(res_sp.x), 1.0))
        assert rel_err < max(xtol * 50.0, 1e-4)

    def test_exact_interpolation_zero_cost_converges_early(self):
        from spectroview.fit_engine.models import BATCHED_MODELS

        x = np.array([497.0, 500.0, 503.0])
        efn, jfn, _ = BATCHED_MODELS["Lorentzian"]
        true_p = np.array([[100.0, 6.0, 500.2]])
        Y = efn(x, true_p)
        p0 = np.array([[80.0, 7.5, 499.6]])
        lo = np.array([0.0, 0.5, 490.0])
        hi = np.array([1e4, 50.0, 510.0])

        calls = {"n": 0}

        def counting_eval(x_in, p, out=None):
            calls["n"] += 1
            return efn(x_in, p, out=out)

        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=counting_eval, jacobian_fn=jfn,
            p0=p0, lower_bounds=lo, upper_bounds=hi,
            max_iter=200, xtol=1e-5, ftol=1e-5,
        )
        assert success[0]
        assert cost[0] < 1e-18
        assert calls["n"] < 50
        np.testing.assert_allclose(p_opt[0], true_p[0], rtol=1e-6, atol=1e-6)

    def test_inf_trial_cost_is_rejected(self):
        x = np.linspace(0.0, 10.0, 20)

        def eval_inf_on_step(x_in, p):
            out = np.tile(p[:, 0:1], (1, len(x_in)))
            out[np.abs(p[:, 0]) > 1.5] = np.inf
            return out

        def jac_const(x_in, p):
            return np.ones((p.shape[0], len(x_in), 1))

        # Start at p=2.0 (cost=+inf) where LM step jumps to p=5.0 (still +inf).
        Y = np.full((1, len(x)), 10.0)
        p0 = np.array([[2.0]])
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=eval_inf_on_step, jacobian_fn=jac_const,
            p0=p0, lower_bounds=np.array([-10.0]), upper_bounds=np.array([10.0]),
            max_iter=20,
        )
        assert not success[0]
        assert np.array_equal(p_opt[0], p0[0])

    def test_masked_nan_channel_and_unmasked_nan_row_isolation(self):
        x, evaluate_fn, jacobian_fn = _linear_problem()
        true_p = np.array([[3.0, -2.0], [1.5, 4.0], [2.0, 1.0]])
        Y = evaluate_fn(x, true_p)
        # Row 0: masked NaN (weight=0.0) must NOT trigger 0.0*NaN poisoning
        Y[0, 5] = np.nan
        weights = np.ones_like(Y)
        weights[0, 5] = 0.0
        # Row 1: unmasked NaN must return success=False without hurting rows 0 or 2
        Y[1, 10] = np.nan

        p0 = np.tile([0.0, 0.0], (3, 1))
        lo, hi = np.array([-50.0, -50.0]), np.array([50.0, 50.0])
        p_opt, success, cost = batched_levenberg_marquardt(
            x=x, Y_data=Y, evaluate_fn=evaluate_fn, jacobian_fn=jacobian_fn,
            p0=p0, lower_bounds=lo, upper_bounds=hi, weights=weights,
        )
        assert success[0] and success[2]
        assert not success[1]
        assert np.isnan(cost[1])
        np.testing.assert_allclose(p_opt[0], true_p[0], atol=1e-4)
        np.testing.assert_allclose(p_opt[2], true_p[2], atol=1e-4)

    def test_normal_eq_sym_vecdot_and_cholesky_parity_and_fallback(self):
        from spectroview.fit_engine.optimizer import (
            _batched_solve,
            _normal_eq_sym_vecdot,
            _vec_cholesky_solve_inplace,
        )

        rng = np.random.default_rng(99)
        for Nr, M, K in ((64, 150, 3), (80, 120, 6), (64, 80, 7)):
            J_knm = rng.normal(size=(K, Nr, M))
            r = rng.normal(size=(Nr, M))
            JTJ_vd = np.empty((Nr, K, K))
            JTr_vd = np.empty((Nr, K))
            _normal_eq_sym_vecdot(J_knm, r, JTJ_vd, JTr_vd)

            Jr = J_knm.transpose(1, 2, 0)
            JTr_mm = Jr.transpose(0, 2, 1)
            np.testing.assert_allclose(JTJ_vd, JTr_mm @ Jr, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(JTr_vd, (JTr_mm @ r[:, :, None])[:, :, 0], rtol=1e-12, atol=1e-12)

            A_spd = JTJ_vd + 0.1 * np.eye(K)[None, :, :]
            rhs = -JTr_vd
            x_cho = np.empty_like(rhs)
            assert _vec_cholesky_solve_inplace(A_spd.copy(), rhs, x_cho) is True
            x_lap = _batched_solve(A_spd, rhs)
            np.testing.assert_allclose(x_cho, x_lap, rtol=1e-12, atol=1e-12)

        # Non-SPD / singular matrix must trigger False fallback cleanly
        A_bad = np.broadcast_to(np.eye(3), (64, 3, 3)).copy()
        A_bad[17] = 0.0
        assert _vec_cholesky_solve_inplace(A_bad, np.ones((64, 3)), np.empty((64, 3))) is False

    @pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber"])
    @pytest.mark.parametrize("use_weights", [False, True])
    @pytest.mark.parametrize("ftol", [1e-4, 0.0])
    def test_single_core_matches_batch_core_exactly(self, loss, use_weights, ftol):
        from spectroview.fit_engine.models import BATCHED_MODELS

        rng = np.random.default_rng(2026)
        x = np.linspace(470.0, 530.0, 120)
        efn, jfn, _ = BATCHED_MODELS["PseudoVoigt"]
        true_p = np.array([[85.0, 9.0, 501.3, 0.4]])
        Y1 = efn(x, true_p) + rng.normal(0.0, 1.2, size=(1, len(x)))
        if loss != "linear":
            Y1[0, 30] += 40.0  # outlier spike
        p0 = np.array([[65.0, 11.5, 499.5, 0.7]])
        lo = np.array([0.0, 0.5, 480.0, 0.0])
        hi = np.array([1e4, 50.0, 520.0, 1.0])
        w1 = np.ones_like(Y1)
        if use_weights:
            w1[0, :15] = 0.0
            w1[0, 50:70] = 0.5
        weights_arg = w1 if use_weights else None

        # N=1 routes to _lm_single_core; N=2 tiled routes to _lm_batch_core
        p_s, s_s, c_s = batched_levenberg_marquardt(
            x=x, Y_data=Y1, evaluate_fn=efn, jacobian_fn=jfn,
            p0=p0, lower_bounds=lo, upper_bounds=hi,
            weights=weights_arg, max_iter=200, xtol=1e-6, ftol=ftol,
            loss=loss, f_scale=2.0,
        )
        p_b, s_b, c_b = batched_levenberg_marquardt(
            x=x, Y_data=np.tile(Y1, (2, 1)), evaluate_fn=efn, jacobian_fn=jfn,
            p0=np.tile(p0, (2, 1)), lower_bounds=lo, upper_bounds=hi,
            weights=np.tile(w1, (2, 1)) if use_weights else None,
            max_iter=200, xtol=1e-6, ftol=ftol,
            loss=loss, f_scale=2.0,
        )
        np.testing.assert_allclose(p_s[0], p_b[0], rtol=1e-13, atol=1e-13)
        assert s_s[0] == s_b[0]
        np.testing.assert_allclose(c_s[0], c_b[0], rtol=1e-13, atol=1e-13)

    def test_single_core_zero_params_and_non_out_callbacks(self):
        x = np.linspace(0.0, 5.0, 20)
        Y = np.full((1, 20), 3.0)
        p_s, s_s, c_s = batched_levenberg_marquardt(
            x=x,
            Y_data=Y,
            evaluate_fn=lambda x_in, p: np.full((p.shape[0], len(x_in)), 1.0),
            jacobian_fn=lambda x_in, p: np.empty((p.shape[0], len(x_in), 0)),
            p0=np.empty((1, 0)),
            lower_bounds=np.empty(0),
            upper_bounds=np.empty(0),
        )
        assert p_s.shape == (1, 0)
        assert bool(s_s[0]) is True
        np.testing.assert_allclose(c_s[0], 20.0 * 4.0)

        # Verify _has_neg_x handles interior negative values even when endpoints are >= 0
        from spectroview.fit_engine.models import _has_neg_x, _width_sign
        x_mid_neg = np.array([1.0, 0.5, -0.1, 2.0, 3.0])
        assert _has_neg_x(x_mid_neg) is True
        x_pos = np.array([0.0, 1.0, 2.0, 3.0])
        assert _has_neg_x(x_pos) is False
        assert _has_neg_x(x_pos) is False  # cache hit
        assert _width_sign(np.array([[2.0]]), 1e-15) == 1.0
        assert _width_sign(np.array([[-2.0]]), 1e-15) == -1.0
        assert _width_sign(np.array([[0.0]]), 1e-15) == 0.0


