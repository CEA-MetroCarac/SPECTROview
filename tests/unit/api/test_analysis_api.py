"""Tests for spectroview.api.analysis -- thin PCA/NMF/reconstruction_error
wrapper contract (math itself belongs to spectroview.model.analysis.m_mva)."""
import numpy as np

from spectroview.api import analysis


class TestPCA:
    def test_shapes_and_variance_ordering(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 50))
        result = analysis.pca(X, n_components=4)
        assert result.scores.shape == (20, 4)
        assert result.loadings.shape == (4, 50)
        assert np.all(np.diff(result.explained_variance) <= 1e-9)  # non-increasing


class TestNMF:
    def test_shapes_and_nonnegativity(self):
        rng = np.random.default_rng(0)
        X = np.abs(rng.normal(size=(15, 30)))
        result = analysis.nmf(X, n_components=3, max_iter=100)
        assert result.W.shape == (15, 3)
        assert result.H.shape == (3, 30)
        assert (result.W >= 0).all()
        assert (result.H >= 0).all()


class TestReconstructionError:
    def test_perfect_reconstruction_is_near_zero(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 20))
        result = analysis.pca(X, n_components=10, center=True)
        errors = analysis.reconstruction_error(X, result.scores, result.loadings, result.mean_spectrum)
        assert errors.shape == (10,)
        assert np.allclose(errors, 0.0, atol=1e-8)


class TestCLS:
    def test_cls_accepts_tuples_dicts_and_dataclass_refs(self):
        import pytest
        from spectroview.api.exceptions import FitError
        from spectroview.model.analysis.m_cls import CLSReference

        x = np.linspace(200.0, 600.0, 100)
        y1 = 1.0 / (1.0 + ((x - 320.0) / 10.0) ** 2)
        y2 = 1.0 / (1.0 + ((x - 480.0) / 12.0) ** 2)
        Y = np.vstack([2.0 * y1 + 1.0 * y2 + 5.0, 0.5 * y1 + 3.0 * y2 - 2.0])

        res = analysis.cls(
            Y,
            x,
            [
                CLSReference("A", x, y1),
                ("B", y2),
            ],
            ref_norm="none",
            add_baseline=True,
            baseline_order=0,
        )
        assert res.scores.shape == (2, 2)
        assert np.allclose(res.scores, [[2.0, 1.0], [0.5, 3.0]], atol=1e-8)

        res_dict = analysis.cls(
            Y[0],
            x,
            [{"name": "A", "y": y1}, ("B", x, y2)],
            ref_norm="max",
            normalize_scores=True,
            add_baseline=False,
        )
        assert res_dict.n_spectra == 1
        assert np.isclose(res_dict.scores[0].sum(), 100.0, atol=1e-8)

        with pytest.raises(FitError):
            analysis.cls(Y, x, [("OnlyBad", np.linspace(900.0, 1000.0, 20), np.ones(20))])
