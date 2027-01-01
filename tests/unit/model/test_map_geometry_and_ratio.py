"""Unit tests for map dimensionality detection and R/B intensity ratio
(spectroview.model.spectra.spectral_parameters)."""

import numpy as np
import pytest

from spectroview.model.spectra.spectral_parameters import (
    analyze_map_geometry,
    compute_intensity_ratio,
)


class TestAnalyzeMapGeometry:
    def test_regular_2d_grid_is_2d(self):
        gx, gy = np.meshgrid(np.arange(5.0), np.arange(4.0))
        coords = np.column_stack([gx.ravel(), gy.ravel()])
        geom = analyze_map_geometry(coords)
        assert geom.ndim == 2
        assert not geom.is_profile
        assert geom.positions is None

    def test_elongated_two_row_map_is_still_2d(self):
        gx, gy = np.meshgrid(np.arange(200.0), np.arange(2.0))
        geom = analyze_map_geometry(np.column_stack([gx.ravel(), gy.ravel()]))
        assert geom.ndim == 2

    def test_horizontal_line_scan_is_profile_along_x(self):
        x = np.array([3.0, 1.0, 2.0, 0.0])  # unordered acquisition
        coords = np.column_stack([x, np.full_like(x, 7.5)])
        geom = analyze_map_geometry(coords)
        assert geom.is_profile
        assert geom.axis_label == "X"
        np.testing.assert_allclose(geom.positions, x)
        np.testing.assert_allclose(geom.positions[geom.order], [0.0, 1.0, 2.0, 3.0])

    def test_vertical_line_scan_is_profile_along_y(self):
        y = np.linspace(-5.0, 5.0, 11)
        geom = analyze_map_geometry(np.column_stack([np.zeros_like(y), y]))
        assert geom.is_profile
        assert geom.axis_label == "Y"
        np.testing.assert_allclose(geom.positions, y)

    def test_diagonal_line_scan_is_profile_with_distance(self):
        t = np.linspace(0.0, 10.0, 6)
        coords = np.column_stack([1.0 + 3.0 * t, 2.0 + 4.0 * t])  # step length 5*dt
        geom = analyze_map_geometry(coords)
        assert geom.is_profile
        assert geom.axis_label == "Distance"
        np.testing.assert_allclose(geom.positions[geom.order], 5.0 * t, atol=1e-9)

    def test_nearly_axis_aligned_jitter_keeps_native_axis(self):
        x = np.linspace(0.0, 100.0, 51)
        y = 2.0 + 1e-6 * np.sin(x)  # rounding jitter in Y
        geom = analyze_map_geometry(np.column_stack([x, y]))
        assert geom.is_profile
        assert geom.axis_label == "X"

    @pytest.mark.parametrize(
        "coords",
        [None, np.empty((0, 2)), np.array([[1.0, 1.0]]), np.array([[1.0, 1.0], [1.0, 1.0]]),
         np.array([[0.0, np.nan], [1.0, 0.0]]), np.zeros((3, 3))],
    )
    def test_degenerate_inputs_fall_back_to_2d(self, coords):
        assert analyze_map_geometry(coords).ndim == 2


class TestComputeIntensityRatio:
    def test_basic_ratio(self):
        ratio, n_masked = compute_intensity_ratio(np.array([2.0, 6.0, 9.0]), np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(ratio, [2.0, 3.0, 3.0])
        assert n_masked == 0

    def test_zero_and_near_zero_denominator_masked(self):
        num = np.array([1.0, 1.0, 1.0, 1.0])
        den = np.array([10.0, 0.0, 1e-9, 5.0])
        with np.errstate(all="raise"):  # must never divide by zero
            ratio, n_masked = compute_intensity_ratio(num, den)
        assert n_masked == 2
        assert np.isnan(ratio[1]) and np.isnan(ratio[2])
        np.testing.assert_allclose(ratio[[0, 3]], [0.1, 0.2])
        assert not np.any(np.isinf(ratio))

    def test_non_finite_operands_masked(self):
        ratio, n_masked = compute_intensity_ratio(
            np.array([np.nan, 1.0, 2.0]), np.array([1.0, np.inf, 2.0])
        )
        assert n_masked == 2
        assert np.isnan(ratio[0]) and np.isnan(ratio[1])
        assert ratio[2] == pytest.approx(1.0)

    def test_all_zero_denominator_fully_masked(self):
        ratio, n_masked = compute_intensity_ratio(np.ones(4), np.zeros(4))
        assert n_masked == 4
        assert np.all(np.isnan(ratio))

    def test_relative_threshold_configurable(self):
        ratio, n_masked = compute_intensity_ratio(np.ones(2), np.array([100.0, 5.0]), rel_eps=0.1)
        assert n_masked == 1
        assert np.isnan(ratio[1])


class TestMatchSelectedSiteIndices:
    def test_exact_match_reordered_rows_preserves_selection_order(self):
        from spectroview.model.spectra.heatmap import match_selected_site_indices

        sel = np.array([[2.0, 1.0], [0.0, 3.0]])
        new = np.array([[0.0, 0.0], [0.0, 3.0], [1.0, 1.0], [2.0, 1.0]])
        # Order [P2, P1] must stay [3, 1]
        assert match_selected_site_indices(sel, new, selected_indices=[0, 1], old_n_rows=4) == [3, 1]

    def test_minor_wafer_stage_jitter_matches_but_shifted_fine_grid_does_not(self):
        from spectroview.model.spectra.heatmap import match_selected_site_indices

        # ~22 mm spacing with 0.001 mm jitter matches exact wafer site
        new_wafer = np.array([
            [0.0, 0.0],
            [29.7, 0.0],
            [-21.0, -20.978],
            [21.0, -20.978],
        ])
        sel_wafer = np.array([[-21.0, -20.977]])
        assert match_selected_site_indices(
            sel_wafer,
            new_wafer,
            selected_indices=[2],
            old_n_rows=4,
            allow_index_fallback=False,
        ) == [2]

        # Reordered rows with jitter still match the right coordinate
        new_wafer_reordered = new_wafer[[3, 0, 2, 1]]
        assert match_selected_site_indices(
            sel_wafer,
            new_wafer_reordered,
            selected_indices=[0],
            old_n_rows=4,
            allow_index_fallback=False,
        ) == [2]

        # 0.045 shift on 0.1 spacing exceeds 0.05 * nn_spacing (0.005) -> must NOT false-match
        xs = np.arange(5, dtype=float) * 0.1
        gx, gy = np.meshgrid(xs, xs)
        new_fine = np.column_stack([gx.ravel(), gy.ravel()])
        sel_shifted = np.array([[0.145, 0.1]])
        assert match_selected_site_indices(
            sel_shifted,
            new_fine,
            selected_indices=[99],
            old_n_rows=25,
            allow_index_fallback=False,
        ) == [0]

    def test_duplicate_time_resolved_coordinates_return_all_rows(self):
        from spectroview.model.spectra.heatmap import match_selected_site_indices

        new = np.array([[0.0, 0.0], [1.0, 2.0], [1.0, 2.0], [3.0, 4.0]])
        sel = np.array([[1.0, 2.0]])
        assert match_selected_site_indices(
            sel,
            new,
            selected_indices=[99],
            old_n_rows=100,
            allow_index_fallback=False,
        ) == [1, 2]

    def test_disjoint_coordinates_fallback_policy(self):
        from spectroview.model.spectra.heatmap import match_selected_site_indices

        new = np.array([[10.0, 20.0], [11.0, 20.0], [12.0, 20.0]])
        sel = np.array([[0.0, 0.0], [1.0, 0.0]])

        # Valid indices carried over when allowed
        assert match_selected_site_indices(
            sel, new, selected_indices=[2, 0], old_n_rows=3, allow_index_fallback=True
        ) == [2, 0]

        # No fallback when disallowed -> [0]
        assert match_selected_site_indices(
            sel, new, selected_indices=[2, 0], old_n_rows=3, allow_index_fallback=False
        ) == [0]

        # All indices out of bounds on smaller map -> [0]
        assert match_selected_site_indices(
            sel, new, selected_indices=[10, 11], old_n_rows=20, allow_index_fallback=True
        ) == [0]

    def test_empty_target_returns_empty_list(self):
        from spectroview.model.spectra.heatmap import match_selected_site_indices

        sel = np.array([[0.0, 0.0]])
        assert match_selected_site_indices(sel, np.empty((0, 2))) == []
        assert match_selected_site_indices(sel, None, n_new=0) == []

    def test_large_map_jitter_uses_kdtree_path(self):
        from spectroview.model.spectra.heatmap import match_selected_site_indices

        gx, gy = np.meshgrid(np.arange(25, dtype=float) * 2.0, np.arange(25, dtype=float) * 2.0)
        new_coords = np.column_stack([gx.ravel(), gy.ravel()])  # 625 sites > 500
        sel_coords = np.array([[20.0, 10.001]])
        expected = int(np.flatnonzero((new_coords[:, 0] == 20.0) & (new_coords[:, 1] == 10.0))[0])
        assert match_selected_site_indices(
            sel_coords,
            new_coords,
            selected_indices=[0],
            old_n_rows=625,
            allow_index_fallback=False,
        ) == [expected]

