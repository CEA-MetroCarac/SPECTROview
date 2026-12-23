"""Unit tests for automatic wafer diameter detection helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spectroview.model.spectra.heatmap import (
    STANDARD_WAFER_DIAMETERS,
    classify_spatial_map,
    infer_wafer_diameter,
    infer_wafer_diameter_from_dataframe,
    resolve_wafer_map_type,
    wafer_diameter_from_map_type,
    wafer_map_type_for_diameter,
)


class TestInferWaferDiameter:
    def test_standard_diameters_constant(self):
        assert STANDARD_WAFER_DIAMETERS == (100.0, 200.0, 300.0)

    @pytest.mark.parametrize(
        "radius,expected",
        [
            (45.0, 100.0),
            (50.0, 100.0),
            (50.5, 100.0),
            (52.0, 100.0),
            (52.1, 200.0),
            (70.71, 200.0),
            (89.0, 200.0),
            (97.0, 200.0),
            (100.0, 200.0),
            (104.0, 200.0),
            (104.1, 300.0),
            (115.0, 300.0),
            (135.0, 300.0),
            (147.0, 300.0),
            (150.0, 300.0),
            (160.0, 300.0),
        ],
    )
    def test_radius_buckets(self, radius, expected):
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        x = radius * np.cos(angles)
        y = radius * np.sin(angles)
        assert infer_wafer_diameter(x, y) == expected

    def test_square_corners_use_euclidean_radius(self):
        # Corners (+/-50, +/-50) have max_r = 70.71 mm -> 200 mm wafer, not 100 mm
        x = np.array([-50.0, -50.0, 50.0, 50.0])
        y = np.array([-50.0, 50.0, -50.0, 50.0])
        assert infer_wafer_diameter(x, y) == 200.0

    def test_quadrant_only_negative_coords(self):
        x = np.array([-10.0, -60.0, -89.0])
        y = np.array([-5.0, -10.0, 0.0])
        assert infer_wafer_diameter(x, y) == 200.0

    def test_edge_cases_return_default(self):
        assert infer_wafer_diameter([], []) is None
        assert infer_wafer_diameter([], [], default=200.0) == 200.0
        assert infer_wafer_diameter([np.nan, np.inf], [0.0, 0.0]) is None
        assert infer_wafer_diameter(["bad", "vals"], ["x", "y"]) is None
        assert infer_wafer_diameter([0.0, 0.0], [0.0, 0.0]) is None
        assert infer_wafer_diameter([0.0, 0.0], [0.0, 0.0], default=100.0) == 100.0
        assert infer_wafer_diameter(None, [1.0, 2.0]) is None
        assert infer_wafer_diameter([1.0], [1.0, 2.0]) is None


class TestMapTypeHelpers:
    def test_wafer_map_type_for_diameter(self):
        assert wafer_map_type_for_diameter(100.0) == "Wafer_100mm"
        assert wafer_map_type_for_diameter(200.0) == "Wafer_200mm"
        assert wafer_map_type_for_diameter(300.0) == "Wafer_300mm"

    @pytest.mark.parametrize(
        "map_type,expected",
        [
            (None, None),
            ("", None),
            ("2Dmap", None),
            ("2dmap", None),
            ("wafer", None),
            ("Wafer_100mm", 100.0),
            ("Wafer_200mm", 200.0),
            ("Wafer_300mm", 300.0),
            ("wafer_150mm", 150.0),
            ("wafer-200mm", 200.0),
        ],
    )
    def test_wafer_diameter_from_map_type(self, map_type, expected):
        assert wafer_diameter_from_map_type(map_type) == expected

    def test_resolve_wafer_map_type(self):
        x200 = np.array([-89.0, 0.0, 89.0])
        y200 = np.array([0.0, 89.0, 0.0])
        assert resolve_wafer_map_type("wafer", x200, y200) == "Wafer_200mm"
        assert resolve_wafer_map_type("wafer_auto", np.array([45.0]), np.array([0.0])) == "Wafer_100mm"
        assert resolve_wafer_map_type("wafer", np.array([140.0]), np.array([0.0])) == "Wafer_300mm"
        assert resolve_wafer_map_type("wafer") == "Wafer_300mm"
        assert resolve_wafer_map_type("Wafer_300mm", x200, y200) == "Wafer_300mm"
        assert resolve_wafer_map_type("2Dmap", x200, y200) == "2Dmap"
        assert resolve_wafer_map_type(None, x200, y200) is None


class TestInferWaferDiameterFromDataFrame:
    def _multi_wafer_df(self) -> pd.DataFrame:
        rows = []
        # Slot 1: 100 mm wafer
        for x, y, zname in [(0.0, 0.0, "Center"), (30.0, 0.0, "Mid-Radius"), (-45.0, 0.0, "Edge")]:
            rows.append({"Slot": 1, "Filename": "w100", "X": x, "Y": y, "Zone": zname, "Val": 1.0})
        # Slot 2: 200 mm wafer
        for x, y, zname in [(0.0, 0.0, "Center"), (29.7, 0.0, "Center"), (-89.0, 0.0, "Edge")]:
            rows.append({"Slot": 2, "Filename": "w200", "X": x, "Y": y, "Zone": zname, "Val": 2.0})
        # Slot 3: 300 mm wafer
        for x, y, zname in [(0.0, 0.0, "Center"), (70.0, 0.0, "Mid-Radius"), (145.0, 0.0, "Edge")]:
            rows.append({"Slot": 3, "Filename": "w300", "X": x, "Y": y, "Zone": zname, "Val": 3.0})
        return pd.DataFrame(rows)

    def test_identity_filters_resolve_per_wafer_diameter(self):
        df = self._multi_wafer_df()
        assert infer_wafer_diameter_from_dataframe(df, "X", "Y", filters=["Slot == 1"]) == 100.0
        assert infer_wafer_diameter_from_dataframe(df, "X", "Y", filters=["Slot == 2"]) == 200.0
        assert infer_wafer_diameter_from_dataframe(df, "X", "Y", filters=["Slot == 3"]) == 300.0
        assert (
            infer_wafer_diameter_from_dataframe(
                df, "X", "Y", filters=[{"expression": "Filename == 'w200'", "state": True}]
            )
            == 200.0
        )

    def test_spatial_zone_filter_is_ignored_to_prevent_misclassification(self):
        df = self._multi_wafer_df()
        # Even when filtering to Zone == 'Center' on w200 (points at r=0 and 29.7 mm),
        # identity filter w200 stays active while Zone filter is skipped -> 200 mm (not 100 mm).
        assert (
            infer_wafer_diameter_from_dataframe(
                df, "X", "Y", filters=["Filename == 'w200'", "Zone == 'Center'"]
            )
            == 200.0
        )

    def test_inactive_filter_is_ignored(self):
        df = self._multi_wafer_df()
        assert (
            infer_wafer_diameter_from_dataframe(
                df, "X", "Y", filters=[{"expression": "Slot == 1", "state": False}]
            )
            == 300.0
        )

    def test_falls_back_to_map_type_when_coords_degenerate(self):
        df = pd.DataFrame({"X": [0.0, 0.0], "Y": [0.0, 0.0], "Z": [1.0, 2.0]})
        assert (
            infer_wafer_diameter_from_dataframe(df, "X", "Y", map_type="Wafer_200mm") == 200.0
        )
        assert (
            infer_wafer_diameter_from_dataframe(None, "X", "Y", map_type="Wafer_100mm") == 100.0
        )
        assert infer_wafer_diameter_from_dataframe(df, "X", "Y", default=300.0) == 300.0


class TestClassifySpatialMap:
    def test_synthetic_regular_2d_grids(self):
        xs, ys = np.meshgrid(np.linspace(0.0, 10.0, 11), np.linspace(0.0, 10.0, 11))
        res = classify_spatial_map(xs.ravel(), ys.ravel())
        assert res["geometry"] == "2d_grid"
        assert res["confidence"] == "high"
        assert res["grid_regular"] is True
        assert res["grid_fill_ratio"] == pytest.approx(1.0)
        assert res["inferred_wafer_diameter"] is None
        assert res["suggested_map_type"] == "2Dmap"
        assert res["suggested_plot_style"] == "2Dmap"

    def test_um_metadata_marks_2d_grid_even_small_extent(self):
        xs, ys = np.meshgrid(np.linspace(-3.0, 3.0, 5), np.linspace(-3.0, 3.0, 5))
        res = classify_spatial_map(
            xs.ravel(), ys.ravel(), metadata={"X Step Size (µm)": "1.500"}
        )
        assert res["geometry"] == "2d_grid"
        assert res["confidence"] == "high"
        assert res["coord_unit"] == "µm"
        assert res["suggested_map_type"] == "2Dmap"
        assert res["inferred_wafer_diameter"] is None

    def test_optical_slit_um_does_not_misclassify_wafer(self):
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        x = np.concatenate([[0.0], 45.0 * np.cos(angles), 89.0 * np.cos(angles)])
        y = np.concatenate([[0.0], 45.0 * np.sin(angles), 89.0 * np.sin(angles)])
        res = classify_spatial_map(x, y, metadata={"Slit Opening (µm)": "50"})
        assert res["geometry"] == "wafer"
        assert res["confidence"] == "high"
        assert res["coord_unit"] is None
        assert res["inferred_wafer_diameter"] == 200.0
        assert res["suggested_map_type"] == "Wafer_200mm"
        assert res["suggested_plot_style"] == "wafer"

    def test_map_type_metadata_does_not_bias_spatial_classification(self):
        xs, ys = np.meshgrid(np.linspace(0.0, 10.0, 5), np.linspace(0.0, 10.0, 5))
        res = classify_spatial_map(
            xs.ravel(), ys.ravel(), metadata={"Map Type": "Wafer_200mm"}
        )
        assert res["geometry"] == "2d_grid"
        assert res["suggested_map_type"] == "2Dmap"

    @pytest.mark.parametrize(
        "radius,expected_diam,expected_type",
        [
            (48.0, 100.0, "Wafer_100mm"),
            (95.0, 200.0, "Wafer_200mm"),
            (145.0, 300.0, "Wafer_300mm"),
        ],
    )
    def test_clipped_circular_die_grid_is_wafer(self, radius, expected_diam, expected_type):
        xs, ys = np.meshgrid(np.arange(-radius, radius + 1.0, 10.0), np.arange(-radius, radius + 1.0, 10.0))
        mask = np.hypot(xs, ys) <= radius
        res = classify_spatial_map(xs[mask], ys[mask])
        assert res["geometry"] == "wafer"
        assert res["confidence"] == "high"
        assert res["inferred_wafer_diameter"] == expected_diam
        assert res["suggested_map_type"] == expected_type
        assert res["suggested_plot_style"] == "wafer"

    def test_single_quadrant_wafer_sector(self):
        xs, ys = np.meshgrid(np.arange(0.0, 50.0, 4.0), np.arange(0.0, 50.0, 4.0))
        mask = np.hypot(xs, ys) <= 48.0
        res = classify_spatial_map(xs[mask], ys[mask])
        assert res["geometry"] == "wafer"
        assert res["inferred_wafer_diameter"] == 100.0
        assert res["suggested_plot_style"] == "wafer"

    def test_three_point_wafer_rim(self):
        x = np.array([-89.0, 0.0, 89.0])
        y = np.array([0.0, 89.0, 0.0])
        res = classify_spatial_map(x, y)
        assert res["geometry"] == "wafer"
        assert res["inferred_wafer_diameter"] == 200.0
        assert res["suggested_map_type"] == "Wafer_200mm"

    def test_collinear_1d_line_scan(self):
        t = np.linspace(0.0, 12.0, 25)
        res = classify_spatial_map(t, t * 0.5)
        assert res["geometry"] == "line_scan"
        assert res["confidence"] == "high"
        assert res["suggested_map_type"] == "Line Profile"
        assert res["suggested_plot_style"] == "line"

    def test_line_profile_map_type_predicates_and_resolution(self):
        from spectroview.model.spectra.heatmap import (
            MAP_TYPE_LINE_PROFILE,
            build_heatmap_grid,
            is_line_profile_map_type,
            is_wafer_map_type,
        )

        assert is_line_profile_map_type(MAP_TYPE_LINE_PROFILE) is True
        assert is_line_profile_map_type("line_profile") is True
        assert is_line_profile_map_type("line_scan") is True
        assert is_line_profile_map_type("2Dmap") is False
        assert is_line_profile_map_type("Wafer_200mm") is False
        assert is_line_profile_map_type(None) is False

        assert is_wafer_map_type("Wafer_100mm") is True
        assert is_wafer_map_type("wafer_200mm") is True
        assert is_wafer_map_type("Wafer_300mm") is True
        assert is_wafer_map_type("wafer") is True
        assert is_wafer_map_type("2Dmap") is False
        assert is_wafer_map_type(MAP_TYPE_LINE_PROFILE) is False
        assert is_wafer_map_type(None) is False

        assert wafer_diameter_from_map_type("Line Profile") is None
        assert resolve_wafer_map_type("line_profile") == MAP_TYPE_LINE_PROFILE
        assert resolve_wafer_map_type("Line Profile") == MAP_TYPE_LINE_PROFILE

        t = np.linspace(0.0, 10.0, 6)
        assert resolve_wafer_map_type("auto", np.zeros_like(t), t) == MAP_TYPE_LINE_PROFILE

        # build_heatmap_grid with Line Profile must use non-wafer pivot path
        xi, yi, zi = build_heatmap_grid(
            np.zeros_like(t),
            t,
            np.arange(len(t), dtype=float),
            map_type=MAP_TYPE_LINE_PROFILE,
        )
        np.testing.assert_allclose(xi, [0.0])
        np.testing.assert_allclose(yi, t)
        assert zi.shape == (len(t), 1)

    def test_ambiguous_geometries(self):
        # 2x2 corners at +/-50 mm without metadata
        res_2x2 = classify_spatial_map([-50.0, -50.0, 50.0, 50.0], [-50.0, 50.0, -50.0, 50.0])
        assert res_2x2["geometry"] == "ambiguous"
        assert res_2x2["suggested_map_type"] is None
        assert res_2x2["suggested_plot_style"] is None

        # Random sub-mm scatter without µm metadata
        rng = np.random.default_rng(7)
        res_rand = classify_spatial_map(rng.uniform(-2.0, 2.0, 25), rng.uniform(-2.0, 2.0, 25))
        assert res_rand["geometry"] == "ambiguous"
        assert res_rand["suggested_map_type"] is None

    def test_resolve_auto_and_2dmap_aliases(self):
        xs, ys = np.meshgrid(np.linspace(0.0, 5.0, 6), np.linspace(0.0, 5.0, 6))
        assert resolve_wafer_map_type("auto", xs.ravel(), ys.ravel()) == "2Dmap"
        assert resolve_wafer_map_type("2d_map", [-89.0, 89.0], [0.0, 0.0]) == "2Dmap"
        assert resolve_wafer_map_type("auto", [-89.0, 0.0, 89.0], [0.0, 89.0, 0.0]) == "Wafer_200mm"
        assert resolve_wafer_map_type("auto") == "2Dmap"

    def test_real_example_maps(self):
        from pathlib import Path
        from spectroview.viewmodel.maps.vm_workspace_maps import VMWorkspaceMaps
        from spectroview.model.m_settings import MSettings

        examples = Path(__file__).resolve().parents[3] / "examples"
        vm = VMWorkspaceMaps(MSettings())

        vm.load_map_files([str(examples / "fit_benchmarking_data" / "3_3721map.wdf")])
        name_wdf = vm.store.map_names[-1]
        md_wdf = vm.store.get_map_data(name_wdf)
        res_wdf = classify_spatial_map(md_wdf.coords[:, 0], md_wdf.coords[:, 1], md_wdf.map_metadata)
        assert res_wdf["geometry"] == "2d_grid"
        assert res_wdf["confidence"] == "high"
        assert res_wdf["inferred_wafer_diameter"] is None
        assert res_wdf["suggested_map_type"] == "2Dmap"
        assert res_wdf["suggested_plot_style"] == "2Dmap"

        vm.load_map_files([str(examples / "fit_benchmarking_data" / "2_MoS2_map.txt")])
        md_txt = vm.store.get_map_data(vm.store.map_names[-1])
        res_txt = classify_spatial_map(md_txt.coords[:, 0], md_txt.coords[:, 1], md_txt.map_metadata)
        assert res_txt["geometry"] == "2d_grid"
        assert res_txt["inferred_wafer_diameter"] is None

        vm.load_work(str(examples / "wafers_NEW.maps"))
        md_wf = vm.store.get_map_data(vm.store.map_names[-1])
        res_wf = classify_spatial_map(md_wf.coords[:, 0], md_wf.coords[:, 1], md_wf.map_metadata)
        assert res_wf["geometry"] == "wafer"
        assert res_wf["inferred_wafer_diameter"] == 200.0
        assert res_wf["suggested_map_type"] == "Wafer_200mm"
