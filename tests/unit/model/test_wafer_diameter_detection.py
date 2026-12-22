"""Unit tests for automatic wafer diameter detection helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spectroview.model.spectra.heatmap import (
    STANDARD_WAFER_DIAMETERS,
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
