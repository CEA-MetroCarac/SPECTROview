"""Validation tests for dedicated MkDocs scientific datasets and native figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from spectroview import PLOT_STYLES
from spectroview.model.graphs.plot_registry import validate_plot_axes
from spectroview.model.io.m_io import (
    detect_file_type,
    extract_map_arrays,
    load_map_file,
    load_spectrum_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "docs" / "assets" / "datasets"
SPECTRA_DIR = DATASETS_DIR / "spectra"
MAPS_DIR = DATASETS_DIR / "maps"
GRAPHS_DIR = DATASETS_DIR / "graphs"
VIZ_DIR = REPO_ROOT / "docs" / "assets" / "visualization"


class TestDedicatedDatasets:
    """Ensure every documentation dataset loads cleanly via SPECTROview's real parsers."""

    def test_spectra_datasets_detect_and_load(self):
        files = sorted(SPECTRA_DIR.glob("*.txt")) + sorted(
            (SPECTRA_DIR / "gan_pl_temperature_series").glob("*.txt")
        )
        assert len(files) == 13, f"Expected 13 spectrum files (4 single + 9 PL series), found {len(files)}"
        for path in files:
            assert detect_file_type(path) == "spectra", f"{path.name} not detected as spectra"
            loaded = load_spectrum_file(path)
            assert loaded["type"] == "spectra"
            item = loaded["items"][0]
            x0, y0 = item["x0"], item["y0"]
            assert len(x0) >= 200
            assert len(x0) == len(y0)
            assert np.all(np.isfinite(x0)) and np.all(np.isfinite(y0))
            assert np.all(np.diff(x0) >= 0), f"{path.name} X-axis not ascending"

    def test_map_datasets_detect_and_load(self):
        files = sorted(MAPS_DIR.glob("*.csv"))
        assert len(files) == 3, f"Expected 3 map CSV files, found {len(files)}"
        for path in files:
            assert detect_file_type(path) == "map", f"{path.name} not detected as map"
            df_map = load_map_file(path)
            assert not df_map.empty
            assert list(df_map.columns[:2]) == ["X", "Y"]
            x0, Y0, coords, fnames = extract_map_arrays(path.stem, df_map)
            assert x0.size >= 50
            assert Y0.shape == (len(df_map), x0.size)
            assert coords.shape == (len(df_map), 2)
            assert len(fnames) == len(df_map)
            assert np.all(np.isfinite(Y0))

    def test_real_mos2_map_loads_and_matches_exported_grid(self):
        real_map = REPO_ROOT / "examples" / "fit_benchmarking_data" / "2_MoS2_map.txt"
        assert real_map.is_file(), f"Missing real MoS2 map: {real_map}"
        assert detect_file_type(real_map) == "map"
        df_map = load_map_file(real_map)
        x0, Y0, coords, fnames = extract_map_arrays(real_map.stem, df_map)
        assert Y0.shape == (1520, 575)
        assert x0.size == 575
        assert coords.shape == (1520, 2)
        assert len(fnames) == 1520

        grid_csv = GRAPHS_DIR / "mos2_fitted_2d_grid.csv"
        df_grid = pd.read_csv(grid_csv)
        assert len(df_grid) == 1520
        assert "Delta_Omega_cm1" in df_grid.columns
        assert df_grid["Delta_Omega_cm1"].notna().sum() > 400

    def test_wafer_datasets_match_49_point_real_layout(self):
        waf_map = MAPS_DIR / "si_wafer_200mm_strain_map.csv"
        assert waf_map.is_file(), f"Missing 200 mm wafer map: {waf_map}"
        df_waf = load_map_file(waf_map)
        _, Y0, coords, _ = extract_map_arrays(waf_map.stem, df_waf)
        assert Y0.shape == (49, 75)
        radii = np.hypot(coords[:, 0], coords[:, 1])
        assert np.isclose(radii.max(), 89.0, atol=0.2)
        assert np.isclose(radii.min(), 0.0, atol=0.2)

        df_lot = pd.read_csv(GRAPHS_DIR / "wafer_metrology_multi_lot.csv")
        assert len(df_lot) == 294
        assert df_lot["Slot"].nunique() == 6
        for _, grp in df_lot.groupby("Slot"):
            assert len(grp) == 49
            assert grp[["X_mm", "Y_mm"]].drop_duplicates().shape[0] == 49
            assert np.isclose(np.hypot(grp["X_mm"], grp["Y_mm"]).max(), 89.0, atol=0.2)

    @pytest.mark.parametrize(
        ("plot_style", "csv_name", "x", "y", "z", "yerr_col", "xerr_col"),
        [
            ("point", "wafer_metrology_multi_lot.csv", "Zone", ["Si_PeakArea"], "Recipe", None, None),
            ("scatter", "wafer_metrology_multi_lot.csv", "Si_Position_cm1", ["Si_FWHM_cm1"], "Zone", None, None),
            ("box", "wafer_metrology_multi_lot.csv", "Quadrant", ["Si_FWHM_cm1"], "Zone", None, None),
            ("bar", "wafer_metrology_multi_lot.csv", "Quadrant", ["Si_Amplitude"], "Zone", None, None),
            ("line", "wafer_metrology_multi_lot.csv", "Slot", ["Si_Position_cm1"], "Recipe", None, None),
            ("trendline", "calibration_raman_stress_errors.csv", "Applied_Stress_MPa", ["Raman_Shift_cm1"], "Material", None, None),
            ("histogram", "wafer_metrology_multi_lot.csv", "Si_Position_cm1", None, "Recipe", None, None),
            ("wafer", "wafer_metrology_multi_lot.csv", "X_mm", ["Y_mm"], "Stress_MPa", None, None),
            ("2Dmap", "mos2_fitted_2d_grid.csv", "X_um", ["Y_um"], "Delta_Omega_cm1", None, None),
            ("line_scatter", "wafer_metrology_multi_lot.csv", "Slot", ["Si_FWHM_cm1"], "Zone", None, None),
            ("step", "xrd_binned_diffraction.csv", "TwoTheta_deg", ["Intensity_AsDep", "Intensity_Annealed"], None, None, None),
            ("errorbar", "calibration_raman_stress_errors.csv", "Applied_Stress_MPa", ["Raman_Shift_cm1"], "Material", "Shift_Err_cm1", "Stress_Err_MPa"),
            ("violin", "wafer_metrology_multi_lot.csv", "Zone", ["Stress_MPa"], "Recipe", None, None),
            ("kde", "wafer_metrology_multi_lot.csv", "Stress_MPa", None, "Zone", None, None),
            ("ecdf", "wafer_metrology_multi_lot.csv", "Si_Position_cm1", None, "Recipe", None, None),
            ("strip", "wafer_metrology_multi_lot.csv", "Zone", ["Si_Amplitude"], "Quadrant", None, None),
            ("hist2d", "wafer_metrology_multi_lot.csv", "Si_Position_cm1", ["Si_FWHM_cm1"], None, None, None),
            ("waterfall", "mos2_raman_waterfall_series.csv", "Wavenumber_cm1", ["1L_MoS2", "2L_MoS2", "Bulk_MoS2"], None, None, None),
            ("contour", "wafer_metrology_multi_lot.csv", "X_mm", ["Y_mm"], "Stress_MPa", None, None),
            ("corr_matrix", "wafer_metrology_multi_lot.csv", None, ["Si_Position_cm1", "Si_FWHM_cm1", "Stress_MPa"], None, None, None),
        ],
    )
    def test_graph_datasets_validate_all_plot_styles(
        self, plot_style, csv_name, x, y, z, yerr_col, xerr_col
    ):
        assert plot_style in PLOT_STYLES
        df = pd.read_csv(GRAPHS_DIR / csv_name)
        assert not df.empty
        errors = validate_plot_axes(
            plot_style, df.columns, x=x, y=y, z=z, yerr_col=yerr_col, xerr_col=xerr_col
        )
        assert not errors, f"Validation failed for {plot_style} on {csv_name}: {errors}"

    def test_ground_truth_metadata_valid(self):
        meta_path = DATASETS_DIR / "ground_truth_parameters.json"
        assert meta_path.is_file()
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        assert "seed" in data
        for section in ("spectra", "maps", "graphs"):
            assert section in data and data[section]

    def test_dataset_directory_size_reasonable(self):
        total_bytes = sum(p.stat().st_size for p in DATASETS_DIR.rglob("*") if p.is_file())
        assert total_bytes < 5 * 1024 * 1024, f"Datasets exceed 5 MB budget: {total_bytes}"


class TestGeneratedVisualizationFigures:
    """Ensure all 40 exported PNGs exist, decode cleanly, and contain rendered content."""

    def test_all_40_figures_valid_and_non_blank(self):
        pngs = sorted(VIZ_DIR.glob("*.png"))
        assert len(pngs) == 40, f"Expected 40 showcase PNGs, found {len(pngs)}: {[p.name for p in pngs]}"
        for path in pngs:
            with Image.open(path) as im:
                w, h = im.size
                assert w >= 400 and h >= 250, f"Unexpected dimensions for {path.name}: {w}x{h}"
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                assert arr.std() > 5.0, f"Figure appears blank or uniform: {path.name}"
