"""End-to-end validation suite for the spectroview-spectroscopy Gemini skill."""
from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from spectroview.api import fitting, workspace

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skills"
SCRIPTS_DIR = SKILL_DIR / "scripts"
DATA_DIR = REPO_ROOT / "examples" / "spectroscopic_data"
BENCH_DIR = REPO_ROOT / "examples" / "fit_benchmarking_data"


def _run_script(script_name: str, args: list[str], expect_ok: bool = True) -> dict:
    script_path = SCRIPTS_DIR / script_name
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    proc = subprocess.run(
        [sys.executable, str(script_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"{script_name} did not emit valid JSON (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        ) from exc
    if expect_ok:
        assert proc.returncode == 0, f"{script_name} failed: {proc.stdout}\n{proc.stderr}"
        assert payload["ok"] is True
    else:
        assert proc.returncode != 0
        assert payload["ok"] is False
        assert "error" in payload and "message" in payload["error"]
    return payload


def test_skill_structure_frontmatter_and_syntax():
    """Verify SKILL.md frontmatter, linked references, and script syntax."""
    skill_md = SKILL_DIR / "SKILL.md"
    assert skill_md.is_file()
    text = skill_md.read_text(encoding="utf-8")
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, flags=re.DOTALL)
    assert match is not None, "SKILL.md must begin with YAML frontmatter."
    meta = yaml.safe_load(match.group(1))
    assert meta["name"] == "spectroview-spectroscopy"
    assert isinstance(meta["description"], str) and len(meta["description"]) > 40

    expected_refs = [
        "api_and_models.md",
        "spectroscopy_interpretation.md",
        "workflows_and_examples.md",
    ]
    for ref in expected_refs:
        assert (SKILL_DIR / "references" / ref).is_file()

    expected_scripts = [
        "_common.py",
        "inspect_data.py",
        "preprocess_spectra.py",
        "detect_peaks.py",
        "fit_spectra.py",
        "analyze_map.py",
        "run_mva.py",
        "spectroscopy_calc.py",
    ]
    for sc in expected_scripts:
        sc_path = SCRIPTS_DIR / sc
        assert sc_path.is_file()
        py_compile.compile(str(sc_path), doraise=True)


def test_inspect_data_raman_pl_map_trpl_and_errors(tmp_path: Path):
    """Test inspect_data.py on Raman, PL map (.l6m), TRPL (.dat), 2D map, and missing file."""
    # 1. MoS2 Raman (.spc)
    res_raman = _run_script("inspect_data.py", [str(DATA_DIR / "MoS2_Raman.spc")])
    assert res_raman["kind"] == "spectra"
    blk = res_raman["blocks"][0]
    assert blk["n_points_raw"] == 1024
    assert blk["metadata"]["Laser Wavelength (nm)"] == "532.43"
    assert blk["quality"]["median_noise"] > 0
    peak_xs = [p["x"] for p in blk["prominent_peaks"]]
    assert any(380 <= x <= 388 for x in peak_xs)
    assert any(401 <= x <= 409 for x in peak_xs)

    # 2. Real PL map (.l6m) + overview plot
    pl_plot = tmp_path / "pl_overview.png"
    res_pl = _run_script(
        "inspect_data.py",
        [str(DATA_DIR / "mapls6.l6m"), "--plot-out", str(pl_plot)],
    )
    assert res_pl["kind"] == "maps"
    pl_blk = res_pl["blocks"][0]
    assert pl_blk["n_spectra"] == 1368
    assert pl_blk["spatial"]["geometry"] == "2D_map"
    assert pl_blk["x_axis"]["unit_hint"] == "eV"
    assert any(1.83 <= p["x"] <= 1.93 for p in pl_blk["prominent_peaks"])
    assert pl_plot.is_file() and pl_plot.stat().st_size > 0

    # 3. TRPL (.dat)
    res_trpl = _run_script("inspect_data.py", [str(DATA_DIR / "specturm_TRPL.dat")])
    trpl_blk = res_trpl["blocks"][0]
    assert trpl_blk["n_points_raw"] == 1596
    assert "Bin Resolution (ns)" in trpl_blk["metadata"]

    # 4. 2D Si map (.txt)
    res_si = _run_script("inspect_data.py", [str(DATA_DIR / "2Dmap_Si.txt")])
    si_blk = res_si["blocks"][0]
    assert si_blk["n_spectra"] == 1681
    assert si_blk["spatial"]["n_unique_x"] == 41
    assert si_blk["spatial"]["n_unique_y"] == 41

    # 5. Missing file returns structured error JSON
    err_res = _run_script("inspect_data.py", [str(tmp_path / "does_not_exist.spc")], expect_ok=False)
    assert err_res["error"]["type"] == "FileNotFoundError"


def test_preprocess_spectra_nondestructive_and_roundtrip(tmp_path: Path):
    """Test cropping, arpls baseline, normalization, Si X-calibration, and .spectra round-trip."""
    src = DATA_DIR / "MoS2_Raman.spc"
    orig_bytes = src.read_bytes()

    ws_out = tmp_path / "mos2_proc.spectra"
    plot_out = tmp_path / "mos2_proc.png"
    res = _run_script(
        "preprocess_spectra.py",
        [
            str(src),
            "--range-min", "340",
            "--range-max", "450",
            "--baseline-mode", "arpls",
            "--baseline-coef", "5.0",
            "--normalize", "max",
            "--save-workspace", str(ws_out),
            "--plot-out", str(plot_out),
        ],
    )
    assert src.read_bytes() == orig_bytes  # raw input file untouched
    assert ws_out.is_file()
    assert plot_out.is_file()

    blk = res["blocks"][0]
    assert blk["n_points_raw"] == 1024
    assert blk["n_points_processed"] < 1024
    assert blk["is_baseline_subtracted"] is True
    assert blk["y_processed_stats"]["max"] == pytest.approx(1.0, abs=1e-4)

    # Reload via official SPECTROview workspace API
    ws = workspace.SpectraWorkspace.load(ws_out)
    md = ws.store.get_map_data(ws.names[0])
    assert len(md.x0) == 1024
    assert len(md.x) == blk["n_points_processed"]
    assert float(md.x.min()) >= 340.0 and float(md.x.max()) <= 450.0

    # Also test Si calibration shift persists in both x0 and x across save/reload
    cal_ws = tmp_path / "mos2_cal.spectra"
    res_cal = _run_script(
        "preprocess_spectra.py",
        [str(src), "--calibrate-si-measured", "519.7", "--save-workspace", str(cal_ws)],
    )
    assert res_cal["operations"]["x_shift_applied"] == pytest.approx(1.0, abs=1e-6)
    ws_cal = workspace.SpectraWorkspace.load(cal_ws)
    md_cal = ws_cal.store.get_map_data(ws_cal.names[0])
    md_raw = workspace.SpectraWorkspace.load(ws_out).store.get_map_data(ws.names[0])
    assert float(md_cal.x0[0]) == pytest.approx(float(md_raw.x0[0]) + 1.0, abs=1e-5)
    assert float(md_cal.x[0]) == pytest.approx(float(md_raw.x0[0]) + 1.0, abs=1e-5)

    # Also test auto-anchored Linear baseline (no --baseline-points supplied)
    res_lin = _run_script(
        "preprocess_spectra.py",
        [str(src), "--range-min", "340", "--range-max", "450", "--baseline-mode", "Linear"],
    )
    assert res_lin["blocks"][0]["is_baseline_subtracted"] is True
    assert len(res_lin["operations"]["baseline"]["points"][0]) == 2


def test_detect_peaks_and_template_roundtrip(tmp_path: Path):
    """Test peak detection and GUI-compatible fit-model JSON template generation."""
    tpl_path = tmp_path / "mos2_auto.json"
    res = _run_script(
        "detect_peaks.py",
        [
            str(DATA_DIR / "MoS2_Raman.spc"),
            "--range-min", "340",
            "--range-max", "450",
            "--baseline-mode", "arpls",
            "--baseline-coef", "5.0",
            "--model", "Lorentzian",
            "--labels", "E2g,A1g",
            "--max-peaks", "2",
            "--save-template", str(tpl_path),
        ],
    )
    assert res["n_peaks"] == 2
    xs = [p["x0"] for p in res["detected_peaks"]]
    assert 380.0 <= xs[0] <= 388.0
    assert 401.0 <= xs[1] <= 409.0
    assert tpl_path.is_file()

    loaded_fm = fitting.load_fit_model_template(tpl_path)
    assert loaded_fm["peak_labels"] == ["E2g", "A1g"]
    assert loaded_fm["range_min"] == 340.0
    assert loaded_fm["range_max"] == 450.0
    assert loaded_fm["baseline"]["mode"] == "arpls"
    assert loaded_fm["baseline"]["is_subtracted"] is True


def test_fit_spectra_single_robust_trpl_and_bound_warnings(tmp_path: Path):
    """Test single Raman multi-peak fit, soft_l1 loss, TRPL DecaySingleExp, and bound warnings."""
    tpl_path = tmp_path / "mos2_tpl.json"
    _run_script(
        "detect_peaks.py",
        [
            str(DATA_DIR / "MoS2_Raman.spc"),
            "--range-min", "340",
            "--range-max", "450",
            "--baseline-mode", "arpls",
            "--labels", "E2g,A1g",
            "--max-peaks", "2",
            "--save-template", str(tpl_path),
        ],
    )

    csv_out = tmp_path / "mos2_fit.csv"
    plot_out = tmp_path / "mos2_fit.png"
    res_fit = _run_script(
        "fit_spectra.py",
        [
            str(DATA_DIR / "MoS2_Raman.spc"),
            "--template", str(tpl_path),
            "--derived-columns", "delta_omega=x0_A1g - x0_E2g",
            "--export-results", str(csv_out),
            "--plot-out", str(plot_out),
        ],
    )
    val = res_fit["validation"]
    assert val["convergence_rate"] == pytest.approx(1.0)
    assert val["r_squared"]["median"] > 0.94
    assert val["bound_warnings"] == []
    assert "delta_omega" in res_fit["derived_columns"]
    row = res_fit["rows"][0]
    assert 380.0 <= row["x0_E2g"] <= 388.0
    assert 401.0 <= row["x0_A1g"] <= 409.0
    assert row["delta_omega"] == pytest.approx(row["x0_A1g"] - row["x0_E2g"], abs=1e-4)
    assert "area_E2g" in row and "area_A1g" in row
    assert csv_out.is_file() and plot_out.is_file()

    # Robust soft_l1 fit
    res_rob = _run_script(
        "fit_spectra.py",
        [
            str(DATA_DIR / "MoS2_Raman.spc"),
            "--template", str(tpl_path),
            "--loss", "soft_l1",
            "--f-scale", "1.0",
        ],
    )
    assert res_rob["validation"]["r_squared"]["median"] > 0.94

    # TRPL DecaySingleExp fit
    trpl_peaks = json.dumps([
        {
            "model": "DecaySingleExp",
            "A": {"value": 1100.0, "min": 0.0, "max": 1e6},
            "tau": {"value": 10.0, "min": 0.05, "max": 500.0},
            "B": {"value": 60.0, "min": 0.0, "max": 1000.0},
        }
    ])
    res_trpl = _run_script(
        "fit_spectra.py",
        [str(DATA_DIR / "specturm_TRPL.dat"), "--labels", "TRPL", "--peaks-json", trpl_peaks],
    )
    assert res_trpl["validation"]["convergence_rate"] == pytest.approx(1.0)
    assert res_trpl["rows"][0]["tau_TRPL"] > 0.1

    # Deliberately tight x0 bound triggers bound_warnings
    tight_peaks = json.dumps([
        {
            "model": "Lorentzian",
            "x0": {"value": 390.5, "min": 390.0, "max": 391.0},
            "ampli": {"value": 500.0, "min": 0.0, "max": 1e7},
            "fwhm": {"value": 5.0, "min": 0.5, "max": 30.0},
        }
    ])
    res_warn = _run_script(
        "fit_spectra.py",
        [
            str(DATA_DIR / "MoS2_Raman.spc"),
            "--range-min", "340",
            "--range-max", "450",
            "--baseline-mode", "arpls",
            "--labels", "BadPeak",
            "--peaks-json", tight_peaks,
        ],
    )
    assert len(res_warn["validation"]["bound_warnings"]) >= 1


def test_batch_fit_discrete_and_1681px_si_map(tmp_path: Path):
    """Test batch fitting on 3 discrete spectra and all 1,681 pixels of 2Dmap_Si.txt."""
    si_peak = json.dumps([
        {
            "model": "Lorentzian",
            "x0": {"value": 520.5, "min": 515.0, "max": 526.0},
            "ampli": {"value": 3000.0, "min": 0.0, "max": 1e7},
            "fwhm": {"value": 4.0, "min": 0.5, "max": 15.0},
        }
    ])
    batch_csv = tmp_path / "batch_si.csv"
    res_batch = _run_script(
        "fit_spectra.py",
        [
            str(DATA_DIR / "spectrum1_1ML.txt"),
            str(DATA_DIR / "spectrum2_1ML.txt"),
            str(DATA_DIR / "spectrum3_3ML.txt"),
            "--range-min", "490",
            "--range-max", "550",
            "--baseline-mode", "arpls",
            "--labels", "Si",
            "--peaks-json", si_peak,
            "--export-results", str(batch_csv),
        ],
    )
    assert res_batch["validation"]["n_total"] == 3
    assert res_batch["validation"]["convergence_rate"] == pytest.approx(1.0)
    assert res_batch["validation"]["r_squared"]["min"] > 0.95
    assert batch_csv.is_file()

    # Full 1,681-pixel Si hyperspectral map
    si_ws = tmp_path / "si_fitted.maps"
    si_csv = tmp_path / "si_fitted.csv"
    res_map = _run_script(
        "fit_spectra.py",
        [
            str(DATA_DIR / "2Dmap_Si.txt"),
            "--template", str(BENCH_DIR / "predefined_fit_models" / "fit_model_Si_.json"),
            "--save-workspace", str(si_ws),
            "--export-results", str(si_csv),
        ],
    )
    assert res_map["kind"] == "maps"
    assert res_map["validation"]["n_total"] == 1681
    assert res_map["validation"]["convergence_rate"] > 0.99
    assert res_map["validation"]["r_squared"]["median"] > 0.98
    assert res_map["rows_truncated"] is True
    assert si_ws.is_file() and si_csv.is_file()


def test_analyze_map_pl_si_and_wafer(tmp_path: Path):
    """Test band_map, ratio map, extract_spectra, fit_map, line_profile, and wafer zone_stats."""
    # 1. PL map (.l6m) band map + ratio map + pixel extraction
    pl_plot = tmp_path / "pl_band.png"
    res_band = _run_script(
        "analyze_map.py",
        [
            str(DATA_DIR / "mapls6.l6m"),
            "--action", "band_map",
            "--x-min", "1.80",
            "--x-max", "1.98",
            "--ratio-min", "2.20",
            "--ratio-max", "2.40",
            "--plot-out", str(pl_plot),
        ],
    )
    assert res_band["n_pixels"] == 1368
    assert res_band["stats"]["n_finite"] > 1000
    assert pl_plot.is_file()

    res_ext_xy = _run_script(
        "analyze_map.py",
        [str(DATA_DIR / "mapls6.l6m"), "--action", "extract_spectra", "--xy", "0.0", "0.0"],
    )
    assert res_ext_xy["n_selected_pixels"] == 1

    res_ext_roi = _run_script(
        "analyze_map.py",
        [str(DATA_DIR / "mapls6.l6m"), "--action", "extract_spectra", "--roi", "-1.0", "1.0", "-1.0", "1.0"],
    )
    assert res_ext_roi["n_selected_pixels"] > 10

    # 2. Fitted Si map (.maps) fit_map + line_profile
    si_ws = tmp_path / "si_fitted.maps"
    _run_script(
        "fit_spectra.py",
        [
            str(DATA_DIR / "2Dmap_Si.txt"),
            "--template", str(BENCH_DIR / "predefined_fit_models" / "fit_model_Si_.json"),
            "--save-workspace", str(si_ws),
        ],
    )
    fit_map_plot = tmp_path / "si_x0_map.png"
    res_fm = _run_script(
        "analyze_map.py",
        [str(si_ws), "--action", "fit_map", "--column", "x0_Si", "--plot-out", str(fit_map_plot)],
    )
    assert 515.0 <= res_fm["stats"]["median"] <= 525.0
    assert fit_map_plot.is_file()

    prof_csv = tmp_path / "si_prof.csv"
    prof_plot = tmp_path / "si_prof.png"
    res_prof = _run_script(
        "analyze_map.py",
        [
            str(si_ws),
            "--action", "line_profile",
            "--column", "x0_Si",
            "--p1", "-10", "0",
            "--p2", "10", "0",
            "--n-samples", "50",
            "--export-csv", str(prof_csv),
            "--plot-out", str(prof_plot),
        ],
    )
    assert res_prof["n_samples"] == 50
    assert prof_csv.is_file() and prof_plot.is_file()

    # 3. Wafer 200mm auto-detected band_map + zone_stats (max radius ~89 mm)
    wafer_plot = tmp_path / "wafer_band.png"
    res_wafer = _run_script(
        "analyze_map.py",
        [
            str(DATA_DIR / "wafer1_process1.csv"),
            "--map-type", "auto",
            "--action", "band_map",
            "--x-min", "500",
            "--x-max", "540",
            "--plot-out", str(wafer_plot),
        ],
    )
    assert res_wafer["map_type"] == "Wafer_200mm"
    assert res_wafer["wafer_diameter_mm"] == pytest.approx(200.0)
    assert wafer_plot.is_file()

    # 4. 1D Line Profile (profil.wdf) auto-detection
    prof_wdf_plot = tmp_path / "line_profile_wdf.png"
    res_lp = _run_script(
        "analyze_map.py",
        [
            str(DATA_DIR / "profil.wdf"),
            "--map-type", "auto",
            "--action", "band_map",
            "--x-min", "500",
            "--x-max", "540",
            "--plot-out", str(prof_wdf_plot),
        ],
    )
    assert res_lp["map_type"] == "Line Profile"
    assert res_lp["geometry"] == "1D_profile"
    assert prof_wdf_plot.is_file()

    res_zone = _run_script(
        "analyze_map.py",
        [
            str(DATA_DIR / "wafer1_process1.csv"),
            "--map-type", "auto",
            "--action", "zone_stats",
            "--x-min", "500",
            "--x-max", "540",
        ],
    )
    assert "Center" in res_zone["by_zone"]
    assert "Edge" in res_zone["by_zone"]


def test_run_mva_pca_and_nmf(tmp_path: Path):
    """Test PCA on PL map (with anomaly detection) and NMF on Si Raman map."""
    scores_csv = tmp_path / "pl_scores.csv"
    loadings_csv = tmp_path / "pl_loadings.csv"
    pca_plot = tmp_path / "pl_pca.png"
    res_pca = _run_script(
        "run_mva.py",
        [
            str(DATA_DIR / "mapls6.l6m"),
            "--method", "pca",
            "--n-components", "3",
            "--range-min", "1.6",
            "--range-max", "2.1",
            "--export-scores", str(scores_csv),
            "--export-loadings", str(loadings_csv),
            "--plot-out", str(pca_plot),
        ],
    )
    assert res_pca["n_spectra"] == 1368
    assert res_pca["components"][0]["explained_variance_ratio"] > 0.5
    assert res_pca["total_explained_variance"] <= 1.0001
    assert scores_csv.is_file() and loadings_csv.is_file() and pca_plot.is_file()

    res_nmf = _run_script(
        "run_mva.py",
        [
            str(DATA_DIR / "2Dmap_Si.txt"),
            "--method", "nmf",
            "--n-components", "2",
            "--range-min", "480",
            "--range-max", "560",
        ],
    )
    assert res_nmf["n_components"] == 2
    assert res_nmf["reconstruction_error_fro"] >= 0.0
    all_pos_peaks = [p["x"] for c in res_nmf["components"] for p in c["positive_peaks"]]
    assert any(515.0 <= x <= 525.0 for x in all_pos_peaks)


def test_spectroscopy_calculators():
    """Test spot-size, penetration-depth, convert-abs, and convert-rel subcommands."""
    res_abs = _run_script("spectroscopy_calc.py", ["convert-abs", "--value", "532", "--from-unit", "nm"])
    assert res_abs["result"]["energy_ev"] == pytest.approx(1239.84193 / 532.0, rel=1e-5)

    res_rel = _run_script(
        "spectroscopy_calc.py",
        ["convert-rel", "--laser-wavelength-nm", "532.43", "--shift-cm1", "3666.18"],
    )
    assert res_rel["result"]["scattered_wavelength_nm"] == pytest.approx(661.6, abs=0.2)

    res_spot = _run_script(
        "spectroscopy_calc.py",
        [
            "spot-size",
            "--wavelength-nm", "532",
            "--na", "0.9",
            "--working-distance-mm", "1.0",
            "--laser-power-mw", "1.5",
        ],
    )
    assert res_spot["result"]["spot_diameter_um"] > 0.5

    res_pen = _run_script(
        "spectroscopy_calc.py",
        ["penetration-depth", "--wavelength-nm", "532", "--k", "0.05"],
    )
    assert res_pen["result"]["penetration_depth_nm"] > 0.0


def test_skill_scripts_resolve_repo_checkout_without_pythonpath():
    """Verify _common resolves the enclosing repo checkout even without PYTHONPATH."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    snippet = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import _common, spectroview, spectroview.model.io; "
        "print(Path(spectroview.__file__).resolve())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert Path(proc.stdout.strip()) == (REPO_ROOT / "spectroview" / "__init__.py").resolve()


def test_analyze_map_emits_structured_json_on_import_error():
    """Verify analyze_map.py emits structured error JSON when spectroview fails to import."""
    script_path = str(SCRIPTS_DIR / "analyze_map.py")
    snippet = (
        "import runpy, sys\n"
        "for name in list(sys.modules):\n"
        "    if name == 'spectroview' or name.startswith('spectroview.'):\n"
        "        del sys.modules[name]\n"
        "class _BlockSpectroview:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'spectroview' or fullname.startswith('spectroview.'):\n"
        "            raise ModuleNotFoundError('Simulated missing spectroview')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockSpectroview())\n"
        f"sys.argv = [{script_path!r}, 'dummy.txt', '--action', 'band_map']\n"
        f"runpy.run_path({script_path!r}, run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode != 0
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert payload["error"]["type"] == "ModuleNotFoundError"


def test_skill_cli_emits_structured_json_on_argument_error():
    """Verify SkillArgumentParser emits JSON error envelope instead of stderr text."""
    err_res = _run_script("inspect_data.py", ["--unknown-flag"], expect_ok=False)
    assert err_res["error"]["type"] == "ArgumentError"

