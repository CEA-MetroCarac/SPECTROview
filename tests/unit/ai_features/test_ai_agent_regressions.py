"""Regression tests for AI agent peak detection, fit diagnostics, map geometry, and compaction."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt

from spectroview.ai_features.chat.m_conversation import MConversation, _compact_tool_content
from spectroview.ai_features.chat.vm_chat import VMChat
from spectroview.application.dispatch import QtMainThreadDispatcher
from spectroview.application.service import SpectroviewApplicationAPI
from spectroview.viewmodel.maps.vm_workspace_maps import VMWorkspaceMaps
from spectroview.viewmodel.spectra.vm_workspace_spectra import VMWorkspaceSpectra

EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples"


def _load_wf_helpers():
    spec = importlib.util.spec_from_file_location(
        "test_mcp_workflows_regressions",
        Path(__file__).resolve().parents[2] / "integration" / "test_mcp_workflows.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_api(settings, tmp_path):
    wf = _load_wf_helpers()

    settings.set_working_folder(str(tmp_path))
    spectra_vm = VMWorkspaceSpectra(settings)
    maps_vm = VMWorkspaceMaps(settings)
    graphs_ws = wf._RealGraphWorkspace(settings)
    maps_vm.set_graphs_workspace(graphs_ws)
    spectra_vm.graphs_workspace = graphs_ws

    spectra_ws = SimpleNamespace(vm=spectra_vm)
    maps_ws = SimpleNamespace(vm=maps_vm)
    app = SimpleNamespace(
        v_spectra_workspace=spectra_ws,
        v_maps_workspace=maps_ws,
        v_graphs_workspace=graphs_ws,
    )
    app.tabWidget = wf._Tabs([spectra_ws, maps_ws, graphs_ws])
    dispatcher = QtMainThreadDispatcher(timeout=30.0)
    api = SpectroviewApplicationAPI(app, dispatcher)
    return api, spectra_vm, maps_vm, graphs_ws


def _cleanup(api, graphs_ws):
    for gid in list(graphs_ws.graph_widgets):
        try:
            graphs_ws.graph_widgets[gid][2].close()
        except Exception:
            pass
    try:
        api.close()
    except Exception:
        pass
    plt.close("all")


class TestMultiPeakDetectionAndFitting:
    def test_full_range_raman_detects_mos2_and_si_without_negative_pit_artifacts(
        self, qapp, settings, tmp_path
    ):
        api, spectra_vm, maps_vm, graphs_ws = _build_api(settings, tmp_path)
        try:
            api.load_files("spectra", [str(EXAMPLES_DIR / "spectroscopic_data" / "spectrum1_1ML.txt")])
            s1_id = f"spectra:{spectra_vm.store.map_names[0]}"
            res_s1 = api.detect_peaks(s1_id, max_peaks=12)
            xs_s1 = [p["x0"] for p in res_s1["peaks"]]
            assert any(380.0 <= x <= 390.0 for x in xs_s1), f"Missing MoS2 E12g in {xs_s1}"
            assert any(400.0 <= x <= 410.0 for x in xs_s1), f"Missing MoS2 A1g in {xs_s1}"
            assert any(517.0 <= x <= 525.0 for x in xs_s1), f"Missing Si peak in {xs_s1}"
            assert res_s1["recommended_baseline"] in ("Linear", "arpls")

            api.load_files("spectra", [str(EXAMPLES_DIR / "spectroscopic_data" / "MoS2_Raman.spc")])
            spc_name = next(n for n in spectra_vm.store.map_names if "MoS2_Raman" in n)
            res_spc = api.detect_peaks(f"spectra:{spc_name}", max_peaks=12)
            xs_spc = [p["x0"] for p in res_spc["peaks"]]
            assert any(380.0 <= x <= 390.0 for x in xs_spc), f"Missing MoS2 E12g in {xs_spc}"
            assert any(400.0 <= x <= 410.0 for x in xs_spc), f"Missing MoS2 A1g in {xs_spc}"

            maps_vm.load_work(str(EXAMPLES_DIR / "wafers_NEW.maps"))
            maps_vm.reinit_current_map_spectra(apply_all=True)
            wf_res = api.detect_peaks("map:wafer4_process1", max_peaks=12)
            wf_xs = [p["x0"] for p in wf_res["peaks"]]
            # Uncalibrated wafer4_process1 has MoS2 near 392/415 and Si near 528.6
            assert any(388.0 <= x <= 397.0 for x in wf_xs), f"Missing E12g in {wf_xs}"
            assert any(410.0 <= x <= 420.0 for x in wf_xs), f"Missing A1g in {wf_xs}"
            assert any(524.0 <= x <= 533.0 for x in wf_xs), f"Missing shifted Si in {wf_xs}"
            # Negative bad-pixel pit near 571 cm^-1 must NOT produce a false peak
            assert not any(565.0 <= x <= 578.0 for x in wf_xs), f"False pit artifact in {wf_xs}"
            assert "calibration_hint" in wf_res
            assert wf_res["calibration_hint"]["shift_cm1"] > 5.0
        finally:
            _cleanup(api, graphs_ws)

    def test_pl_spectrum_detects_broad_band_with_realistic_fwhm_and_fits_well(
        self, qapp, settings, tmp_path
    ):
        api, spectra_vm, _maps_vm, graphs_ws = _build_api(settings, tmp_path)
        try:
            api.load_files("spectra", [str(EXAMPLES_DIR / "spectroscopic_data" / "MoS2_PL.spc")])
            name = spectra_vm.store.map_names[0]
            res = api.detect_peaks(f"spectra:{name}", max_peaks=10)
            pl_peaks = [p for p in res["peaks"] if p["x0"] > 2000.0]
            assert pl_peaks, f"Expected broad PL band > 2000 cm^-1, got {res['peaks']}"
            main_pl = max(pl_peaks, key=lambda p: p["prominence"])
            assert main_pl["suggested_fwhm"] > 200.0

            fit_out = api.run_batch_fit_workflow(
                workspace="spectra",
                range_min=main_pl["x0"] - 900.0,
                range_max=main_pl["x0"] + 900.0,
                baseline={"mode": "Linear"},
                peaks=[{
                    "model": "PseudoVoigt",
                    "x0": main_pl["x0"],
                    "fwhm": main_pl["suggested_fwhm"],
                    "min_fwhm": 50.0,
                    "max_fwhm": 1500.0,
                    "max_shift": 400.0,
                    "label": "A_exciton",
                }],
            )
            assert fit_out["status"] == "completed"
            assert fit_out["r2_summary"]["min"] > 0.95
        finally:
            _cleanup(api, graphs_ws)

    def test_map_p95_discovers_localized_flake_peaks_when_pixel0_is_bare_si(
        self, qapp, settings, tmp_path
    ):
        api, _spectra_vm, maps_vm, graphs_ws = _build_api(settings, tmp_path)
        try:
            api.load_files("maps", [str(EXAMPLES_DIR / "fit_benchmarking_data" / "2_MoS2_map.txt")])
            name = maps_vm.current_map_name
            res = api.detect_peaks(f"map:{name}", max_peaks=10)
            xs = [p["x0"] for p in res["peaks"]]
            assert any(378.0 <= x <= 390.0 for x in xs), f"Missing localized E12g in {res['peaks']}"
            assert any(398.0 <= x <= 410.0 for x in xs), f"Missing localized A1g in {res['peaks']}"
            assert any(p.get("source") == "map_p95" for p in res["peaks"])
        finally:
            _cleanup(api, graphs_ws)

    def test_fit_quality_flags_missing_peak_bound_pegging_and_derived_shorthand(
        self, qapp, settings, tmp_path
    ):
        api, spectra_vm, _maps_vm, graphs_ws = _build_api(settings, tmp_path)
        try:
            api.load_files("spectra", [str(EXAMPLES_DIR / "spectroscopic_data" / "spectrum1_1ML.txt")])

            # 1. Missing peak (fit E12g only inside [370, 430], omitting A1g near ~403-405 cm^-1)
            missing = api.run_batch_fit_workflow(
                workspace="spectra",
                range_min=370.0,
                range_max=430.0,
                baseline={"mode": "Linear"},
                peaks=[{
                    "model": "Lorentzian",
                    "x0": 384.0,
                    "fwhm": 5.0,
                    "min_fwhm": 1.0,
                    "max_fwhm": 20.0,
                    "max_shift": 5.0,
                    "label": "E12g",
                }],
            )
            missing_warns = " ".join(missing["fit_quality"]["warnings"]).lower()
            assert "residual" in missing_warns, f"Expected missing-peak warning, got {missing['fit_quality']}"

            # 2. Bound pegging (intentionally offset x0 with tight max_shift=0.2)
            pegged = api.run_batch_fit_workflow(
                workspace="spectra",
                range_min=505.0,
                range_max=535.0,
                baseline={"mode": "Linear"},
                peaks=[{
                    "model": "Lorentzian",
                    "x0": 518.0,
                    "fwhm": 4.0,
                    "min_fwhm": 1.0,
                    "max_fwhm": 15.0,
                    "max_shift": 0.2,
                    "label": "Si",
                }],
            )
            pegged_warns = " ".join(pegged["fit_quality"]["warnings"]).lower()
            assert "hit its fit bound" in pegged_warns, f"Expected bound-pegging warning, got {pegged['fit_quality']}"

            # 3. Single-key dict shorthand in derived_columns
            ok_fit = api.run_batch_fit_workflow(
                workspace="spectra",
                range_min=370.0,
                range_max=430.0,
                baseline={"mode": "Linear"},
                peaks=[
                    {"model": "Lorentzian", "x0": 384.0, "fwhm": 5.0, "max_shift": 10.0, "label": "E12g"},
                    {"model": "Lorentzian", "x0": 404.0, "fwhm": 5.0, "max_shift": 10.0, "label": "A1g"},
                ],
                derived_columns=[{"delta_w": "x0_A1g - x0_E12g"}],
                send_to_graphs_as="mos2_single",
            )
            assert "delta_w" in ok_fit["derived_columns"]
            df_out = api.get_dataframe("mos2_single")
            assert "delta_w" in df_out.columns
            assert float(df_out["delta_w"].iloc[0]) > 15.0
        finally:
            _cleanup(api, graphs_ws)


class TestMapGeometryRecognitionAndStaleWaferImmunity:
    def test_wafer_then_rectangular_2d_map_switches_geometry_cleanly(
        self, qapp, settings, tmp_path
    ):
        api, _spectra_vm, maps_vm, graphs_ws = _build_api(settings, tmp_path)
        vm_chat = VMChat(application_api=api)
        try:
            # Step 1: Load wafer map -> geometry=wafer, inferred_wafer=200mm
            maps_vm.load_work(str(EXAMPLES_DIR / "wafers_NEW.maps"))
            api.select_map(maps_vm.current_map_name, map_type="auto")
            assert maps_vm.map_type == "Wafer_200mm"
            wafer_prompt = vm_chat._format_workspaces_section(api)
            assert "geometry=wafer, inferred_wafer=200mm" in wafer_prompt

            # Step 2: Load rectangular 2D spatial map (must clear stale Wafer_200mm!)
            load_res = api.load_files("maps", [str(EXAMPLES_DIR / "fit_benchmarking_data" / "3_3721map.wdf")])
            assert load_res["detected_geometry"] == "2d_grid"
            assert load_res["map_type"] == "2Dmap"
            assert maps_vm.map_type == "2Dmap"

            wdf_name = load_res["loaded"][0]
            info = api.get_dataset_info(f"map:{wdf_name}")
            sp = info["spatial"]
            assert sp["geometry"] == "2d_grid"
            assert sp["inferred_wafer_diameter"] is None
            assert sp["suggested_map_type"] == "2Dmap"
            assert sp["suggested_plot_style"] == "2Dmap"

            grid_prompt = vm_chat._format_workspaces_section(api)
            assert f"map:{wdf_name}" in grid_prompt
            assert "geometry=2Dmap (61x61 grid)" in grid_prompt
            wdf_line = next(line for line in grid_prompt.splitlines() if f"map:{wdf_name}" in line)
            assert "inferred_wafer" not in wdf_line

            # Fit a subset (active map = wdf) and verify no bogus Zone/Quadrant or wafer stats
            fit_res = api.run_batch_fit_workflow(
                workspace="maps",
                apply_all=False,
                peaks=[{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "max_shift": 15.0, "label": "Si"}],
                range_min=500.0,
                range_max=540.0,
                baseline={"mode": "Linear"},
                send_to_graphs_as="wdf_fit",
            )
            assert fit_res["map_type"] == "2Dmap"
            assert "Zone" not in fit_res["columns"]
            assert "Quadrant" not in fit_res["columns"]

            hm = api.get_map_heatmap("x0_Si", dataset_id=f"map:{wdf_name}", include_grid=False)
            assert hm["map_type"] == "2Dmap"
            assert hm["zone_stats"] == {}
            assert hm["quadrant_stats"] == {}

            api.transform_dataframe(
                df_name="wdf_fit",
                filters=[f"Filename == '{wdf_name}'"],
                output_df_name="wdf_only",
            )
            gr = api.create_graph({
                "df_name": "wdf_only",
                "x": "X",
                "y": ["Y"],
                "z": "x0_Si",
                "plot_style": "2Dmap",
            })
            assert gr["graph_id"] >= 1
        finally:
            vm_chat.shutdown()
            _cleanup(api, graphs_ws)


class TestTokenOptimizationPreserved:
    def test_peaks_retained_while_bulky_arrays_stripped_in_older_turns(self):
        payload = json.dumps({
            "ok": True,
            "result": {
                "peaks": [
                    {"x0": 384.1, "amplitude": 1200.0, "suggested_fwhm": 4.2},
                    {"x0": 404.5, "amplitude": 2100.0, "suggested_fwhm": 5.1},
                    {"x0": 520.7, "amplitude": 18000.0, "suggested_fwhm": 3.2},
                ],
                "x": [float(i) for i in range(400)],
                "y": [float(i) for i in range(400)],
                "rows": [{"a": i} for i in range(200)],
            },
        })
        compacted = _compact_tool_content(payload, max_chars=800)
        parsed = json.loads(compacted)
        assert isinstance(parsed["result"]["peaks"], list)
        assert len(parsed["result"]["peaks"]) == 3
        assert "omitted from older turn" in str(parsed["result"]["x"])
        assert "omitted from older turn" in str(parsed["result"]["rows"])

        conv = MConversation()
        assert "keep_recent_tool_turns" in conv.to_llm_messages.__code__.co_varnames
        conv.add_message("user", "fit")
        conv.add_message("assistant", "", tool_calls=[{"id": "1", "type": "function", "function": {"name": "detect_peaks", "arguments": "{}"}}])
        conv.add_message("tool", payload, tool_call_id="1", is_hidden=True)
        conv.add_message("assistant", "", tool_calls=[{"id": "2", "type": "function", "function": {"name": "get_fit_configuration", "arguments": "{}"}}])
        conv.add_message("tool", '{"ok": true}', tool_call_id="2", is_hidden=True)
        msgs = conv.to_llm_messages()
        old_tool = next(m for m in msgs if m.get("tool_call_id") == "1")
        assert "384.1" in old_tool["content"] and "404.5" in old_tool["content"]
        assert "omitted from older turn" in old_tool["content"]

    def test_get_spectrum_extrema_downsampling_preserves_narrow_peak_apex(
        self, qapp, settings, tmp_path
    ):
        api, spectra_vm, _maps_vm, graphs_ws = _build_api(settings, tmp_path)
        try:
            api.load_files("spectra", [str(EXAMPLES_DIR / "spectroscopic_data" / "spectrum1_1ML.txt")])
            name = spectra_vm.store.map_names[0]
            full = api.get_spectrum(f"spectra:{name}", max_points=5000)
            ds = api.get_spectrum(f"spectra:{name}", max_points=120)
            assert ds["downsampled"] is True
            assert len(ds["y"]) == 120
            assert set(ds["y_summary"]) == {"min", "max", "peak_x"}
            assert max(ds["y"]) >= 0.98 * max(full["y"])
            assert ds["prominent_peaks_x"]
            assert any(380.0 <= x <= 390.0 for x in ds["prominent_peaks_x"])
            assert any(400.0 <= x <= 410.0 for x in ds["prominent_peaks_x"])
        finally:
            _cleanup(api, graphs_ws)
