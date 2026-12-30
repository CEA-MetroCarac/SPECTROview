"""End-to-end integration tests for autonomous multi-wafer MoS2 scientific workflows.

Validates the exact user scenario from the integrated AI Chat screenshot:
4 loaded MoS2 wafer hypermaps (``examples/wafers_NEW.maps``: ``wafer4_process1``,
``wafer5_process2``, ``wafer6_process3``, ``wafer7_process2``, 49 spectra each =
196 spectra total), reset to raw ``[-96.7, 1079.4]`` cm^-1 with ZERO Graphs
DataFrames loaded initially.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PySide6.QtCore import QEvent

from spectroview.ai_features.chat.v_chat_panel import VChatPanel
from spectroview.ai_features.chat.vm_chat import VMChat
from spectroview.model.m_settings import MSettings

_WF_SPEC = importlib.util.spec_from_file_location(
    "test_mcp_workflows_helpers_m3",
    Path(__file__).with_name("test_mcp_workflows.py"),
)
_WF_MOD = importlib.util.module_from_spec(_WF_SPEC)
_WF_SPEC.loader.exec_module(_WF_MOD)
_build_api = _WF_MOD._build_api

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WAFERS_PATH = _REPO_ROOT / "examples" / "wafers_NEW.maps"


def _tc(call_id: str, name: str, arguments: Dict[str, Any] | str) -> Dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


class _ScriptedLLMClient:
    """Synchronous stand-in for LLMClient driving multi-turn tool calls."""

    def __init__(self, script: List[tuple[str, list]]) -> None:
        self._script = list(script)
        self.calls: List[Dict[str, Any]] = []

    def is_available(self) -> bool:
        return True

    def is_busy(self) -> bool:
        return False

    def get_models(self) -> List[str]:
        return ["deepseek-chat"]

    def set_provider(self, *args, **kwargs) -> None:
        pass

    def cancel(self) -> None:
        pass

    def chat(
        self,
        model,
        messages,
        on_chunk,
        on_done,
        on_error,
        tools=None,
        parent=None,
        request_options=None,
        on_thinking_chunk=None,
    ) -> None:
        self.calls.append({
            "model": model,
            "messages": messages,
            "tools": tools,
            "request_options": request_options,
        })
        if not self._script:
            on_done("Done.", [])
            return
        text, tool_calls = self._script.pop(0)
        if text:
            on_chunk(text)
        on_done(text, tool_calls)


def _drive(vm: VMChat, user_text: str, script: List[tuple[str, list]]):
    fake = _ScriptedLLMClient(script)
    vm._client = fake
    results, errors, tool_events = [], [], []
    vm.result_ready.connect(results.append)
    vm.error_occurred.connect(errors.append)
    vm.tool_execution_received.connect(lambda name, text: tool_events.append((name, text)))
    vm.process_query(user_text)
    return fake, results, errors, tool_events


def _reset_wafers_to_raw(maps_vm) -> None:
    """Load wafers_NEW.maps and reset all 4 wafers to raw un-fitted state."""
    maps_vm.load_work(str(_WAFERS_PATH))
    maps_vm.reinit_current_map_spectra(apply_all=True)
    for name in maps_vm.store.map_names:
        md = maps_vm.store.get_map_data(name)
        md.fit_model = None
        md.peak_params = None
        md.fit_success = None
        md.fit_r2 = None
        md.Y_bestfit = None
        md.Y_peaks = None
    maps_vm.df_fit_results = None
    maps_vm.map_type = "Wafer_200mm"


@pytest.fixture
def wafer_app(qapp, _isolate_qsettings, tmp_path):
    settings = MSettings()
    api, _spectra_vm, maps_vm, graphs_ws = _build_api(settings, tmp_path)
    _reset_wafers_to_raw(maps_vm)
    panel = VChatPanel(application_api=api)
    panel.set_dataframes({}, "")
    yield maps_vm, graphs_ws, api, panel
    panel.vm.shutdown()
    api.close()
    for gid in list(graphs_ws.graph_widgets):
        try:
            graphs_ws.graph_widgets[gid][2].close()
        except Exception:
            pass
    panel.close()
    plt.close("all")
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()


def test_multiwafer_mos2_full_workflow_through_chat_panel(wafer_app, tmp_path):
    """Exact user scenario: 4 raw MoS2 wafer hypermaps, 0 DataFrames -> fit, analyze, plot, export."""
    maps_vm, graphs_ws, _api, panel = wafer_app
    graphs_vm = graphs_ws.vm

    assert len(maps_vm.store.map_names) == 4
    assert len(graphs_vm.dataframes) == 0
    # Must NOT show misleading "No DataFrames available" warning
    assert panel.lbl_no_data.text() == ""

    # System prompt lists all 4 wafers with ranges & spatial bounds
    prompt = panel.vm._build_system_prompt()
    for wname in ("wafer4_process1", "wafer5_process2", "wafer6_process3", "wafer7_process2"):
        assert f"map:{wname}" in prompt
    assert "X=[-96.7, 1079.4]" in prompt
    assert "coords X=[-89.0, 89.0]" in prompt
    assert "inferred_wafer=200mm" in prompt

    # Check windowed peak detection actually finds MoS2 peaks (not drowned by Si @ 520 cm^-1)
    user_prompt = (
        "Analyze all currently loaded MoS2 Raman hyperspectral datasets across the different wafers. "
        "Identify the E12g and A1g Raman modes, configure appropriate fitting models, perform batch "
        "fitting across all available spectra, collect and compare the best-fit parameters, analyze "
        "their statistical and spatial distributions, and generate appropriate comparison graphs using "
        "SPECTROview's native Graph workspace."
    )
    export_png = tmp_path / "mos2_comparison.png"
    script = [
        # Turn 1: Discover datasets & inspect representative MoS2 window
        ("", [
            _tc("c1", "list_datasets", {}),
            _tc("c2", "get_dataset_info", {"dataset_id": "map:wafer4_process1"}),
            _tc("c3", "detect_peaks", {"dataset_id": "map:wafer4_process1", "xmin": 330.0, "xmax": 490.0}),
        ]),
        # Turn 2: Set wafer type, crop, auto-anchored Linear baseline, configure E12g + A1g, batch fit
        ("", [
            _tc("c4", "select_map", {"map_name": "wafer4_process1", "map_type": "Wafer_200mm"}),
            _tc("c5", "crop_spectrum", {"workspace": "maps", "xmin": 330.0, "xmax": 490.0, "apply_all": True}),
            _tc("c6", "configure_baseline", {"workspace": "maps", "mode": "Linear", "subtract": True, "apply_all": True}),
            _tc("c7", "set_fit_configuration", {
                "workspace": "maps",
                "peaks": [
                    {"model": "Lorentzian", "x0": 392.5, "fwhm": 8.0, "min_fwhm": 2.0, "max_fwhm": 80.0, "max_shift": 20.0, "label": "E12g"},
                    {"model": "Lorentzian", "x0": 414.7, "fwhm": 8.0, "min_fwhm": 2.0, "max_fwhm": 80.0, "max_shift": 20.0, "label": "A1g"},
                ],
                "apply_all": True,
            }),
            _tc("c8", "fit_spectrum", {"workspace": "maps", "apply_all": True, "wait": True, "timeout": 60.0}),
        ]),
        # Turn 3: Collect results directly in-memory to Graphs & derive E12g-A1g separation
        ("", [
            _tc("c9", "get_fit_results", {"workspace": "maps", "collect": True, "limit": 10, "send_to_graphs_as": "mos2_wafers_fit"}),
            _tc("c10", "enrich_fit_results", {"workspace": "maps", "mode": "expression", "column_name": "delta_A1g_E12g", "expression": "x0_A1g - x0_E12g"}),
            _tc("c11", "send_results_to_graphs", {"workspace": "maps", "df_name": "mos2_wafers_fit", "force_replace": True}),
        ]),
        # Turn 4: Statistical comparison + per-wafer heatmap isolation + radial profile
        ("", [
            _tc("c12", "analyze_dataframe", {"df_name": "mos2_wafers_fit", "group_by": "Filename", "include_correlations": True}),
            _tc("c13", "get_map_heatmap", {"column": "x0_A1g", "dataset_id": "map:wafer4_process1"}),
            _tc("c14", "get_map_heatmap", {"column": "x0_A1g", "dataset_id": "map:wafer5_process2"}),
            _tc("c15", "extract_map_profile", {"column": "x0_A1g", "start_xy": [-80.0, 0.0], "end_xy": [80.0, 0.0], "dataset_id": "map:wafer4_process1"}),
        ]),
        # Turn 5: Create native Graph workspace plots (wafer, box, point, scatter, histogram)
        ("", [
            _tc("c16", "plot_graphs", {"plots": [
                {"df_name": "mos2_wafers_fit", "plot_style": "wafer", "x": "X", "y": "Y", "z": "x0_A1g", "filters": ["Filename == 'wafer4_process1'"], "plot_title": "Wafer 4 A1g"},
                {"df_name": "mos2_wafers_fit", "plot_style": "box", "x": "Filename", "y": "delta_A1g_E12g"},
                {"df_name": "mos2_wafers_fit", "plot_style": "point", "x": "Filename", "y": "x0_A1g", "z": "Zone"},
                {"df_name": "mos2_wafers_fit", "plot_style": "scatter", "x": "x0_E12g", "y": "x0_A1g", "z": "Filename"},
                {"df_name": "mos2_wafers_fit", "plot_style": "histogram", "x": "R2"},
            ]}),
        ]),
        # Turn 6: Export graph 1 to PNG
        ("", [
            _tc("c17", "export_graph", {"graph_id": 1, "output_path": str(export_png), "dpi": 150, "overwrite": True}),
        ]),
        # Final summary
        ("Completed multi-wafer MoS2 batch fit (196 spectra), analyzed wafer/zone distributions, and created 5 native graphs.", []),
    ]

    _fake, results, errors, events = _drive(panel.vm, user_prompt, script)
    assert errors == []
    assert len(results) == 1
    by_name = {name: text for name, text in events}
    # Assert peak detection returned MoS2 peaks inside [330, 490]
    dp = json.loads(by_name["detect_peaks"])
    assert dp["ok"] is True
    assert dp["result"]["x_range"][0] >= 329.0
    assert dp["result"]["x_range"][1] <= 491.0
    assert len(dp["result"]["peaks"]) >= 2

    # Assert auto-anchored Linear baseline succeeded
    bl = json.loads(by_name["configure_baseline"])
    assert bl["ok"] is True
    assert bl["result"]["auto_anchored"] is True
    assert bl["result"]["subtracted"] is True

    # Assert VBF batch fit ran across all 4 wafers = 196 spectra
    fit = json.loads(by_name["fit_spectrum"])
    assert fit["ok"] is True
    assert fit["result"]["status"] == "completed"
    assert fit["result"]["fit_status"]["total_spectra"] == 196
    assert fit["result"]["fit_status"]["converged_spectra"] >= 190

    # Assert collected DataFrame transferred in-memory and activated in Graphs
    gfr = json.loads(by_name["get_fit_results"])
    assert gfr["ok"] is True
    assert gfr["result"]["total_rows"] == 196
    assert gfr["result"]["sent_to_graphs_as"] == "mos2_wafers_fit"
    assert set(gfr["result"]["fit_quality"]["per_dataset"].keys()) == {
        "wafer4_process1", "wafer5_process2", "wafer6_process3", "wafer7_process2"
    }
    assert graphs_vm.selected_df_name == "mos2_wafers_fit"
    df_loaded = graphs_vm.get_dataframe("mos2_wafers_fit")
    assert df_loaded is not None and len(df_loaded) == 196
    for col in ("Filename", "X", "Y", "Zone", "Quadrant", "x0_E12g", "x0_A1g", "delta_A1g_E12g", "R2"):
        assert col in df_loaded.columns

    # Assert per-wafer heatmap isolation (wafer4 vs wafer5 must NOT mix all 196 rows)
    hm_events = [json.loads(text) for name, text in events if name == "get_map_heatmap"]
    assert len(hm_events) == 2
    assert hm_events[0]["result"]["point_count"] == 49
    assert hm_events[1]["result"]["point_count"] == 49
    assert hm_events[0]["result"]["map_name"] == "wafer4_process1"
    assert hm_events[1]["result"]["map_name"] == "wafer5_process2"
    assert hm_events[0]["result"]["z_summary"]["mean"] != hm_events[1]["result"]["z_summary"]["mean"]
    assert len(hm_events[0]["result"]["zone_stats"]) >= 2

    # Assert 5 native VGraph widgets created, wafer plot auto-detected 200 mm, and PNG exported
    assert len(graphs_ws.graph_widgets) == 5
    wafer_model = graphs_vm.get_graph(1)
    assert wafer_model is not None and wafer_model.plot_style == "wafer"
    assert wafer_model.wafer_size == 200.0
    assert export_png.is_file() and export_png.stat().st_size > 1000


def test_run_batch_fit_workflow_and_active_mask(wafer_app):
    """High-level run_batch_fit_workflow orchestrator fits only active spectra and transfers in-memory."""
    maps_vm, graphs_ws, api, _panel = wafer_app
    graphs_vm = graphs_ws.vm

    # Deactivate 1 spectrum in wafer4_process1 to verify active-mask parity on apply_all=True
    md4 = maps_vm.store.get_map_data("wafer4_process1")
    md4.is_active[0] = False

    out = api.run_batch_fit_workflow(
        workspace="maps",
        peaks=[
            {"model": "Lorentzian", "x0": 392.5, "fwhm": 8.0, "min_fwhm": 2.0, "max_fwhm": 80.0, "max_shift": 20.0, "label": "E12g"},
            {"model": "Lorentzian", "x0": 414.7, "fwhm": 8.0, "min_fwhm": 2.0, "max_fwhm": 80.0, "max_shift": 20.0, "label": "A1g"},
        ],
        range_min=330.0,
        range_max=490.0,
        baseline={"mode": "Linear", "is_subtracted": True},
        map_type="Wafer_200mm",
        apply_all=True,
        reset_first=True,
        collect=True,
        derived_columns=[{"name": "delta_A1g_E12g", "expression": "x0_A1g - x0_E12g"}],
        send_to_graphs_as="mos2_workflow_df",
        timeout=60.0,
    )

    assert out["status"] == "completed"
    # 196 - 1 deactivated spectrum = 195 active rows
    assert out["total_rows"] == 195
    assert out["fit_quality"]["total_spectra"] == 195
    assert "delta_A1g_E12g" in out["derived_columns"]
    assert out["sent_to_graphs_as"] == "mos2_workflow_df"
    assert graphs_vm.selected_df_name == "mos2_workflow_df"
    df = graphs_vm.get_dataframe("mos2_workflow_df")
    assert df is not None and len(df) == 195
    assert np.isfinite(df["delta_A1g_E12g"]).any()


def test_unspecified_material_inspects_and_requests_clarification(wafer_app):
    """When material is omitted, agent inspects peaks first and asks targeted clarification instead of guessing."""
    maps_vm, _graphs_ws, _api, panel = wafer_app

    panel.vm.set_small_model_mode(False)
    prompt = panel.vm._build_system_prompt()
    assert "observed facts" in prompt.lower()
    assert "clarification" in prompt.lower()

    panel.vm.set_small_model_mode(True)
    small_prompt = panel.vm._build_system_prompt()
    assert "observations vs. hypotheses" in small_prompt.lower()
    panel.vm.set_small_model_mode(False)

    clarification = (
        "Observed: 4 maps loaded (X = -96.7 to 1079.4 cm^-1) with a dominant peak near 520.7 cm^-1 "
        "and weaker peaks in 330-490 cm^-1. Hypothesis: this resembles a layered dichalcogenide "
        "(e.g. MoS2) on a Si substrate, though other materials can show similar features. "
        "Could you confirm the target material and spectral window before I run batch fitting?"
    )
    script = [
        ("", [
            _tc("u1", "list_datasets", {}),
            _tc("u2", "detect_peaks", {"dataset_id": "map:wafer4_process1"}),
        ]),
        (clarification, []),
    ]
    _fake, results, errors, events = _drive(panel.vm, "Analyze and fit all loaded spectra.", script)
    assert errors == []
    assert [n for n, _ in events] == ["list_datasets", "detect_peaks"]
    assert "Could you confirm" in results[0].text_summary
    # Crucially, no fit was executed prematurely
    assert all(not maps_vm.store.get_map_data(n).has_fit_results() for n in maps_vm.store.map_names)


def test_live_log_model_defaults_baseline_subtraction_to_true(wafer_app):
    """Regression test from live conversation log: omitting is_subtracted on Linear baseline
    must subtract the baseline before fitting (median R^2 >= 0.95 instead of 0.749)."""
    maps_vm, _graphs_ws, api, _panel = wafer_app

    out = api.run_batch_fit_workflow(
        workspace="maps",
        peaks=[
            {
                "model": "Lorentzian",
                "x0": 393.0,
                "fwhm": 6.0,
                "min_fwhm": 0.7,
                "max_fwhm": 25.0,
                "max_shift": 8.0,
                "label": "E12g",
            },
            {
                "model": "Lorentzian",
                "x0": 414.5,
                "fwhm": 6.0,
                "min_fwhm": 0.7,
                "max_fwhm": 25.0,
                "max_shift": 8.0,
                "label": "A1g",
            },
        ],
        range_min=376.0,
        range_max=445.0,
        baseline={"mode": "Linear"},  # is_subtracted intentionally omitted
        map_type="Wafer_200mm",
        apply_all=True,
        reset_first=True,
        collect=True,
        send_to_graphs_as="mos2_default_sub",
        timeout=60.0,
    )

    assert out["status"] == "completed"
    assert out["total_rows"] == 196
    assert out["r2_summary"]["median"] >= 0.95
    assert len(out["rows_preview"]) <= 5
    assert out["fit_quality"]["warnings"] == []
    ps = out["parameter_summary"]
    for col in ("x0_E12g", "x0_A1g", "fwhm_E12g", "fwhm_A1g"):
        assert col in ps
    # With baseline subtracted, E12g locks onto ~392 cm^-1 (not dragged down to ~388 cm^-1)
    assert 391.0 <= ps["x0_E12g"]["median"] <= 394.0
    assert all(bool(maps_vm.store.get_map_data(n).is_baseline_subtracted) for n in maps_vm.store.map_names)


def test_unsubtracted_baseline_fits_equivalently_without_warning(wafer_app):
    """Explicitly passing is_subtracted=False keeps raw Y unsubtracted while accounting
    for the baseline inside the fitting model and producing clean peak parameters."""
    maps_vm, _graphs_ws, api, _panel = wafer_app

    out = api.run_batch_fit_workflow(
        workspace="maps",
        peaks=[
            {"model": "Lorentzian", "x0": 393.0, "fwhm": 6.0, "min_fwhm": 0.7, "max_fwhm": 25.0, "max_shift": 8.0, "label": "E12g"},
            {"model": "Lorentzian", "x0": 414.5, "fwhm": 6.0, "min_fwhm": 0.7, "max_fwhm": 25.0, "max_shift": 8.0, "label": "A1g"},
        ],
        range_min=376.0,
        range_max=445.0,
        baseline={"mode": "Linear", "is_subtracted": False},
        apply_all=True,
        reset_first=True,
        collect=True,
        timeout=60.0,
    )
    assert out["status"] == "completed"
    assert out["total_rows"] == 196
    assert out["r2_summary"]["median"] >= 0.95
    assert out["fit_quality"]["warnings"] == []
    assert 391.0 <= out["parameter_summary"]["x0_E12g"]["median"] <= 394.0
    assert all(not bool(maps_vm.store.get_map_data(n).is_baseline_subtracted) for n in maps_vm.store.map_names)
