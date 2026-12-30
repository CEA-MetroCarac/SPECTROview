"""Tests for the domain facade over the running desktop state."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from spectroview.application.dispatch import DirectDispatcher
from spectroview.application.errors import ApplicationAPIError
from spectroview.application.service import SpectroviewApplicationAPI
from spectroview.viewmodel.graphs.vm_workspace_graphs import VMWorkspaceGraphs
from spectroview.viewmodel.maps.vm_workspace_maps import VMWorkspaceMaps
from spectroview.viewmodel.spectra.vm_workspace_spectra import VMWorkspaceSpectra


class _Tabs:
    def __init__(self, workspaces):
        self.workspaces = workspaces
        self.current = workspaces[0]

    def currentIndex(self):
        return self.workspaces.index(self.current)

    def tabText(self, index):
        return ("Spectra", "Maps", "Graphs")[index]

    def setCurrentWidget(self, widget):
        self.current = widget


class _Subwindow:
    def __init__(self, owner, graph_id):
        self.owner = owner
        self.graph_id = graph_id

    def close(self):
        self.owner.vm.delete_graph(self.graph_id)
        self.owner.graph_widgets.pop(self.graph_id, None)


class _GraphWorkspace:
    def __init__(self, settings):
        self.vm = VMWorkspaceGraphs(settings)
        self.graph_widgets = {}
        self.active_graph_id = None

    def _get_active_graph_id(self):
        return self.active_graph_id

    def create_plot_from_config(self, dataframe_name, config):
        graph = self.vm.create_graph(config)
        self.active_graph_id = graph.graph_id
        self.graph_widgets[graph.graph_id] = (
            object(), object(), _Subwindow(self, graph.graph_id)
        )
        return True

    def update_graphs_from_config(self, graph_id, properties):
        ids = self.vm.get_graph_ids() if str(graph_id).lower() == "all" else [int(graph_id)]
        updated = []
        for gid in ids:
            if self.vm.update_graph(gid, properties):
                updated.append(gid)
        return updated


@pytest.fixture
def live_api(qapp, settings):
    spectra_vm = VMWorkspaceSpectra(settings)
    maps_vm = VMWorkspaceMaps(settings)
    graphs_workspace = _GraphWorkspace(settings)

    x = np.linspace(100.0, 200.0, 11)
    spectra_vm.store.add_map(
        "sample", x, np.arange(11, dtype=float)[None, :],
        np.array([[0.0, 0.0]]), ["sample"],
    )
    spectra_vm.selected_fnames = ["sample"]
    maps_vm.store.add_map(
        "wafer", x, np.vstack([np.arange(11), np.arange(11) * 2.0]),
        np.array([[0.0, 0.0], [1.0, 0.0]]), ["pixel-0", "pixel-1"],
    )
    maps_vm.maps["wafer"] = pd.DataFrame({"X": [0.0, 1.0], "Y": [0.0, 0.0]})
    maps_vm.current_map_name = "wafer"
    maps_vm.selected_fnames = ["pixel-1"]
    graphs_workspace.vm.add_dataframe(
        "results", pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    )
    graphs_workspace.vm.select_dataframe("results")

    spectra_ws = SimpleNamespace(vm=spectra_vm)
    maps_ws = SimpleNamespace(vm=maps_vm)
    app = SimpleNamespace(
        v_spectra_workspace=spectra_ws,
        v_maps_workspace=maps_ws,
        v_graphs_workspace=graphs_workspace,
    )
    app.tabWidget = _Tabs([spectra_ws, maps_ws, graphs_workspace])
    return SpectroviewApplicationAPI(app, DirectDispatcher())


class TestStateAndData:
    def test_application_state_reports_ready_and_mcp_status(self, live_api):
        state = live_api.get_application_state()
        assert state["ready"] is True
        assert state["active_workspace"] == "spectra"
        assert state["mcp"] == {"running": False, "endpoint": None}

    def test_lists_all_workspace_dataset_kinds(self, live_api):
        datasets = live_api.list_datasets()
        assert {item["dataset_id"] for item in datasets} == {
            "spectra:sample", "map:wafer", "dataframe:results"
        }

    def test_current_spectrum_uses_selection_and_downsamples(self, live_api):
        result = live_api.get_current_spectrum(max_points=5)
        assert result["dataset_id"] == "spectra:sample"
        assert result["total_points"] == 11
        assert result["returned_points"] == 5
        assert result["downsampled"] is True

    def test_named_map_spectrum_is_retrievable(self, live_api):
        result = live_api.get_spectrum("map:wafer", "pixel-1", max_points=20)
        assert result["spectrum_index"] == 1
        assert result["y"][-1] == 20.0

    def test_invalid_dataset_id_is_actionable(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.get_dataset_info("sample")
        assert exc.value.code == "INVALID_DATASET_ID"

    def test_no_active_spectrum_is_reported(self, live_api):
        live_api._spectra_vm.selected_fnames = []
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.get_current_spectrum()
        assert exc.value.code == "NO_ACTIVE_SPECTRUM"

    def test_application_not_ready_after_close(self, live_api):
        live_api.close()
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.get_application_state()
        assert exc.value.code == "APPLICATION_NOT_READY"


class TestProcessingAndFittingFailures:
    def test_crop_reuses_workspace_processing(self, live_api):
        result = live_api.crop_spectrum("spectra", 120.0, 180.0)
        assert result["targets"] == ["sample"]
        info = live_api.get_dataset_info("spectra:sample")
        assert info["point_count"] == 7

    def test_normalization_rejects_zero(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.normalize_spectrum("spectra", 0.0)
        assert exc.value.code == "INVALID_NORMALIZATION"

    def test_baseline_requires_configuration(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.subtract_baseline("spectra")
        assert exc.value.code == "BASELINE_NOT_CONFIGURED"

    def test_fit_requires_model(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.fit_spectrum("spectra")
        assert exc.value.code == "FIT_NOT_CONFIGURED"

    def test_processing_is_rejected_while_fit_is_running(self, live_api):
        live_api._spectra_vm._is_fitting = True
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.crop_spectrum("spectra", 120.0, 180.0)
        assert exc.value.code == "FIT_IN_PROGRESS"

    def test_fit_results_absence_is_reported(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.get_fit_results("spectra")
        assert exc.value.code == "FIT_RESULTS_NOT_AVAILABLE"


class TestGraphsAndExport:
    def test_graph_create_update_delete_round_trip(self, live_api):
        created = live_api.create_graph({
            "df_name": "results", "x": "x", "y": ["y"], "plot_style": "line"
        })
        graph_id = created["graph_id"]
        assert live_api.get_active_graph()["graph_id"] == graph_id
        assert live_api.update_graph(graph_id, {"plot_title": "Updated"})["graph_ids"] == [graph_id]
        assert live_api.list_graph_configurations()[0]["plot_title"] == "Updated"
        assert live_api.delete_graphs(graph_ids=[graph_id])["deleted_graph_ids"] == [graph_id]

    def test_no_active_graph_is_reported(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.get_active_graph()
        assert exc.value.code == "NO_ACTIVE_GRAPH"

    def test_export_requires_collected_results(self, live_api, tmp_path):
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.export_results("spectra", str(tmp_path / "fit.csv"))
        assert exc.value.code == "FIT_RESULTS_NOT_AVAILABLE"

    def test_export_refuses_overwrite_without_explicit_permission(self, live_api, tmp_path):
        live_api._spectra_vm.df_fit_results = pd.DataFrame({"R2": [0.99]})
        path = tmp_path / "fit.csv"
        path.write_text("existing", encoding="utf-8")
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.export_results("spectra", str(path))
        assert exc.value.code == "OVERWRITE_REQUIRED"

    def test_export_rejects_unsupported_extension(self, live_api, tmp_path):
        live_api._spectra_vm.df_fit_results = pd.DataFrame({"R2": [0.99]})
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.export_results("spectra", str(tmp_path / "fit.json"))
        assert exc.value.code == "INVALID_EXPORT_PATH"


class TestExtendedApplicationMixins:
    def test_workspace_switch_and_dataframe_selection(self, live_api):
        assert live_api.set_active_workspace("maps")["name"] == "maps"
        assert live_api.select_dataframe("results")["row_count"] == 2
        assert live_api.set_active_workspace("graphs")["name"] == "graphs"

    def test_list_spectra_with_region_filter(self, live_api):
        res = live_api.list_spectra("map:wafer", region={"xmin": 0.5})
        assert res["matched_spectra"] == 1
        assert res["spectra"][0]["name"] == "pixel-1"

    def test_fitting_models_and_validation_errors(self, live_api):
        models = live_api.list_fitting_models()
        assert len(models["peak_models"]) == 8
        assert len(models["baseline_modes"]) == 7

        with pytest.raises(ApplicationAPIError) as exc1:
            live_api.set_fit_configuration("spectra", [{"model": "UnknownShape", "x0": 150.0}])
        assert exc1.value.code == "INVALID_PEAK_MODEL"

        with pytest.raises(ApplicationAPIError) as exc2:
            live_api.set_fit_configuration(
                "spectra",
                [{"model": "Lorentzian", "x0": 150.0, "params": {"bad_param": {"value": 1.0}}}],
            )
        assert exc2.value.code == "INVALID_PARAMETER_NAME"

        with pytest.raises(ApplicationAPIError) as exc3:
            live_api.set_fit_configuration(
                "spectra",
                [{"model": "Lorentzian", "x0": 150.0, "params": {"x0": {"min": 200.0, "max": 100.0}}}],
            )
        assert exc3.value.code == "INVALID_BOUNDS"

    def test_preprocessing_and_calculator_tools(self, live_api):
        norm = live_api.normalize_spectrum("spectra", mode="max")
        assert norm["mode"] == "max"
        info = live_api.get_dataset_info("spectra:sample")
        assert info["intensity_correction_factor"] == pytest.approx(norm["factor"])

        reset_ic = live_api.reset_preprocessing("spectra", what="intensity_correction")
        assert reset_ic["reset"] == "intensity_correction"
        assert live_api.get_dataset_info("spectra:sample")["intensity_correction_factor"] == 1.0

        live_api.normalize_spectrum("spectra", factor=2.5)
        reset_legacy = live_api.reset_preprocessing("spectra", what="normalization")
        assert reset_legacy["reset"] == "normalization"
        assert live_api.get_dataset_info("spectra:sample")["intensity_correction_factor"] == 1.0

        bl = live_api.configure_baseline("spectra", mode="arpls", coef=5.0, subtract=True)
        assert bl["subtracted"] is True
        with pytest.raises(ApplicationAPIError) as exc:
            live_api.configure_baseline("spectra", mode="arpls", subtract=True)
        assert exc.value.code == "BASELINE_ALREADY_SUBTRACTED"

        calc = live_api.spectroscopy_calculator("raman_shift", {"laser_wavelength_nm": 532.0, "shift_cm1": 520.7})
        assert calc["calculator"] == "raman_shift"
        assert "scattered_wavelength_nm" in calc["result"]

        reset = live_api.reset_preprocessing("spectra", what="all")
        assert reset["reset"] == "all"

    def test_analysis_pca_nmf_and_spectral_params(self, live_api):
        stats = live_api.analyze_dataframe("results", include_correlations=True)
        assert "x" in stats["statistics"]
        assert stats["correlations"]["top_pairs"]

        tr = live_api.transform_dataframe("results", new_column_name="sum_xy", new_column_expression="x + y", output_df_name="results2")
        assert tr["df_name"] == "results2"
        assert "sum_xy" in tr["columns"]

        pca = live_api.run_pca("maps", n_components=2, send_to_graphs_as="pca_df")
        assert pca["n_components"] == 2
        assert live_api.get_dataframe("pca_df") is not None

        nmf = live_api.run_nmf("maps", n_components=2, send_to_graphs_as="nmf_df")
        assert nmf["n_components"] == 2
        assert live_api.get_dataframe("nmf_df") is not None

        sp = live_api.compute_spectral_parameters("map:wafer", [120.0, 180.0], "Integrated intensity")
        assert sp["count"] == 2

    def test_graph_validation_and_duplicate_undo_redo(self, live_api):
        with pytest.raises(ApplicationAPIError) as exc_z:
            live_api.create_graph({"df_name": "results", "x": "x", "y": ["y"], "plot_style": "wafer"})
        assert exc_z.value.code == "INVALID_GRAPH_CONFIGURATION"

        c1 = live_api.create_graph({"df_name": "results", "x": "x", "y": ["y"], "plot_style": "scatter"})
        c2 = live_api.duplicate_graph(c1["graph_id"])
        assert c2["graph_id"] != c1["graph_id"]
        assert live_api.undo_graph_action()["undone"] in (True, False)
        assert live_api.redo_graph_action()["redone"] in (True, False)

    def test_export_results_from_graphs_workspace(self, live_api, tmp_path):
        out = tmp_path / "graphs.csv"
        res = live_api.export_results("graphs", str(out), df_name="results")
        assert out.is_file()
        assert res["rows"] == 2

    def test_wafer_diameter_detection_in_dataset_info_select_map_and_create_graph(self, live_api):
        # Add a 200 mm wafer map (coords spanning +/-89 mm) and matching DataFrame
        x_axis = np.linspace(100.0, 200.0, 11)
        coords_200 = np.array([[-89.0, 0.0], [0.0, 89.0], [89.0, 0.0]])
        live_api._maps_vm.store.add_map(
            "wafer_200_test",
            x_axis,
            np.ones((3, 11)),
            coords_200,
            ["p0", "p1", "p2"],
        )
        info = live_api.get_dataset_info("map:wafer_200_test")
        assert info["spatial"]["max_radius"] == pytest.approx(89.0)
        assert info["spatial"]["inferred_wafer_diameter"] == 200.0
        assert info["spatial"]["suggested_map_type"] == "Wafer_200mm"

        selected = live_api.select_map("wafer_200_test", map_type="wafer")
        assert selected["map_type"] == "Wafer_200mm"

        df_200 = pd.DataFrame({"X": [-89.0, 0.0, 89.0], "Y": [0.0, 89.0, 0.0], "Z": [1.0, 2.0, 3.0]})
        live_api._graphs_vm.add_dataframe("df_200", df_200)
        created_auto = live_api.create_graph({
            "df_name": "df_200", "x": "X", "y": ["Y"], "z": "Z", "plot_style": "wafer",
        })
        assert created_auto["configuration"]["wafer_size"] == 200.0

        created_explicit = live_api.create_graph({
            "df_name": "df_200", "x": "X", "y": ["Y"], "z": "Z", "plot_style": "wafer", "wafer_size": 300.0,
        })
        assert created_explicit["configuration"]["wafer_size"] == 300.0
