"""End-to-end integration tests for SPECTROview MCP Workflows 1-5 and edge cases.

All workflows execute through the real MCP ClientSession interface backed by
SpectroviewApplicationAPI and real SPECTROview ViewModels / VGraph widgets.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mcp import ClientSession
from mcp.client._memory import InMemoryTransport
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from spectroview import PLOT_STYLES
from spectroview.ai_features.mcp.server import create_desktop_mcp_server
from spectroview.application.dispatch import QtMainThreadDispatcher
from spectroview.application.service import SpectroviewApplicationAPI
from spectroview.model.graphs.m_plot_recipe_store import MPlotRecipeStore
from spectroview.model.graphs.m_style_template_store import MStyleTemplateStore
from spectroview.view.components.graphs.v_graph import VGraph
from spectroview.viewmodel.graphs.vm_workspace_graphs import VMWorkspaceGraphs
from spectroview.viewmodel.maps.vm_workspace_maps import VMWorkspaceMaps
from spectroview.viewmodel.spectra.vm_workspace_spectra import VMWorkspaceSpectra


class _Tabs:
    def __init__(self, workspaces):
        self.workspaces = workspaces
        self.current = workspaces[0]

    def currentIndex(self):
        return self.workspaces.index(self.current)

    def currentWidget(self):
        return self.current

    def tabText(self, index):
        return ("Spectra", "Maps", "Graphs")[index]

    def setCurrentWidget(self, widget):
        self.current = widget


class _RealSubwindow:
    def __init__(self, owner, graph_id):
        self.owner = owner
        self.graph_id = graph_id

    def close(self):
        entry = self.owner.graph_widgets.pop(self.graph_id, None)
        if entry and entry[0] is not None:
            gw = entry[0]
            try:
                fig = getattr(gw, "figure", None)
                if fig is not None:
                    plt.close(fig)
            except Exception:
                pass
            try:
                gw.close()
                gw.deleteLater()
            except Exception:
                pass
        self.owner.vm.delete_graph(self.graph_id)


class _RealGraphWorkspace:
    """Minimal host around real VMWorkspaceGraphs + real VGraph/PlotRenderer widgets."""

    def __init__(self, settings):
        self.vm = VMWorkspaceGraphs(settings)
        self.m_settings = settings
        self.graph_widgets = {}
        self.active_graph_id = None
        self.recipe_store = None
        self.style_template_store = None
        self._refresh_recipe_and_style_stores()

    def _refresh_recipe_and_style_stores(self):
        self.recipe_store = MPlotRecipeStore(self.m_settings.get_plot_recipe_folder())
        self.style_template_store = MStyleTemplateStore(self.m_settings.get_plot_style_folder())

    def _get_active_graph_id(self):
        return self.active_graph_id

    def create_plot_from_config(self, dataframe_name, config):
        from spectroview.view.workspaces.graphs.v_graphs_mdi import GraphsMdiMixin

        df = self.vm.get_dataframe(dataframe_name)
        if df is None:
            return False
        graph = self.vm.create_graph(config)
        gw = VGraph(graph_id=graph.graph_id)
        GraphsMdiMixin._configure_graph_from_model(self, gw, graph)
        gw.create_plot_widget(graph.dpi)
        gw.plot(df)
        self.active_graph_id = graph.graph_id
        self.graph_widgets[graph.graph_id] = (gw, None, _RealSubwindow(self, graph.graph_id))
        return True

    def update_graphs_from_config(self, graph_id, properties):
        ids = self.vm.get_graph_ids() if str(graph_id).lower() == "all" else [int(graph_id)]
        updated = []
        for gid in ids:
            res = self.vm.update_graph(gid, properties)
            if res:
                entry = self.graph_widgets.get(gid)
                if entry and entry[0] is not None:
                    gw = entry[0]
                    for k, v in properties.items():
                        if hasattr(gw, k):
                            setattr(gw, k, v)
                    if gw.df is not None:
                        gw.plot(gw.df)
                updated.append(gid)
        return updated

    def _apply_style_to_graph(self, gw, style):
        from spectroview.model.graphs.graph_style import apply_style_dict

        applied = apply_style_dict(gw, style)
        if gw.df is not None:
            gw.plot(gw.df)
        self.vm.update_graph(gw.graph_id, applied)


def _lorentzian(x, ampli, x0, fwhm):
    g = fwhm / 2.0
    return ampli / (1.0 + ((x - x0) / g) ** 2)


def _build_api(settings, working_dir: Path):
    settings.set_working_folder(str(working_dir))
    spectra_vm = VMWorkspaceSpectra(settings)
    maps_vm = VMWorkspaceMaps(settings)
    graphs_ws = _RealGraphWorkspace(settings)
    maps_vm.set_graphs_workspace(graphs_ws)
    spectra_vm.graphs_workspace = graphs_ws

    # Inject a synthetic single Lorentzian spectrum + small 3x3 hyperspectral map
    x = np.linspace(490.0, 550.0, 121)
    y_single = 15.0 + _lorentzian(x, 100.0, 520.5, 4.0)
    spectra_vm.store.add_map("si_sample", x, y_single[None, :], np.array([[0.0, 0.0]]), ["si_sample"])
    spectra_vm.selected_fnames = ["si_sample"]

    coords = np.array([[float(ix), float(iy)] for iy in range(3) for ix in range(3)])
    map_rows = np.vstack([
        10.0 + _lorentzian(x, 80.0 + 5.0 * i, 519.0 + 0.4 * i, 3.5 + 0.2 * (i % 3))
        for i in range(9)
    ])
    fnames = [f"p_{i}" for i in range(9)]
    maps_vm.store.add_map("si_map", x, map_rows, coords, fnames)
    maps_vm.maps["si_map"] = pd.DataFrame({"X": coords[:, 0], "Y": coords[:, 1], "Filename": fnames})
    maps_vm.current_map_name = "si_map"
    maps_vm.selected_fnames = [fnames[0]]

    spectra_ws = SimpleNamespace(vm=spectra_vm)
    maps_ws = SimpleNamespace(vm=maps_vm)
    app = SimpleNamespace(
        v_spectra_workspace=spectra_ws,
        v_maps_workspace=maps_ws,
        v_graphs_workspace=graphs_ws,
    )
    app.tabWidget = _Tabs([spectra_ws, maps_ws, graphs_ws])
    dispatcher = QtMainThreadDispatcher(timeout=30.0)
    return SpectroviewApplicationAPI(app, dispatcher), spectra_vm, maps_vm, graphs_ws


def _run_async_pumping_qt(coro_fn):
    box = {}

    def _worker():
        try:
            box["result"] = asyncio.run(coro_fn())
        except BaseException as exc:
            box["error"] = exc

    app = QApplication.instance()
    t = threading.Thread(target=_worker, name="mcp-test-client", daemon=True)
    t.start()
    while t.is_alive():
        if app is not None:
            app.processEvents()
        t.join(timeout=0.005)
    if app is not None:
        app.processEvents()
    if "error" in box:
        raise box["error"]
    return box["result"]


def _run_mcp_calls(api, calls):
    async def runner():
        server = create_desktop_mcp_server(api)
        results = []
        async with InMemoryTransport(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                for tool_name, args in calls:
                    res = await session.call_tool(tool_name, args)
                    results.append(res)
        return results

    return _run_async_pumping_qt(runner)


def _parse_envelope(result):
    txt = result.content[0].text
    if "\n\nDetails: " in txt:
        _, _, details = txt.partition("\n\nDetails: ")
        return json.loads(details)
    return json.loads(txt)


def _cleanup_graphs(graphs_ws, api=None):
    for gid in list(graphs_ws.graph_widgets):
        try:
            graphs_ws.graph_widgets[gid][2].close()
        except Exception:
            pass
    if api is not None:
        try:
            api.close()
        except Exception:
            pass
    try:
        plt.close("all")
    except Exception:
        pass
    app = QApplication.instance()
    if app is not None:
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


class TestEndToEndWorkflows:
    def test_workflow_1_single_spectrum_fitting(self, qapp, settings, tmp_path):
        api, _, _, graphs_ws = _build_api(settings, tmp_path)
        try:
            res = _run_mcp_calls(api, [
                ("detect_peaks", {"dataset_id": "spectra:si_sample"}),
                ("configure_baseline", {"workspace": "spectra", "mode": "arpls", "coef": 5.0, "subtract": True}),
                ("set_fit_configuration", {
                    "workspace": "spectra",
                    "peaks": [{"model": "Lorentzian", "x0": 520.0, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 20.0}],
                }),
                ("fit_spectrum", {"workspace": "spectra", "wait": True, "timeout": 30.0}),
                ("get_fit_results", {"workspace": "spectra", "collect": True}),
                ("get_spectrum", {"dataset_id": "spectra:si_sample", "include_fit": True}),
            ])
            peaks = _parse_envelope(res[0])
            assert peaks["ok"] is True and peaks["result"]["peaks"]
            assert abs(peaks["result"]["peaks"][0]["x0"] - 520.5) < 1.5

            assert _parse_envelope(res[1])["ok"] is True
            assert _parse_envelope(res[2])["ok"] is True
            fit_out = _parse_envelope(res[3])
            assert fit_out["ok"] is True and fit_out["result"]["status"] == "completed"

            tbl = _parse_envelope(res[4])
            assert tbl["ok"] is True and tbl["result"]["total_rows"] == 1
            assert tbl["result"]["r2_summary"]["min"] > 0.95

            spec = _parse_envelope(res[5])
            assert spec["ok"] is True
            assert "y_bestfit" in spec["result"] and "residuals" in spec["result"]
            assert spec["result"]["fit_converged"] is True
        finally:
            _cleanup_graphs(graphs_ws, api)

    def test_workflow_2_3_4_5_hyperspectral_analysis_and_all_plot_styles(self, qapp, settings, tmp_path):
        api, _, _, graphs_ws = _build_api(settings, tmp_path)
        try:
            # Fit entire active map (all 9 pixels), analyze, send to graphs
            res = _run_mcp_calls(api, [
                ("configure_baseline", {"workspace": "maps", "mode": "arpls", "coef": 5.0, "subtract": True, "apply_all": True}),
                ("set_fit_configuration", {
                    "workspace": "maps",
                    "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 25.0, "max_shift": 10.0}],
                    "apply_all": True,
                }),
                ("fit_spectrum", {"workspace": "maps", "scope": "active_map", "wait": True, "timeout": 30.0}),
                ("get_fit_results", {"workspace": "maps", "collect": True, "send_to_graphs_as": "map_fit"}),
                ("analyze_dataframe", {"df_name": "map_fit", "include_correlations": True}),
                ("run_pca", {"workspace": "maps", "n_components": 2, "send_to_graphs_as": "map_pca"}),
                ("save_workspace", {"workspace": "maps", "output_path": str(tmp_path / "work.maps")}),
            ])
            assert _parse_envelope(res[2])["result"]["status"] == "completed"
            fit_tbl = _parse_envelope(res[3])
            assert fit_tbl["ok"] is True
            assert fit_tbl["result"]["total_rows"] == 9
            assert _parse_envelope(res[4])["ok"] is True
            assert _parse_envelope(res[5])["ok"] is True
            saved_maps = _parse_envelope(res[6])
            assert saved_maps["ok"] is True, f"save_workspace failed: {saved_maps}"
            assert (tmp_path / "work.maps").is_file()

            df = api.get_dataframe("map_fit")
            # Identify actual x0/fwhm column names produced by SpectraStore
            x0_col = next(c for c in df.columns if "x0" in c.lower())
            fwhm_col = next(c for c in df.columns if "fwhm" in c.lower())
            # Add a categorical column for grouping/box/bar checks
            api.transform_dataframe("map_fit", new_column_name="Zone", new_column_expression="X + 0")

            hm = api.get_map_heatmap(x0_col, grid_size=15)
            assert hm["grid_size"] == 15

            # Test ALL 20 native plot styles through MCP
            plot_calls = []
            for style in PLOT_STYLES:
                if style in ("wafer", "2Dmap", "contour"):
                    plot_calls.append(("plot_graph", {
                        "df_name": "map_fit", "x": "X", "y": "Y", "z": x0_col, "plot_style": style,
                    }))
                elif style in ("histogram", "kde", "ecdf"):
                    plot_calls.append(("plot_graph", {
                        "df_name": "map_fit", "x": x0_col, "plot_style": style,
                    }))
                elif style == "corr_matrix":
                    plot_calls.append(("plot_graph", {
                        "df_name": "map_fit", "y": [x0_col, fwhm_col], "plot_style": style,
                    }))
                else:
                    plot_calls.append(("plot_graph", {
                        "df_name": "map_fit", "x": x0_col, "y": fwhm_col, "plot_style": style,
                    }))
            plot_results = _run_mcp_calls(api, plot_calls)
            created_ids = []
            for style, pr in zip(PLOT_STYLES, plot_results):
                env = _parse_envelope(pr)
                assert env["ok"] is True, f"Style {style} failed: {env}"
                created_ids.append(env["result"]["graph_id"])
            assert len(created_ids) == len(PLOT_STYLES)

            # Style template save/apply + recipe save + export PNG/SVG/PDF + multipanel composition
            png_path = tmp_path / "single.png"
            svg_path = tmp_path / "single.svg"
            pdf_path = tmp_path / "single.pdf"
            mp_path = tmp_path / "multipanel.png"
            g_ws_path = tmp_path / "work.graphs"

            post_res = _run_mcp_calls(api, [
                ("update_graph", {"graph_id": str(created_ids[0]), "plot_title": "Refined Plot", "color_palette": "viridis"}),
                ("save_graph_style_template", {"graph_id": created_ids[0], "name": "pub_style"}),
                ("apply_graph_style", {"graph_id": created_ids[1], "style_template": "pub_style"}),
                ("save_plot_recipe", {"name": "map_recipe"}),
                ("export_graph", {"graph_id": created_ids[0], "output_path": str(png_path), "fmt": "png", "journal_preset": "Nature - single column (89 mm)"}),
                ("export_graph", {"graph_id": created_ids[0], "output_path": str(svg_path), "fmt": "svg"}),
                ("export_graph", {"graph_id": created_ids[0], "output_path": str(pdf_path), "fmt": "pdf"}),
                ("compose_multipanel_figure", {
                    "graph_ids": created_ids[:4],
                    "output_path": str(mp_path),
                    "rows": 2,
                    "cols": 2,
                    "shared_labels": True,
                    "show_panel_labels": True,
                }),
                ("save_workspace", {"workspace": "graphs", "output_path": str(g_ws_path)}),
            ])
            for idx, r in enumerate(post_res):
                env = _parse_envelope(r)
                assert env["ok"] is True, f"Step {idx} failed: {env}"
            assert png_path.is_file() and png_path.stat().st_size > 0
            assert svg_path.is_file() and svg_path.stat().st_size > 0
            assert pdf_path.is_file() and pdf_path.stat().st_size > 0
            assert mp_path.is_file() and mp_path.stat().st_size > 0
            assert g_ws_path.is_file()
        finally:
            _cleanup_graphs(graphs_ws, api)

    def test_workflow_5_complete_ai_workflow_from_real_files(self, qapp, settings, tmp_path):
        repo_root = Path(__file__).resolve().parents[2]
        real_files = [
            str(repo_root / "examples" / "spectroscopic_data" / "spectrum1_1ML.txt"),
            str(repo_root / "examples" / "spectroscopic_data" / "spectrum2_1ML.txt"),
            str(repo_root / "examples" / "spectroscopic_data" / "spectrum3_3ML.txt"),
        ]
        for fp in real_files:
            assert Path(fp).is_file(), f"Missing fixture file: {fp}"

        api, _, _, graphs_ws = _build_api(settings, tmp_path)
        tpl_path = tmp_path / "si_lorentzian.json"
        csv_path = tmp_path / "si_batch_results.csv"
        pdf_path = tmp_path / "si_batch_plot.pdf"
        ws_path = tmp_path / "si_batch.spectra"
        try:
            init_res = _run_mcp_calls(api, [
                ("clear_workspace", {"workspace": "spectra"}),
                ("load_files", {"workspace": "spectra", "file_paths": real_files}),
                ("select_spectra", {"workspace": "spectra", "select_all": True}),
                ("crop_spectrum", {"workspace": "spectra", "xmin": 490.0, "xmax": 550.0, "apply_all": True}),
                ("configure_baseline", {"workspace": "spectra", "mode": "arpls", "coef": 5.0, "subtract": True, "apply_all": True}),
            ])
            for idx, r in enumerate(init_res):
                env = _parse_envelope(r)
                assert env["ok"] is True, f"Init stage {idx} failed: {env}"
            loaded_env = _parse_envelope(init_res[1])["result"]
            assert loaded_env["total_datasets"] == 3
            first_ds_id = loaded_env["dataset_ids"][0]

            res = _run_mcp_calls(api, [
                ("detect_peaks", {"dataset_id": first_ds_id}),
                ("set_fit_configuration", {
                    "workspace": "spectra",
                    "peaks": [{"model": "Lorentzian", "x0": 520.0, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 30.0, "max_shift": 10.0}],
                    "apply_all": True,
                }),
                ("save_fit_model_template", {"workspace": "spectra", "output_path": str(tpl_path)}),
                ("load_fit_model_template", {"workspace": "spectra", "path": str(tpl_path), "apply_all": True}),
                ("fit_spectrum", {"workspace": "spectra", "apply_all": True, "wait": True, "timeout": 30.0}),
                ("get_fit_status", {"workspace": "spectra"}),
                ("get_fit_results", {"workspace": "spectra", "collect": True}),
            ])
            for idx, r in enumerate(res):
                env = _parse_envelope(r)
                assert env["ok"] is True, f"Fit stage {idx} failed: {env}"
            assert tpl_path.is_file()
            assert _parse_envelope(res[4])["result"]["status"] == "completed"
            assert _parse_envelope(res[5])["result"]["converged_spectra"] == 3
            fit_tbl = _parse_envelope(res[6])["result"]
            assert fit_tbl["total_rows"] == 3
            assert fit_tbl["r2_summary"]["min"] > 0.90

            # Enrich, push to Graphs, compute spectral parameters & calculator
            r2_col = fit_tbl["r2_summary"]["column"]
            res2 = _run_mcp_calls(api, [
                ("enrich_fit_results", {
                    "workspace": "spectra",
                    "mode": "expression",
                    "column_name": "R2_pct",
                    "expression": f"{r2_col} * 100.0",
                }),
                ("send_results_to_graphs", {"workspace": "spectra", "df_name": "si_batch", "force_replace": True}),
                ("compute_spectral_parameters", {
                    "dataset_id": first_ds_id,
                    "x_range": [510.0, 530.0],
                    "parameter": "Integrated intensity",
                }),
                ("spectroscopy_calculator", {
                    "calculator": "raman_shift",
                    "params": {"laser_wavelength_nm": 532.0, "shift_cm1": 520.0},
                }),
                ("export_results", {"workspace": "spectra", "output_path": str(csv_path)}),
            ])
            for idx, r in enumerate(res2):
                env = _parse_envelope(r)
                assert env["ok"] is True, f"Analysis stage {idx} failed: {env}"
            assert csv_path.is_file() and csv_path.stat().st_size > 0

            df_batch = api.get_dataframe("si_batch")
            x0_col = next(c for c in df_batch.columns if "x0" in c.lower())
            fwhm_col = next(c for c in df_batch.columns if "fwhm" in c.lower())

            # Batch plots with persisted recipe, update, duplicate/undo/redo, apply recipe, export PDF, save/reload workspace
            batch_res = _run_mcp_calls(api, [
                ("plot_graphs", {
                    "plots": [
                        {"df_name": "si_batch", "x": x0_col, "y": fwhm_col, "plot_style": "scatter"},
                        {"df_name": "si_batch", "x": "Filename", "y": "R2_pct", "plot_style": "bar"},
                    ],
                    "recipe_name": "si_batch_recipe",
                }),
            ])
            batch_env = _parse_envelope(batch_res[0])
            assert batch_env["ok"] is True, f"plot_graphs failed: {batch_env}"
            assert batch_env["saved_recipe"]["ok"] is True
            first_gid = batch_env["batch"][0]["result"]["graph_id"]

            post_res = _run_mcp_calls(api, [
                ("update_graph", {
                    "graph_id": str(first_gid),
                    "other_properties": {"legend_visible": True, "grid": True},
                }),
                ("duplicate_graph", {"graph_id": first_gid}),
                ("undo_graph_action", {}),
                ("redo_graph_action", {}),
                ("apply_plot_recipe", {"recipe_name_or_id": "si_batch_recipe", "df_name": "si_batch"}),
                ("export_graph", {"graph_id": first_gid, "output_path": str(pdf_path), "fmt": "pdf"}),
                ("save_workspace", {"workspace": "spectra", "output_path": str(ws_path)}),
            ])
            for idx, r in enumerate(post_res):
                env = _parse_envelope(r)
                assert env["ok"] is True, f"Graph/save stage {idx} failed: {env}"
            assert pdf_path.is_file() and pdf_path.stat().st_size > 0
            assert ws_path.is_file() and ws_path.stat().st_size > 0

            # Clear and reload saved .spectra archive via MCP
            reload_res = _run_mcp_calls(api, [
                ("clear_workspace", {"workspace": "spectra"}),
                ("load_files", {"workspace": "spectra", "file_paths": [str(ws_path)]}),
            ])
            assert _parse_envelope(reload_res[0])["ok"] is True
            reload_env = _parse_envelope(reload_res[1])
            assert reload_env["ok"] is True
            assert reload_env["result"]["total_datasets"] == 3
        finally:
            _cleanup_graphs(graphs_ws, api)

    def test_edge_cases_and_error_codes(self, qapp, settings, tmp_path):
        api, _, _, graphs_ws = _build_api(settings, tmp_path)
        existing_csv = tmp_path / "existing.csv"
        existing_csv.write_text("a,b\n1,2\n", encoding="utf-8")
        try:
            res = _run_mcp_calls(api, [
                ("load_files", {"workspace": "spectra", "file_paths": [str(tmp_path / "does_not_exist.txt")]}),
                ("get_dataset_info", {"dataset_id": "bad_id"}),
                ("set_fit_configuration", {"workspace": "spectra", "peaks": [{"model": "NoSuchModel", "x0": 520.0}]}),
                ("set_fit_configuration", {
                    "workspace": "spectra",
                    "peaks": [{"model": "Lorentzian", "x0": 520.0, "params": {"x0": {"min": 600.0, "max": 400.0}}}],
                }),
                ("cancel_fit", {"workspace": "spectra"}),
                ("subtract_baseline", {"workspace": "spectra"}),
                ("fit_spectrum", {"workspace": "spectra"}),
                ("export_results", {"workspace": "graphs", "output_path": str(existing_csv), "df_name": "nonexistent"}),
                ("get_spectrum", {"dataset_id": "spectra:si_sample", "max_points": 25}),
                ("list_spectra", {"dataset_id": "map:si_map", "offset": 3, "limit": 3}),
            ])
            assert _parse_envelope(res[0])["error"]["code"] == "FILE_NOT_FOUND"
            assert _parse_envelope(res[1])["error"]["code"] == "INVALID_DATASET_ID"
            assert res[2].is_error or "validation error" in res[2].content[0].text.lower()
            assert _parse_envelope(res[3])["error"]["code"] == "INVALID_BOUNDS"
            assert _parse_envelope(res[4])["ok"] is True
            assert _parse_envelope(res[4])["result"]["was_running"] is False
            assert _parse_envelope(res[5])["error"]["code"] == "BASELINE_NOT_CONFIGURED"
            assert _parse_envelope(res[6])["error"]["code"] == "FIT_NOT_CONFIGURED"
            assert _parse_envelope(res[7])["error"]["code"] == "DATAFRAME_NOT_FOUND"
            spec_ds = _parse_envelope(res[8])
            assert spec_ds["ok"] is True
            assert spec_ds["result"]["returned_points"] == 25
            assert spec_ds["result"]["downsampled"] is True
            page = _parse_envelope(res[9])
            assert page["ok"] is True
            assert page["result"]["returned"] == 3
            assert page["result"]["offset"] == 3

            # EMPTY_RESULT + OVERWRITE_REQUIRED via real loaded dataframe
            api._graphs_vm.add_dataframe("sample_df", pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}), force_replace=True)
            extra = _run_mcp_calls(api, [
                ("transform_dataframe", {"df_name": "sample_df", "filters": ["x > 100"]}),
                ("export_results", {"workspace": "graphs", "output_path": str(existing_csv), "df_name": "sample_df", "overwrite": False}),
            ])
            assert _parse_envelope(extra[0])["error"]["code"] == "EMPTY_RESULT"
            assert _parse_envelope(extra[1])["error"]["code"] == "OVERWRITE_REQUIRED"
        finally:
            _cleanup_graphs(graphs_ws, api)

    def test_live_http_runtime_roundtrip(self, qapp, settings, tmp_path):
        import socket
        from spectroview.ai_features.mcp.runtime import LocalMCPRuntime

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        api, _, _, graphs_ws = _build_api(settings, tmp_path)
        runtime = LocalMCPRuntime(api, port=port)
        try:
            runtime.start()
            endpoint = runtime.endpoint

            async def call_over_http():
                from mcp.client.streamable_http import streamable_http_client

                async with streamable_http_client(endpoint) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        state = await session.call_tool("get_application_state", {})
                        return len(tools.tools), json.loads(state.content[0].text)

            tool_count, state = _run_async_pumping_qt(call_over_http)
            assert tool_count >= 60
            assert state["ok"] is True
            assert state["result"]["ready"] is True
        finally:
            runtime.stop()
            _cleanup_graphs(graphs_ws, api)
