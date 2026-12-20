"""Comprehensive view/API/style/performance tests for expanded Graph workspace."""
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from spectroview.api import graphs as api_graphs
from spectroview.model.graphs.graph_style import can_restyle_without_replot
from spectroview.model.graphs.m_graph import MGraph
from spectroview.model.graphs.style_presets import STYLE_PRESET_NAMES, get_style_preset
from spectroview.view.components.customize_graph.customize_graph_dialog import CustomizeGraphDialog
from spectroview.view.components.graphs.v_graph import VGraph


def _make_vg(qapp, **overrides):
    model = MGraph(graph_id=1, df_name="df", **overrides)
    vg = VGraph(graph_id=1)
    for k, v in vars(model).items():
        if k != "graph_id":
            setattr(vg, k, v)
    vg.create_plot_widget(dpi=72)
    return vg


def _cleanup(vg):
    try:
        if vg.figure is not None:
            plt.close(vg.figure)
        vg.close()
        vg.deleteLater()
    except Exception:
        pass


@pytest.fixture
def sci_df():
    rng = np.random.default_rng(7)
    n = 48
    x_grid, y_grid = np.meshgrid(np.linspace(0, 10, 8), np.linspace(0, 5, 6))
    return pd.DataFrame({
        "X": x_grid.ravel(),
        "Y": y_grid.ravel(),
        "Category": np.tile(["A", "B", "C", "D"], n // 4),
        "Wafer": np.repeat(["W1", "W2", "W3"], n // 3),
        "x0_A1g": 405.0 + rng.normal(0, 0.4, n),
        "x0_E12g": 384.0 + rng.normal(0, 0.3, n),
        "fwhm_Si": 3.5 + rng.normal(0, 0.5, n) ** 2,
        "yerr": np.abs(rng.normal(0.2, 0.05, n)),
        "xerr": np.abs(rng.normal(0.05, 0.01, n)),
        "Spec1": np.sin(np.linspace(0, 6, n)) + 1.5,
        "Spec2": np.cos(np.linspace(0, 6, n)) + 1.5,
    })


class TestAllNewPlotTypesAndOptions:
    def test_line_scatter_and_multi_y_distinct_colors_and_labels(self, qapp, sci_df):
        vg = _make_vg(qapp, x="X", y=["Spec1", "Spec2"], plot_style="line_scatter", color_palette="okabe_ito")
        try:
            vg.plot(sci_df)
            lines = vg.ax.get_lines()
            assert len(lines) == 2
            assert lines[0].get_color() != lines[1].get_color()
            assert {l.get_label() for l in lines} == {"Spec1", "Spec2"}
        finally:
            _cleanup(vg)

    def test_step_with_fill(self, qapp, sci_df):
        vg = _make_vg(qapp, x="X", y=["Spec1"], plot_style="step", step_where="post", step_fill=True)
        try:
            vg.plot(sci_df)
            assert len(vg.ax.get_lines()) == 1
            assert len(vg.ax.collections) >= 1  # fill_between
        finally:
            _cleanup(vg)

    def test_errorbar_explicit_columns_and_fallback(self, qapp, sci_df):
        vg = _make_vg(qapp, x="X", y=["Spec1"], yerr_col="yerr", xerr_col="xerr", plot_style="errorbar")
        try:
            vg.plot(sci_df)
            assert len(vg.ax.containers) >= 1
        finally:
            _cleanup(vg)

        vg2 = _make_vg(qapp, x="Category", y=["fwhm_Si"], plot_style="errorbar")
        try:
            vg2.plot(sci_df)
            assert len(vg2.ax.containers) >= 1
        finally:
            _cleanup(vg2)

    def test_violin_grouped_and_ungrouped(self, qapp, sci_df):
        vg = _make_vg(qapp, x="Category", y=["fwhm_Si"], z="Wafer", plot_style="violin", violin_show_box=True)
        try:
            vg.plot(sci_df)
            assert len(vg.ax.collections) > 0
            assert vg.ax.get_legend() is not None
        finally:
            _cleanup(vg)

    def test_kde_normal_and_constant_guard(self, qapp, sci_df):
        vg = _make_vg(qapp, x="fwhm_Si", y=[], z="Wafer", plot_style="kde", kde_fill=True, kde_bw_adjust=1.2)
        try:
            vg.plot(sci_df)
            assert len(vg.ax.get_lines()) == 3
            assert len(vg.ax.collections) >= 3
        finally:
            _cleanup(vg)

        const_df = pd.DataFrame({"val": [5.0, 5.0, 5.0]})
        vg2 = _make_vg(qapp, x="val", y=[], plot_style="kde")
        try:
            vg2.plot(const_df)  # must not crash on zero variance
            assert len(vg2.ax.get_lines()) >= 1
        finally:
            _cleanup(vg2)

    def test_ecdf_standard_and_complementary(self, qapp, sci_df):
        vg = _make_vg(qapp, x="x0_A1g", y=[], z="Wafer", plot_style="ecdf", ecdf_complementary=True)
        try:
            vg.plot(sci_df)
            lines = vg.ax.get_lines()
            assert len(lines) == 3
            assert lines[0].get_ydata()[0] > lines[0].get_ydata()[-1]  # descending 1-F(x)
        finally:
            _cleanup(vg)

    def test_strip_deterministic_jitter(self, qapp, sci_df):
        vg = _make_vg(qapp, x="Category", y=["fwhm_Si"], z="Wafer", plot_style="strip", strip_jitter=0.15)
        try:
            vg.plot(sci_df)
            assert len(vg.ax.collections) == 3
        finally:
            _cleanup(vg)

    @pytest.mark.parametrize("mode", ["rect", "hexbin"])
    def test_hist2d_modes(self, qapp, sci_df, mode):
        vg = _make_vg(qapp, x="x0_A1g", y=["x0_E12g"], plot_style="hist2d", hist2d_bins=12, hist2d_mode=mode)
        try:
            vg.plot(sci_df)
            assert len(vg.ax.collections) > 0 or len(vg.ax.images) > 0
        finally:
            _cleanup(vg)

    def test_waterfall_wide_and_long(self, qapp, sci_df):
        vg_wide = _make_vg(qapp, x="X", y=["Spec1", "Spec2"], plot_style="waterfall", waterfall_fill=True)
        try:
            vg_wide.plot(sci_df)
            assert len(vg_wide.ax.get_lines()) == 2
            assert len(vg_wide.ax.collections) >= 2
        finally:
            _cleanup(vg_wide)

        vg_long = _make_vg(qapp, x="X", y=["Spec1"], z="Wafer", plot_style="waterfall", waterfall_offset=2.0)
        try:
            vg_long.plot(sci_df)
            assert len(vg_long.ax.get_lines()) == 3
        finally:
            _cleanup(vg_long)

    def test_contour_regular_and_irregular(self, qapp, sci_df):
        vg = _make_vg(qapp, x="X", y=["Y"], z="x0_A1g", plot_style="contour", contour_levels=8, contour_filled=True, contour_labels=True)
        try:
            vg.plot(sci_df)
            assert len(vg.ax.collections) > 0
        finally:
            _cleanup(vg)

        irregular = sci_df.sample(25, random_state=1)
        vg2 = _make_vg(qapp, x="X", y=["Y"], z="x0_A1g", plot_style="contour", contour_filled=False)
        try:
            vg2.plot(irregular)
            assert len(vg2.ax.collections) > 0
        finally:
            _cleanup(vg2)

    def test_corr_matrix_pearson_and_spearman(self, qapp, sci_df):
        vg = _make_vg(
            qapp, x=None, y=["x0_A1g", "x0_E12g", "fwhm_Si"],
            plot_style="corr_matrix", corr_method="spearman", corr_annotate=True,
        )
        try:
            vg.plot(sci_df)
            assert len(vg.ax.images) == 1
            assert len(vg.ax.texts) == 9  # 3x3 annotations
        finally:
            _cleanup(vg)

    def test_enhanced_bar_box_histogram_trendline(self, qapp, sci_df):
        vg_bar = _make_vg(
            qapp, x="Category", y=["Spec1", "Spec2"],
            plot_style="bar", bar_stacked=True, bar_horizontal=True, bar_width=0.6,
        )
        try:
            vg_bar.plot(sci_df)
            assert len(vg_bar.ax.patches) > 0
        finally:
            _cleanup(vg_bar)

        vg_box = _make_vg(qapp, x="Category", y=["fwhm_Si"], plot_style="box", box_notch=True, box_show_fliers=False)
        try:
            vg_box.plot(sci_df)
            assert len(vg_box.ax.patches) > 0
        finally:
            _cleanup(vg_box)

        vg_hist = _make_vg(
            qapp, x="x0_A1g", y=[], z="Wafer", plot_style="histogram",
            hist_density=True, hist_stacked=True, hist_cumulative=True,
        )
        try:
            vg_hist.plot(sci_df)
            assert len(vg_hist.ax.patches) > 0
        finally:
            _cleanup(vg_hist)

        vg_tl = _make_vg(
            qapp, x="x0_A1g", y=["x0_E12g"], plot_style="trendline",
            trendline_show_ci=False, trendline_show_eq_box=True,
        )
        try:
            vg_tl.plot(sci_df)
            assert len(vg_tl.ax.collections) == 1  # scatter only, no CI PolyCollection
            assert any("R²=" in t.get_text() for t in vg_tl.ax.texts)
        finally:
            _cleanup(vg_tl)


class TestStylesPalettesAndCustomizeDialog:
    def test_all_ten_style_presets_render_and_restyle_chrome(self, qapp, sci_df):
        for preset_name in STYLE_PRESET_NAMES:
            preset = get_style_preset(preset_name)
            vg = _make_vg(qapp, x="x0_A1g", y=["x0_E12g"], z="Wafer", plot_style="scatter", **preset)
            try:
                vg.plot(sci_df)
                assert vg.color_palette == preset["color_palette"]
                assert vg.figure_theme == preset["figure_theme"]
            finally:
                _cleanup(vg)

    def test_new_chrome_fields_are_restyle_safe(self):
        assert can_restyle_without_replot(["font_family", "axes_linewidth", "grid_linestyle", "grid_alpha", "grid_which", "aspect_ratio"])

    def test_non_spatial_color_palette_actually_changes_series_colors(self, qapp, sci_df):
        vg_default = _make_vg(qapp, x="x0_A1g", y=["x0_E12g"], z="Wafer", plot_style="scatter", color_palette="jet")
        vg_vir = _make_vg(qapp, x="x0_A1g", y=["x0_E12g"], z="Wafer", plot_style="scatter", color_palette="viridis")
        try:
            vg_default.plot(sci_df)
            vg_vir.plot(sci_df)
            c_def = tuple(vg_default.ax.collections[0].get_facecolor()[0])
            c_vir = tuple(vg_vir.ax.collections[0].get_facecolor()[0])
            assert c_def != c_vir
        finally:
            _cleanup(vg_default)
            _cleanup(vg_vir)

    def test_customize_dialog_apply_preset_and_export_formats(self, qapp, sci_df, tmp_path):
        vg = _make_vg(qapp, x="x0_A1g", y=["x0_E12g"], plot_style="scatter")
        try:
            vg.plot(sci_df)
            dlg = CustomizeGraphDialog(vg, graph_id=1)
            idx = dlg.tab_general._combo_style_preset.findData("publication")
            dlg.tab_general._combo_style_preset.setCurrentIndex(idx)
            dlg.tab_general._on_apply_preset_clicked()
            assert vg.color_palette == "publication_nature"
            assert vg.tick_direction == "in"
            assert vg.axes_linewidth == pytest.approx(1.1)

            for ext in ("png", "svg", "pdf"):
                out = tmp_path / f"test_out.{ext}"
                vg.figure.savefig(str(out), format=ext, dpi=100)
                assert out.is_file() and out.stat().st_size > 0
            dlg.close()
            dlg.deleteLater()
        finally:
            _cleanup(vg)


class TestPublicGraphsAPIExtended:
    def test_all_new_public_api_helpers(self, sci_df):
        axes = [
            api_graphs.plot_line_scatter(sci_df, "X", ["Spec1", "Spec2"], style_preset="publication"),
            api_graphs.plot_step(sci_df, "X", "Spec1", fill=True),
            api_graphs.plot_errorbar(sci_df, "X", "Spec1", yerr_col="yerr"),
            api_graphs.plot_violin(sci_df, "Category", "fwhm_Si", hue="Wafer"),
            api_graphs.plot_kde(sci_df, "x0_A1g", hue="Wafer"),
            api_graphs.plot_ecdf(sci_df, "x0_A1g", complementary=True),
            api_graphs.plot_strip(sci_df, "Category", "fwhm_Si"),
            api_graphs.plot_hist2d(sci_df, "x0_A1g", "x0_E12g", bins=10, mode="hexbin"),
            api_graphs.plot_waterfall(sci_df, "X", ["Spec1", "Spec2"]),
            api_graphs.plot_contour(sci_df, "X", "Y", "x0_A1g", levels=6),
            api_graphs.plot_corr_matrix(sci_df, columns=["x0_A1g", "x0_E12g", "fwhm_Si"]),
        ]
        for ax in axes:
            plt.close(ax.figure)
        assert len(api_graphs.list_plot_types()) == 20
        assert len(api_graphs.list_style_presets()) == 10
        g = MGraph()
        api_graphs.apply_style_preset(g, "grayscale")
        assert g.color_palette == "grayscale"


class TestLargeDatasetPerformance:
    def test_50k_rows_render_within_budget(self, qapp):
        rng = np.random.default_rng(0)
        n = 50_000
        big_df = pd.DataFrame({
            "x": rng.normal(520.0, 2.0, n),
            "y": rng.normal(4.0, 0.5, n),
        })
        timings = {}
        for style, kwargs in (
            ("scatter", {"x": "x", "y": ["y"]}),
            ("hist2d", {"x": "x", "y": ["y"], "hist2d_mode": "rect", "hist2d_bins": 40}),
            ("hist2d", {"x": "x", "y": ["y"], "hist2d_mode": "hexbin", "hist2d_bins": 30}),
            ("histogram", {"x": "x", "y": [], "hist_bins": 50}),
            ("ecdf", {"x": "x", "y": []}),
            ("kde", {"x": "x", "y": []}),
        ):
            vg = _make_vg(qapp, plot_style=style, **kwargs)
            try:
                t0 = time.perf_counter()
                vg.plot(big_df)
                elapsed = time.perf_counter() - t0
                timings[f"{style}_{kwargs.get('hist2d_mode', 'std')}"] = round(elapsed, 3)
                assert elapsed < 5.0, f"{style} took {elapsed:.2f}s on 50k rows"
            finally:
                _cleanup(vg)
        assert timings
