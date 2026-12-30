# tests/unit/view/test_customize_graph_two_panel.py
"""Unit tests for the redesigned two-panel CustomizeGraphDialog with search and 7 modular tabs."""

import pytest

from spectroview.model.graphs.m_graph import MGraph
from spectroview.view.components.customize_graph.customize_graph_dialog import (
    CustomizeGraphDialog,
)
from spectroview.view.components.graphs.v_graph import VGraph

_active_test_widgets = []


@pytest.fixture(autouse=True)
def _cleanup_test_widgets():
    yield
    while _active_test_widgets:
        w = _active_test_widgets.pop()
        try:
            if hasattr(w, "figure") and w.figure is not None:
                w.figure.clear()
            w.close()
            w.deleteLater()
        except Exception:
            pass


def _make_graph(qapp, excel_df, plot_style="scatter"):
    model = MGraph(graph_id=1, df_name="sheet1", x="x0_Si", y=["ampli_Si"], z="Quadrant", plot_style=plot_style)
    vg = VGraph(graph_id=1)
    for key, value in vars(model).items():
        if key != "graph_id":
            setattr(vg, key, value)
    vg.create_plot_widget(dpi=72)
    vg.plot(excel_df)
    _active_test_widgets.append(vg)
    return vg


class TestCustomizeGraphTwoPanelUI:
    """Tests covering the new Settings-like two-panel layout, navigation, and proxy."""

    def test_sidebar_initializes_with_seven_categories(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)
        assert dialog._nav_list.count() == 7
        assert dialog._stack.count() == 7

        expected_titles = [
            "General & Typography",
            "Axes & Limits",
            "Ticks & Spines",
            "Legend & Series",
            "Plot Style & Fitting",
            "Annotations",
            "Secondary & Inset Axes",
        ]
        actual_titles = [dialog._nav_list.item(i).text() for i in range(7)]
        assert actual_titles == expected_titles

    def test_navigation_row_change_switches_stacked_widget(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        # Switch to Axes & Limits (index 1)
        dialog._nav_list.setCurrentRow(1)
        assert dialog._stack.currentIndex() == 1
        assert dialog._content_title.text() == "Axes & Limits"

        # Switch to Annotations (index 5)
        dialog._nav_list.setCurrentRow(5)
        assert dialog._stack.currentIndex() == 5
        assert dialog._content_title.text() == "Annotations"

        # Switch to Secondary & Inset Axes (index 6)
        dialog._nav_list.setCurrentRow(6)
        assert dialog._stack.currentIndex() == 6
        assert dialog._content_title.text() == "Secondary & Inset Axes"

    def test_select_section_shortcuts(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        dialog.select_section("ticks")
        assert dialog._stack.currentWidget() is dialog.tab_ticks_spines

        dialog.select_section("secondary")
        assert dialog._stack.currentWidget() is dialog.tab_secondary_inset

        dialog.select_section("legend")
        assert dialog._stack.currentWidget() is dialog.tab_legend

        dialog.select_section("fitting")
        assert dialog._stack.currentWidget() is dialog.tab_plot_styles

        dialog.select_section("annotations")
        assert dialog._stack.currentWidget() is dialog.tab_annotations

        dialog.select_section("general")
        assert dialog._stack.currentWidget() is dialog.tab_general

    def test_tabs_compatibility_proxy(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        assert dialog.tabs.count() == 7
        assert dialog.tabs.tabText(0) == "General & Typography"
        assert dialog.tabs.widget(0) is dialog.tab_general

        dialog.tabs.setCurrentIndex(2)
        assert dialog._stack.currentIndex() == 2
        assert dialog.tabs.currentIndex() == 2
        assert dialog.tabs.currentWidget() is dialog.tab_ticks_spines


class TestGlobalSearchAndFiltering:
    """Tests covering real-time search filtering across all categories and in-page highlighting."""

    def test_search_filters_navigation_list(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        # Search for "broken" -> should only match Axes & Limits (index 1)
        dialog._search_edit.setText("broken")
        assert not dialog._nav_list.item(1).isHidden()
        assert dialog._nav_list.item(0).isHidden()
        assert dialog._nav_list.item(2).isHidden()
        assert dialog._nav_list.item(5).isHidden()
        assert dialog._stack.currentIndex() == 1

        # Search for "arrow" -> matches Annotations (index 5)
        dialog._search_edit.setText("arrow")
        assert not dialog._nav_list.item(5).isHidden()
        assert dialog._nav_list.item(1).isHidden()
        assert dialog._stack.currentIndex() == 5

        # Clear search -> all visible
        dialog._search_edit.setText("")
        for i in range(7):
            assert not dialog._nav_list.item(i).isHidden()

    def test_search_keywords_cover_all_categories(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        queries_to_expected_index = [
            ("typography", 0),  # General & Typography
            ("symlog", 1),      # Axes & Limits
            ("spines", 2),      # Ticks & Spines
            ("palette", 3),     # Legend & Series
            ("trendline", 4),   # Plot Style & Fitting
            ("callout", 5),     # Annotations
            ("twin", 6),        # Secondary & Inset Axes
        ]

        for query, expected_idx in queries_to_expected_index:
            dialog._search_edit.setText(query)
            assert not dialog._nav_list.item(expected_idx).isHidden(), f"Query '{query}' did not match index {expected_idx}"

    def test_in_page_groupbox_highlighting(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df)
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        # Tab General
        dialog.tab_general.highlight_search("theme")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_general.grp_display.styleSheet()
        dialog.tab_general.highlight_search("")
        assert dialog.tab_general.grp_display.styleSheet() == ""

        # Tab Axes Limits
        dialog.tab_axes_limits.highlight_search("broken")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_axes_limits.grp_break.styleSheet()
        dialog.tab_axes_limits.highlight_search("")
        assert dialog.tab_axes_limits.grp_break.styleSheet() == ""

        # Tab Ticks Spines
        dialog.tab_ticks_spines.highlight_search("minor")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_ticks_spines.grp_minor.styleSheet()
        dialog.tab_ticks_spines.highlight_search("")
        assert dialog.tab_ticks_spines.grp_minor.styleSheet() == ""

        # Tab Secondary Inset
        dialog.tab_secondary_inset.highlight_search("inset")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_secondary_inset.inset_group.styleSheet()
        dialog.tab_secondary_inset.highlight_search("")
        assert dialog.tab_secondary_inset.inset_group.styleSheet() == ""

        # Tab Legend
        dialog.tab_legend.highlight_search("marker")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_legend.grp_markers.styleSheet()
        dialog.tab_legend.highlight_search("")
        assert dialog.tab_legend.grp_markers.styleSheet() == ""

        # Tab Plot Styles
        dialog.tab_plot_styles.highlight_search("error")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_plot_styles.grp_error_bars.styleSheet()
        dialog.tab_plot_styles.highlight_search("")
        assert dialog.tab_plot_styles.grp_error_bars.styleSheet() == ""

        # Tab Annotations
        dialog.tab_annotations.highlight_search("arrow")
        assert "border: 1.5px solid #3B82F6" in dialog.tab_annotations.grp_add.styleSheet()
        dialog.tab_annotations.highlight_search("")
        assert dialog.tab_annotations.grp_add.styleSheet() == ""


class TestUnifiedErrorBarsAndOptions:
    """Tests covering unified error bar options and style settings."""

    def test_error_bars_in_plot_styles_tab(self, qapp, excel_df):
        vg = _make_graph(qapp, excel_df, plot_style="bar")
        dialog = CustomizeGraphDialog(vg, graph_id=1)

        tab = dialog.tab_plot_styles
        assert tab.grp_error_bars.isVisibleTo(tab) is True
        assert tab._cb_error_bar.isVisibleTo(tab) is True

        tab._cb_error_bar.setChecked(True)
        idx = tab.cbb_error_bar_type.findData("sem")
        tab.cbb_error_bar_type.setCurrentIndex(idx)
        tab.spin_error_bar_capsize.setValue(5.5)

        dialog.apply_all()

        assert vg.show_bar_plot_error_bar is True
        assert vg.bar_error_bar_type == "sem"
        assert vg.error_bar_capsize == 5.5

    def test_2dmap_smoothing_checkbox_enabled_only_for_2dmap_and_applies(self, qapp, excel_df):
        import pandas as pd

        vg_scatter = _make_graph(qapp, excel_df, plot_style="scatter")
        dlg_scatter = CustomizeGraphDialog(vg_scatter, graph_id=1)
        assert not dlg_scatter.tab_plot_styles._cb_heatmap_smoothing.isEnabled()

        wafer_model = MGraph(graph_id=3, df_name="sheet1", x="X", y=["Y"], z="ampli_Si", plot_style="wafer")
        vg_wafer = VGraph(graph_id=3)
        for key, value in vars(wafer_model).items():
            if key != "graph_id":
                setattr(vg_wafer, key, value)
        vg_wafer.create_plot_widget(dpi=72)
        vg_wafer.plot(excel_df)
        _active_test_widgets.append(vg_wafer)
        dlg_wafer = CustomizeGraphDialog(vg_wafer, graph_id=3)
        assert not dlg_wafer.tab_plot_styles._cb_heatmap_smoothing.isEnabled()

        df_2d = pd.DataFrame({
            "X": [0.0, 1.0, 0.0, 1.0],
            "Y": [0.0, 0.0, 1.0, 1.0],
            "Z": [10.0, 20.0, 30.0, 40.0],
        })
        model = MGraph(graph_id=2, df_name="grid", x="X", y=["Y"], z="Z", plot_style="2Dmap")
        vg_2d = VGraph(graph_id=2)
        for key, value in vars(model).items():
            if key != "graph_id":
                setattr(vg_2d, key, value)
        vg_2d.create_plot_widget(dpi=72)
        vg_2d.plot(df_2d)
        _active_test_widgets.append(vg_2d)

        dlg_2d = CustomizeGraphDialog(vg_2d, graph_id=2)
        tab = dlg_2d.tab_plot_styles
        assert tab._cb_heatmap_smoothing.isEnabled()
        assert not tab._cb_heatmap_smoothing.isChecked()
        assert vg_2d.ax.images[0].get_interpolation() == "none"

        tab._cb_heatmap_smoothing.setChecked(True)
        dlg_2d.apply_all()

        assert vg_2d.heatmap_smoothing is True
        assert vg_2d.ax.images[0].get_interpolation() == "bilinear"

        dlg_2d._search_edit.setText("smoothing")
        assert not dlg_2d._nav_list.item(4).isHidden()
        assert "border: 1.5px solid #3B82F6" in tab.grp_style_options.styleSheet()


class TestAnnotationsTrAndDialogButtons:
    """Regression tests for annotation text/callout tr() formatting and dialog OK button."""

    def test_annotations_text_and_callout_load_switch_and_cancel_without_error(self, qapp, excel_df):
        from spectroview.i18n import set_language

        set_language("en", persist=False)
        vg1 = _make_graph(qapp, excel_df, plot_style="scatter")
        vg1.annotations = [
            {"id": "t1", "type": "text", "x": 514.5, "y": 55990.6, "text": "Annotation"},
            {"id": "c1", "type": "callout", "x": 515.0, "y": 1000.0, "tx": 516.0, "ty": 2000.0, "text": "Peak"},
        ]
        vg2 = _make_graph(qapp, excel_df, plot_style="scatter")
        vg2.graph_id = 2

        dialog = CustomizeGraphDialog(vg1, graph_id=1)
        try:
            items = [
                dialog.tab_annotations.annotation_list.item(i).text()
                for i in range(dialog.tab_annotations.annotation_list.count())
            ]
            assert 'Text "Annotation" @ (514.5, 55990.6)' in items
            assert 'Callout "Peak" @ (515.0, 1000.0)' in items

            dialog.switch_graph(vg2, graph_id=2)
            assert dialog.tab_annotations.annotation_list.count() == 0

            dialog.switch_graph(vg1, graph_id=1)
            assert dialog.tab_annotations.annotation_list.count() == 2

            dialog.cancel_all()
            assert dialog.tab_annotations.annotation_list.count() == 2
        finally:
            dialog.close()
            dialog.deleteLater()

    def test_load_examples_graphs_new_open_graph_25_and_switch_all(self, qapp):
        from pathlib import Path
        from spectroview.view.workspaces.graphs.v_workspace_graphs import VWorkspaceGraphs

        graphs_file = Path(__file__).resolve().parents[3] / "examples" / "graphs_NEW.graphs"
        ws = VWorkspaceGraphs()
        try:
            ws.load_workspace(str(graphs_file))
            assert 25 in ws.graph_widgets

            ws._show_or_switch_customize_dialog(25)
            dlg = ws._customize_dialog
            assert dlg is not None
            texts = [
                dlg.tab_annotations.annotation_list.item(i).text()
                for i in range(dlg.tab_annotations.annotation_list.count())
            ]
            assert any('Text "Annotation"' in t for t in texts)

            for gid in sorted(ws.graph_widgets.keys()):
                ws._show_or_switch_customize_dialog(gid)
                assert dlg.graph_id == gid
        finally:
            if getattr(ws, "_customize_dialog", None) is not None:
                ws._customize_dialog.close()
                ws._customize_dialog.deleteLater()
            ws.close()
            ws.deleteLater()

    def test_bottom_buttons_order_i18n_accept_all_and_no_duplicate_commit(self, qapp, excel_df):
        from PySide6.QtWidgets import QDialog, QPushButton
        from spectroview.i18n import set_language

        set_language("en", persist=False)
        vg = _make_graph(qapp, excel_df, plot_style="scatter")
        dialog = CustomizeGraphDialog(vg, graph_id=1)
        received = []
        vg.properties_changed.connect(lambda gid, props: received.append((gid, props)))

        try:
            buttons = [
                dialog.btn_cancel,
                dialog.btn_apply,
                dialog.btn_ok,
            ]
            assert all(isinstance(b, QPushButton) for b in buttons)
            assert [b.text() for b in buttons] == ["Cancel", "Apply", "OK"]

            # Verify live localization across languages
            set_language("zh", persist=False)
            assert [b.text() for b in buttons] == ["取消", "应用", "确定"]
            set_language("ru", persist=False)
            assert [b.text() for b in buttons] == ["Отмена", "Применить", "ОК"]
            set_language("en", persist=False)
            assert [b.text() for b in buttons] == ["Cancel", "Apply", "OK"]

            # Pending edit + OK applies once and closes the dialog
            dialog.show()
            assert dialog.isVisible() is True
            dialog.tab_general._spin_title_fontsize.setValue(24)
            dialog.btn_ok.click()
            assert vg.title_fontsize == 24
            assert len(received) == 1
            assert dialog.isVisible() is False
            assert dialog.result() == QDialog.Accepted

            # Apply followed immediately by OK must not emit a duplicate commit
            received.clear()
            dialog.show()
            dialog.tab_general._spin_title_fontsize.setValue(26)
            dialog.btn_apply.click()
            assert len(received) == 1
            assert dialog.isVisible() is True

            dialog.btn_ok.click()
            assert len(received) == 1
            assert dialog.isVisible() is False
            assert dialog.result() == QDialog.Accepted
        finally:
            set_language("en", persist=False)
            dialog.close()
            dialog.deleteLater()

    def test_reopen_same_graph_refreshes_tabs_after_ok_close(self, qapp, excel_df):
        from spectroview.view.workspaces.graphs.v_workspace_graphs import VWorkspaceGraphs

        ws = VWorkspaceGraphs()
        try:
            ws.vm.dataframes["sheet1"] = excel_df
            model = ws.vm.create_graph({
                "df_name": "sheet1",
                "x": "x0_Si",
                "y": ["ampli_Si"],
                "z": "Quadrant",
                "plot_style": "scatter",
            })
            ws._build_graph_widget(model, excel_df, lambda e: None)
            gid = model.graph_id
            gw = ws.graph_widgets[gid][0]

            ws._show_or_switch_customize_dialog(gid)
            dlg = ws._customize_dialog
            assert dlg.isVisible() is True
            original_size = gw.title_fontsize

            # Close via OK without edits
            dlg.btn_ok.click()
            assert dlg.isVisible() is False

            # External mutation while dialog is hidden
            gw.title_fontsize = original_size + 7

            # Reopening the singleton on the same graph must refresh controls & baseline
            ws._show_or_switch_customize_dialog(gid)
            assert dlg.isVisible() is True
            assert dlg.tab_general._spin_title_fontsize.value() == original_size + 7
            assert dlg._original_snapshot["title_fontsize"] == original_size + 7
        finally:
            if getattr(ws, "_customize_dialog", None) is not None:
                ws._customize_dialog.close()
                ws._customize_dialog.deleteLater()
            ws.close()
            ws.deleteLater()

