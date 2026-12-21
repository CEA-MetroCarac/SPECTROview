"""Graph plotting, filtering, export, and style/recipe dialog components."""

from spectroview.view.components.graphs.graph_commit import diff, snapshot
from spectroview.view.components.graphs.v_data_filter import VDataFilter
from spectroview.view.components.graphs.v_export_dialog import (
    VBatchExportDialog,
    VExportDialog,
    VFigureExportDialog,
    export_with_theme_override,
    gw_display_name,
)
from spectroview.view.components.graphs.v_graph import VGraph
from spectroview.view.components.graphs.v_graph_annotations import GraphAnnotationMixin
from spectroview.view.components.graphs.v_graph_axes import GraphAxesStyleMixin
from spectroview.view.components.graphs.v_graph_breaks import GraphBreakInsetMixin
from spectroview.view.components.graphs.v_graph_canvas import (
    _DebouncedFigureCanvas,
    _FastNavigationToolbar,
)
from spectroview.view.components.graphs.v_multipanel_dialog import (
    VMultiPanelDialog,
    panel_label,
    suggest_grid,
)
from spectroview.view.components.graphs.v_plot_recipe_dialog import VPlotRecipeDialog
from spectroview.view.components.graphs.v_plot_renderer import PlotRenderer, WaferPlot
from spectroview.view.components.graphs.v_plot_scientific import ScientificPlotMixin
from spectroview.view.components.graphs.v_plot_spatial import SpatialPlotMixin
from spectroview.view.components.graphs.v_plot_statistical import StatisticalPlotMixin
from spectroview.view.components.graphs.v_style_template_dialog import (
    VStyleTemplateDialog,
)

__all__ = [
    "GraphAnnotationMixin",
    "GraphAxesStyleMixin",
    "GraphBreakInsetMixin",
    "PlotRenderer",
    "ScientificPlotMixin",
    "SpatialPlotMixin",
    "StatisticalPlotMixin",
    "VBatchExportDialog",
    "VDataFilter",
    "VExportDialog",
    "VFigureExportDialog",
    "VGraph",
    "VMultiPanelDialog",
    "VPlotRecipeDialog",
    "VStyleTemplateDialog",
    "WaferPlot",
    "_DebouncedFigureCanvas",
    "_FastNavigationToolbar",
    "diff",
    "export_with_theme_override",
    "gw_display_name",
    "panel_label",
    "snapshot",
    "suggest_grid",
]
