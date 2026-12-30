"""Lower tabs package: Fit Model Builder, Peak Table, Fit Results, Multivariate Analysis (MVA), and More."""

from spectroview.view.components.lower_tabs.mva import (
    DEFAULT_MVA_VIEW_OPTIONS,
    MVAOptionsMenuMixin,
    MVAPlotMixin,
    VCLSControls,
    VMVA,
    _PlotTab,
)
from spectroview.view.components.lower_tabs.v_fit_model_builder import VFitModelBuilder
from spectroview.view.components.lower_tabs.v_fit_results import VFitResults
from spectroview.view.components.lower_tabs.v_moretab import VMoreTab
from spectroview.view.components.lower_tabs.v_peak_table import ROW_HEIGHT, VPeakTable

__all__ = [
    "DEFAULT_MVA_VIEW_OPTIONS",
    "ROW_HEIGHT",
    "MVAOptionsMenuMixin",
    "MVAPlotMixin",
    "VCLSControls",
    "VFitModelBuilder",
    "VFitResults",
    "VMVA",
    "VMoreTab",
    "VPeakTable",
    "_PlotTab",
]
