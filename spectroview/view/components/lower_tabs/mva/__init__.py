"""Multivariate Analysis (MVA) lower-tab view subpackage."""

from spectroview.view.components.lower_tabs.mva.v_cls_controls import VCLSControls
from spectroview.view.components.lower_tabs.mva.v_mva import VMVA
from spectroview.view.components.lower_tabs.mva.v_mva_options import (
    DEFAULT_MVA_VIEW_OPTIONS,
    MVAOptionsMenuMixin,
)
from spectroview.view.components.lower_tabs.mva.v_mva_plots import (
    MVAPlotMixin,
    _PlotTab,
)

__all__ = [
    "DEFAULT_MVA_VIEW_OPTIONS",
    "MVAOptionsMenuMixin",
    "MVAPlotMixin",
    "VCLSControls",
    "VMVA",
    "_PlotTab",
]
