"""Model analysis subpackage: multivariate analysis (PCA/NMF/CLS) and optical/spectroscopic calculators."""

from spectroview.model.analysis.m_cls import (
    CLSConfig,
    CLSReference,
    CLSResult,
    MCLS,
)
from spectroview.model.analysis.m_mva import (
    MMVA,
    MVAResultEntry,
    MapMVAState,
    NMFResult,
    PCAResult,
)
from spectroview.model.analysis.m_quick_calculators import (
    calc_penetration_depth,
    calc_spot_size,
    convert_absolute_units,
    convert_relative_units,
)

__all__ = [
    "CLSConfig",
    "CLSReference",
    "CLSResult",
    "MCLS",
    "MMVA",
    "MVAResultEntry",
    "MapMVAState",
    "NMFResult",
    "PCAResult",
    "calc_penetration_depth",
    "calc_spot_size",
    "convert_absolute_units",
    "convert_relative_units",
]
