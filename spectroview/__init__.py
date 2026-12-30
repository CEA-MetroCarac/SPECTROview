
import os
import sys
from pathlib import Path

# The app uses PySide6 throughout, but superqt (used for QLabeledDoubleRangeSlider)
os.environ.setdefault("QT_API", "pyside6")

from spectroview.model.system.m_macos_font_patch import apply_macos_font_cache_fix
apply_macos_font_cache_fix()

VERSION = "27.1.1"

try:
    from ._build_info import BUILD_NUMBER
except ImportError:
    BUILD_NUMBER = "Dev"


TEXT_EXPIRE = (
    "The current SPECTROview version has expired. Checkout the SPECTROview's "
    "Github page (cf. About) to update newest version."
)

DOCS_BASE_URL = "https://cea-metrocarac.github.io/SPECTROview/"
DOCS_LANGUAGES = ("en", "fr", "de", "ru", "zh")


def docs_url(path: str = "", lang: str = "en") -> str:
    """Return the localized online documentation URL for ``lang`` and ``path``."""
    clean_path = path.lstrip("/")
    if lang in DOCS_LANGUAGES and lang != "en":
        return f"{DOCS_BASE_URL}{lang}/{clean_path}"
    return f"{DOCS_BASE_URL}{clean_path}"

# Predefined axis labels for autocomplete
AXIS_LABELS = [
    "Si peak position (cm$^{-1}$)",
    "Si peak FWHM (cm$^{-1}$)",
    "Si peak intensity (a.u.)", 
    r"Stress $\sigma_{yy}$ (MPa)", 
    r"Strain $\epsilon_{xx}$ (%)",
]

PEAK_MODELS = [
    "Lorentzian", "Gaussian", "PseudoVoigt",
    "GaussianAsym", "LorentzianAsym", "Fano",
    "DecaySingleExp", "DecayBiExp"
]

PALETTE = [
    'jet', 'viridis', 'plasma', 'magma',
    'cividis', 'cool', 'hot', 'YlGnBu', 'YlOrRd', 'seismic', 'bwr', 'Spectral',
    'inferno', 'turbo', 'coolwarm', 'RdBu_r', 'PiYG',
]

PLOT_STYLES = [
    'point', 'scatter', 'box', 'bar',
    'line', 'trendline', 'histogram', 'wafer', '2Dmap',
    'line_scatter', 'step', 'errorbar', 'violin', 'kde', 'ecdf', 'strip', 'hist2d',
    'waterfall', 'contour', 'corr_matrix',
]

DEFAULT_COLORS = [
    '#E31A1C', '#33A02C', '#FF7F00', '#1F78B4', '#6A3D9A',
    '#FB9A99', '#B2DF8A', '#FDBF6F', '#A6CEE3', '#CAB2D6',
    '#B15928', '#E6AB02', '#00A6D6', '#F564E3', '#7F7F7F',
    '#1B9E77', '#D95F02', '#7570B3', '#E7298A', '#66A61E',
]

MARKERS = [
    'o', 's', 'D', '^', '*', 'x', '+', 'v', '<', '>',
    'p', 'h', 'H', '|', '_', 'P', 'X',
    '1', '2', '3', '4', '5', '6', '7', '8'
]

DEFAULT_MARKERS = ['o'] * len(MARKERS)

X_AXIS_UNIT = [
    'Wavenumber (cm$^{-1}$)',
    'Wavelength (nm)',
    'Emission energy (eV)',
    'Binding energy (eV)',
    'Energy (keV)',
    'Frequency (GHz)',
    r'$2\theta$ (°)',
    'Time (ns)',
]

Y_AXIS_UNIT = [
    'Intensity (a.u.)',
    'Intensity (a.u./s)',
]
 
# 🔑 PyInstaller-safe resource path helper
def resource_path(relative_path: str) -> str:
    """
    Return absolute path to resource.
    Works in development and in PyInstaller onefile/onedir.
    """
    if hasattr(sys, "_MEIPASS"):
        # PyInstaller extracts files here
        base_path = Path(sys._MEIPASS)
    else:
        # Project root (one level ABOVE spectroview/)
        base_path = Path(__file__).resolve().parent.parent

    return str(base_path / relative_path)


# 📁 Resource paths 
RESOURCES_DIR = resource_path("spectroview/resources")

ICON_DIR = resource_path("spectroview/resources/icons")
PLOT_POLICY = resource_path("spectroview/resources/plotpolicy.mplstyle")
PLOT_POLICY_LIGHT = resource_path("spectroview/resources/plotpolicy_light.mplstyle")
PLOT_POLICY_GRAY = resource_path("spectroview/resources/plotpolicy_gray.mplstyle")
PLOT_POLICY_DARK = resource_path("spectroview/resources/plotpolicy_dark.mplstyle")

UI_FILE = resource_path("spectroview/config/gui/gui.ui")
LOGO_APPLI = resource_path("spectroview/resources/icons/logo_spectroview.png")
LOGO_APPLI_ICO = resource_path("spectroview/resources/icons/logo_spectroview.ico")


def get_app_icon():
    """Return the application QIcon with multi-resolution support (.ico and .png)."""
    from PySide6.QtGui import QIcon, QPixmap

    ico_path = Path(LOGO_APPLI_ICO)
    png_path = Path(LOGO_APPLI)

    icon = QIcon()
    if ico_path.is_file():
        icon = QIcon(str(ico_path))
    if png_path.is_file():
        icon.addFile(str(png_path))

    if not icon.isNull():
        return icon

    # Fallback: 1×1 transparent pixmap so callers always get a valid QIcon
    return QIcon(QPixmap(1, 1))
