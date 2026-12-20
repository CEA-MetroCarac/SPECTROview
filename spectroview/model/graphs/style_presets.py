"""Built-in scientific plot style presets and unified color palette resolution.

Pure Python (zero Qt imports). Matplotlib colormap sampling happens lazily
inside :func:`resolve_series_colors` so startup import time is unaffected.
Every preset contains strictly keys from ``STYLE_FIELD_NAMES``, keeping
visual styling cleanly separated from scientific data, axis bindings, limits,
titles, and annotations.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from spectroview import DEFAULT_COLORS, PALETTE

# Curated discrete categorical & accessible color palettes
DISCRETE_PALETTES: Dict[str, List[str]] = {
    "default": list(DEFAULT_COLORS),
    "okabe_ito": [
        "#0072B2", "#E69F00", "#009E73", "#D55E00",
        "#CC79A7", "#56B4E9", "#F0E442", "#000000",
    ],
    "tol_bright": [
        "#4477AA", "#EE6677", "#228833", "#CCBB44",
        "#66CCEE", "#AA3377", "#BBBBBB",
    ],
    "tol_muted": [
        "#332288", "#88CCEE", "#44AA99", "#117733",
        "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499",
    ],
    "tab10": [
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
        "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
    ],
    "Set2": [
        "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3",
        "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3",
    ],
    "Dark2": [
        "#1B9E77", "#D95F02", "#7570B3", "#E7298A",
        "#66A61E", "#E6AB02", "#A6761D", "#666666",
    ],
    "high_contrast": [
        "#004488", "#DDAA33", "#BB5566", "#000000",
        "#009988", "#EE7733",
    ],
    "grayscale": [
        "#111111", "#444444", "#777777", "#999999",
        "#BBBBBB", "#333333",
    ],
    "publication_nature": [
        "#E64B35", "#4DBBD5", "#00A087", "#3C5488",
        "#F39B7F", "#8491B4", "#91D1C2", "#DC0000",
    ],
}

# Unified palette list exposed in UI combos and MCP discovery
ALL_PALETTES: List[str] = list(PALETTE) + [
    name for name in DISCRETE_PALETTES if name not in PALETTE
]

# Mapping discrete names to sensible continuous colormaps for spatial plots
_DISCRETE_TO_CMAP: Dict[str, str] = {
    "default": "viridis",
    "okabe_ito": "viridis",
    "tol_bright": "plasma",
    "tol_muted": "cividis",
    "tab10": "viridis",
    "Set2": "YlGnBu",
    "Dark2": "viridis",
    "high_contrast": "inferno",
    "grayscale": "gray",
    "publication_nature": "coolwarm",
}


def resolve_series_colors(color_palette: Optional[str], n_series: int) -> List[str]:
    """Return a list of ``max(1, n_series)`` hex/color strings for categorical/multi-series plots.

    Backward-compatibility invariant: ``None``, ``""``, ``"jet"``, and
    ``"default"`` resolve to ``DEFAULT_COLORS`` so existing non-spatial graphs
    keep their historical colors unchanged.
    """
    count = max(1, int(n_series))
    name = (color_palette or "").strip()

    if not name or name in ("jet", "default"):
        base = DEFAULT_COLORS
        return [base[i % len(base)] for i in range(count)]

    if name in DISCRETE_PALETTES:
        base = DISCRETE_PALETTES[name]
        return [base[i % len(base)] for i in range(count)]

    # Continuous Matplotlib colormap sampling (lazy import keeps startup fast)
    try:
        import matplotlib as mpl
        import matplotlib.colors as mcolors
        import numpy as np

        cmap = mpl.colormaps.get_cmap(name)
        if count == 1:
            stops = [0.5]
        else:
            stops = np.linspace(0.1, 0.9, count)
        return [mcolors.to_hex(cmap(float(s))) for s in stops]
    except (ValueError, KeyError, ImportError):
        base = DEFAULT_COLORS
        return [base[i % len(base)] for i in range(count)]


def resolve_colormap_name(color_palette: Optional[str], *, default: str = "viridis") -> str:
    """Resolve a continuous Matplotlib colormap name for spatial/heatmap/contour plots."""
    name = (color_palette or "").strip()
    if not name:
        return default
    if name in _DISCRETE_TO_CMAP:
        return _DISCRETE_TO_CMAP[name]
    try:
        import matplotlib as mpl

        mpl.colormaps.get_cmap(name)
        return name
    except (ValueError, KeyError, ImportError):
        return default


def _all_spines() -> Dict[str, bool]:
    return {"top": True, "right": True, "bottom": True, "left": True}


def _despined() -> Dict[str, bool]:
    return {"top": False, "right": False, "bottom": True, "left": True}


STYLE_PRESET_DESCRIPTIONS: Dict[str, str] = {
    "spectroview_light": "Default clean SPECTROview light analysis style.",
    "spectroview_dark": "SPECTROview dark theme with subtle dotted grid and Tol Bright palette.",
    "publication": "Journal-ready light style with inward ticks, minor ticks, and Nature-inspired colors.",
    "minimal": "Minimalist despined style with subtle grid, frameless legend, and Tol Muted palette.",
    "classic_scientific": "Traditional serif textbook/APS style with boxed inward ticks and Dark2 palette.",
    "presentation": "High-legibility slide style with large fonts, thick lines, and bright colors.",
    "high_contrast": "Accessibility-focused bold style with thick spines and high-contrast colors.",
    "grayscale": "Print-ready monochrome style with serif fonts and luminance-separated grays.",
    "colorblind_safe": "Colorblind-friendly Okabe-Ito palette with clean despined grid.",
    "dark_presentation": "High-legibility dark-background slide style with Okabe-Ito colors.",
}


BUILTIN_STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "spectroview_light": {
        "figure_theme": "light",
        "figure_facecolor": None,
        "color_palette": "default",
        "font_family": "DejaVu Sans",
        "title_fontsize": 12,
        "axis_label_fontsize": 12,
        "tick_label_fontsize": 9,
        "colorbar_fontsize": 10,
        "legend_fontsize": 9,
        "legend_frame": True,
        "legend_alpha": 0.7,
        "tick_direction": None,
        "axes_linewidth": None,
        "grid": False,
        "grid_linestyle": "--",
        "grid_alpha": 0.5,
        "grid_which": "major",
        "spines_visible": _all_spines(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": None,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 70,
        "scatter_edgecolor": "black",
    },
    "spectroview_dark": {
        "figure_theme": "dark",
        "figure_facecolor": None,
        "color_palette": "tol_bright",
        "font_family": "DejaVu Sans",
        "title_fontsize": 12,
        "axis_label_fontsize": 12,
        "tick_label_fontsize": 9,
        "colorbar_fontsize": 10,
        "legend_fontsize": 9,
        "legend_frame": True,
        "legend_alpha": 0.75,
        "tick_direction": None,
        "axes_linewidth": 1.0,
        "grid": True,
        "grid_linestyle": ":",
        "grid_alpha": 0.25,
        "grid_which": "major",
        "spines_visible": _all_spines(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": 1.8,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 70,
        "scatter_edgecolor": "#111111",
    },
    "publication": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "publication_nature",
        "font_family": "DejaVu Sans",
        "title_fontsize": 11,
        "axis_label_fontsize": 10,
        "tick_label_fontsize": 9,
        "colorbar_fontsize": 9,
        "legend_fontsize": 8,
        "legend_frame": False,
        "legend_alpha": 0.9,
        "tick_direction": "in",
        "axes_linewidth": 1.1,
        "grid": False,
        "grid_linestyle": ":",
        "grid_alpha": 0.25,
        "grid_which": "major",
        "spines_visible": _all_spines(),
        "minor_ticks_top": True,
        "minor_ticks_right": True,
        "line_width": 1.6,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 45,
        "scatter_edgecolor": "black",
    },
    "minimal": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "tol_muted",
        "font_family": "DejaVu Sans",
        "title_fontsize": 12,
        "axis_label_fontsize": 11,
        "tick_label_fontsize": 9,
        "colorbar_fontsize": 9,
        "legend_fontsize": 9,
        "legend_frame": False,
        "legend_alpha": 0.85,
        "tick_direction": "out",
        "axes_linewidth": 0.9,
        "grid": True,
        "grid_linestyle": "-",
        "grid_alpha": 0.2,
        "grid_which": "major",
        "spines_visible": _despined(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": 1.8,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 60,
        "scatter_edgecolor": "white",
    },
    "classic_scientific": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "Dark2",
        "font_family": "DejaVu Serif",
        "title_fontsize": 12,
        "axis_label_fontsize": 11,
        "tick_label_fontsize": 10,
        "colorbar_fontsize": 9,
        "legend_fontsize": 9,
        "legend_frame": True,
        "legend_alpha": 0.9,
        "tick_direction": "in",
        "axes_linewidth": 1.2,
        "grid": False,
        "grid_linestyle": "--",
        "grid_alpha": 0.3,
        "grid_which": "major",
        "spines_visible": _all_spines(),
        "minor_ticks_top": True,
        "minor_ticks_right": True,
        "line_width": 1.5,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 55,
        "scatter_edgecolor": "black",
    },
    "presentation": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "tol_bright",
        "font_family": "DejaVu Sans",
        "title_fontsize": 16,
        "axis_label_fontsize": 14,
        "tick_label_fontsize": 12,
        "colorbar_fontsize": 11,
        "legend_fontsize": 12,
        "legend_frame": False,
        "legend_alpha": 0.85,
        "tick_direction": "out",
        "axes_linewidth": 1.6,
        "grid": True,
        "grid_linestyle": "--",
        "grid_alpha": 0.3,
        "grid_which": "major",
        "spines_visible": _despined(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": 2.5,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 120,
        "scatter_edgecolor": "black",
    },
    "high_contrast": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "high_contrast",
        "font_family": "DejaVu Sans",
        "title_fontsize": 14,
        "axis_label_fontsize": 13,
        "tick_label_fontsize": 11,
        "colorbar_fontsize": 11,
        "legend_fontsize": 11,
        "legend_frame": True,
        "legend_alpha": 0.95,
        "tick_direction": "out",
        "axes_linewidth": 1.8,
        "grid": True,
        "grid_linestyle": ":",
        "grid_alpha": 0.45,
        "grid_which": "major",
        "spines_visible": _all_spines(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": 2.4,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 110,
        "scatter_edgecolor": "#000000",
    },
    "grayscale": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "grayscale",
        "font_family": "DejaVu Serif",
        "title_fontsize": 12,
        "axis_label_fontsize": 11,
        "tick_label_fontsize": 10,
        "colorbar_fontsize": 9,
        "legend_fontsize": 9,
        "legend_frame": True,
        "legend_alpha": 0.95,
        "tick_direction": "in",
        "axes_linewidth": 1.1,
        "grid": True,
        "grid_linestyle": ":",
        "grid_alpha": 0.3,
        "grid_which": "major",
        "spines_visible": _all_spines(),
        "minor_ticks_top": True,
        "minor_ticks_right": True,
        "line_width": 1.6,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 65,
        "scatter_edgecolor": "#000000",
    },
    "colorblind_safe": {
        "figure_theme": "light",
        "figure_facecolor": "#FFFFFF",
        "color_palette": "okabe_ito",
        "font_family": "DejaVu Sans",
        "title_fontsize": 12,
        "axis_label_fontsize": 11,
        "tick_label_fontsize": 10,
        "colorbar_fontsize": 10,
        "legend_fontsize": 10,
        "legend_frame": False,
        "legend_alpha": 0.85,
        "tick_direction": "out",
        "axes_linewidth": 1.1,
        "grid": True,
        "grid_linestyle": "--",
        "grid_alpha": 0.25,
        "grid_which": "major",
        "spines_visible": _despined(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": 2.0,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 80,
        "scatter_edgecolor": "black",
    },
    "dark_presentation": {
        "figure_theme": "dark",
        "figure_facecolor": None,
        "color_palette": "okabe_ito",
        "font_family": "DejaVu Sans",
        "title_fontsize": 16,
        "axis_label_fontsize": 14,
        "tick_label_fontsize": 12,
        "colorbar_fontsize": 11,
        "legend_fontsize": 12,
        "legend_frame": False,
        "legend_alpha": 0.8,
        "tick_direction": "out",
        "axes_linewidth": 1.5,
        "grid": True,
        "grid_linestyle": ":",
        "grid_alpha": 0.25,
        "grid_which": "major",
        "spines_visible": _despined(),
        "minor_ticks_top": False,
        "minor_ticks_right": False,
        "line_width": 2.5,
        "line_style": "-",
        "series_alpha": None,
        "scatter_size": 120,
        "scatter_edgecolor": "#111111",
    },
}

STYLE_PRESET_NAMES: tuple[str, ...] = tuple(BUILTIN_STYLE_PRESETS.keys())


def get_style_preset(name: str) -> Dict[str, Any]:
    """Return a deep copy of the named built-in style preset, raising ``KeyError`` if unknown."""
    if name not in BUILTIN_STYLE_PRESETS:
        valid = ", ".join(STYLE_PRESET_NAMES)
        raise KeyError(f"Unknown style_preset {name!r}; expected one of: {valid}.")
    return copy.deepcopy(BUILTIN_STYLE_PRESETS[name])


def list_style_presets() -> List[Dict[str, Any]]:
    """Return JSON-serializable metadata for every built-in style preset."""
    return [
        {
            "name": name,
            "description": STYLE_PRESET_DESCRIPTIONS.get(name, ""),
            "figure_theme": fields.get("figure_theme", "light"),
            "color_palette": fields.get("color_palette", "default"),
            "fields": copy.deepcopy(fields),
        }
        for name, fields in BUILTIN_STYLE_PRESETS.items()
    ]
