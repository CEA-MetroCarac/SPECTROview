"""Single source of truth for SPECTROview Graph workspace plot type metadata.

Pure Python (zero Qt or Matplotlib imports) so Model, ViewModel, View, Public
API, Application Service, and MCP discovery tools all share one authoritative
registry without duplicating plot-style lists or axis validation logic.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from spectroview import PLOT_STYLES


@dataclass(frozen=True)
class PlotTypeSpec:
    """Declarative specification for a supported Graph workspace plot type."""

    name: str
    label: str
    category: str  # standard | statistical | spectroscopy | spatial | multivariate
    description: str
    requires_x: bool = True
    requires_y: bool = True
    requires_z: bool = False
    supports_hue: bool = True
    supports_multi_y: bool = False
    supports_colormap: bool = False
    supports_markers: bool = False
    supports_lines: bool = False
    supports_error_bars: bool = False
    supports_twin_axes: bool = False
    hide_xy_limits: bool = False
    x_axis_kind: str = "auto"  # numeric | categorical | spatial | auto
    y_axis_kind: str = "auto"  # numeric | spatial | auto
    default_ylabel: Optional[str] = None
    option_fields: tuple[str, ...] = ()
    limitations: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary of this plot type."""
        data = asdict(self)
        data["option_fields"] = list(self.option_fields)
        return data


_SPECS: tuple[PlotTypeSpec, ...] = (
    PlotTypeSpec(
        name="point",
        label="Point",
        category="standard",
        description="Statistical point plot with mean/center markers and optional error bars (CI95/SD/SEM).",
        supports_multi_y=True,
        supports_markers=True,
        supports_error_bars=True,
        supports_twin_axes=True,
        x_axis_kind="categorical",
        option_fields=(
            "join_for_point_plot", "dodge_point_plot",
            "error_bar_type", "error_bar_capsize",
            "scatter_size", "scatter_edgecolor", "scatter_marker", "unify_marker_style",
        ),
        limitations="Treats X as categorical by default unless x_as_numeric=True.",
    ),
    PlotTypeSpec(
        name="scatter",
        label="Scatter",
        category="standard",
        description="Individual (X, Y) observations with optional categorical color grouping (Z) or multi-Y series.",
        supports_multi_y=True,
        supports_markers=True,
        supports_twin_axes=True,
        x_axis_kind="auto",
        option_fields=(
            "dodge_scatter_plot", "scatter_size", "scatter_edgecolor",
            "scatter_marker", "unify_marker_style", "series_alpha",
        ),
        limitations="Heavy overplotting above ~50k points; prefer hist2d for very large datasets.",
    ),
    PlotTypeSpec(
        name="box",
        label="Box",
        category="statistical",
        description="Box-and-whisker distribution summary grouped by X category and optional Z hue.",
        supports_hue=True,
        x_axis_kind="categorical",
        option_fields=("box_notch", "box_show_fliers", "series_alpha"),
        limitations="Displays one Y column per plot.",
    ),
    PlotTypeSpec(
        name="bar",
        label="Bar",
        category="standard",
        description="Grouped, stacked, vertical, or horizontal bar chart with optional statistical error bars.",
        supports_multi_y=True,
        supports_error_bars=True,
        x_axis_kind="categorical",
        option_fields=(
            "show_bar_plot_error_bar", "bar_error_bar_type", "error_bar_capsize",
            "bar_stacked", "bar_horizontal", "bar_width", "series_alpha",
        ),
        limitations="Categorical X axis by default.",
    ),
    PlotTypeSpec(
        name="line",
        label="Line",
        category="standard",
        description="Connected line plot supporting multiple Y series, Z hue grouping, and optional error bands/bars.",
        supports_multi_y=True,
        supports_lines=True,
        supports_error_bars=True,
        supports_twin_axes=True,
        x_axis_kind="auto",
        option_fields=(
            "line_width", "line_style", "series_alpha",
            "error_bar_type", "error_bar_capsize",
        ),
        limitations="Sorts by X when intelligent sorting is enabled.",
    ),
    PlotTypeSpec(
        name="trendline",
        label="Trendline",
        category="spectroscopy",
        description="Scatter plot overlaid with polynomial regression fit, optional anchor, 95% CI band, and equation box.",
        supports_multi_y=True,
        supports_markers=True,
        supports_lines=True,
        x_axis_kind="auto",
        option_fields=(
            "trendline_order", "show_trendline_eq", "trendline_show_ci",
            "trendline_show_eq_box", "trendline_anchor_enabled",
            "trendline_anchor_origin", "trendline_anchor_x", "trendline_anchor_y",
            "scatter_size", "scatter_edgecolor", "scatter_marker", "line_width", "line_style",
        ),
        limitations="Requires numeric X values and non-empty data.",
    ),
    PlotTypeSpec(
        name="histogram",
        label="Histogram",
        category="statistical",
        description="Univariate distribution histogram of X with optional hue grouping, KDE, step, density, stacking, or CDF.",
        requires_y=False,
        supports_hue=True,
        x_axis_kind="auto",
        y_axis_kind="numeric",
        default_ylabel="Frequency",
        option_fields=(
            "hist_bins", "hist_kde", "hist_step",
            "hist_density", "hist_stacked", "hist_cumulative", "series_alpha",
        ),
        limitations="Univariate on X; Y is ignored.",
    ),
    PlotTypeSpec(
        name="wafer",
        label="Wafer",
        category="spatial",
        description="Semiconductor wafer spatial heatmap with optional summary statistics.",
        requires_z=True,
        supports_hue=False,
        supports_colormap=True,
        hide_xy_limits=True,
        x_axis_kind="spatial",
        y_axis_kind="spatial",
        option_fields=(
            "wafer_size", "wafer_stats", "color_palette",
            "colormap_norm", "colormap_center", "colorbar_fontsize",
        ),
        limitations="Circular wafer geometry in millimetres; X/Y limits are auto-managed.",
    ),
    PlotTypeSpec(
        name="2Dmap",
        label="2D Map",
        category="spatial",
        description="Regular 2D heatmap pivoted over unique (X, Y) coordinates colored by Z.",
        requires_z=True,
        supports_hue=False,
        supports_colormap=True,
        hide_xy_limits=True,
        x_axis_kind="spatial",
        y_axis_kind="spatial",
        option_fields=(
            "color_palette", "colormap_norm", "colormap_center", "colorbar_fontsize",
            "heatmap_smoothing",
        ),
        limitations="Requires unique (X, Y) coordinate pairs; use contour for scattered/irregular data.",
    ),
    PlotTypeSpec(
        name="line_scatter",
        label="Line + Scatter",
        category="standard",
        description="Combined connected line and data-point markers for discrete series and calibration curves.",
        supports_multi_y=True,
        supports_markers=True,
        supports_lines=True,
        supports_twin_axes=True,
        x_axis_kind="auto",
        option_fields=(
            "line_width", "line_style", "scatter_size", "scatter_edgecolor",
            "scatter_marker", "series_alpha", "unify_marker_style",
        ),
        limitations="Best suited for series under ~5,000 points.",
    ),
    PlotTypeSpec(
        name="step",
        label="Step",
        category="standard",
        description="Piecewise-constant step plot (binned spectra, thresholds, timing/state transitions).",
        supports_multi_y=True,
        supports_lines=True,
        supports_twin_axes=True,
        x_axis_kind="auto",
        option_fields=("step_where", "step_fill", "line_width", "line_style", "series_alpha"),
        limitations="Works best with ordered numeric X coordinates.",
    ),
    PlotTypeSpec(
        name="errorbar",
        label="Error Bar",
        category="standard",
        description="Data series with explicit yerr/xerr columns or aggregated SD/SEM/CI95 uncertainty bars.",
        supports_multi_y=True,
        supports_markers=True,
        supports_lines=True,
        supports_error_bars=True,
        supports_twin_axes=True,
        x_axis_kind="auto",
        option_fields=(
            "yerr_col", "xerr_col", "errorbar_connect",
            "error_bar_type", "error_bar_capsize",
            "line_width", "line_style", "scatter_size", "scatter_marker", "series_alpha",
        ),
        limitations="Explicit yerr_col/xerr_col columns must be numeric.",
    ),
    PlotTypeSpec(
        name="violin",
        label="Violin",
        category="statistical",
        description="Kernel-smoothed distribution violins across X categories with optional Z hue and inner quartiles.",
        supports_hue=True,
        x_axis_kind="categorical",
        option_fields=("violin_show_box", "series_alpha"),
        limitations="Groups with fewer than 2 distinct observations are skipped.",
    ),
    PlotTypeSpec(
        name="kde",
        label="Density (KDE)",
        category="statistical",
        description="Smooth univariate kernel density estimate of X with optional hue grouping and area fill.",
        requires_y=False,
        supports_hue=True,
        supports_lines=True,
        x_axis_kind="auto",
        y_axis_kind="numeric",
        default_ylabel="Density",
        option_fields=("kde_fill", "kde_bw_adjust", "line_width", "line_style", "series_alpha"),
        limitations="Univariate on X; constant or single-point groups render a fallback marker line.",
    ),
    PlotTypeSpec(
        name="ecdf",
        label="ECDF",
        category="statistical",
        description="Exact, bin-free empirical cumulative distribution function of X (optional complementary 1 - F(x)).",
        requires_y=False,
        supports_hue=True,
        supports_lines=True,
        x_axis_kind="auto",
        y_axis_kind="numeric",
        default_ylabel="Cumulative Probability",
        option_fields=("ecdf_complementary", "line_width", "line_style", "series_alpha"),
        limitations="Univariate on X; Y is ignored.",
    ),
    PlotTypeSpec(
        name="strip",
        label="Strip",
        category="statistical",
        description="Categorical observation strip plot with deterministic horizontal jitter and optional Z hue dodging.",
        supports_hue=True,
        supports_markers=True,
        x_axis_kind="categorical",
        option_fields=("strip_jitter", "scatter_size", "scatter_edgecolor", "scatter_marker", "series_alpha"),
        limitations="Very dense categories may overplot; consider violin for large group counts.",
    ),
    PlotTypeSpec(
        name="hist2d",
        label="2D Histogram",
        category="statistical",
        description="High-density 2D rectangular histogram or hexbin plot for large bivariate (X, Y) datasets.",
        supports_hue=False,
        supports_colormap=True,
        x_axis_kind="auto",
        y_axis_kind="numeric",
        option_fields=(
            "hist2d_bins", "hist2d_mode", "color_palette",
            "colormap_norm", "colormap_center", "colorbar_fontsize",
        ),
        limitations="Requires numeric X and Y columns.",
    ),
    PlotTypeSpec(
        name="waterfall",
        label="Waterfall",
        category="spectroscopy",
        description="Vertically stacked/offset spectral curves from either wide multi-Y columns or long Z-grouped data.",
        supports_hue=True,
        supports_multi_y=True,
        supports_lines=True,
        x_axis_kind="auto",
        option_fields=("waterfall_offset", "waterfall_fill", "line_width", "line_style", "series_alpha"),
        limitations="Uniform vertical offset is applied in Y units (0.0 computes an automatic offset).",
    ),
    PlotTypeSpec(
        name="contour",
        label="Contour",
        category="spatial",
        description="Filled or line contour map supporting both regular grids and irregular scattered (X, Y, Z) points.",
        requires_z=True,
        supports_hue=False,
        supports_colormap=True,
        x_axis_kind="auto",
        y_axis_kind="auto",
        option_fields=(
            "contour_levels", "contour_filled", "contour_labels",
            "color_palette", "colormap_norm", "colormap_center", "colorbar_fontsize",
        ),
        limitations="Irregular triangulation requires at least 3 non-collinear (X, Y) points.",
    ),
    PlotTypeSpec(
        name="corr_matrix",
        label="Correlation Matrix",
        category="multivariate",
        description="Annotated correlation heatmap (Pearson/Spearman/Kendall) across selected Y columns or all numeric columns.",
        requires_x=False,
        requires_y=False,
        supports_hue=False,
        supports_multi_y=True,
        supports_colormap=True,
        hide_xy_limits=True,
        x_axis_kind="spatial",
        y_axis_kind="spatial",
        option_fields=(
            "corr_method", "corr_annotate", "color_palette",
            "colormap_norm", "colormap_center", "colorbar_fontsize",
        ),
        limitations="Requires at least 2 numeric columns; cell text annotations are hidden above 20 columns.",
    ),
)

PLOT_REGISTRY: Dict[str, PlotTypeSpec] = {spec.name: spec for spec in _SPECS}

# Sanity check against spectroview.PLOT_STYLES at import time (pure list check)
assert tuple(PLOT_REGISTRY.keys()) == tuple(PLOT_STYLES), (
    "PLOT_REGISTRY must stay strictly synchronized with spectroview.PLOT_STYLES"
)


def get_plot_spec(plot_style: str) -> PlotTypeSpec:
    """Return the :class:`PlotTypeSpec` for *plot_style*, raising ``KeyError`` if unknown."""
    if plot_style not in PLOT_REGISTRY:
        valid = ", ".join(PLOT_STYLES)
        raise KeyError(f"Unsupported plot_style {plot_style!r}; expected one of: {valid}.")
    return PLOT_REGISTRY[plot_style]


def list_plot_specs(category: Optional[str] = None) -> List[PlotTypeSpec]:
    """Return registered plot specs in canonical order, optionally filtered by *category*."""
    if category is None:
        return list(_SPECS)
    return [spec for spec in _SPECS if spec.category == category]


def can_render_with_axes(plot_style: str, x: Any, y: Any, z: Any = None) -> bool:
    """Return True when the supplied X/Y bindings satisfy *plot_style*'s minimum render requirements.

    ``requires_z`` is intentionally NOT short-circuited here so spatial styles
    without ``z`` still reach their renderer and raise ``KeyError`` as tested by
    ``TestFailureModes``.
    """
    spec = PLOT_REGISTRY.get(plot_style)
    if spec is None:
        return bool(x is not None and y is not None)
    if spec.requires_x and not x:
        return False
    if spec.requires_y:
        if isinstance(y, (list, tuple)):
            if not y:
                return False
        elif not y:
            return False
    return True


def validate_plot_axes(
    plot_style: str,
    df_columns: Sequence[str],
    *,
    x: Optional[str] = None,
    y: Optional[Sequence[str] | str] = None,
    z: Optional[str] = None,
    yerr_col: Optional[str] = None,
    xerr_col: Optional[str] = None,
) -> List[str]:
    """Validate axis requirements and column existence for *plot_style*.

    Returns a list of actionable human-readable error strings (empty when valid).
    """
    errors: List[str] = []
    if plot_style not in PLOT_REGISTRY:
        errors.append(
            f"Unsupported plot_style {plot_style!r}. Valid styles: {', '.join(PLOT_STYLES)}."
        )
        return errors

    spec = PLOT_REGISTRY[plot_style]
    available = set(df_columns)

    y_list: List[str]
    if y is None:
        y_list = []
    elif isinstance(y, str):
        y_list = [y] if y else []
    else:
        y_list = [col for col in y if col]

    if spec.requires_x and not x:
        errors.append(f"Plot style '{plot_style}' requires 'x'.")
    if spec.requires_y and not y_list:
        errors.append(f"Plot style '{plot_style}' requires 'y'.")
    if spec.requires_z and not z:
        errors.append(f"Plot style '{plot_style}' requires 'z' (value/color column).")

    if x and x not in available:
        errors.append(f"Unknown X column '{x}'. Available columns: {', '.join(sorted(available))}.")
    for y_col in y_list:
        if y_col not in available:
            errors.append(f"Unknown Y column '{y_col}'. Available columns: {', '.join(sorted(available))}.")
    if z and z not in available:
        errors.append(f"Unknown Z column '{z}'. Available columns: {', '.join(sorted(available))}.")
    if yerr_col and yerr_col not in available:
        errors.append(f"Unknown yerr_col '{yerr_col}'. Available columns: {', '.join(sorted(available))}.")
    if xerr_col and xerr_col not in available:
        errors.append(f"Unknown xerr_col '{xerr_col}'. Available columns: {', '.join(sorted(available))}.")

    return errors


def plot_capabilities_catalog(plot_style: Optional[str] = None) -> Dict[str, Any]:
    """Return a JSON-serializable plot capabilities catalog for MCP and API discovery."""
    if plot_style is not None:
        spec = get_plot_spec(plot_style)
        return {
            "plot_types": [spec.to_dict()],
            "categories": [spec.category],
        }
    return {
        "plot_types": [spec.to_dict() for spec in _SPECS],
        "categories": sorted({spec.category for spec in _SPECS}),
    }
