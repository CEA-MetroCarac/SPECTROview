"""Unit tests for plot_registry.py and style_presets.py (zero Qt imports)."""
import pytest

from spectroview import DEFAULT_COLORS, PALETTE, PLOT_STYLES
from spectroview.model.graphs.graph_style import STYLE_FIELD_NAMES
from spectroview.model.graphs.plot_registry import (
    PLOT_REGISTRY,
    can_render_with_axes,
    get_plot_spec,
    list_plot_specs,
    plot_capabilities_catalog,
    validate_plot_axes,
)
from spectroview.model.graphs.style_presets import (
    ALL_PALETTES,
    BUILTIN_STYLE_PRESETS,
    DISCRETE_PALETTES,
    STYLE_PRESET_NAMES,
    get_style_preset,
    list_style_presets,
    resolve_colormap_name,
    resolve_series_colors,
)


class TestPlotRegistry:
    def test_registry_matches_plot_styles_exactly(self):
        assert tuple(PLOT_REGISTRY.keys()) == tuple(PLOT_STYLES)
        assert len(PLOT_REGISTRY) == 20

    def test_list_plot_specs_filters_by_category(self):
        all_specs = list_plot_specs()
        assert len(all_specs) == 20
        spatial = list_plot_specs("spatial")
        assert {s.name for s in spatial} == {"wafer", "2Dmap", "contour"}
        stat = list_plot_specs("statistical")
        assert {"box", "histogram", "violin", "kde", "ecdf", "strip", "hist2d"} == {s.name for s in stat}

    def test_get_plot_spec_unknown_raises_keyerror(self):
        with pytest.raises(KeyError, match="Unsupported plot_style"):
            get_plot_spec("does_not_exist")

    def test_can_render_with_axes_unary_and_matrix_and_spatial(self):
        assert can_render_with_axes("histogram", "x0", [], None) is True
        assert can_render_with_axes("kde", "x0", None, None) is True
        assert can_render_with_axes("ecdf", "x0", [], None) is True
        assert can_render_with_axes("corr_matrix", None, [], None) is True
        assert can_render_with_axes("point", None, ["y"], None) is False
        assert can_render_with_axes("scatter", "x0", [], None) is False
        # Spatial without z still returns True so renderer raises KeyError (legacy contract)
        assert can_render_with_axes("wafer", "X", ["Y"], None) is True
        assert can_render_with_axes("2Dmap", "X", ["Y"], None) is True

    def test_validate_plot_axes_positive_and_negative_cases(self):
        cols = ["X", "Y", "Z", "x0_Si", "fwhm_Si", "err_y", "err_x"]
        assert validate_plot_axes("histogram", cols, x="x0_Si") == []
        assert validate_plot_axes("kde", cols, x="x0_Si") == []
        assert validate_plot_axes("ecdf", cols, x="x0_Si") == []
        assert validate_plot_axes("corr_matrix", cols) == []
        assert validate_plot_axes("contour", cols, x="X", y="Y", z="Z") == []
        assert validate_plot_axes("errorbar", cols, x="X", y="Y", yerr_col="err_y", xerr_col="err_x") == []

        assert any("requires 'z'" in e for e in validate_plot_axes("wafer", cols, x="X", y="Y"))
        assert any("requires 'z'" in e for e in validate_plot_axes("contour", cols, x="X", y="Y"))
        assert any("requires 'y'" in e for e in validate_plot_axes("line", cols, x="X"))
        assert any("requires 'x'" in e for e in validate_plot_axes("violin", cols, y="Y"))
        assert any("Unknown yerr_col" in e for e in validate_plot_axes("errorbar", cols, x="X", y="Y", yerr_col="missing"))
        assert any("Unsupported plot_style" in e for e in validate_plot_axes("bogus", cols, x="X", y="Y"))

    def test_plot_capabilities_catalog_all_and_filtered(self):
        full = plot_capabilities_catalog()
        assert len(full["plot_types"]) == 20
        assert "spectroscopy" in full["categories"]
        one = plot_capabilities_catalog("waterfall")
        assert len(one["plot_types"]) == 1
        assert one["plot_types"][0]["name"] == "waterfall"


class TestStylePresetsAndPalettes:
    def test_ten_presets_strictly_use_style_field_names(self):
        assert len(BUILTIN_STYLE_PRESETS) == 10
        style_set = set(STYLE_FIELD_NAMES)
        for name, fields in BUILTIN_STYLE_PRESETS.items():
            leaked = set(fields.keys()) - style_set
            assert leaked == set(), f"Preset {name!r} leaked non-style fields: {leaked}"

    def test_get_style_preset_returns_deep_copy(self):
        p1 = get_style_preset("publication")
        p1["spines_visible"]["top"] = False
        p2 = get_style_preset("publication")
        assert p2["spines_visible"]["top"] is True

    def test_get_style_preset_unknown_raises_keyerror(self):
        with pytest.raises(KeyError, match="Unknown style_preset"):
            get_style_preset("nope")

    def test_list_style_presets_has_metadata(self):
        items = list_style_presets()
        assert [i["name"] for i in items] == list(STYLE_PRESET_NAMES)
        assert all(i["description"] and isinstance(i["fields"], dict) for i in items)

    def test_resolve_series_colors_backward_compat_and_palettes(self):
        # Default / jet preserve DEFAULT_COLORS on non-spatial plots
        assert resolve_series_colors(None, 3) == DEFAULT_COLORS[:3]
        assert resolve_series_colors("jet", 3) == DEFAULT_COLORS[:3]
        assert resolve_series_colors("default", 3) == DEFAULT_COLORS[:3]

        # Discrete accessible palettes
        assert resolve_series_colors("okabe_ito", 4) == DISCRETE_PALETTES["okabe_ito"][:4]
        assert resolve_series_colors("grayscale", 3) == DISCRETE_PALETTES["grayscale"][:3]
        assert resolve_series_colors("high_contrast", 2) == DISCRETE_PALETTES["high_contrast"][:2]
        assert resolve_series_colors("publication_nature", 3) == DISCRETE_PALETTES["publication_nature"][:3]

        # Continuous colormaps sampled to distinct hex colors
        vir = resolve_series_colors("viridis", 4)
        assert len(vir) == 4 and len(set(vir)) == 4
        assert vir[0].startswith("#")
        assert vir != DEFAULT_COLORS[:4]

        # Unknown palette safely falls back to DEFAULT_COLORS
        assert resolve_series_colors("no_such_cmap_xyz", 2) == DEFAULT_COLORS[:2]

    def test_resolve_colormap_name_and_all_palettes(self):
        assert resolve_colormap_name("grayscale") == "gray"
        assert resolve_colormap_name("okabe_ito") == "viridis"
        assert resolve_colormap_name("plasma") == "plasma"
        assert resolve_colormap_name("unknown_xyz", default="cividis") == "cividis"
        for p in PALETTE:
            assert p in ALL_PALETTES
        for p in DISCRETE_PALETTES:
            assert p in ALL_PALETTES
