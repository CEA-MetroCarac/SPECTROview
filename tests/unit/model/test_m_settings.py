"""Unit tests for model/m_settings.py - MSettings.

Relies on the session-wide _isolate_qsettings autouse fixture (tests/conftest.py)
so these round-trips never touch the real user registry/plist.
"""
import pytest
from PySide6.QtCore import QSettings

from spectroview.model.m_settings import (
    BUILTIN_PEAK_PROFILES,
    BUILTIN_PEAK_PROFILE_XAXIS,
    MSettings,
    resolve_peak_profile_xaxis,
)


class TestFitSettings:
    def test_defaults_when_unset(self, settings):
        data = settings.load_fit_settings()
        assert data["fit_negative"] is False
        assert data["max_ite"] == 200
        assert data["xtol"] == 1e-4
        assert data["coef_noise"] == 0.0

    def test_save_and_reload_round_trip(self, settings):
        settings.save_fit_settings({
            "fit_negative": True, "max_ite": 500, "xtol": 1e-6,
            "coef_noise": 2.5, "maxshift": 30.0,
        })
        reloaded = MSettings().load_fit_settings()
        assert reloaded["fit_negative"] is True
        assert reloaded["max_ite"] == 500
        assert reloaded["xtol"] == 1e-6
        assert reloaded["coef_noise"] == 2.5
        assert reloaded["maxshift"] == 30.0

    def test_save_is_visible_to_a_second_independent_instance(self, settings):
        settings.save_fit_settings({"max_ite": 777})
        other = MSettings()
        assert other.load_fit_settings()["max_ite"] == 777


class TestLastDirectory:
    def test_default_is_root(self, settings):
        assert settings.get_last_directory() == "/"

    def test_round_trip(self, settings, tmp_path):
        settings.set_last_directory(str(tmp_path))
        assert MSettings().get_last_directory() == str(tmp_path)


class TestWorkingFolder:
    """One user-configured root folder with 3 auto-created subfolders
    (fit_model/plot_recipe/plot_style), replacing the old separate
    "Fit model folder"/"Plot template folder" settings."""

    def test_defaults_to_empty_when_unset(self, settings):
        assert settings.get_working_folder() == ""

    def test_round_trip(self, settings, tmp_path):
        settings.set_working_folder(str(tmp_path))
        assert MSettings().get_working_folder() == str(tmp_path)

    def test_set_creates_all_three_subfolders(self, settings, tmp_path):
        working = tmp_path / "spectroview_data"
        settings.set_working_folder(str(working))
        assert (working / "fit_model").is_dir()
        assert (working / "peak_profile").is_dir()
        assert (working / "plot_recipe").is_dir()
        assert (working / "plot_style").is_dir()
        assert (working / "ai_chat_history").is_dir()
        assert (working / "skills").is_dir()
        assert (working / "stt_model").is_dir()
        assert (working / "template").is_dir()
        assert (working / "config.json").is_file()

    def test_derived_history_subfolder_getter(self, settings, tmp_path):
        settings.set_working_folder(str(tmp_path))
        assert settings.get_history_folder() == str(tmp_path / "ai_chat_history")
        assert settings.get_ai_history_folder() == str(tmp_path / "ai_chat_history")

    def test_history_folder_empty_when_unconfigured_and_no_legacy(self, settings):
        assert settings.get_history_folder() == ""
        assert settings.get_ai_history_folder() == ""

    def test_derived_subfolder_getters(self, settings, tmp_path):
        settings.set_working_folder(str(tmp_path))
        assert settings.get_fit_model_folder() == str(tmp_path / "fit_model")
        assert settings.get_peak_profile_folder() == str(tmp_path / "peak_profile")
        assert settings.get_plot_recipe_folder() == str(tmp_path / "plot_recipe")
        assert settings.get_plot_style_folder() == str(tmp_path / "plot_style")
        assert settings.get_skills_folder() == str(tmp_path / "skills")
        assert settings.get_stt_model_folder() == str(tmp_path / "stt_model")
        assert settings.get_template_folder() == str(tmp_path / "template")

    def test_derived_subfolder_getters_empty_when_unconfigured(self, settings):
        assert settings.get_fit_model_folder() == ""
        assert settings.get_peak_profile_folder() == ""
        assert settings.get_plot_recipe_folder() == ""
        assert settings.get_plot_style_folder() == ""
        assert settings.get_skills_folder() == ""
        assert settings.get_stt_model_folder() == ""
        assert settings.get_template_folder() == ""

    def test_stt_language_round_trip(self, settings):
        assert settings.get_stt_language() == "en"
        settings.set_stt_language("fr")
        assert MSettings().get_stt_language() == "fr"
        settings.set_stt_language("unsupported")
        assert MSettings().get_stt_language() == "en"

    def test_stt_silence_timeout_round_trip_and_clamp(self, settings):
        assert settings.get_stt_silence_timeout() == 0.8
        settings.set_stt_silence_timeout(1.4)
        assert MSettings().get_stt_silence_timeout() == 1.4
        settings.set_stt_silence_timeout(0.05)
        assert MSettings().get_stt_silence_timeout() == 0.3
        settings.set_stt_silence_timeout(9.9)
        assert MSettings().get_stt_silence_timeout() == 3.0

    def test_migrates_from_legacy_template_folder(self, settings, tmp_path):
        """One-time migration: an existing "template_folder" setting (from
        before this feature) seeds the new working_folder so it isn't
        orphaned -- this is also the regression case for the reported bug
        (a configured template_folder that appeared to do nothing)."""
        settings.settings.setValue("template_folder", str(tmp_path))

        assert MSettings().get_working_folder() == str(tmp_path)
        # The migration is persisted, not just computed on the fly.
        assert settings.settings.value("working_folder", "", str) == str(tmp_path)

    def test_migrates_from_legacy_model_folder_when_no_template_folder(self, settings, tmp_path):
        settings.settings.setValue("model_folder", str(tmp_path))
        assert MSettings().get_working_folder() == str(tmp_path)

    def test_legacy_template_folder_takes_priority_over_model_folder(self, settings, tmp_path):
        settings.settings.setValue("template_folder", str(tmp_path / "recipes"))
        settings.settings.setValue("model_folder", str(tmp_path / "models"))
        assert MSettings().get_working_folder() == str(tmp_path / "recipes")

    def test_explicit_working_folder_wins_over_legacy_settings(self, settings, tmp_path):
        settings.settings.setValue("template_folder", str(tmp_path / "old"))
        settings.set_working_folder(str(tmp_path / "new"))
        assert MSettings().get_working_folder() == str(tmp_path / "new")


class TestDefaultGraphStyle:
    """The user-chosen "Set as Default Style" baseline that new graphs
    start with (see VWorkspaceGraphs._apply_default_style_to_config()) --
    deliberately separate from "Reset to Default"
    (graph_style.default_style()), which always stays hardcoded/factory."""

    def test_defaults_to_empty_when_unset(self, settings):
        assert settings.get_default_graph_style() == {}

    def test_round_trip(self, settings):
        style = {"grid": True, "title_fontsize": 22, "color_palette": "viridis"}
        settings.set_default_graph_style(style)
        assert MSettings().get_default_graph_style() == style

    def test_round_trip_preserves_nested_values(self, settings):
        """Style dicts can contain nested containers (spines_visible dict,
        figure_margins list) -- must survive the JSON round trip intact."""
        style = {
            "spines_visible": {"top": False, "right": False, "bottom": True, "left": True},
            "figure_margins": [0.1, 0.15],
        }
        settings.set_default_graph_style(style)
        assert MSettings().get_default_graph_style() == style

    def test_clear_removes_it(self, settings):
        settings.set_default_graph_style({"grid": True})
        settings.clear_default_graph_style()
        assert MSettings().get_default_graph_style() == {}

    def test_corrupted_value_falls_back_to_empty(self, settings):
        """Defensive: a hand-edited or version-mismatched QSettings value
        that isn't valid JSON must not crash the app on load."""
        settings.settings.setValue("default_graph_style", "{not valid json")
        assert MSettings().get_default_graph_style() == {}


class TestUpdateChecker:
    def test_defaults(self, settings):
        assert settings.get_check_for_updates() is True
        assert settings.get_skipped_version() == ""
        assert settings.get_last_check_date() == ""

    def test_round_trip(self, settings):
        settings.set_check_for_updates(False)
        settings.set_skipped_version("26.0.0")
        settings.set_last_check_date("2026-01-01")
        other = MSettings()
        assert other.get_check_for_updates() is False
        assert other.get_skipped_version() == "26.0.0"
        assert other.get_last_check_date() == "2026-01-01"


class TestViewOptions:
    def test_defaults(self, settings):
        data = settings.load_view_options()
        assert data["theme"] == "Light Mode"
        assert data["xaxis"] == "Wavenumber (cm$^{-1}$)"
        assert data["legend"] is False
        assert data["legend_outside"] is False
        assert data["legend_colorbar"] is False
        assert data["colorbar_param"] == "Index"
        assert data["colorbar_label"] == ""
        assert data["bestfit"] is True
        assert data["bestfit_colorful"] is True
        assert data["fill_peak_area"] is True
        assert data["average_envelope"] is True
        assert data["color_palette"] == "DEFAULT_COLORS"
        assert data["max_legend_items"] == 15
        assert data["lw"] == 0.75

    def test_round_trip(self, settings):
        settings.save_view_options({
            "theme": "Light Mode",
            "grid": True,
            "fill_peak_area": False,
            "average_envelope": False,
            "legend_outside": True,
            "legend_colorbar": True,
            "colorbar_param": "25°C",
            "colorbar_label": "Temperature (°C)",
            "lw": 2.5,
            "color_palette": "plasma",
            "max_legend_items": 27,
        })
        reloaded = MSettings().load_view_options()
        assert reloaded["theme"] == "Light Mode"
        assert reloaded["grid"] is True
        assert reloaded["fill_peak_area"] is False
        assert reloaded["average_envelope"] is False
        assert reloaded["legend_outside"] is True
        assert reloaded["legend_colorbar"] is True
        assert reloaded["colorbar_param"] == "25°C"
        assert reloaded["colorbar_label"] == "Temperature (°C)"
        assert reloaded["lw"] == 2.5
        assert reloaded["color_palette"] == "plasma"
        assert reloaded["max_legend_items"] == 27

    def test_theme_normalization_and_gray_persistence(self, settings):
        settings.save_view_options({"theme": "Gray Mode"})
        assert MSettings().load_view_options()["theme"] == "Gray Mode"

        settings.save_view_options({"theme": "Gray"})
        assert MSettings().load_view_options()["theme"] == "Gray Mode"

        settings.save_view_options({"theme": "Soft Dark Mode"})
        assert MSettings().load_view_options()["theme"] == "Dark Mode"

        settings.save_view_options({"copy_fig_theme": "Gray Mode"})
        assert MSettings().load_view_options()["copy_fig_theme"] == "Gray Mode"

        settings.save_view_options({"copy_fig_theme": "Gray"})
        assert MSettings().load_view_options()["copy_fig_theme"] == "Gray Mode"

        settings.save_view_options({"copy_fig_theme": "Soft Dark Mode"})
        assert MSettings().load_view_options()["copy_fig_theme"] == "Light Mode"


class TestExportOptions:
    def test_defaults(self, settings):
        data = settings.load_export_options()
        assert data["format"] == "png"
        assert data["dpi"] == 300
        assert data["transparent"] is False
        assert data["theme"] == "Light Mode"

    def test_round_trip(self, settings):
        settings.save_export_options({
            "format": "svg", "dpi": 600, "transparent": True, "theme": "Dark Mode",
        })
        reloaded = MSettings().load_export_options()
        assert reloaded["format"] == "svg"
        assert reloaded["dpi"] == 600
        assert reloaded["transparent"] is True
        assert reloaded["theme"] == "Dark Mode"


class TestAiSettings:
    def test_round_trip_api_keys(self, settings):
        settings.save_ai_settings({"api_key_Anthropic": "sk-test-123", "history_folder": "/tmp/hist"})
        reloaded = MSettings().load_ai_settings()
        assert reloaded["api_key_Anthropic"] == "sk-test-123"
        assert reloaded["history_folder"] == "/tmp/hist"

    def test_round_trip_custom_provider(self, settings):
        settings.save_ai_settings({
            "custom_base_url": "https://llm.example.com/v1",
            "custom_models": "model-a, model-b",
        })
        reloaded = MSettings().load_ai_settings()
        assert reloaded["custom_base_url"] == "https://llm.example.com/v1"
        assert reloaded["custom_models"] == "model-a, model-b"

    def test_unknown_keys_are_ignored(self, settings):
        settings.save_ai_settings({"not_a_real_key": "value"})
        reloaded = MSettings().load_ai_settings()
        assert "not_a_real_key" not in reloaded


class TestPortableConfiguration:
    """Tests for export_config, import_config, and portable backup/restore across PCs."""

    def test_export_and_import_round_trip(self, settings, tmp_path):
        # Configure non-default settings
        settings.save_fit_settings({"max_ite": 432, "fit_negative": True})
        settings.save_view_options({"theme": "Light Mode", "lw": 2.5})
        settings.set_theme("light")
        settings.set_default_graph_style({"grid": True, "title_fontsize": 18})
        settings.save_ai_settings({"api_key_Custom": "my-custom-key", "custom_base_url": "https://api.test/v1"})

        export_path = str(tmp_path / "my_backup.json")
        saved_file = settings.export_config(export_path)
        assert saved_file == export_path
        assert (tmp_path / "my_backup.json").is_file()

        # Verify that secret API keys are NOT stored in the JSON backup
        with open(export_path, "r", encoding="utf-8") as f:
            backup_content = f.read()
        assert "my-custom-key" not in backup_content
        assert "api_key_Custom" not in backup_content
        assert "https://api.test/v1" in backup_content

        # Reset / mutate settings
        settings.save_fit_settings({"max_ite": 100, "fit_negative": False})
        settings.set_theme("dark")

        # Import backup
        success = settings.import_config(export_path)
        assert success is True

        # Verify restoration
        fit = settings.load_fit_settings()
        assert fit["max_ite"] == 432
        assert fit["fit_negative"] is True
        assert settings.get_theme() == "light"
        assert settings.get_default_graph_style() == {"grid": True, "title_fontsize": 18}
        ai = settings.load_ai_settings()
        assert ai["custom_base_url"] == "https://api.test/v1"

    def test_transfer_folder_to_new_pc_restores_everything(self, settings, tmp_path):
        """Simulate copying the working folder from PC A to PC B."""
        # 1. On PC A: User sets working folder and customizes settings
        pc_a_folder = tmp_path / "pc_a_working"
        settings.set_working_folder(str(pc_a_folder))
        settings.save_fit_settings({"max_ite": 888, "loss": "huber"})
        settings.save_ai_settings({"api_key_Gemini": "AIza-secret-123", "custom_base_url": "https://pc-a.local/v1"})
        # Working folder now has config.json, fit_model, plot_recipe, plot_style, ai_chat_history
        assert (pc_a_folder / "config.json").is_file()

        # Ensure API key is NOT written to config.json
        with open(pc_a_folder / "config.json", "r", encoding="utf-8") as f:
            cfg_text = f.read()
        assert "AIza-secret-123" not in cfg_text
        assert "api_key_Gemini" not in cfg_text
        assert "https://pc-a.local/v1" in cfg_text

        # 2. Simulate copying the whole folder to PC B at a completely different path
        import shutil
        pc_b_folder = tmp_path / "pc_b_transferred"
        shutil.copytree(pc_a_folder, pc_b_folder)

        # 3. On PC B: User opens fresh SPECTROview (represented by isolated settings)
        # and specifies the transferred folder as their Working Folder:
        fresh_settings = MSettings()
        # Clear settings to simulate fresh machine
        fresh_settings.save_fit_settings({"max_ite": 200, "loss": "linear"})
        fresh_settings.set_working_folder(str(pc_b_folder))

        # 4. Verify configuration is restored (excluding machine-local secrets)
        loaded_fit = fresh_settings.load_fit_settings()
        assert loaded_fit["max_ite"] == 888
        assert loaded_fit["loss"] == "huber"
        loaded_ai = fresh_settings.load_ai_settings()
        assert loaded_ai["custom_base_url"] == "https://pc-a.local/v1"

        # 5. Verify all subfolder getters now point to PC B's folder (not PC A)
        assert fresh_settings.get_working_folder() == str(pc_b_folder)
        assert fresh_settings.get_fit_model_folder() == str(pc_b_folder / "fit_model")
        assert fresh_settings.get_plot_recipe_folder() == str(pc_b_folder / "plot_recipe")
        assert fresh_settings.get_plot_style_folder() == str(pc_b_folder / "plot_style")
        assert fresh_settings.get_history_folder() == str(pc_b_folder / "ai_chat_history")
        assert fresh_settings.get_template_folder() == str(pc_b_folder / "template")


class TestLiveMapsViewOptions:
    def test_defaults_when_unset(self, settings):
        opts = settings.load_live_maps_view_options()
        assert opts["plot_theme"] == "Light Mode"
        assert opts["plot_style"] == "line"
        assert opts["line_width"] == 1.5
        assert opts["dot_size"] == 1.5
        assert opts["show_figure_label"] is False
        assert opts["show_grid"] is False
        assert opts["copy_fig_width"] == "5.5"
        assert opts["copy_fig_height"] == "4.0"
        assert opts["copy_fig_theme"] == "Light Mode"
        assert opts["custom_labels"] == {}
        assert opts["custom_colors"] == {}

    def test_save_and_reload_round_trip(self, settings):
        payload = {
            "plot_theme": "Dark Mode",
            "xscale": "log",
            "yscale": "log",
            "zscale": "log",
            "plot_style": "dot",
            "line_width": 2.4,
            "dot_size": 5.5,
            "text_fontsize": 14,
            "show_legend": True,
            "legend_loc": "outside right",
            "legend_ncol": 2,
            "legend_fontsize": 11,
            "show_figure_label": True,
            "show_grid": True,
            "share_y": True,
            "heatmap_smoothing": True,
            "show_colorbar": False,
            "copy_fig_width": "7.2",
            "copy_fig_height": "3.6",
            "copy_fig_theme": "Dark Mode",
            "custom_labels": {"red": "Peak A", "Line1": "Sample X"},
            "custom_colors": {"red": "#e11d48", "Line1": "#2563eb"},
        }
        settings.save_live_maps_view_options(payload)
        reloaded = MSettings().load_live_maps_view_options()
        assert reloaded == payload

    def test_config_export_and_import_preserves_live_maps_options(self, settings, tmp_path):
        settings.save_live_maps_view_options({
            "plot_theme": "Dark Mode",
            "plot_style": "line+dots",
            "line_width": 3.0,
            "show_grid": True,
            "custom_labels": {"blue": "Shift B"},
        })
        export_path = str(tmp_path / "live_maps_backup.json")
        assert settings.export_config(export_path) == export_path

        settings.save_live_maps_view_options({"plot_theme": "Light Mode", "line_width": 1.5, "show_grid": False})
        assert settings.import_config(export_path) is True

        restored = MSettings().load_live_maps_view_options()
        assert restored["plot_theme"] == "Dark Mode"
        assert restored["plot_style"] == "line+dots"
        assert restored["line_width"] == 3.0
        assert restored["show_grid"] is True
        assert restored["custom_labels"] == {"blue": "Shift B"}


class TestThemeSettings:
    def test_default_theme_is_modern_gray(self, settings):
        assert settings.get_theme() == "gray"
        assert MSettings().get_theme() == "gray"

        settings.settings.setValue("theme", "")
        assert settings.get_theme() == "gray"

        settings.settings.setValue("theme", "unknown_theme")
        assert settings.get_theme() == "gray"

    def test_modern_gray_persistence_and_alias_normalization(self, settings):
        settings.set_theme("gray")
        assert settings.get_theme() == "gray"
        assert MSettings().get_theme() == "gray"

        for alias in ("modern_gray", "grey", "modern_grey", "Modern_Gray"):
            settings.set_theme(alias)
            assert settings.get_theme() == "gray"

        settings.settings.setValue("theme", "modern_gray")
        assert settings.get_theme() == "gray"

    def test_modern_gray_config_export_and_import_round_trip(self, settings, tmp_path):
        settings.set_theme("gray")
        backup = str(tmp_path / "theme_backup.json")
        assert settings.export_config(backup) == backup

        settings.set_theme("light")
        assert settings.get_theme() == "light"

        assert settings.import_config(backup) is True
        assert settings.get_theme() == "gray"


class TestLanguageSettings:
    def test_default_language_is_en_and_normalizes_aliases(self, settings):
        assert settings.get_language() == "en"
        assert MSettings().get_language() == "en"

        settings.settings.setValue("language", "")
        assert settings.get_language() == "en"

        settings.settings.setValue("language", "xx_unsupported")
        assert settings.get_language() == "en"

        settings.set_language("fr-FR")
        assert settings.get_language() == "fr"
        assert MSettings().get_language() == "fr"

        for raw, expected in (("zh_CN", "zh"), ("de-DE", "de"), ("ru_RU", "ru")):
            settings.set_language(raw)
            assert settings.get_language() == expected
            assert MSettings().get_language() == expected

    def test_language_config_export_and_import_round_trip(self, settings, tmp_path):
        settings.set_language("fr")
        backup = str(tmp_path / "lang_backup.json")
        assert settings.export_config(backup) == backup

        settings.set_language("en")
        assert settings.get_language() == "en"

        assert settings.import_config(backup) is True
        assert settings.get_language() == "fr"


class TestPeakProfiles:
    def test_builtin_profiles_exist(self, settings):
        profiles = settings.get_all_peak_profiles()
        assert "Raman (cm⁻¹)" in profiles
        assert "PL (eV)" in profiles
        assert "PL (nm)" in profiles
        assert "XRD (°)" in profiles
        assert profiles["Raman (cm⁻¹)"] == BUILTIN_PEAK_PROFILES["Raman (cm⁻¹)"]

    def test_save_load_override_and_delete_user_profile(self, settings, tmp_path):
        import pytest

        with pytest.raises(ValueError):
            settings.save_peak_profile("NoFolder", 1.0, 0.1, 2.0)

        settings.set_working_folder(str(tmp_path))
        saved_path = settings.save_peak_profile("PL/eV:Custom*", 0.25, 0.002, 0.8, default_fwhm=0.04)
        assert saved_path.endswith(".json")
        assert (tmp_path / "peak_profile").is_dir()

        user_profiles = settings.load_user_peak_profiles()
        assert "PL/eV:Custom*" in user_profiles
        assert user_profiles["PL/eV:Custom*"] == {
            "maxshift": 0.25,
            "minfwhm": 0.002,
            "maxfwhm": 0.8,
            "default_fwhm": 0.04,
        }

        merged = settings.get_all_peak_profiles()
        assert "PL/eV:Custom*" in merged

        applied = settings.apply_peak_profile("PL (eV)")
        assert applied is not None
        assert applied["default_fwhm"] == 0.05
        assert settings.get_active_peak_profile_name() == "PL (eV)"
        assert settings.load_fit_settings()["default_fwhm"] == 0.05

        assert settings.delete_peak_profile("PL/eV:Custom*") is True
        assert "PL/eV:Custom*" not in settings.load_user_peak_profiles()
        assert settings.delete_peak_profile("NonExistent") is False

    def test_fit_settings_persists_peak_profile_name(self, settings):
        assert settings.load_fit_settings()["peak_profile"] == ""
        settings.save_fit_settings({"peak_profile": "PL (eV)", "maxshift": 0.1})
        reloaded = MSettings().load_fit_settings()
        assert reloaded["peak_profile"] == "PL (eV)"
        assert reloaded["maxshift"] == 0.1

    def test_builtin_peak_profile_xaxis_mapping_and_resolution(self):
        assert set(BUILTIN_PEAK_PROFILE_XAXIS.keys()) == set(BUILTIN_PEAK_PROFILES.keys())
        assert resolve_peak_profile_xaxis("Raman (cm⁻¹)") == "Wavenumber (cm$^{-1}$)"
        assert resolve_peak_profile_xaxis("PL (eV)") == "Emission energy (eV)"
        assert resolve_peak_profile_xaxis("PL (nm)") == "Wavelength (nm)"
        assert resolve_peak_profile_xaxis("XRD (°)") == r"$2\theta$ (°)"

        # User-saved profile name heuristics (priority order: keV & XPS before generic eV)
        assert resolve_peak_profile_xaxis("My_PL_eV") == "Emission energy (eV)"
        assert resolve_peak_profile_xaxis("XPS (eV)") == "Binding energy (eV)"
        assert resolve_peak_profile_xaxis("EDX (keV)") == "Energy (keV)"
        assert resolve_peak_profile_xaxis("Brillouin (GHz)") == "Frequency (GHz)"
        assert resolve_peak_profile_xaxis("TRPL (ns)") == "Time (ns)"
        assert resolve_peak_profile_xaxis("Si Raman (cm-1)") == "Wavenumber (cm$^{-1}$)"
        assert resolve_peak_profile_xaxis("Custom_nm") == "Wavelength (nm)"
        assert resolve_peak_profile_xaxis("XRD 2theta") == r"$2\theta$ (°)"

        # Unitless / empty / custom sentinel return None
        assert resolve_peak_profile_xaxis("") is None
        assert resolve_peak_profile_xaxis("__custom__") is None
        assert resolve_peak_profile_xaxis("MyLabPreset") is None

    def test_load_view_options_normalizes_legacy_wavenumber_xaxis(self, settings):
        settings.save_view_options({"xaxis": "Wavenumber (cm⁻¹)"})
        assert MSettings().load_view_options()["xaxis"] == "Wavenumber (cm$^{-1}$)"

    def test_apply_peak_profile_updates_view_xaxis_and_preserves_on_unitless(self, settings, tmp_path):
        settings.set_working_folder(str(tmp_path))
        settings.save_view_options({"xaxis": "Wavenumber (cm$^{-1}$)"})

        applied = settings.apply_peak_profile("PL (eV)")
        assert applied is not None
        assert settings.load_view_options()["xaxis"] == "Emission energy (eV)"

        # Unitless custom profile leaves current X-axis untouched
        settings.save_peak_profile("MyLabPreset", 1.0, 0.1, 10.0, default_fwhm=2.0)
        assert settings.apply_peak_profile("MyLabPreset") is not None
        assert settings.load_view_options()["xaxis"] == "Emission energy (eV)"

    def test_disabled_skills_round_trip_and_config_export(self, settings, tmp_path):
        assert settings.get_disabled_skills() == []
        assert settings.is_skill_enabled("demo-skill") is True

        settings.set_skill_enabled("demo-skill", False)
        settings.set_skill_enabled("other-skill", False)
        assert MSettings().get_disabled_skills() == ["demo-skill", "other-skill"]
        assert settings.is_skill_enabled("demo-skill") is False

        cfg_path = tmp_path / "cfg.json"
        settings.export_config(str(cfg_path))
        settings.set_skill_enabled("demo-skill", True)
        assert settings.is_skill_enabled("demo-skill") is True

        assert settings.import_config(str(cfg_path)) is True
        assert settings.is_skill_enabled("demo-skill") is False
        assert settings.is_skill_enabled("other-skill") is False


@pytest.fixture(scope="module")
def _module_scoped_settings():
    return MSettings()


class TestQSettingsScopeIsolation:
    def test_module_scoped_settings_is_isolated_from_function_settings(
        self, _module_scoped_settings, settings
    ):
        assert _module_scoped_settings.settings.format() == QSettings.IniFormat
        assert settings.settings.format() == QSettings.IniFormat
        assert _module_scoped_settings.get_theme() == "gray"
        assert _module_scoped_settings.get_working_folder() == ""

        _module_scoped_settings.set_theme("dark")
        assert _module_scoped_settings.get_theme() == "dark"
        assert settings.get_theme() == "gray"

        settings.set_theme("light")
        assert settings.get_theme() == "light"
        assert _module_scoped_settings.get_theme() == "dark"


class TestWelcomeState:
    def test_defaults_and_round_trip(self, settings):
        assert settings.get_onboarding_status() == "not_started"
        assert settings.get_onboarding_last_step() == 0
        assert settings.get_last_launched_version() == ""
        assert settings.get_last_seen_whats_new_version() == ""
        assert settings.get_show_whats_new_on_update() is True
        assert settings.has_existing_user_settings() is False

        settings.set_onboarding_status("in_progress")
        settings.set_onboarding_last_step(3)
        settings.set_last_launched_version("27.1.0")
        settings.set_last_seen_whats_new_version("27.1.0")
        settings.set_show_whats_new_on_update(False)

        other = MSettings()
        assert other.load_welcome_state() == {
            "onboarding_status": "in_progress",
            "onboarding_last_step": 3,
            "last_launched_version": "27.1.0",
            "last_seen_whats_new_version": "27.1.0",
            "show_whats_new_on_update": False,
        }
        assert other.has_existing_user_settings() is False

        other.set_theme("dark")
        assert other.has_existing_user_settings() is True

        other.reset_welcome_state()
        assert other.get_onboarding_status() == "not_started"
        assert other.get_last_launched_version() == ""

    def test_welcome_keys_excluded_from_portable_config_json(self, settings, tmp_path):
        settings.set_onboarding_status("completed")
        settings.set_last_launched_version("27.1.1")
        settings.set_last_seen_whats_new_version("27.1.1")
        settings.set_show_whats_new_on_update(False)

        cfg_path = tmp_path / "config.json"
        settings.export_config(str(cfg_path))
        payload = cfg_path.read_text(encoding="utf-8")
        assert "welcome" not in payload
        assert "onboarding_status" not in payload
        assert "last_launched_version" not in payload
        assert "last_seen_whats_new_version" not in payload

    def test_invalid_status_raises_value_error(self, settings):
        with pytest.raises(ValueError, match="Invalid onboarding status"):
            settings.set_onboarding_status("unknown")




