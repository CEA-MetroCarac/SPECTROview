# spectroview/settings/m_settings.py
"""Model: persistent application settings stored in QSettings and portable JSON."""

from __future__ import annotations

import json
import os
import re
from typing import Optional

from PySide6.QtCore import QSettings


_DEFAULT_THEME = "gray"
_VALID_THEMES = ("dark", "gray", "light", "classic_dark", "classic_light")

BUILTIN_PEAK_PROFILES: dict[str, dict[str, float]] = {
    "Raman (cm⁻¹)": {"maxshift": 20.0, "minfwhm": 0.1, "maxfwhm": 200.0, "default_fwhm": 5.0},
    "PL (eV)": {"maxshift": 0.1, "minfwhm": 0.001, "maxfwhm": 0.5, "default_fwhm": 0.05},
    "PL (nm)": {"maxshift": 20.0, "minfwhm": 0.5, "maxfwhm": 150.0, "default_fwhm": 15.0},
    "XRD (°)": {"maxshift": 0.5, "minfwhm": 0.01, "maxfwhm": 5.0, "default_fwhm": 0.2},
}

_DEFAULT_VIEW_XAXIS = "Wavenumber (cm$^{-1}$)"

BUILTIN_PEAK_PROFILE_XAXIS: dict[str, str] = {
    "Raman (cm⁻¹)": "Wavenumber (cm$^{-1}$)",
    "PL (eV)": "Emission energy (eV)",
    "PL (nm)": "Wavelength (nm)",
    "XRD (°)": r"$2\theta$ (°)",
}

_PEAK_PROFILE_XAXIS_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            r"cm⁻¹",
            r"cm-1",
            r"cm\^-1",
            r"cm\^\{-1\}",
            r"cm\$-1\$",
            r"wavenumber",
            r"raman",
        ),
        "Wavenumber (cm$^{-1}$)",
    ),
    (
        (
            r"(?<![a-z0-9])kev(?![a-z0-9])",
            r"(?<![a-z0-9])(?:edx|eds)(?![a-z0-9])",
        ),
        "Energy (keV)",
    ),
    (
        (r"(?<![a-z0-9])(?:binding|xps)(?![a-z0-9])",),
        "Binding energy (eV)",
    ),
    (
        (
            r"(?<![a-z0-9])ev(?![a-z0-9])",
            r"(?<![a-z0-9])emission(?![a-z0-9])",
        ),
        "Emission energy (eV)",
    ),
    (
        (
            r"(?<![a-z0-9])nm(?![a-z0-9])",
            r"(?<![a-z0-9])wavelength(?![a-z0-9])",
        ),
        "Wavelength (nm)",
    ),
    (
        (
            r"(?<![a-z0-9])ghz(?![a-z0-9])",
            r"(?<![a-z0-9])(?:frequency|brillouin)(?![a-z0-9])",
        ),
        "Frequency (GHz)",
    ),
    (
        (
            r"°",
            r"2\s*(?:θ|theta)",
            r"(?<![a-z0-9])(?:xrd|deg|degrees?)(?![a-z0-9])",
        ),
        r"$2\theta$ (°)",
    ),
    (
        (
            r"(?<![a-z0-9])ns(?![a-z0-9])",
            r"(?<![a-z0-9])(?:trpl|lifetime)(?![a-z0-9])",
        ),
        "Time (ns)",
    ),
)


def _normalize_view_xaxis(xaxis: Optional[str]) -> str:
    """Normalize saved/legacy SpectraViewer X-axis labels to canonical itemData."""
    raw = str(xaxis or "").strip()
    if not raw or raw == "Wavenumber (cm⁻¹)":
        return _DEFAULT_VIEW_XAXIS
    return raw


def resolve_peak_profile_xaxis(profile_name: Optional[str]) -> Optional[str]:
    """Map a peak profile name to its matching canonical SpectraViewer X-axis unit."""
    clean = str(profile_name or "").strip()
    if not clean or clean == "__custom__":
        return None
    if clean in BUILTIN_PEAK_PROFILE_XAXIS:
        return BUILTIN_PEAK_PROFILE_XAXIS[clean]
    lower = clean.lower()
    for patterns, xaxis in _PEAK_PROFILE_XAXIS_PATTERNS:
        if any(re.search(pat, lower) for pat in patterns):
            return xaxis
    return None


def _fallback_default_fwhm(minfwhm: float, maxfwhm: float) -> float:
    """Return 5.0 when inside [minfwhm, maxfwhm], otherwise the interval midpoint."""
    if minfwhm <= 5.0 <= maxfwhm:
        return 5.0
    return round((minfwhm + maxfwhm) / 2.0, 6)


def _sanitize_profile_filename(name: str) -> str:
    """Map a user-defined peak profile name to a safe filename stem."""
    cleaned = str(name or "").strip().strip(".")
    for ch in '<>:"/\\|?*':
        cleaned = cleaned.replace(ch, "_")
    cleaned = cleaned.strip()
    return cleaned or "profile"


def _normalize_app_theme(theme: Optional[str]) -> str:
    """Normalize legacy/alias application theme names to canonical keys."""
    raw = str(theme or "").strip().lower()
    if not raw:
        return _DEFAULT_THEME
    if raw == "soft_dark":
        return "dark"
    if raw in ("modern_warm", "warm"):
        return "light"
    if raw in ("modern_gray", "grey", "modern_grey"):
        return "gray"
    if raw in _VALID_THEMES:
        return raw
    return _DEFAULT_THEME


def _normalize_view_plot_theme(theme: Optional[str]) -> str:
    """Normalize saved/alias SpectraViewer plot background names."""
    raw = str(theme or "").strip().lower()
    if raw in ("dark", "dark mode", "dark theme", "soft dark mode"):
        return "Dark Mode"
    if raw in (
        "gray",
        "gray mode",
        "gray theme",
        "grey",
        "grey mode",
        "modern_gray",
        "modern gray",
    ):
        return "Gray Mode"
    return "Light Mode"


LIVE_MAPS_VIEW_OPTION_DEFAULTS = {
    "plot_theme": "Light Mode",
    "xscale": "linear",
    "yscale": "linear",
    "zscale": "linear",
    "plot_style": "line",
    "line_width": 1.5,
    "dot_size": 1.5,
    "text_fontsize": 10,
    "show_legend": False,
    "legend_loc": "best",
    "legend_ncol": 1,
    "legend_fontsize": 8,
    "show_figure_label": False,
    "show_grid": False,
    "share_y": False,
    "heatmap_smoothing": False,
    "show_colorbar": True,
    "copy_fig_width": "5.5",
    "copy_fig_height": "4.0",
    "copy_fig_theme": "Light Mode",
    "custom_labels": {},
    "custom_colors": {},
}


class MSettings:
    """Model: persistent application settings"""

    def __init__(self):
        self.settings = QSettings("CEA-Leti", "SPECTROview")
        from spectroview.settings.secrets import SecretStore
        self._secrets = SecretStore()
        self._is_importing = False
        self._batch_saving = False
        self._migrate_legacy_ai_settings()

    # ---------- Fit settings ----------
    def load_fit_settings(self) -> dict:
        return {
            "fit_negative": self.settings.value("fit_settings/fit_negative", False, bool),
            "max_ite": self.settings.value("fit_settings/max_ite", 200, int),
            "xtol": self.settings.value("fit_settings/xtol", 1e-4, float),
            "ftol": self.settings.value("fit_settings/ftol", 1e-4, float),
            "coef_noise": self.settings.value("fit_settings/coef_noise", 0.0, float),
            "maxshift": self.settings.value("fit_settings/maxshift", 20.0, float),
            "maxfwhm": self.settings.value("fit_settings/maxfwhm", 200.0, float),
            "minfwhm": self.settings.value("fit_settings/minfwhm", 0.1, float),
            "default_fwhm": self.settings.value("fit_settings/default_fwhm", 5.0, float),
            "loss": self.settings.value("fit_settings/loss", "linear", str),
            "f_scale": self.settings.value("fit_settings/f_scale", 1.0, float),
            "peak_profile": self.settings.value("fit_settings/peak_profile", "", str),
        }

    def save_fit_settings(self, data: dict):
        for key, value in data.items():
            self.settings.setValue(f"fit_settings/{key}", value)
        self.settings.sync()
        self._auto_export_config()

    # ---------- View Options ----------
    def load_view_options(self) -> dict:
        """Load view options of spectra viewer from settings"""
        theme = _normalize_view_plot_theme(
            self.settings.value("view_options/theme", "Light Mode", str)
        )
        raw_copy = self.settings.value("view_options/copy_fig_theme", "Light Mode", str)
        if raw_copy == "Soft Dark Mode":
            copy_theme = "Light Mode"
        else:
            copy_theme = _normalize_view_plot_theme(raw_copy)
        return {
            "theme": theme,
            "xaxis": _normalize_view_xaxis(
                self.settings.value("view_options/xaxis", _DEFAULT_VIEW_XAXIS, str)
            ),
            "yaxis": self.settings.value("view_options/yaxis", "Intensity (a.u.)", str),
            "yscale": self.settings.value("view_options/yscale", "Linear", str),
            "plotstyle": self.settings.value("view_options/plotstyle", "line", str),
            "color_palette": self.settings.value(
                "view_options/color_palette", "DEFAULT_COLORS", str),
            "lw": self.settings.value("view_options/lw", 0.75, float),
            "dotsize": self.settings.value("view_options/dotsize", 3.0, float),
            "raw": self.settings.value("view_options/raw", False, bool),
            "bestfit_colorful": self.settings.value("view_options/bestfit_colorful", True, bool),
            "fill_peak_area": self.settings.value("view_options/fill_peak_area", True, bool),
            "show_peak_label": self.settings.value("view_options/show_peak_label", False, bool),
            "residual": self.settings.value("view_options/residual", False, bool),
            "grid": self.settings.value("view_options/grid", False, bool),
            "noise_level": self.settings.value("view_options/noise_level", False, bool),
            "average_envelope": self.settings.value("view_options/average_envelope", True, bool),
            "width": self.settings.value("view_options/width", "5.5", str),
            "height": self.settings.value("view_options/height", "4.0", str),
            "legend": self.settings.value("view_options/legend", False, bool),
            "legend_outside": self.settings.value(
                "view_options/legend_outside", False, bool),
            "legend_colorbar": self.settings.value(
                "view_options/legend_colorbar", False, bool),
            "colorbar_param": self.settings.value(
                "view_options/colorbar_param", "Index", str),
            "colorbar_label": self.settings.value(
                "view_options/colorbar_label", "", str),
            "bestfit": self.settings.value("view_options/bestfit", True, bool),
            "max_legend_items": self.settings.value(
                "view_options/max_legend_items", 15, int),
            "copy_fig_theme": copy_theme,
        }

    def save_view_options(self, data: dict):
        for key, value in data.items():
            self.settings.setValue(f"view_options/{key}", value)
        self.settings.sync()
        self._auto_export_config()

    # ---------- Live Maps View Options ----------
    @staticmethod
    def _parse_json_dict(raw) -> dict:
        if isinstance(raw, dict):
            return dict(raw)
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except (json.JSONDecodeError, TypeError):
                pass
        return {}

    def load_live_maps_view_options(self) -> dict:
        """Load persistent RGB Live Maps view options from QSettings."""
        defaults = LIVE_MAPS_VIEW_OPTION_DEFAULTS
        raw_theme = str(
            self.settings.value("live_maps_view_options/plot_theme", defaults["plot_theme"], str)
        )
        plot_theme = "Dark Mode" if "dark" in raw_theme.lower() else "Light Mode"
        raw_copy_theme = str(
            self.settings.value(
                "live_maps_view_options/copy_fig_theme", defaults["copy_fig_theme"], str
            )
        )
        copy_fig_theme = "Dark Mode" if "dark" in raw_copy_theme.lower() else "Light Mode"
        result = {
            "plot_theme": plot_theme,
            "xscale": self.settings.value("live_maps_view_options/xscale", defaults["xscale"], str),
            "yscale": self.settings.value("live_maps_view_options/yscale", defaults["yscale"], str),
            "zscale": self.settings.value("live_maps_view_options/zscale", defaults["zscale"], str),
            "plot_style": self.settings.value("live_maps_view_options/plot_style", defaults["plot_style"], str),
            "line_width": self.settings.value("live_maps_view_options/line_width", defaults["line_width"], float),
            "dot_size": self.settings.value("live_maps_view_options/dot_size", defaults["dot_size"], float),
            "text_fontsize": self.settings.value("live_maps_view_options/text_fontsize", defaults["text_fontsize"], int),
            "show_legend": self.settings.value("live_maps_view_options/show_legend", defaults["show_legend"], bool),
            "legend_loc": self.settings.value("live_maps_view_options/legend_loc", defaults["legend_loc"], str),
            "legend_ncol": self.settings.value("live_maps_view_options/legend_ncol", defaults["legend_ncol"], int),
            "legend_fontsize": self.settings.value(
                "live_maps_view_options/legend_fontsize", defaults["legend_fontsize"], int
            ),
            "show_figure_label": self.settings.value(
                "live_maps_view_options/show_figure_label", defaults["show_figure_label"], bool
            ),
            "show_grid": self.settings.value("live_maps_view_options/show_grid", defaults["show_grid"], bool),
            "share_y": self.settings.value("live_maps_view_options/share_y", defaults["share_y"], bool),
            "heatmap_smoothing": self.settings.value(
                "live_maps_view_options/heatmap_smoothing", defaults["heatmap_smoothing"], bool
            ),
            "show_colorbar": self.settings.value(
                "live_maps_view_options/show_colorbar", defaults["show_colorbar"], bool
            ),
            "copy_fig_width": str(
                self.settings.value(
                    "live_maps_view_options/copy_fig_width", defaults["copy_fig_width"], str
                )
            ),
            "copy_fig_height": str(
                self.settings.value(
                    "live_maps_view_options/copy_fig_height", defaults["copy_fig_height"], str
                )
            ),
            "copy_fig_theme": copy_fig_theme,
            "custom_labels": self._parse_json_dict(
                self.settings.value("live_maps_view_options/custom_labels", "{}")
            ),
            "custom_colors": self._parse_json_dict(
                self.settings.value("live_maps_view_options/custom_colors", "{}")
            ),
        }
        return result

    def save_live_maps_view_options(self, data: dict):
        """Persist RGB Live Maps view options to QSettings and working-folder config."""
        if not isinstance(data, dict):
            return
        for key in LIVE_MAPS_VIEW_OPTION_DEFAULTS:
            if key not in data:
                continue
            val = data[key]
            if isinstance(val, dict):
                val = json.dumps(val, ensure_ascii=False)
            self.settings.setValue(f"live_maps_view_options/{key}", val)
        self.settings.sync()
        self._auto_export_config()

    # ---------- Export Options (Graph Workspace figure export) ----------
    def load_export_options(self) -> dict:
        """Last-used figure export settings, remembered across dialog opens."""
        theme = self.settings.value("export_options/theme", "Light Mode", str)
        if theme == "Soft Dark Mode":
            theme = "Dark Mode"
        return {
            "format": self.settings.value("export_options/format", "png", str),
            "dpi": self.settings.value("export_options/dpi", 300, int),
            "transparent": self.settings.value("export_options/transparent", False, bool),
            "theme": theme,
        }

    def save_export_options(self, data: dict):
        for key, value in data.items():
            self.settings.setValue(f"export_options/{key}", value)
        self.settings.sync()
        self._auto_export_config()

    # ---------- Working folder ----------
    # Universal user-configured root folder with auto-created subfolders:
    # fit_model/ (fit models), peak_profile/ (global peak limit profiles),
    # plot_recipe/ (recipes), plot_style/ (styles),
    # ai_chat_history/ (chat logs), skills/ (user AI skills),
    # stt_model/ (local TinyASR STT models),
    # template/ (templates), plus config.json.
    _WORKING_SUBFOLDERS = (
        "fit_model",
        "peak_profile",
        "plot_recipe",
        "plot_style",
        "ai_chat_history",
        "skills",
        "stt_model",
        "template",
    )
    CONFIG_FILENAME = "config.json"

    def get_working_folder(self) -> str:
        working_folder = self.settings.value("working_folder", "", str)
        if working_folder:
            return working_folder

        # One-time migration: adopt a legacy folder setting (if any) as the
        # seed, so an existing configured path isn't orphaned.
        legacy = (
            self.settings.value("template_folder", "", str)
            or self.settings.value("model_folder", "", str)
        )
        if legacy:
            self.set_working_folder(legacy)
            return legacy
        return ""

    def set_working_folder(self, path: str):
        self.settings.setValue("working_folder", path)
        self.settings.sync()
        if path:
            for name in self._WORKING_SUBFOLDERS:
                subfolder = os.path.join(path, name)
                if not os.path.exists(subfolder):
                    try:
                        os.makedirs(subfolder, exist_ok=True)
                    except OSError as e:
                        print(f"Error creating {subfolder}: {e}")

            # Restore existing config or save initial config into working folder
            config_file = os.path.join(path, self.CONFIG_FILENAME)
            alt_config_file = os.path.join(path, "spectroview_config.json")
            if os.path.isfile(config_file):
                self.import_config(config_file)
            elif os.path.isfile(alt_config_file):
                self.import_config(alt_config_file)
            else:
                self.export_config(config_file)

    def get_fit_model_folder(self) -> str:
        working_folder = self.get_working_folder()
        return os.path.join(working_folder, "fit_model") if working_folder else ""

    def get_peak_profile_folder(self) -> str:
        """Return the folder for global peak limit profiles ('peak_profile' subfolder)."""
        working_folder = self.get_working_folder()
        return os.path.join(working_folder, "peak_profile") if working_folder else ""

    def _resolve_peak_profile_folder(self, working_folder: Optional[str] = None) -> str:
        folder = (working_folder or "").strip() if working_folder is not None else self.get_working_folder()
        return os.path.join(folder, "peak_profile") if folder else ""

    def load_user_peak_profiles(self, working_folder: Optional[str] = None) -> dict[str, dict[str, float]]:
        """Load user-saved peak limit profiles from `<working_folder>/peak_profile/*.json`."""
        profile_dir = self._resolve_peak_profile_folder(working_folder)
        if not profile_dir or not os.path.isdir(profile_dir):
            return {}

        profiles: dict[str, dict[str, float]] = {}
        try:
            filenames = sorted(f for f in os.listdir(profile_dir) if f.lower().endswith(".json"))
        except OSError:
            return {}

        for fname in filenames:
            fpath = os.path.join(profile_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if not isinstance(raw, dict):
                    continue
                name = str(raw.get("name") or os.path.splitext(fname)[0]).strip()
                if not name:
                    continue
                minfwhm = float(raw["minfwhm"])
                maxfwhm = float(raw["maxfwhm"])
                raw_default = raw.get("default_fwhm")
                default_fwhm = (
                    float(raw_default)
                    if raw_default is not None
                    else _fallback_default_fwhm(minfwhm, maxfwhm)
                )
                profiles[name] = {
                    "maxshift": float(raw["maxshift"]),
                    "minfwhm": minfwhm,
                    "maxfwhm": maxfwhm,
                    "default_fwhm": default_fwhm,
                }
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
        return profiles

    def get_all_peak_profiles(self, working_folder: Optional[str] = None) -> dict[str, dict[str, float]]:
        """Return merged built-in and user-saved peak limit profiles."""
        merged: dict[str, dict[str, float]] = {
            name: dict(vals) for name, vals in BUILTIN_PEAK_PROFILES.items()
        }
        user_profiles = self.load_user_peak_profiles(working_folder)
        for name in sorted(user_profiles):
            merged[name] = dict(user_profiles[name])
        return merged

    def save_peak_profile(
        self,
        name: str,
        maxshift: float,
        minfwhm: float,
        maxfwhm: float,
        default_fwhm: Optional[float] = None,
        working_folder: Optional[str] = None,
    ) -> str:
        """Persist a peak limit profile JSON file in `<working_folder>/peak_profile/`."""
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Peak profile name cannot be empty.")

        profile_dir = self._resolve_peak_profile_folder(working_folder)
        if not profile_dir:
            raise ValueError("SPECTROview Working Folder must be configured before saving peak profiles.")

        os.makedirs(profile_dir, exist_ok=True)
        stem = _sanitize_profile_filename(clean_name)
        filepath = os.path.join(profile_dir, f"{stem}.json")
        resolved_default = (
            float(default_fwhm)
            if default_fwhm is not None
            else _fallback_default_fwhm(float(minfwhm), float(maxfwhm))
        )
        payload = {
            "name": clean_name,
            "maxshift": float(maxshift),
            "minfwhm": float(minfwhm),
            "maxfwhm": float(maxfwhm),
            "default_fwhm": resolved_default,
        }
        tmp_path = f"{filepath}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            if os.path.exists(filepath):
                os.replace(tmp_path, filepath)
            else:
                os.rename(tmp_path, filepath)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        return filepath

    def delete_peak_profile(self, name: str, working_folder: Optional[str] = None) -> bool:
        """Delete a user-saved peak limit profile JSON file from `<working_folder>/peak_profile/`."""
        clean_name = str(name or "").strip()
        if not clean_name:
            return False
        profile_dir = self._resolve_peak_profile_folder(working_folder)
        if not profile_dir or not os.path.isdir(profile_dir):
            return False

        # First try sanitized filename directly
        candidate = os.path.join(profile_dir, f"{_sanitize_profile_filename(clean_name)}.json")
        if os.path.isfile(candidate):
            try:
                os.remove(candidate)
                return True
            except OSError:
                return False

        # Fallback: scan files in case internal 'name' differs from filename
        try:
            for fname in os.listdir(profile_dir):
                if not fname.lower().endswith(".json"):
                    continue
                fpath = os.path.join(profile_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    if isinstance(raw, dict) and str(raw.get("name", "")).strip() == clean_name:
                        os.remove(fpath)
                        return True
                except (OSError, json.JSONDecodeError, TypeError):
                    continue
        except OSError:
            pass
        return False

    def get_active_peak_profile_name(self, working_folder: Optional[str] = None) -> str:
        """Return the peak profile name matching current fit limits, or '' if custom."""
        fit_settings = self.load_fit_settings()
        profiles = self.get_all_peak_profiles(working_folder)
        tol = 1e-6

        def _matches(vals: dict[str, float]) -> bool:
            return (
                abs(float(fit_settings["maxshift"]) - float(vals["maxshift"])) <= tol
                and abs(float(fit_settings["minfwhm"]) - float(vals["minfwhm"])) <= tol
                and abs(float(fit_settings["maxfwhm"]) - float(vals["maxfwhm"])) <= tol
                and abs(float(fit_settings["default_fwhm"]) - float(vals["default_fwhm"])) <= tol
            )

        preferred = str(fit_settings.get("peak_profile", "") or "")
        if preferred and preferred in profiles and _matches(profiles[preferred]):
            return preferred
        for name, vals in profiles.items():
            if _matches(vals):
                return name
        return ""

    def apply_peak_profile(
        self, name: str, working_folder: Optional[str] = None
    ) -> Optional[dict[str, float]]:
        """Persist the named peak profile's limits (and matching X-axis unit) as active settings."""
        profiles = self.get_all_peak_profiles(working_folder)
        if name not in profiles:
            return None
        vals = dict(profiles[name])
        xaxis = resolve_peak_profile_xaxis(name)
        prev_batch = self._batch_saving
        self._batch_saving = True
        try:
            self.save_fit_settings(
                {
                    "maxshift": float(vals["maxshift"]),
                    "minfwhm": float(vals["minfwhm"]),
                    "maxfwhm": float(vals["maxfwhm"]),
                    "default_fwhm": float(vals["default_fwhm"]),
                    "peak_profile": name,
                }
            )
            if xaxis:
                self.save_view_options({"xaxis": xaxis})
        finally:
            self._batch_saving = prev_batch
        self._auto_export_config()
        return vals

    def get_plot_recipe_folder(self) -> str:
        working_folder = self.get_working_folder()
        return os.path.join(working_folder, "plot_recipe") if working_folder else ""

    def get_plot_style_folder(self) -> str:
        working_folder = self.get_working_folder()
        return os.path.join(working_folder, "plot_style") if working_folder else ""

    def get_template_folder(self) -> str:
        """Return the folder for templates (the 'template' subfolder of the Working Folder)."""
        working_folder = self.get_working_folder()
        return os.path.join(working_folder, "template") if working_folder else ""

    def get_history_folder(self) -> str:
        """Return the folder where AI chat history JSON files are stored.

        Derives from the universal working folder's 'ai_chat_history' subfolder.
        Falls back to legacy 'ai_chat/history_folder' if working folder is unset.
        """
        working_folder = self.get_working_folder()
        if working_folder:
            return os.path.join(working_folder, "ai_chat_history")
        return self.get_ai_value("history_folder", "", str)

    def get_ai_history_folder(self) -> str:
        """Alias for get_history_folder()."""
        return self.get_history_folder()

    def get_skills_folder(self, working_folder: Optional[str] = None) -> str:
        """Return the folder for user-defined AI skills ('skills' subfolder)."""
        folder = (
            (working_folder or "").strip()
            if working_folder is not None
            else self.get_working_folder()
        )
        return os.path.join(folder, "skills") if folder else ""

    def get_stt_model_folder(self, working_folder: Optional[str] = None) -> str:
        """Return the folder for local TinyASR speech-to-text models ('stt_model' subfolder)."""
        folder = (
            (working_folder or "").strip()
            if working_folder is not None
            else self.get_working_folder()
        )
        return os.path.join(folder, "stt_model") if folder else ""

    def get_stt_language(self) -> str:
        """Return the persisted TinyASR dictation language code (default ``'en'``)."""
        from spectroview.ai_features.stt.m_stt_models import normalize_stt_language

        raw = self.get_ai_value("stt_language", "en", str)
        return normalize_stt_language(raw)

    def set_stt_language(self, lang_code: str) -> None:
        """Persist the preferred TinyASR dictation language code."""
        from spectroview.ai_features.stt.m_stt_models import normalize_stt_language

        self.set_ai_value("stt_language", normalize_stt_language(lang_code))

    DEFAULT_STT_SILENCE_SEC = 0.8
    MIN_STT_SILENCE_SEC = 0.3
    MAX_STT_SILENCE_SEC = 3.0

    def get_stt_silence_timeout(self) -> float:
        """Return the silence-pause timeout (seconds) triggering segment transcription."""
        raw = self.get_ai_value("stt_silence_timeout", self.DEFAULT_STT_SILENCE_SEC)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = self.DEFAULT_STT_SILENCE_SEC
        return round(max(self.MIN_STT_SILENCE_SEC, min(self.MAX_STT_SILENCE_SEC, val)), 2)

    def set_stt_silence_timeout(self, seconds: float) -> None:
        """Persist the silence-pause timeout (clamped to ``0.3–3.0 s``)."""
        try:
            val = float(seconds)
        except (TypeError, ValueError):
            val = self.DEFAULT_STT_SILENCE_SEC
        clamped = round(max(self.MIN_STT_SILENCE_SEC, min(self.MAX_STT_SILENCE_SEC, val)), 2)
        self.set_ai_value("stt_silence_timeout", clamped)

    # ---------- Portable JSON Configuration (Backup & Restore) ----------
    def get_config_dict(self) -> dict:
        """Assemble persistent application configuration into a dictionary.

        Note: API keys and secret credentials are intentionally excluded and stored
        exclusively in user-private QSettings under '_credentials/' to prevent
        accidental cleartext leakage in backups and shared directories.
        """
        ai_data = {}
        from spectroview.settings.secrets import sanitize_url_for_storage

        self.settings.beginGroup(self.AI_GROUP)
        for k in self.settings.allKeys():
            if not k.startswith("_") and k != "history_folder" and not k.startswith("api_key_"):
                val = self.settings.value(k)
                if k == "custom_base_url" and val:
                    val = sanitize_url_for_storage(str(val))
                ai_data[k] = val
        self.settings.endGroup()

        return {
            "version": "1.0",
            "fit_settings": self.load_fit_settings(),
            "view_options": self.load_view_options(),
            "live_maps_view_options": self.load_live_maps_view_options(),
            "export_options": self.load_export_options(),
            "theme": self.get_theme(),
            "language": self.get_language(),
            "default_graph_style": self.get_default_graph_style(),
            "mcp": self.load_mcp_settings(),
            "ai_settings": ai_data,
        }

    def apply_config_dict(self, data: dict) -> None:
        """Apply a configuration dictionary into QSettings / SecretStore."""
        if not isinstance(data, dict):
            return

        self._is_importing = True
        try:
            if "fit_settings" in data and isinstance(data["fit_settings"], dict):
                self.save_fit_settings(data["fit_settings"])

            if "view_options" in data and isinstance(data["view_options"], dict):
                self.save_view_options(data["view_options"])

            if "live_maps_view_options" in data and isinstance(data["live_maps_view_options"], dict):
                self.save_live_maps_view_options(data["live_maps_view_options"])

            if "export_options" in data and isinstance(data["export_options"], dict):
                self.save_export_options(data["export_options"])

            if "theme" in data and isinstance(data["theme"], str):
                self.set_theme(data["theme"])

            if "language" in data and isinstance(data["language"], str):
                self.set_language(data["language"])

            if "default_graph_style" in data and isinstance(data["default_graph_style"], dict):
                self.set_default_graph_style(data["default_graph_style"])

            if "mcp" in data and isinstance(data["mcp"], dict):
                mcp = data["mcp"]
                if "mcp_enabled" in mcp and "mcp_port" in mcp:
                    try:
                        self.save_mcp_settings(bool(mcp["mcp_enabled"]), int(mcp["mcp_port"]))
                    except Exception:
                        pass

            if "ai_settings" in data and isinstance(data["ai_settings"], dict):
                for k, v in data["ai_settings"].items():
                    if not k.startswith("_") and k != "history_folder":
                        if k.startswith("api_key_") and v:
                            self._secrets.set_api_key(k, str(v))
                        elif k == "max_agent_turns":
                            self.set_ai_max_agent_turns(v)
                        else:
                            self.set_ai_value(k, v)
        finally:
            self._is_importing = False

    def export_config(self, filepath: Optional[str] = None) -> Optional[str]:
        """Export settings to a JSON file. Defaults to config.json in working folder."""
        if getattr(self, "_is_importing", False):
            return None
        if not filepath:
            working = self.get_working_folder()
            if not working or not os.path.isdir(working):
                return None
            filepath = os.path.join(working, self.CONFIG_FILENAME)

        try:
            config_dict = self.get_config_dict()
            tmp_path = f"{filepath}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
            if os.path.exists(filepath):
                os.replace(tmp_path, filepath)
            else:
                os.rename(tmp_path, filepath)
            return filepath
        except Exception as e:
            print(f"Error exporting config to {filepath}: {e}")
            if os.path.exists(f"{filepath}.tmp"):
                try:
                    os.remove(f"{filepath}.tmp")
                except OSError:
                    pass
            return None

    def import_config(self, filepath: Optional[str] = None) -> bool:
        """Import settings from a JSON file. Defaults to config.json in working folder."""
        if not filepath:
            working = self.get_working_folder()
            if not working or not os.path.isdir(working):
                return False
            filepath = os.path.join(working, self.CONFIG_FILENAME)
            if not os.path.exists(filepath):
                alt = os.path.join(working, "spectroview_config.json")
                if os.path.exists(alt):
                    filepath = alt

        if not os.path.isfile(filepath):
            return False

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.apply_config_dict(data)
            return True
        except Exception as e:
            print(f"Error importing config from {filepath}: {e}")
            return False

    def _auto_export_config(self) -> None:
        """Silently sync settings to config.json if a working folder exists."""
        if getattr(self, "_is_importing", False) or getattr(self, "_batch_saving", False):
            return
        working = self.get_working_folder()
        if working and os.path.isdir(working):
            self.export_config()

    # ---------- Default graph style ----------
    def get_default_graph_style(self) -> dict:
        raw = self.settings.value("default_graph_style", "", str)
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}

    def set_default_graph_style(self, style: dict):
        self.settings.setValue("default_graph_style", json.dumps(style))
        self.settings.sync()
        self._auto_export_config()

    def clear_default_graph_style(self):
        self.settings.remove("default_graph_style")
        self.settings.sync()
        self._auto_export_config()

    # ---------- Last directory ----------
    def get_last_directory(self) -> str:
        """Get the last working directory used for file operations."""
        return self.settings.value("last_directory", "/", str)
    
    def set_last_directory(self, path: str):
        """Set the last working directory for file operations."""
        self.settings.setValue("last_directory", path)
        self.settings.sync()
    
    # ---------- Theme ----------
    def get_theme(self) -> str:
        """Get current theme (dark, gray, light, classic_dark, classic_light)."""
        raw = self.settings.value("theme", _DEFAULT_THEME, str)
        val = _normalize_app_theme(raw)
        if val != raw:
            self.set_theme(val)
        return val

    def set_theme(self, theme: str):
        """Set theme (dark, gray, light, classic_dark, classic_light)."""
        theme = _normalize_app_theme(theme)
        self.settings.setValue("theme", theme)
        self.settings.sync()
        self._auto_export_config()

    # ---------- Language ----------
    def get_language(self) -> str:
        """Get current GUI language code (e.g. ``'en'`` or ``'fr'``)."""
        from spectroview.i18n.manager import normalize_language

        raw = self.settings.value("language", "en", str)
        val = normalize_language(raw)
        if raw and val != raw:
            self.set_language(val)
        return val

    def set_language(self, language: str) -> None:
        """Persist GUI language code (e.g. ``'en'`` or ``'fr'``)."""
        from spectroview.i18n.manager import normalize_language

        norm = normalize_language(language)
        self.settings.setValue("language", norm)
        self.settings.sync()
        self._auto_export_config()

    # ---------- Update checker ----------
    def get_check_for_updates(self) -> bool:
        """Whether automatic update checks are enabled (default: True)."""
        return self.settings.value("update_checker/enabled", True, bool)

    def set_check_for_updates(self, enabled: bool):
        self.settings.setValue("update_checker/enabled", enabled)
        self.settings.sync()

    def get_skipped_version(self) -> str:
        """Return the version tag the user chose to skip, or empty string."""
        return self.settings.value("update_checker/skipped_version", "", str)

    def set_skipped_version(self, tag: str):
        self.settings.setValue("update_checker/skipped_version", tag)
        self.settings.sync()

    def get_last_check_date(self) -> str:
        """ISO date string (YYYY-MM-DD) of the last successful update check."""
        return self.settings.value("update_checker/last_check_date", "", str)

    def set_last_check_date(self, date_str: str):
        self.settings.setValue("update_checker/last_check_date", date_str)
        self.settings.sync()

    def get_update_include_prereleases(self) -> bool:
        """Whether pre-release (rc/beta) versions are offered during update checks."""
        return self.settings.value("update_checker/include_prereleases", False, bool)

    def set_update_include_prereleases(self, enabled: bool) -> None:
        self.settings.setValue("update_checker/include_prereleases", bool(enabled))
        self.settings.sync()

    def get_update_cache(self) -> dict:
        """Return cached GitHub release metadata & ETag from QSettings."""
        raw = self.settings.value("update_checker/cache_json", "", str)
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}

    def set_update_cache(self, cache: dict) -> None:
        """Persist GitHub release metadata & ETag in QSettings."""
        try:
            self.settings.setValue("update_checker/cache_json", json.dumps(cache))
            self.settings.sync()
        except Exception:
            pass

    # ---------- AI Settings ----------
    AI_GROUP = "ai_chat"

    #: The pre-unification store, kept readable for the one-time migration.
    _LEGACY_AI_STORE = ("SPECTROview", "AIChat")
    _AI_MIGRATED_KEY = "ai_chat/_migrated_from_legacy_store"

    DEFAULT_AI_MAX_AGENT_TURNS = 200
    MIN_AI_MAX_AGENT_TURNS = 50
    MAX_AI_MAX_AGENT_TURNS = 1000

    #: Keys the Settings dialog owns.
    AI_SETTING_KEYS = (
        "api_key_OpenAI", "api_key_Anthropic", "api_key_Gemini",
        "api_key_DeepSeek", "api_key_Mistral", "api_key_Custom",
        "custom_base_url", "custom_models", "custom_label", "history_folder",
        "max_agent_turns",
    )

    @classmethod
    def _clamp_ai_max_agent_turns(cls, value) -> int:
        """Validate and clamp the configured AI agent loop limit to [50, 1000]."""
        if isinstance(value, bool) or value is None:
            return cls.DEFAULT_AI_MAX_AGENT_TURNS
        if isinstance(value, str) and not value.strip():
            return cls.DEFAULT_AI_MAX_AGENT_TURNS
        try:
            turns = int(value)
        except (TypeError, ValueError):
            return cls.DEFAULT_AI_MAX_AGENT_TURNS
        return max(cls.MIN_AI_MAX_AGENT_TURNS, min(cls.MAX_AI_MAX_AGENT_TURNS, turns))

    def get_ai_max_agent_turns(self) -> int:
        """Return the configured max tool-calling turns for integrated AI Chat."""
        raw = self.get_ai_value("max_agent_turns", self.DEFAULT_AI_MAX_AGENT_TURNS)
        return self._clamp_ai_max_agent_turns(raw)

    def set_ai_max_agent_turns(self, turns: int) -> None:
        """Persist the max tool-calling turns for integrated AI Chat (clamped to 50–1000)."""
        self.set_ai_value("max_agent_turns", self._clamp_ai_max_agent_turns(turns))

    def get_ai_confidential_mode(self) -> bool:
        """Return ``True`` when confidential-data mode restricts AI to local/self-hosted endpoints.

        Honors either the ``SPECTROVIEW_CONFIDENTIAL_MODE`` environment variable
        (``1``, ``true``, ``yes``, ``on``) or persisted QSettings key
        ``ai_chat/confidential_mode``.
        """
        env_val = os.environ.get("SPECTROVIEW_CONFIDENTIAL_MODE", "").strip().lower()
        if env_val in ("1", "true", "yes", "on"):
            return True
        if env_val in ("0", "false", "no", "off"):
            return False
        raw = self.get_ai_value("confidential_mode", False)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")

    def set_ai_confidential_mode(self, enabled: bool) -> None:
        """Persist confidential-data mode (blocks cloud LLM providers)."""
        self.set_ai_value("confidential_mode", bool(enabled))

    def get_disabled_skills(self) -> list[str]:
        """Return sorted unique canonical names of disabled AI skills."""
        raw = self.get_ai_value("disabled_skills", "[]")
        items: list = []
        if isinstance(raw, (list, tuple, set)):
            items = list(raw)
        elif isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    items = parsed
            except (json.JSONDecodeError, TypeError):
                items = [part.strip() for part in raw.split(",") if part.strip()]
        seen: dict[str, str] = {}
        for item in items:
            name = str(item or "").strip()
            if name:
                seen[name.lower()] = name
        return sorted(seen.values(), key=lambda s: s.lower())

    def set_disabled_skills(self, names) -> None:
        """Persist the list of disabled AI skill names (exported in config.json)."""
        seen: dict[str, str] = {}
        for item in names or ():
            name = str(item or "").strip()
            if name:
                seen[name.lower()] = name
        cleaned = sorted(seen.values(), key=lambda s: s.lower())
        self.set_ai_value("disabled_skills", json.dumps(cleaned, ensure_ascii=False))

    def is_skill_enabled(self, skill_name: str) -> bool:
        """Return ``True`` unless *skill_name* is explicitly disabled."""
        key = str(skill_name or "").strip().lower()
        if not key:
            return False
        return key not in {n.lower() for n in self.get_disabled_skills()}

    def set_skill_enabled(self, skill_name: str, enabled: bool) -> None:
        """Enable or disable a single AI skill by canonical name."""
        name = str(skill_name or "").strip()
        if not name:
            return
        key = name.lower()
        current = [n for n in self.get_disabled_skills() if n.lower() != key]
        if not enabled:
            current.append(name)
        self.set_disabled_skills(current)

    def _migrate_legacy_ai_settings(self):
        """Copy the old QSettings("SPECTROview", "AIChat") values over once, moving API keys to SecretStore."""
        if self.settings.value(self._AI_MIGRATED_KEY, False, bool):
            return

        legacy = QSettings(*self._LEGACY_AI_STORE)
        legacy.beginGroup(self.AI_GROUP)
        for key in legacy.allKeys():
            val = legacy.value(key)
            if key.startswith("api_key_") and val:
                self._secrets.set_api_key(key, str(val))
            else:
                target = f"{self.AI_GROUP}/{key}"
                if not self.settings.contains(target):
                    self.settings.setValue(target, val)
        legacy.endGroup()

        # Also migrate any existing api_key in current QSettings to SecretStore
        for key in self.AI_SETTING_KEYS:
            if key.startswith("api_key_"):
                target = f"{self.AI_GROUP}/{key}"
                if self.settings.contains(target):
                    val = str(self.settings.value(target, ""))
                    if val:
                        self._secrets.set_api_key(key, val)
                    self.settings.remove(target)

        self.settings.setValue(self._AI_MIGRATED_KEY, True)
        self.settings.sync()

    def get_ai_value(self, key: str, default=None, value_type=None):
        """Read one ``ai_chat/<key>`` setting."""
        if key.startswith("api_key_"):
            val = self._secrets.get_api_key(key)
            if val:
                return val
            return default if default is not None else ""
        path = f"{self.AI_GROUP}/{key}"
        if value_type is not None:
            return self.settings.value(path, default, value_type)
        return self.settings.value(path, default)

    def set_ai_value(self, key: str, value):
        """Write one ``ai_chat/<key>`` setting."""
        if key.startswith("api_key_"):
            self._secrets.set_api_key(key, str(value) if value else "")
            return
        self.settings.setValue(f"{self.AI_GROUP}/{key}", value)
        self.settings.sync()
        if not getattr(self, "_batch_saving", False):
            self._auto_export_config()

    def load_ai_settings(self) -> dict:
        res = {}
        for key in self.AI_SETTING_KEYS:
            if key == "max_agent_turns":
                res[key] = self.get_ai_max_agent_turns()
            else:
                res[key] = self.get_ai_value(key, "", str)
        working = self.get_working_folder()
        if working:
            res["history_folder"] = self.get_history_folder()
        return res

    def save_ai_settings(self, data: dict):
        self._batch_saving = True
        try:
            for key, value in data.items():
                if key == "max_agent_turns":
                    self.set_ai_max_agent_turns(value)
                elif key in self.AI_SETTING_KEYS:
                    self.set_ai_value(key, value)
        finally:
            self._batch_saving = False
        self._auto_export_config()

    # ---------- Welcome / Onboarding & What's New (machine-local only) ----------
    WELCOME_GROUP = "welcome"
    ONBOARDING_STATUS_NOT_STARTED = "not_started"
    ONBOARDING_STATUS_IN_PROGRESS = "in_progress"
    ONBOARDING_STATUS_COMPLETED = "completed"
    ONBOARDING_STATUS_SKIPPED = "skipped"
    _VALID_ONBOARDING_STATUSES = (
        ONBOARDING_STATUS_NOT_STARTED,
        ONBOARDING_STATUS_IN_PROGRESS,
        ONBOARDING_STATUS_COMPLETED,
        ONBOARDING_STATUS_SKIPPED,
    )

    def get_onboarding_status(self) -> str:
        """Return machine-local onboarding status."""
        raw = str(
            self.settings.value(
                f"{self.WELCOME_GROUP}/onboarding_status",
                self.ONBOARDING_STATUS_NOT_STARTED,
                str,
            )
            or self.ONBOARDING_STATUS_NOT_STARTED
        ).strip().lower()
        return raw if raw in self._VALID_ONBOARDING_STATUSES else self.ONBOARDING_STATUS_NOT_STARTED

    def set_onboarding_status(self, status: str) -> None:
        """Persist machine-local onboarding status (excluded from portable config.json)."""
        norm = str(status or "").strip().lower()
        if norm not in self._VALID_ONBOARDING_STATUSES:
            raise ValueError(f"Invalid onboarding status: {status!r}")
        self.settings.setValue(f"{self.WELCOME_GROUP}/onboarding_status", norm)
        self.settings.sync()

    def get_onboarding_last_step(self) -> int:
        """Return the last onboarding step index reached (0-based, clamped >= 0)."""
        raw = self.settings.value(f"{self.WELCOME_GROUP}/onboarding_last_step", 0)
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return 0

    def set_onboarding_last_step(self, step: int) -> None:
        """Persist the last onboarding step index reached (0-based, clamped >= 0)."""
        try:
            val = max(0, int(step))
        except (TypeError, ValueError):
            val = 0
        self.settings.setValue(f"{self.WELCOME_GROUP}/onboarding_last_step", val)
        self.settings.sync()

    def get_last_launched_version(self) -> str:
        """Return the last SPECTROview version launched on this machine."""
        return str(
            self.settings.value(f"{self.WELCOME_GROUP}/last_launched_version", "", str) or ""
        ).strip()

    def set_last_launched_version(self, version: str) -> None:
        """Persist the last SPECTROview version launched on this machine."""
        self.settings.setValue(
            f"{self.WELCOME_GROUP}/last_launched_version",
            str(version or "").strip(),
        )
        self.settings.sync()

    def get_last_seen_whats_new_version(self) -> str:
        """Return the highest What's New release version already shown to the user."""
        return str(
            self.settings.value(f"{self.WELCOME_GROUP}/last_seen_whats_new_version", "", str) or ""
        ).strip()

    def set_last_seen_whats_new_version(self, version: str) -> None:
        """Persist the highest What's New release version already shown."""
        self.settings.setValue(
            f"{self.WELCOME_GROUP}/last_seen_whats_new_version",
            str(version or "").strip(),
        )
        self.settings.sync()

    def get_show_whats_new_on_update(self) -> bool:
        """Whether to display What's New highlights once after an upgrade (default: True)."""
        return self.settings.value(f"{self.WELCOME_GROUP}/show_whats_new_on_update", True, bool)

    def set_show_whats_new_on_update(self, enabled: bool) -> None:
        """Persist user preference for showing What's New highlights after updates."""
        self.settings.setValue(f"{self.WELCOME_GROUP}/show_whats_new_on_update", bool(enabled))
        self.settings.sync()

    def load_welcome_state(self) -> dict:
        """Return all machine-local onboarding and What's New tracking fields."""
        return {
            "onboarding_status": self.get_onboarding_status(),
            "onboarding_last_step": self.get_onboarding_last_step(),
            "last_launched_version": self.get_last_launched_version(),
            "last_seen_whats_new_version": self.get_last_seen_whats_new_version(),
            "show_whats_new_on_update": self.get_show_whats_new_on_update(),
        }

    def reset_welcome_state(self) -> None:
        """Clear machine-local welcome/onboarding tracking keys."""
        self.settings.beginGroup(self.WELCOME_GROUP)
        self.settings.remove("")
        self.settings.endGroup()
        self.settings.sync()

    def has_existing_user_settings(self) -> bool:
        """Return True if QSettings already holds non-empty user preferences.

        Ignores ``welcome/*`` tracking keys and the automatic one-time AI
        migration flag so legacy installations upgrading from <= v27.1.1 can be
        distinguished from clean first-time installations before default writes
        like ``ThemeManager.apply()`` persist ``theme``.
        """
        ignored_prefix = f"{self.WELCOME_GROUP}/"
        for key in self.settings.allKeys():
            if key.startswith(ignored_prefix) or key == self._AI_MIGRATED_KEY:
                continue
            val = self.settings.value(key)
            if val is None:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            return True
        return False

    # ---------- Local MCP server ----------
    def load_mcp_settings(self) -> dict:
        """Return local MCP settings (disabled and loopback-only by default)."""
        return {
            "mcp_enabled": self.settings.value("mcp/enabled", False, bool),
            "mcp_port": self.settings.value("mcp/port", 8765, int),
            "mcp_host": "127.0.0.1",
        }

    def save_mcp_settings(self, enabled: bool, port: int) -> None:
        port = int(port)
        if not 1024 <= port <= 65535:
            raise ValueError("MCP port must be between 1024 and 65535.")
        self.settings.setValue("mcp/enabled", bool(enabled))
        self.settings.setValue("mcp/port", port)
        self.settings.sync()
        self._auto_export_config()


# Module-level aliases for backward compatibility
_WORKING_SUBFOLDERS = MSettings._WORKING_SUBFOLDERS
CONFIG_FILENAME = MSettings.CONFIG_FILENAME
AI_SETTING_KEYS = MSettings.AI_SETTING_KEYS
