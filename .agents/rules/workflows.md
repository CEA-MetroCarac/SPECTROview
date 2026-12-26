---
name: workflows
description: Step-by-step touchpoints for recurring tasks including adding shortcuts, plot styles, graph customizations, file loaders, API functions, and settings.
trigger: model_decision
---

# Common Development Workflows

Step-by-step implementation touchpoints for recurring tasks. Always read the referenced files first; these lists guide orientation, not replace code investigation. Every task must conclude with localization sync ([.agents/rules/i18n.md](i18n.md) + `{fr,zh,de,ru}.json`), tests, and **five-language documentation synchronization** (`docs/<page>.md` and `docs/{fr,de,ru,zh}/<page>.md`) per [.agents/rules/documentation.md](documentation.md).

---

## 1. Add a Keyboard Shortcut (Workspace)

1. In the target workspace View's `_setup_keyboard_shortcuts()`, add a `QShortcut` attached to the workspace container (e.g. `self.mdi_area` for Graphs) with `Qt.ShortcutContext.WidgetWithChildrenShortcut`.
2. Connect it to a dedicated handler `_on_<action>_shortcut` that checks for the active target and delegates to the existing handler or button method.
3. Add tests in the matching test file (e.g. `TestKeyboardShortcuts` in `tests/unit/view/`).
4. Update `docs/user_manual/shortcuts.md`.

---

## 2. Replace or Add a Matplotlib Nav-Toolbar Icon (Graphs)

1. Custom navigation icons are mapped in `view/components/graphs/v_graph.py::_CUSTOM_TOOLBAR_ICONS` (action text $\rightarrow$ colorful PNG in `spectroview/resources/icons/`).
2. Custom icons are theme-independent and maintained across palette changes by the toolbar's `ToolbarEventFilter`.
3. Add the PNG to `spectroview/resources/icons/` and map the action text. Do not add tinting.

---

## 3. Add a Plot Style (Graphs)

1. Register the plot style name in `PLOT_STYLES` in `spectroview/__init__.py`.
2. Implement rendering logic in `spectroview/view/components/graphs/v_plot_renderer.py` (`PlotRenderer`).
3. Add any necessary backing configuration fields to `MGraph` (`model/graphs/m_graph.py`).
4. Update `ALL_SAVE_KEYS` and `CUSTOM_VALUES` in `tests/unit/model/test_m_graph.py`, and add test coverage to `TestPlotStyleCoverage` in `tests/unit/view/test_v_graph_plotting.py`.
5. If UI controls are required, extend `spectroview/view/components/customize_graph/`.
6. Update documentation: `docs/developer/graphs.md`, `docs/user_manual/graphs.md`, `docs/api/graphs.md`.

---

## 4. Add a Customization Option (Customize Graph Dialog)

1. Add the backing field and default value to `MGraph` in `spectroview/model/graphs/m_graph.py`.
2. Add the UI control to the appropriate tab page in `spectroview/view/components/customize_graph/` (`tab_general`, `tab_axes_limits`, `tab_ticks_spines`, `tab_legend_series`, `tab_plot_styles`, `tab_annotations`, `tab_secondary_inset`, or legacy `customize_*` modules), wiring data load and apply handlers.
3. Read and apply the field in `spectroview/view/components/graphs/v_plot_renderer.py`. If the modification only restyles existing artists without data reshaping, consider adding it to `model/graphs/graph_style.py::RESTYLE_SAFE_FIELDS` for the fast path.
4. Cover the option in `tests/unit/view/test_customize_graph_dialog.py` and `test_m_graph.py`.
5. Update `docs/user_manual/graphs.md`.

---

## 5. Add a File Loader (Spectra / Maps)

1. Implement format parsing in `spectroview/model/io/m_io.py` (or a dedicated format module in `spectroview/model/io/` such as `m_spc.py`).
2. Connect loader in the loading pipeline in `viewmodel/spectra/vm_workspace_spectra.py` and `viewmodel/maps/vm_workspace_maps.py`.
3. Add sample data files in `examples/` if appropriate.
4. Write unit tests in `tests/unit/model/test_m_io.py`.
5. Update `docs/developer/file_loading.md` and `docs/user_manual/supported_data.md`.

---

## 6. Add a Public API Function

1. Extend the appropriate module in `spectroview/api/` (`spectra.py`, `2dmap.py`, `graphs.py`, `fitting.py`, etc.).
2. Ensure signatures are backward compatible; positional arguments must remain stable.
3. Add unit tests in `tests/unit/api/` or matching unit test module.
4. Document the function, arguments, and return types in `docs/api/`.

---

## 7. Wire Two Workspaces Together

1. Add cross-workspace linkages in `main.py::setup_connections()` (via reference injection or Qt signals/slots).
2. Never couple workspaces by traversing widget trees across tabs.

---

## 8. Persist a New Application Setting

1. Add getter and setter methods to `MSettings` (`spectroview/settings/m_settings.py`, mirrored via `model/m_settings.py`).
2. Add localized control (`spectroview.i18n` + `{fr,zh,de,ru}.json`) to the appropriate tab under `spectroview/settings/ui/` and wire in `vm_settings.py`.
3. Add unit test in `tests/unit/model/test_m_settings.py` (and `tests/unit/test_i18n.py` if user-facing).
4. Update `docs/user_manual/settings.md` and `docs/{fr,de,ru,zh}/user_manual/settings.md`.

---

## 9. Write or Rewrite GitHub Release Notes

1. Determine the previous release tag (`<prev_tag>`) and inspect **every** commit in `<prev_tag>..HEAD` (`git rev-list --count <prev_tag>..HEAD`, full subjects + bodies).
2. Cross-check evolving commits against the final code on `main` and `.github/workflows/release.yml` artifact names.
3. Author concise, user-focused release notes following the compact structure, single-level bullet style, and public-safe rules in [.agents/rules/release-notes.md](release-notes.md).

---

## 10. Move/Rename Modules or Prepare a Release (CI & Packaging Checklist)

Whenever modules, packages, data assets, or entry points move/rename — and before tagging a release — inspect and update all non-source consumers:

1. `.github/workflows/release.yml` (inline Python checks, `VERSION`/tag parity, clean wheel verification imports, artifact filenames, `pip`/`certifi` minimums).
2. `main.spec` (top-level imports, `hidden_imports`, `datas`, `runtime_hooks`, `excludes`).
3. `packaging/` (`windows/build_windows.py`, `macos/build_dmg.py`, `macos/pyinstaller_runtime_hook.py`, `linux/build_linux.py`, `linux/spectroview.desktop`).
4. `pyproject.toml` (`[project.scripts]`, `[tool.setuptools.package-data]`, `[tool.setuptools.packages.find]`, `dependencies`).
5. `spectroview/main.py` (keep concrete module imports rather than PEP 562 `__getattr__` lazy facades so PyInstaller `ModuleGraph` statically traverses all workspaces, ViewModels, and components).
6. Run the release & packaging gate (and verify PyInstaller `ModuleGraph` coverage whenever entry points or lazy facades change):
   `python -m pytest tests/unit/test_release_workflow.py tests/unit/test_packaging_windows.py tests/unit/test_packaging_macos.py tests/unit/test_packaging_linux.py tests/performance/test_startup_imports.py -v`
