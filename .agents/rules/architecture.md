---
name: architecture
description: System architecture, MVVM boundaries, module map, workspaces, data backbone, and cross-workspace wiring for SPECTROview.
trigger: always_on
---

# Architecture & Design Principles

On-demand orientation. Detailed diagrams and narrative are in `docs/developer/index.md` (mkdocs). This file is the module map and wiring rules required before any structural change.

## 1. MVVM Architecture

`SPECTROview` enforces strict Model-View-ViewModel separation across all workspaces:

- **View $\leftrightarrow$ ViewModel communicate exclusively via Qt signals/slots**. A ViewModel that needs to reach a View emits a signal; it never calls View methods or imports View classes.
- **Model layer (`spectroview/model/`) holds no Qt widget references** and can be tested independently without a `QApplication`.
- **View layer (`spectroview/view/`) delegates all data operations and mutations to its ViewModel**.

### Layer & Naming Conventions

| Layer | Prefix | Location | May Import |
|---|---|---|---|
| **View** | `v_` | `view/`, `view/components/` | ViewModel, components, theme |
| **ViewModel** | `vm_` | `viewmodel/` | Model, `fit_engine`, `application` (never View) |
| **Model** | `m_` (preferred) / unprefixed | `model/`, or Qt item-view model adapters (`QAbstractTableModel`/`QAbstractListModel`) co-located inside `view/components/` | Standard library, numpy, pandas, scipy (never View widgets or ViewModel) |

- Always apply the MVVM file prefix strictly by module role: use `m_` for Model modules — including Qt item-view model adapters co-located in `view/components/` (e.g., `lists/m_dataframe_table.py` paired with `lists/v_dataframe_table.py`) — `v_` for Views/widgets/dialogs, and `vm_` for ViewModels.
- Private members: `_leading_underscore`
- Qt event handlers: `_on_<event>`
- Signals: past-tense naming (e.g. `spectra_list_changed`, `fit_progress_updated`)
- Tests: `tests/**/test_*.py`, classes `Test*`, functions `test_*`

---

## 2. Package Map

```text
spectroview/
├── __init__.py        # VERSION, constants (PLOT_STYLES, MARKERS, PALETTE, ICON_DIR…), QT_API=pyside6
├── main.py            # QMainWindow, tab wiring, cross-workspace injection, launcher()
├── application/       # Domain services and main-thread dispatch boundaries
├── model/             # io/, spectra/, graphs/, analysis/, system/, m_settings
│                      #   (m_io, spectra_store, m_graph, m_mva, m_update_manager…)
├── viewmodel/         # spectra/, maps/, graphs/, analysis/, common/, vm_settings, utils
│                      #   (vm_workspace_{spectra,maps,graphs}, vm_live_maps, vm_fit_model_builder, vm_mva…)
├── view/
│   ├── workspaces/    # v_workspace_{spectra,maps}.py, graphs/ (MdiSubWindow + mixins)
│   ├── components/    # Shared subpackages: common/, customize_graph/, graphs/,
│   │                  #   lists/, lower_tabs/, map_viewer/, rgb_live_maps/,
│   │                  #   spectra_viewer/, plus v_settings.py compat shim
│   └── theme/         # ThemeManager, QSS templates, light/dark/soft-dark
├── api/               # Public programmatic API (analysis, fitting, graphs, io, preprocessing, settings…)
├── fit_engine/        # Vectorized Batch Fit: vbf_engine, optimizer, models, baseline, vbf_thread …
├── ai_features/       # Modular AI features: agent/, chat/ (VChatPanel/VMChat/MConversation),
│                      #   llm/ (clients/prompts), skills/, mcp/ (server/hub/config/runtime), stt/, utils/
└── resources/         # icons/, *.mplstyle
```

---

## 3. Workspaces & Inheritance

- **Spectra Workspace** (`view/workspaces/v_workspace_spectra`, `viewmodel/spectra/vm_workspace_spectra`): Base workspace for discrete 1D spectra.
- **Maps Workspace** (`view/workspaces/v_workspace_maps`, `viewmodel/maps/vm_workspace_maps`): Subclasses both `VWorkspaceSpectra` and `VMWorkspaceSpectra` using the template-method pattern. Always inspect parent implementation before overriding methods.
- **Graphs Workspace** (`view/workspaces/graphs/v_workspace_graphs`, `viewmodel/graphs/vm_workspace_graphs`): Standalone plotting workspace based on MDI subwindows hosting `VGraph` widgets. See [.agents/rules/graphs-workspace.md](graphs-workspace.md).
- **Cross-Workspace Wiring**: Centralized in `main.py::setup_connections()` (e.g. Maps $\rightarrow$ Graphs reference injection, `send_spectra_to_workspace`, `fit_results_updated` $\rightarrow$ Graphs). Wire workspaces here, never by reaching across widget hierarchies.

---

## 4. Data Backbone

- **`model/spectra/spectra_store.py`**: Tensor-centric `SpectraStore` and `MapData` structures. Single source of truth for all spectral arrays. See [.agents/rules/spectra-maps-workspace.md](spectra-maps-workspace.md).
- **`model/graphs/m_graph.py`**: `MGraph` dataclass is the plot configuration model. Its fields define the schema from which graph settings, undo/redo diffs, and dialogs derive. See [.agents/rules/graphs-workspace.md](graphs-workspace.md).
- **`model/m_settings.py`**: `MSettings` wraps `QSettings("CEA-Leti", "SPECTROview")` for persistent app configuration.

---

## 5. Startup Import Deferral

To ensure fast application startup:

- Heavy scientific libraries (`scipy.*`) and LLM SDKs (`anthropic`, `openai`, `ollama`, `mcp`) must **never** be imported at top-level module scope.
- Import them lazily inside the functions that require them.
- `scipy` is prewarmed in a background thread by `Main._prewarm_heavy_imports()` after the UI is rendered.
- Check with `python -X importtime -c "import spectroview.main"`; enforced by `tests/performance/test_startup_imports.py`.

---

## 6. Public API Stability

Public APIs in `spectroview/api/` (`spectra.py`, `2dmap.py`, `graphs.py`, `fitting.py`, etc.) are stable contracts:

- Never rename, reorder, or remove parameters (even unused ones) without explicit instruction.
- Positional call sites in external scripts, tests, and the AI agent depend on these signatures.
