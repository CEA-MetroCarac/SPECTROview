---
name: documentation
description: Mandatory documentation synchronization policy, the three documentation surfaces, mapping table, and formatting standards.
trigger: model_decision
---

# Documentation Synchronization

## 1. Mandatory Synchronization Policy

Documentation is an essential part of every implementation task, not optional follow-up work. Whenever application code, features, public interfaces, configuration, keyboard shortcuts, or architecture change, agents **must** update the corresponding documentation across **all five supported languages — English (`en`), French (`fr`), German (`de`), Russian (`ru`), and Simplified Chinese (`zh`)** — in the same task.

Never leave any language silently outdated when modifying another, never regress English or French content, and never declare a task complete while documentation or translations remain out of sync.

---

## 2. The Three Documentation Surfaces

`SPECTROview` maintains three multilingual documentation surfaces configured via `mkdocs-static-i18n` (`docs_structure: folder`), with English at the `docs/` root and each translated language isolated in its own subdirectory (`docs/fr/`, `docs/de/`, `docs/ru/`, `docs/zh/`):

| Surface | Location | Audience | Rendered By |
|---|---|---|---|
| **Developer Guide** | `docs/developer/*.md` & `docs/{fr,de,ru,zh}/developer/*.md` | Maintainers and contributors | MkDocs (`mkdocs.yml`) |
| **Public API** | `docs/api/*.md` & `docs/{fr,de,ru,zh}/api/*.md` | External Python API users | MkDocs (`mkdocs.yml`) |
| **User Manual** | `docs/user_manual/*.md` & `docs/{fr,de,ru,zh}/user_manual/*.md` | End users | Online MkDocs (`mkdocs.yml`, `docs_hooks.py`) |

> [!NOTE]
> `docs/user_manual/` (along with `docs/assets/user_manual/`) is the single source of truth for user-facing documentation, opened directly via the User Manual toolbar button (`spectroview.docs_url("user_manual/", get_language())`, resolving to `/user_manual/` for English and `/<lang>/user_manual/` for `fr`, `de`, `ru`, and `zh`). All five languages share centralized assets under `docs/assets/` (including `docs/assets/user_manual/`, `docs/assets/home/`, `docs/assets/visualization/`, and `docs/assets/datasets/`).

---

## 3. Multilingual Documentation Policy (EN / FR / DE / RU / ZH)

- **Folder-Based Locale Convention (`docs_structure: folder`)**: English remains the default language at the top level of `docs/` (`docs/<page>.md`, served at `/`), while each translated language lives in a dedicated mirror subdirectory:
  - French: `docs/fr/<page>.md` (served at `/fr/`)
  - German: `docs/de/<page>.md` (served at `/de/`)
  - Russian: `docs/ru/<page>.md` (served at `/ru/`)
  - Simplified Chinese: `docs/zh/<page>.md` (served at `/zh/`)
  Internal non-nav documents (`docs/log.md`, `docs/roadmaps/`, `docs/paper/`, `docs/developer/theme_design_system.md`) remain English-only and are excluded from the public build via `exclude_docs` in `mkdocs.yml`.
- **Two-Letter Top-Level Directory Constraint**: Under `mkdocs-static-i18n`'s `folder` structure, never create a non-locale top-level directory under `docs/` whose name is two lowercase letters (e.g., `docs/ai/`, `docs/ui/`), as the plugin's `RE_LOCALE` regex treats 2-letter root directories as locale folders.
- **Filesystem-Accurate Relative Asset Paths**: Always write relative links to shared assets according to each file's true position on disk so images and datasets render in both MkDocs and IDE/GitHub Markdown previews:
  - English root pages (`docs/*.md`): `assets/...`
  - English subpages (`docs/user_manual/*.md`): `../assets/user_manual/...`
  - Translated root pages (`docs/<lang>/*.md`): `../assets/...`
  - Translated subpages (`docs/<lang>/user_manual/*.md`): `../../assets/user_manual/...`
  - Internal Markdown page links within the same language (`user_manual/graphs.md`, `../developer/mcp_server.md`, `spectra.md`) stay identical across all locales because every `docs/<lang>/` tree mirrors the English hierarchy.
- **Mandatory Five-Language Sync**: Updating or fixing any page requires updating `docs/<page>.md` and `docs/{fr,de,ru,zh}/<page>.md` in the same task so all versions stay semantically aligned and technically accurate.
- **Adding a New Documentation Page**: Create all five files (`docs/<page>.md` and `docs/{fr,de,ru,zh}/<page>.md`), register `<page>.md` under `nav:` in `mkdocs.yml`, and add its localized title to `nav_translations` under each non-default locale (`fr`, `de`, `ru`, `zh`) in `mkdocs.yml`.
- **Adding a New Language (`<lang>`)**: Create `docs/<lang>/` mirroring the English tree, add a `languages:` block (with `nav_translations`) in `mkdocs.yml`, add `<lang>` to `hero_i18n` in `docs/overrides/partials/home_hero.html`, register its locale stamp in `docs/docs_hooks.py` and `docs/overrides/main.html`, and update `DOCS_LANGUAGES` in `spectroview/__init__.py`.
- **Stable Heading Anchors (`{ #english-slug }`)**:
  - In `docs/de/`, `docs/ru/`, and `docs/zh/` files, every Markdown heading (`#`–`######`) **must** carry an explicit `attr_list` anchor ID matching the English heading slug, e.g. `## **Arbeitsbereich Diagramme** { #workspace-graphs }`. (Inspect English slugs with `python docs/i18n_check.py slugs docs/<page>.md`.)
  - Preserve existing heading IDs when editing `docs/de/`, `docs/ru/`, and `docs/zh/` files, and keep `docs/fr/` `#anchor` links aligned with French heading slugs so existing URLs and cross-page links never break.
- **GUI Terminology & Label Convention**:
  - Reuse terminology from the GUI localization catalogs (`spectroview/resources/i18n/{fr,de,ru,zh}.json`) so documentation matches the live interface.
  - In `docs/de/`, `docs/ru/`, and `docs/zh/`, when an English UI label exists as an exact key in the GUI catalog `strings`, write the catalog translation in bold followed by the English original in parentheses on its **first occurrence on the page** — e.g. `**Plot hinzufügen** (Add plot)`, `**Добавить график** (Add plot)`, `**添加图表** (Add plot)` — and use the translated term thereafter. UI labels not present in the catalog remain verbatim in English. (`docs/fr/` preserves its established English widget-label convention.)
- **Non-Translatable Exclusions**:
  - Write natural, idiomatic scientific and software prose for native readers — never literal machine translations.
  - Keep fenced code blocks (except human-facing quoted labels inside `mermaid` diagrams, which should be translated inside quotes), inline code, API identifiers, class/function/parameter names, CLI commands, configuration keys, file paths, file extensions, keyboard shortcuts, physical units, and LaTeX equations unchanged.
- **Verification Gate**: Before declaring documentation work complete, install docs extras if needed (`pip install -e ".[docs]"`) and validate markdown spacing, five-language parity, structural checks, links, and strict MkDocs build:
  ```powershell
  $env:SPECTROVIEW_DOCS_NO_STAMP="1"
  python -m pytest tests/unit/test_markdown_syntax.py tests/unit/test_docs_i18n.py tests/unit/test_docs_url.py -v
  python docs/i18n_check.py check de
  python docs/i18n_check.py check ru
  python docs/i18n_check.py check zh
  python -m mkdocs build --strict -d .tmp_site_check
  ```
  (Remove `.tmp_site_check` after verifying; use `SPECTROVIEW_DOCS_NO_STAMP=1` during dry-run checks so tracked timestamps in `docs/[<lang>/]user_manual/index.md` are not dirtied.)

---

## 4. Which Documentation File to Touch by Area

| Area | Developer Guide (`docs/developer/`) | User Manual (`docs/user_manual/`) | Public API (`docs/api/`) |
|---|---|---|---|
| **Spectra Workspace** | `spectra.md`, `spectra_store.md` | `spectra_maps.md` | `spectra.md` |
| **Maps Workspace** | `maps.md` | `spectra_maps.md` | `2dmap.md` |
| **Graphs Workspace** | `graphs.md` | `graphs.md` | `graphs.md` |
| **Fitting Engine (VBF)** | `vbf_engine.md` | `spectra_maps.md` | — |
| **File Loading & Formats** | `file_loading.md` | `supported_data.md` | — |
| **Multivariate Analysis (MVA)** | `mva.md` | `mva.md` | — |
| **AI Data Chat & MCP** | `ai_agent.md`, `mcp_server.md` | `ai_agent.md` | — |
| **Quick Calculators** | — | `calculators.md` | `calculators.md` |
| **Settings / Shortcuts / Menus** | — | `settings.md`, `shortcuts.md`, `menu_bar.md`, `save_load.md` | — |
| **Public API Additions** | — | — | `extending.md` + matching API file |

*(For every file listed above, update `docs/<section>/<page>.md` and `docs/{fr,de,ru,zh}/<section>/<page>.md` together.)*

---

## 5. What to Update

- **New Feature or UI Control**: Describe it in the workspace's user-manual page and the developer guide across all five languages (`docs/<section>/<page>.md` and `docs/{fr,de,ru,zh}/<section>/<page>.md`); add any new keyboard shortcut to `user_manual/shortcuts.md` across all five languages.
- **Structural or Architecture Change**: Update `docs/developer/index.md` and `docs/{fr,de,ru,zh}/developer/index.md` project structure and relevant subsystem pages.
- **Changed Behavior or Bug Fix**: Fix existing prose across all five languages immediately — never leave stale descriptions, parameters, or out-of-sync translations.
- **New Public API Function**: Add signature, docstring, and examples to `docs/api/*.md` and `docs/{fr,de,ru,zh}/api/*.md`.

---

## 6. Style & Quality Standards

- **Developer Docs**: MkDocs Material format (Mermaid diagrams, admonitions, and syntax highlighting).
- **User Manual**: Clean, task-oriented Markdown rendered by MkDocs.
- **Conciseness**: Group long reference tables (e.g. `MGraph` fields) by logical category with a pointer to the source file rather than copying volatile lists.

---

## 7. Markdown Formatting Rules for Python-Markdown Compatibility

`SPECTROview` user manual pages and documentation are rendered by **Python-Markdown** (used by MkDocs Material). Python-Markdown enforces John Gruber's standard Markdown specification:

- **Mandatory Blank Line Before Lists**:
  Always insert an empty line between paragraph text and an unordered (`-`, `*`, `+`) or ordered (`1.`) list:
  ```markdown
  <!-- CORRECT -->
  Here is some introductory text:

  - Item 1
  - Item 2

  <!-- INCORRECT (Python-Markdown collapses all items into a single paragraph line) -->
  Here is some introductory text:
  - Item 1
  - Item 2
  ```
  > [!WARNING]
  > CommonMark / GFM parsers (e.g., VS Code or GitHub Markdown preview) allow lists to interrupt paragraphs without a preceding blank line. Python-Markdown does NOT. If the blank line is omitted, the list will render as an unformatted run-on paragraph in both MkDocs (`mkdocs gh-deploy`) and the in-app manual.

- **Mandatory Blank Line Before Tables**:
  Always separate tables from preceding text with a blank line.
- **Lists in Admonitions & Blockquotes**:
  Lists inside admonitions (`!!! note`) and blockquotes (`>`) also require an empty line (matching blockquote / indentation prefix) before the first list item.

---

## 8. Mandatory Screenshots & Visual Assets Synchronization

Whenever code, styling, or UI changes affect buttons, icons, colors, layouts, dialogs, viewers, tables, or themes, agents **must** update and re-capture the corresponding screenshots and illustrations in `docs/assets/user_manual/` alongside Markdown prose:

1. **Modern Dark Mode**:
   - All screenshots and illustrations must consistently represent the application in **Modern Dark mode**.
   - Populate with realistic example datasets (`examples/graphs_NEW.graphs`, `examples/wafers_NEW.maps`, `examples/spectra_NEW.spectra`, `examples/spectroscopic_data/`).
2. **Button Icons & High-Contrast Tiles**:
   - Standalone toolbar/action button images (used in tables in `menu_bar.md`, `spectra_maps.md`, `save_load.md`) must be rendered on a solid dark button tile background (`#28282D`, 1px subtle border `#3E3E46`, rounded corners).
   - **Never** save white vector icon strokes with a transparent background for documentation tables: transparent white icons become completely invisible when users view the MkDocs site in Light theme.
3. **Native Typography (No Headless Tofu Squares)**:
   - **Never** capture text-bearing widgets under `QT_QPA_PLATFORM=offscreen` on Windows. Headless Qt offscreen QPA lacks DirectWrite font engine initialization (`len(QFontDatabase.families()) == 0`), causing text, labels, and table headers to render as missing-glyph square tofu boxes (`□□□□`).
   - Always render widgets with the native platform font engine (`Segoe UI` via standard Windows QPA) so all typography remains crisp and legible.
4. **Clean Presentation**:
   - Crop tightly to the relevant widget or panel; avoid desktop clutter, OS titlebars, or irrelevant windows.
   - Maintain existing filenames and image paths in `docs/assets/user_manual/` whenever possible to preserve Markdown link integrity.
