## **Навыки ИИ** { #ai-skills }

**Навыки ИИ** (*AI Skills*) — это модульные пакеты Markdown (с дополнительными руководствами и базами CSV/JSON/YAML), которые объясняют [ИИ-чату](ai_chat.md) и [клиентам MCP](mcp_tools.md), **как именно выполнять ваши научные процедуры** без изменения исходного кода приложения.

Если **[инструменты MCP](mcp_tools.md)** задают, *что* может делать SPECTROview, то **навыки ИИ** описывают *вашу методику, допуски и справочные знания*.

---

### **1. Встроенные и пользовательские навыки** { #1-built-in-skills-vs-user-defined-skills }

| Параметр | Встроенные навыки | Пользовательские навыки |
|---|---|---|
| **Расположение** | Поставляются со SPECTROview (`skills/`) | `<Рабочая папка>/skills/<имя>/` |
| **Состав** | `spectroview-spectroscopy`, `spectroview-raman-pl-interpretation`, `spectroview-publication-plotting` | Любые ваши протоколы, базы и сценарии |
| **Изменение / удаление** | Только для чтения | Полное редактирование, импорт и удаление |
| **Настройка встроенного** | Нажмите **Создать копию** (Customize Copy) | Прямое редактирование в редакторе |
| **Включение / отключение** | Доступно в любой момент | Доступно в любой момент |
| **Исполняемые скрипты** | Только внутренние CLI-утилиты | **Заблокированы** по соображениям безопасности |
| **Обновления приложения** | Обновляются вместе с релизами | Сохраняются между обновлениями |

---

### **2. Управление в настройках (вкладка `Навыки ИИ`)** { #2-managing-skills-in-settings-ai-skills-tab }

Откройте **Настройки** (Settings, `Ctrl + Shift + S`) и выберите **Навыки ИИ** (AI Skills).

- **Панель папки**: показывает `<Рабочая папка>/skills/`, кнопки **Открыть папку** (Open Folder) и **Перезагрузить** (Reload). Если рабочая папка не задана, нажмите **Настроить рабочую папку…** (см. [Настройки](settings.md#1-spectroview-working-folder-preferences-general-tab)).
- **Панель действий**:
  - **Новый навык** (New Skill) — открывает редактор с 4 шаблонами (*Пустой навык*, *Протокол подгонки КР / ФЛ*, *Научная справочная база данных*, *Сценарий анализа и визуализации*).
  - **Импорт папки…** (Import Folder…) — проверяет и устанавливает папку с `SKILL.md`.
  - **Импорт ZIP…** (Import ZIP…) — безопасно распаковывает и проверяет `.zip`-архив.
  - **Редактировать** (Edit) — открывает редактор инструкций и ресурсов `references/` / `data/`.
  - **Создать копию** (Customize Copy) — создаёт редактируемую копию без `scripts/`.
  - **Удалить** (Delete) — удаляет пользовательский навык после подтверждения.
- **Таблица**: флажок **Активен** (Active) сразу включает/выключает навык без перезапуска; есть поиск и фильтр по источнику.
- **Инспектор навыка**: отображает метаданные и предпросмотр `SKILL.md`, `references/*` и `data/*`.

!!! note "Защита от перезаписи и безопасная миграция"
    При совпадении имён программа всегда запрашивает подтверждение. При смене **Рабочей папки** SPECTROview предлагает **скопировать** существующие навыки в новую папку, сохраняя оригиналы.

---

### **3. Структура папки пользовательского навыка** { #3-user-skill-directory-structure }

```text
<Working Folder>/
└── skills/
    ├── mos2-fitting-protocol/
    │   ├── SKILL.md
    │   └── references/
    │       └── notes.md
    ├── raman-reference-database/
    │   ├── SKILL.md
    │   └── data/
    │       └── reference_peaks.csv
    └── my-analysis-workflow/
        └── SKILL.md
```

- **`SKILL.md`** *(обязательно)*: YAML-заголовок (`name`, `description`, опционально `category`, `workspaces`, `triggers`, `version`, `author`) и инструкции Markdown.
- **`references/`** *(опционально)*: справочные файлы `.md` и `.txt`.
- **`data/`** *(опционально)*: научные таблицы и базы (`.csv`, `.tsv`, `.json`, `.yaml`, `.yml`, `.txt`, `.md`).

Исполняемые файлы (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js` и др.) и внешние символические ссылки блокируются автоматически.

---

### **4. Эффективная работа с контекстом и токенами** { #4-how-ai-chat-discovers-uses-skills-efficiently }

1. **Ноль лишних токенов на простых запросах**: приветствия и простые действия UI не подгружают навыки.
2. **Компактный индекс**: для активных пользовательских навыков передаётся только **одна строка** с кратким описанием.
3. **Загрузка по требованию**: до **2 релевантных навыков** подключаются автоматически (`triggers`, имя, описание, область).
4. **Структурированный поиск**: для больших баз `data/*.csv|tsv|json|yaml` ИИ вызывает `query_skill_resource` (`filters`, `target_values`, `tolerance`).
5. **Мгновенная синхронизация**: изменения видны ИИ-чату и MCP-серверу сразу без перезапуска.

!!! warning "Граница доверия"
    Пользовательские навыки помечаются как недоверенный пользовательский контент (`<user_skill>`, `trust_level="user_provided"`) и не могут переопределять системные правила безопасности и разрешения инструментов.

---

### **5. Готовые примеры навыков** { #5-ready-to-use-skill-examples }

Вставьте любой пример в **Настройки → Навыки ИИ → Новый навык** или сохраните в `<Рабочая папка>/skills/<имя>/` и нажмите **Перезагрузить**.

#### **Пример 1 — Пользовательский протокол подгонки КР** { #example-1-customized-raman-fitting-protocol }

Путь: `<Рабочая папка>/skills/mos2-raman-protocol/SKILL.md`

```markdown
---
name: mos2-raman-protocol
description: Optimized Raman fitting protocol for monolayer and few-layer MoS2 on Si/SiO2 substrates.
category: fitting
workspaces:
  - spectra
  - maps
triggers:
  - mos2 fitting protocol
  - optimized fitting protocol
  - mos2 protocol
---

# MoS2 Raman Fitting Protocol (532 nm)

## Spectral Window & Preprocessing

1. Inspect loaded datasets with `list_datasets` and check peak locations using `detect_peaks(xmin=350, xmax=540)`.
2. If a Si substrate peak is present near `520.7 cm⁻¹`, calibrate the X axis with `apply_x_correction(apply_all=True)`.
3. Crop to `350–430 cm⁻¹` (or fit only inside `range_min=350, range_max=430` to exclude the Si peak).
4. Subtract a linear endpoint-anchored baseline: `configure_baseline(mode="Linear", subtract=True, apply_all=True)`.

## Peak Model & Constraints

| Peak | Model | Initial x0 (cm⁻¹) | FWHM bounds (cm⁻¹) | Max shift (cm⁻¹) |
|---|---|---|---|---|
| E¹₂g | `Lorentzian` | 384.5 | 1.5–12.0 | 6.0 |
| A₁g | `Lorentzian` | 404.0 | 2.0–15.0 | 6.0 |

## Execution Sequence

1. Apply the model with `run_batch_fit_workflow` (for maps) or `set_fit_configuration` + `fit_spectrum` (for single spectra).
2. Check `fit_quality` warnings for unmodeled shoulders (possible defect or LA(M) mode near `227 cm⁻¹`) or pegged FWHM bounds.
3. Compute peak separation `delta_w = center_A1g - center_E1_2g` (`~18–19 cm⁻¹` monolayer, `~21–23 cm⁻¹` bilayer, `~25 cm⁻¹` bulk).
4. Report centers, FWHM, peak areas, `delta_w`, and `R²`.
```

#### **Пример 2 — Научная справочная база КР/ФЛ** { #example-2-ramanpl-scientific-reference-database }

Структура папки:

```text
<Working Folder>/skills/raman-pl-reference-db/
├── SKILL.md
└── data/
    └── reference_peaks.csv
```

Файл `data/reference_peaks.csv`:

```csv
material,technique,position,unit,mode,tolerance,assignment,reference
Si,Raman,520.7,cm-1,F2g,1.5,First-order optical phonon (calibration reference),Parker et al. 1967
Si,Raman,302.0,cm-1,2TA,5.0,Second-order transverse acoustic phonon,Temple & Hathaway 1973
MoS2,Raman,384.5,cm-1,E1_2g,2.5,In-plane optical vibration (strain sensitive),Li et al. 2012
MoS2,Raman,404.0,cm-1,A1g,2.5,Out-of-plane sulfur vibration (doping sensitive),Li et al. 2012
WS2,Raman,355.5,cm-1,E1_2g,2.5,In-plane optical mode,Berkdemir et al. 2013
WS2,Raman,417.5,cm-1,A1g,2.5,Out-of-plane optical mode,Berkdemir et al. 2013
Graphene,Raman,1350.0,cm-1,D,15.0,Defect-activated breathing mode,Ferrari et al. 2006
Graphene,Raman,1582.0,cm-1,G,8.0,In-plane sp2 C-C stretching mode,Ferrari et al. 2006
Graphene,Raman,2685.0,cm-1,2D,25.0,Second-order zone-boundary phonon,Ferrari et al. 2006
MoS2,PL,1.85,eV,A-exciton,0.04,Direct bandgap exciton emission (monolayer),Mak et al. 2010
WS2,PL,2.01,eV,A-exciton,0.04,Direct bandgap exciton emission (monolayer),Zhao et al. 2013
```

Файл `SKILL.md`:

```markdown
---
name: raman-pl-reference-db
description: Personal Raman and PL reference peak database for identifying peaks and citing literature.
category: reference-database
workspaces:
  - spectra
  - maps
triggers:
  - reference database
  - identify peaks
  - compare reference
  - peak assignment
---

# Raman & PL Scientific Reference Database

## Lookup Procedure

1. Measure experimental peak positions using `detect_peaks` or `get_fit_results`.
2. **Never read the full CSV file into context.** Call `query_skill_resource`:
   - `skill_name="raman-pl-reference-db"`
   - `resource="data/reference_peaks.csv"`
   - `target_values=[...]` (list of measured peak centers)
   - `tolerance=3.0` (adjust to `0.05` for PL in eV or `15.0` for broad carbon D/2D bands)
   - Optional: `filters={"technique": "Raman"}` or `filters={"material": "MoS2"}`.
3. Present a comparison table with Measured Position, Matched Reference, Delta (`_delta`), Mode Assignment, and Literature Citation.
4. Distinguish confirmed assignments (delta within tolerance) from tentative candidates.
```

#### **Пример 3 — Пользовательский сценарий спектрального анализа** { #example-3-customized-spectral-analysis-workflow }

Путь: `<Рабочая папка>/skills/standard-comparison-workflow/SKILL.md`

```markdown
---
name: standard-comparison-workflow
description: Standard end-to-end preprocessing, peak fitting, parameter extraction, and comparison plotting workflow.
category: workflow
workspaces:
  - spectra
  - maps
  - graphs
triggers:
  - standard workflow
  - standard visualization
  - compare spectra
  - standard analysis
---

# Standard Spectral Comparison Workflow

## Step 1 — Inspect & Preprocess

1. Run `list_datasets` and `get_dataset_info` to confirm X ranges, sample count, and spatial geometry (`2Dmap`, `wafer`, or `Line Profile`).
2. Apply `configure_baseline(mode="arpls", coef=5.0, subtract=True, apply_all=True)` unless spectra are already baseline-subtracted.
3. Ask before normalizing if absolute intensities must be preserved.

## Step 2 — Peak Detection & Batch Fitting

1. Run `detect_peaks` on the spectral window of interest.
2. Fit all active spectra using `run_batch_fit_workflow(..., send_to_graphs_as="comparison_results")`.
3. Review `fit_quality` warnings and summarize any unconverged or low-`R²` spectra (`R² < 0.90`).

## Step 3 — Statistical Summary & Visualization

1. Call `analyze_dataframe(df_name="comparison_results")` to compute mean, std, and min/max per group.
2. Create complementary native graphs using `plot_graphs`:
   - `box` or `violin` plot comparing peak center across sample groups.
   - `scatter` plot of FWHM vs peak center colored by sample.
   - `histogram` of `R2` to verify overall fit quality.
   - `wafer` or `2Dmap` plot if spatial coordinates are available.
3. Keep SPECTROview's default color palettes unless asked for a specific palette or preset.
```

---

### **6. Устранение неполадок** { #6-troubleshooting }

| Симптом | Причина и решение |
|---|---|
| **Кнопки отключены** | Сначала задайте **Рабочую папку** в **Настройки → Общие**. |
| **Редактировать / Удалить недоступны** | Встроенные навыки защищены от записи. Нажмите **Создать копию**. |
| **Метка `[Invalid]` в баннере** | Проверьте файл `SKILL.md`, блок YAML между `---`, строчное имя `name` и непустое `description`. |
| **Импорт ZIP отклонён** | В архиве должен быть один навык без `..`, симлинков и исполняемых файлов (`.py`, `.sh`, `.bat`, `.ps1`, `.exe`, `.js`). |
| **ИИ не применяет навык** | Проверьте флажок **Активен**, добавьте `triggers:` или укажите имя навыка в запросе. |
| **Большой CSV обрезан в `get_skill`** | Используйте `query_skill_resource` с `target_values`, `tolerance` или `filters`. |
