# Локальный MCP-сервер { #local-mcp-server }

SPECTROview может предоставлять состояние и научные рабочие процессы
запущенного настольного приложения доверенным MCP-клиентам на том же
компьютере. Сервер **отключён по умолчанию**, привязывается только к `127.0.0.1`
и использует MCP Streamable HTTP по адресу `http://127.0.0.1:8765/mcp`, если не
выбран другой порт.

## Архитектура { #architecture }

```mermaid
flowchart TD
    GUI["Интерфейс PySide6"] --> VM["ViewModel рабочих пространств"]
    CHAT["Встроенный ИИ-чат (VMChat + MCPHub)"] --> DESK["create_desktop_mcp_server (74 инструмента, 11 ресурсов, 3 промпта)"]
    CHAT --> CTX["VMChatContext -> SpectroviewApplicationAPI"]
    CTX --> API["SpectroviewApplicationAPI"]
    HTTP["Локальный MCP Streamable HTTP"] --> TOOLS["Общие инструменты FastMCP (server.py)"]
    HTTP --> DESK
    TOOLS --> API
    DESK --> API
    API --> MIXINS["Миксины: datasets / fitting / analysis / graphs"]
    MIXINS --> DISPATCH["Диспетчер главного потока Qt"]
    DISPATCH --> VM
    VM --> STORE["SpectraStore / MGraph / VBF engine / MMVA"]
    MIXINS --> COMPOSE["VGraph и compose_multipanel_figure_from_widgets"]
```

Есть два связанных API:

- `spectroview.api` создаёт независимые headless-пространства для Python-скриптов.
- `spectroview.application.SpectroviewApplicationAPI` управляет запущенной
  настольной сессией. Он состоит из четырёх миксинов (`service_datasets.py`,
  `service_fitting.py`, `service_analysis.py`, `service_graphs.py`) и является
  единой границей MCP.

Слой MCP не содержит алгоритмов аппроксимации, предобработки или рендеринга.
Он переиспользует ViewModel, `SpectraStore`, `graph_control`,
`MPlotRecipeStore`, `MStyleTemplateStore`, `MMVA`, `spectral_parameters`,
`m_quick_calculators` и движок Vectorized Batch Fit. Отрисовка и многопанельная
компоновка переиспользуют `VGraph`, `export_with_theme_override` и
`compose_multipanel_figure_from_widgets`.

### Почему встроенный Streamable HTTP { #why-embedded-streamable-http }

Рассматривались три варианта:

| Архитектура | Решение |
|---|---|
| Встроенный сервер в процессе приложения | Выбран. Прямой доступ к живому состоянию и одна граница диспетчеризации Qt. |
| Отдельный localhost-сервис с IPC | Отклонён. Добавляет лишний протокол и синхронизацию состояния. |
| Отдельный stdio-процесс MCP с мостом IPC | Отклонён для живого состояния, поскольку владельцем состояния уже является GUI. |

Streamable HTTP заменяет устаревший транспорт SSE. Uvicorn работает в
демон-потоке; `LocalMCPRuntime.stop()` гарантирует детерминированную остановку.
ASGI-приложение FastMCP сохраняет проверки localhost Host/Origin.

## Включение и подключение { #enable-and-connect }

1. Откройте **Settings → AI Settings → Local MCP Server**.
2. Включите **Enable local MCP endpoint**.
3. Оставьте порт по умолчанию или выберите свободный порт (1024–65535).
4. Нажмите **Save**. Сервер запустится сразу без перезапуска.
5. Подключите MCP-клиент к отображаемому URL Streamable HTTP:

   ```text
   http://127.0.0.1:8765/mcp
   ```

SPECTROview должен оставаться запущенным. Отключение опции или закрытие
приложения останавливает сервер.

## Безопасность и разрешения { #security-and-permissions }

- Адрес привязки жёстко ограничен IPv4 loopback.
- В этой локальной версии нет аутентификации — не проксируйте порт.
- Инструменты чтения и записи разделены и помечены аннотациями
  `read_only_hint`, `destructive_hint`, `idempotent_hint`, `open_world_hint`.
- Инструменты записи на диск (`export_results`, `export_spectral_data`,
  `export_graph`, `compose_multipanel_figure`, `save_workspace`,
  `save_fit_model_template`, `convert_renishaw_map`) требуют явный путь, не
  создают родительские папки неявно и перезаписывают файлы только при
  `overwrite=true`.
- Удаление данных и графиков никогда не выполняется неявно.
- Все файловые точки входа ИИ/MCP проверяют пути и расширения через `spectroview/ai_features/utils/security.py` (блокировка UNC/устройств, нулевых байтов, чувствительных системных путей и ключей, а также записи внутрь пакета `spectroview/`). `WorkspaceIO.load_workspace` применяет защиту от ZIP-бомб и выхода за каталог (до 5 000 элементов, 2 ГБ после распаковки, коэффициент сжатия >200× свыше 10 МБ), а `LocalMCPRuntime` ограничивает Uvicorn (`timeout_keep_alive=15`, `limit_concurrency=32`).

## Инструменты { #tools }

Внешний настольный профиль предоставляет **74 инструмента** в пяти группах.
Каждый прикладной инструмент возвращает стабильную JSON-обёртку:

```json
{"ok": true, "result": {}}
```

или стабильный код ошибки:

```json
{"ok": false, "error": {"code": "NO_ACTIVE_GRAPH", "message": "No graph is active."}}
```

### Приложение, рабочее пространство и выбор { #application-workspace-and-selection }

| Инструмент | Назначение | Доступ |
|---|---|---|
| `get_application_state` | Активное пространство, выбор, рабочая папка, счётчики, прогресс подгонки, статус MCP | Чтение |
| `get_active_workspace` | Видимая вкладка рабочего пространства | Чтение |
| `set_active_workspace` | Переключить вкладку (`spectra`, `maps`, `graphs`) | Запись |
| `get_current_selection` | Текущий выбор в активном пространстве | Чтение |
| `show_graph` | Вывести окно на передний план и сфокусировать график | Чтение |

### Наборы данных, спектры, карты и сохранение { #datasets-spectra-maps-and-persistence }

| Инструмент | Назначение | Доступ |
|---|---|---|
| `list_datasets` | Каталог спектров, карт и DataFrame со стабильными ID | Чтение |
| `get_dataset_info` | Размер, диапазон X, состояние предобработки/подгонки, координаты и геометрия (`2d_grid`/`wafer`/`line_scan`/`ambiguous`), диаметр пластины (только wafer), метаданные | Чтение |
| `list_spectra` | Постраничный список спектров с флагом активности, координатами и сходимостью | Чтение |
| `get_spectrum` | Исходные/обработанные X/Y плюс бейзлайн, подгонка, пики, невязки и параметры | Чтение |
| `get_current_spectrum` | Выбранный спектр в Spectra/Maps | Чтение |
| `get_active_map` | Конфигурация и метаданные выделения активной карты | Чтение |
| `load_files` | Загрузить спектры, карты, DataFrame или архивы `.spectra`/`.maps`/`.graphs` | Запись |
| `load_dataframe` | Загрузить CSV/TSV/Excel напрямую в Graphs | Запись |
| `select_spectra` | Выбор по имени, индексу, всех или по области ROI (`region`) | Запись |
| `select_map` | Выбрать активную карту, `map_type` (`'2Dmap'`, `'Line Profile'`, `'Wafer_100mm'`, `'Wafer_200mm'`, `'Wafer_300mm'`, `'wafer'` или `'auto'`) и карты для сравнения | Запись |
| `select_dataframe` | Выбрать активный DataFrame в Graphs | Запись |
| `set_spectra_active` | Включить/исключить спектры из пакетной обработки и подгонки | Запись |
| `extract_map_spectra` | Скопировать выбранные/ROI спектры карты в Spectra | Запись |
| `remove_dataset` | Удалить набор данных по `dataset_id` | Разрушающая запись |
| `clear_workspace` | Очистить рабочее пространство | Разрушающая запись |
| `save_workspace` | Сохранить нативный архив `.spectra`, `.maps` или `.graphs` | Запись на диск |
| `export_spectral_data` | Экспорт матрицы X/Y в CSV, TXT или TSV | Запись на диск |
| `export_results` | Экспорт результатов подгонки (или DataFrame Graphs) в CSV/Excel | Запись на диск |
| `convert_renishaw_map` | Конвертация длинного TXT Renishaw InVia в матричный TXT | Запись на диск |

### Предобработка, модели и VBF-подгонка { #preprocessing-fit-models-and-vbf-fitting }

| Инструмент | Назначение | Доступ |
|---|---|---|
| `crop_spectrum` | Обрезка спектрального диапазона | Разрушающая запись |
| `normalize_spectrum` | Деление на `factor` или `mode="max"` | Запись |
| `configure_baseline` | Настроить любой из 7 режимов бейзлайна (`Linear` автоматически привязывается к краям без `points`) | Разрушающая запись |
| `subtract_baseline` | Вычесть настроенный бейзлайн | Разрушающая запись |
| `apply_x_correction` | Выровнять пик Si по 520,7 см⁻¹ (`apply_all=True` или отмена) | Запись |
| `reset_preprocessing` | Сброс `all`, `baseline`, `intensity_correction` (псевдоним: `normalization`) или `x_correction` | Разрушающая запись |
| `detect_peaks` | Адаптивный к шуму поиск пиков (SNR, эмпирическая FWHM, асимметрия, бейзлайн, `calibration_hint`; скан `p95` без `spectrum`; ленивые `scipy.signal`/`scipy.ndimage`) | Чтение |
| `list_fitting_models` | Все 8 моделей VBF, имена параметров, 7 режимов бейзлайна и значения по умолчанию | Чтение |
| `get_fit_configuration` | Прочитать текущую конфигурацию подгонки | Чтение |
| `set_fit_configuration` | Построить валидированную модель VBF (пики, границы, ограничения, диапазон, бейзлайн, оптимизатор) | Разрушающая запись |
| `run_batch_fit_workflow` | Сброс, настройка, пакетная VBF-подгонка, сбор, производные столбцы и передача в Graphs | Разрушающая запись |
| `delete_peaks` | Удалить настроенные пики | Разрушающая запись |
| `list_fit_model_templates` | Список сохранённых JSON-шаблонов моделей | Чтение |
| `load_fit_model_template` | Загрузить JSON-шаблон модели (и опционально запустить подгонку) | Разрушающая запись |
| `save_fit_model_template` | Сохранить активную модель как JSON-шаблон | Запись на диск |
| `fit_spectrum` | Запустить VBF (`scope`: `auto`, `selected`, `active_map`, `all`; опционально `wait=true`) | Разрушающая запись |
| `get_fit_status` | Прогресс, %, сообщение, тайминги и число сошедшихся спектров | Чтение |
| `cancel_fit` | Остановить текущую подгонку через `stop_fit()` | Разрушающая запись |
| `get_fit_results` | Собрать/разбить на страницы, фильтровать сходимость, `r2_summary`, `fit_quality` (предупреждения о пропущенных пиках и границах), отправить в Graphs | Запись |
| `enrich_fit_results` | Добавить вычисляемый столбец выражением или из имени файла | Запись |
| `send_results_to_graphs` | Отправить результаты подгонки в Graphs | Запись |

Поддерживаемые модели VBF: `Lorentzian`, `Gaussian`, `PseudoVoigt`,
`GaussianAsym`, `LorentzianAsym`, `Fano`, `DecaySingleExp`, `DecayBiExp`.

Поддерживаемые режимы бейзлайна: `arpls`, `airpls`, `asls`, `modpoly`,
`sonneveld_vesser`, `Linear`, `Polynomial`.

### Анализ данных, MVA и калькуляторы { #data-analysis-mva-and-calculators }

| Инструмент | Назначение | Доступ |
|---|---|---|
| `query_dataframe` | Валидированный pandas-запрос / агрегация | Чтение |
| `get_statistics` | Описательная статистика для столбцов | Чтение |
| `analyze_dataframe` | Статистика, квантили, `group_by`, корреляции Пирсона/Спирмена | Чтение |
| `transform_dataframe` | Фильтрация строк и/или вычисление одного или нескольких столбцов (`new_columns` или одиночное выражение) | Запись |
| `run_pca` | PCA через нативный `MMVA`, опционально в Graphs | Запись |
| `run_nmf` | NMF через нативный `MMVA`, опционально в Graphs | Запись |
| `compute_spectral_parameters` | 8 нативных параметров полос и отношение интенсивностей | Запись |
| `get_map_heatmap` | Пространственные экстремумы и статистика зон/квадрантов (пусто для `2Dmap`; `include_grid=True` для исходной 2D-сетки, фильтр по `dataset_id`) | Чтение |
| `extract_map_profile` | Профиль вдоль отрезка (опционально `dataset_id`; `RegularGridInterpolator`) | Запись |
| `spectroscopy_calculator` | `spot_size`, `penetration_depth`, `absolute_units`, `raman_shift` | Чтение |

### Нативное пространство Graphs и экспорт { #native-graph-workspace-and-export }

Поддерживаются все **20 нативных стилей графиков**, валидируемых через
`plot_registry.py` и `MGraph`: `point`, `scatter`, `box`, `bar`, `line`,
`trendline`, `histogram`, `wafer`, `2Dmap`, `line_scatter`, `step`, `errorbar`,
`violin`, `kde`, `ecdf`, `strip`, `hist2d`, `waterfall`, `contour`,
`corr_matrix`. Все изменяемые поля `MGraph` доступны через типизированный
`GraphPatch` (`other_properties`), а **10 встроенных пресетов стилей** можно
выбрать через `style_preset` или применить ко всем открытым графикам с помощью
`apply_graph_style(graph_id="all", ...)`.

| Инструмент | Назначение | Доступ |
|---|---|---|
| `describe_graph_capabilities` | Просмотр всех 20 типов графиков, требований к осям, 10 пресетов стилей, палитр и схемы настройки | Чтение |
| `list_graphs` | Полные типизированные конфигурации `MGraph` | Чтение |
| `get_active_graph` | Конфигурация активного графика | Чтение |
| `plot_graph` | Создать нативный график (`x`/`y` необязательны для унарных/матричных стилей; опционально `style_preset`; `wafer_size` определяется автоматически, если не указан) | Запись |
| `plot_graphs` | Пакетное создание графиков (автоопределение `wafer_size` для каждого графика); опционально сохранить `recipe_name` | Запись |
| `update_graph` | Типизированное частичное обновление любых полей `MGraph` плюс опциональные `style_preset` и `wafer_size` | Запись |
| `duplicate_graph` | Дублировать открытый график | Запись |
| `delete_graph` | Закрыть выбранные или все графики | Разрушающая запись |
| `undo_graph_action` | Отменить последнее действие в Graphs | Запись |
| `redo_graph_action` | Повторить отменённое действие в Graphs | Запись |
| `list_graph_styles_and_recipes` | Встроенные пресеты, шаблоны стилей, палитры, рецепты, пресеты журналов, форматы экспорта | Чтение |
| `apply_graph_style` | Применить пресет, шаблон, стиль исходного графика или сброс к одному графику, `'active'` или `'all'` | Запись |
| `save_graph_style_template` | Сохранить стиль графика как шаблон | Запись |
| `save_plot_recipe` | Сохранить графики как рецепт | Запись |
| `apply_plot_recipe` | Применить рецепт к DataFrame | Запись |
| `export_graph` | Экспорт PNG/TIFF/SVG/PDF/EPS (DPI 72–1200, прозрачность, тема, размер, пресет журнала) | Запись на диск |
| `compose_multipanel_figure` | Собрать несколько графиков в сетку с общими/панельными подписями и экспортировать | Запись на диск |
| `get_skill` | Загрузить модульный предметный навык SPECTROview (`mode="mcp"|"full"`) или справочник `references/*.md` | Чтение |
| `query_skill_resource` | Выполнить запрос, фильтрацию или сопоставление пиков по ресурсу CSV/TSV/JSON/YAML/MD/TXT навыка | Чтение |

## Ресурсы и промпты { #resources-and-prompts }

### Ресурсы { #resources }

| URI | Содержимое |
|---|---|
| `spectroview://application/state` | Сводка состояния и прогресс подгонки |
| `spectroview://workspace/current` | Текущее пространство и выбор |
| `spectroview://datasets` | Компактный каталог загруженных наборов |
| `spectroview://dataframes/detail` | Столбцы, примеры и предпросмотр DataFrame |
| `spectroview://graphs/detail` | Конфигурации всех графиков |
| `spectroview://graphs/current` | Активный график или типизированная ошибка |
| `spectroview://fit/current` | Активная модель подгонки или ошибка |
| `spectroview://fit/results` | Предпросмотр собранных результатов подгонки |
| `spectroview://capabilities` | Стили, параметры, модели, бейзлайны и пресеты |
| `spectroview://styles_and_recipes` | Шаблоны стилей, рецепты, пресеты и форматы |
| `spectroview://skills` | Каталог модульных предметных навыков SPECTROview и справочных руководств |

### Промпты { #prompts }

| Промпт | Сценарий |
|---|---|
| `spectrum_fitting_workflow` | Одиночный спектр: загрузка → поиск пиков → бейзлайн → подгонка → невязки |
| `hyperspectral_map_workflow` | Карта: загрузка → бейзлайн → пакетная подгонка → анализ → PCA → карты → экспорт |
| `publication_plotting_workflow` | Проверка DataFrame → многопанельная компоновка → стиль → экспорт для журнала |

## Пример рабочего процесса { #example-workflow }

```json
// 1. Configure and run a single-spectrum fit
{"tool": "configure_baseline", "arguments": {"workspace": "spectra", "mode": "arpls", "coef": 5.0, "subtract": true}}
{"tool": "set_fit_configuration", "arguments": {
  "workspace": "spectra",
  "peaks": [{"model": "Lorentzian", "x0": 520.5, "fwhm": 4.0, "min_fwhm": 0.5, "max_fwhm": 20.0}]
}}
{"tool": "fit_spectrum", "arguments": {"workspace": "spectra", "wait": true, "timeout": 30.0}}
{"tool": "get_fit_results", "arguments": {"workspace": "spectra", "collect": true, "send_to_graphs_as": "si_fit"}}

// 2. Plot in native Graph workspace and export for publication
{"tool": "plot_graph", "arguments": {
  "df_name": "map_fit", "x": "X", "y": "Y", "z": "Peak1_x0", "plot_style": "2Dmap", "color_palette": "viridis"
}}
{"tool": "export_graph", "arguments": {
  "graph_id": 1, "output_path": "/tmp/si_map.pdf", "fmt": "pdf", "journal_preset": "Nature - single column (89 mm)"
}}
```

## Потокобезопасность { #thread-safety }

HTTP/ASGI-поток никогда не обращается к состоянию Qt напрямую.
`QtMainThreadDispatcher` выполняет вызовы в главном потоке `QApplication` и
возвращает `MAIN_THREAD_TIMEOUT` при зависании.

Подгонка выполняется в `VBFthread`. Клиенты могут использовать
`fit_spectrum(..., wait=true)` или опрашивать `get_fit_status` (и отменять
через `cancel_fit`). Для Maps `scope="auto"` подгоняет все активные пиксели
активной карты.

## Совместимость со встроенным ИИ-чатом { #existing-ai-chat-compatibility }

И внешние MCP-клиенты (`LocalMCPRuntime`), и встроенный ИИ-чат (`VMChat` +
`VChatPanel`) используют одну и ту же фабрику `create_desktop_mcp_server`
(`spectroview/ai_features/config/servers.yaml`). `Main` передаёт
`self.application_api` в `VChatPanel`, поэтому `VMChatContext` напрямую
делегирует все 74 инструмента, 11 ресурсов (через `get_context`) и 3 промпта
в `SpectroviewApplicationAPI`. `MCPHub._submit()` вызывает
`QCoreApplication.processEvents()` в главном потоке Qt, исключая взаимную
блокировку с `QtMainThreadDispatcher`, а `MAX_APP_AGENT_TURNS = 200`
(настраивается от `50` до `1000` через `MSettings.get_ai_max_agent_turns()`) поддерживает
многошаговые сценарии. Компактная фабрика
`create_mcp_server(..., include_application_tools=False)` сохранена для
изолированных модульных тестов DataFrame.

## Добавление новой возможности { #adding-a-capability }

1. Переиспользуйте или добавьте операцию в Model/ViewModel или `spectroview.api`.
2. Добавьте метод в нужный миксин `spectroview/application/service_*.py` (тяжёлые импорты — ленивые).
3. Зарегистрируйте типизированный инструмент/ресурс/промпт в `spectroview/ai_features/mcp/desktop_tools.py` с `ToolAnnotations`.
4. Добавьте модульные и сквозные MCP-тесты.
5. Обновите `hidden_imports` в `main.spec` и все пять языковых версий этой страницы.

## Устранение неполадок { #troubleshooting }

- **Отказ в соединении:** включите сервер в настройках и держите SPECTROview открытым.
- **HTTP 421:** используйте `127.0.0.1` или `localhost`.
- **`APPLICATION_NOT_READY`:** приложение запускается/останавливается или активен внутренний профиль.
- **`MAIN_THREAD_TIMEOUT`:** модальный диалог блокирует цикл событий Qt.
- **`OVERWRITE_REQUIRED`:** передайте `overwrite=true` явно.

## Оставшиеся ограничения { #remaining-limitations }

- Нет общего инструмента сглаживания из-за отсутствия единого контракта в рабочем пространстве.
- Интерактивное удаление космических лучей и перетаскивание точек бейзлайна остаются только в GUI (точки можно передать в `configure_baseline` для `Linear`/`Polynomial`).
- Нет аутентификации, удалённой привязки, TLS, sampling и elicitation.
- Нет потоковых MCP-уведомлений о прогрессе VBF; используйте `fit_spectrum(wait=true)` или `get_fit_status`.
- Настройки отображения Maps Viewer и прямой экспорт его холста не открыты; карты экспортируются через Graphs (`wafer`/`2Dmap`).
