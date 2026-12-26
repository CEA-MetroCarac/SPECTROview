## **Инструменты MCP** { #mcp-tools }

**Model Context Protocol (MCP)** — это открытый стандарт, позволяющий ИИ-моделям безопасно вызывать структурированные функции приложения. В SPECTROview единый сервер MCP обслуживает одновременно:

1. **Встроенный [ИИ-чат](ai_chat.md)** (подключается автоматически без настройки).
2. **Внешние ИИ-клиенты** (Claude Code, Claude Desktop, Cursor, VS Code, Antigravity или скрипты) через `http://127.0.0.1:8765/mcp`.

Каталог включает **74 типизированных инструмента**, **11 ресурсов только для чтения** и **3 промпта рабочих процессов**.

---

### **1. Как ИИ использует инструменты MCP в SPECTROview** { #1-how-ai-uses-mcp-tools-in-spectroview }

Вместо генерации временных скриптов или ручного экспорта CSV ИИ-агент напрямую вызывает инструменты MCP:

1. **Осмотр** — читает состояние через `get_context` (`spectroview://...`) или инструменты чтения (`list_datasets`, `get_dataset_info`, `detect_peaks`).
2. **Инструкции** — получает руководства и обращается к пользовательским базам CSV/JSON через `get_skill` и `query_skill_resource` (см. [Навыки ИИ](ai_skills.md)).
3. **Выполнение** — запускает предобработку, VBF-подгонку, MVA, пространственную статистику и построение графиков.
4. **Проверка и экспорт** — анализирует предупреждения `fit_quality`, корректирует стиль или сохраняет файлы по явному запросу.

Каждому вызову соответствует единый JSON-конверт:

```json
{"ok": true, "result": { ... }}
```

или при ошибке:

```json
{"ok": false, "error": {"code": "ERROR_CODE", "message": "Actionable details"}}
```

---

### **2. Категории инструментов (74 инструмента)** { #2-tool-categories-74-tools }

| Категория | Основные инструменты | Назначение |
|---|---|---|
| **Области, наборы данных и сохранение** | `get_application_state`, `get_active_workspace`, `set_active_workspace`, `load_files`, `list_datasets`, `get_dataset_info`, `get_active_map`, `list_spectra`, `select_spectra`, `select_map`, `select_dataframe`, `set_spectra_active`, `extract_map_spectra`, `save_workspace`, `export_spectral_data`, `convert_renishaw_map`, `remove_dataset`, `clear_workspace` | Открытие файлов/архивов, проверка метаданных и геометрии (`2Dmap`, `wafer`, `Line Profile`), фильтрация ROI, управление выделением, сохранение и экспорт. |
| **Предобработка спектров** | `configure_baseline`, `apply_x_correction`, `reset_preprocessing`, `crop_spectrum`, `normalize_spectrum` | Обрезка, нормировка, калибровка оси X по Si `520,7 см⁻¹` (`apply_all=True`), все 7 режимов базовой линии (`Linear` с автопривязкой). |
| **Поиск пиков и VBF-подгонка** | `detect_peaks`, `list_fitting_models`, `set_fit_configuration`, `run_batch_fit_workflow`, `fit_spectrum`, `delete_peaks`, `get_fit_configuration`, `get_fit_status`, `cancel_fit`, `get_fit_results`, `enrich_fit_results`, `send_results_to_graphs`, `list_fit_model_templates`, `load_fit_model_template`, `save_fit_model_template` | Адаптивный поиск пиков (`p95`-скан, `calibration_hint`), 8 моделей, JSON-шаблоны, пакетная подгонка с `fit_quality` и передача в **Графики**. |
| **Анализ, MVA и карты** | `query_dataframe`, `transform_dataframe`, `analyze_dataframe`, `get_statistics`, `run_pca`, `run_nmf`, `compute_spectral_parameters`, `get_map_heatmap`, `extract_map_profile`, `spectroscopy_calculator` | Фильтрация таблиц, производные столбцы, PCA/NMF, спектральные метрики, тепловые карты со статистикой `Zone`/`Quadrant`, извлечение профилей, 4 калькулятора. |
| **Нативные «Графики» и экспорт** | `describe_graph_capabilities`, `list_graphs`, `get_active_graph`, `plot_graph`, `plot_graphs`, `update_graph`, `duplicate_graph`, `delete_graph`, `show_graph`, `undo_graph_action`, `redo_graph_action`, `apply_graph_style`, `list_graph_styles_and_recipes`, `save_graph_style_template`, `save_plot_recipe`, `apply_plot_recipe`, `export_graph`, `compose_multipanel_figure` | Все 20 стилей и 10 пресетов, шаблоны/рецепты, отмена/повтор, экспорт (`PNG`/`TIFF`/`SVG`/`PDF`/`EPS`, 72–1200 DPI, пресеты журналов). |
| **Навыки ИИ и запрос к ресурсам** | `get_skill`, `query_skill_resource` | Подгрузка инструкций навыков и фильтрация/поиск совпадений пиков (`target_values`, `tolerance`) в CSV/TSV/JSON/YAML базах без загрузки файла целиком. |

Полные схемы и расширение описаны в разделе [Руководство разработчика — Локальный MCP-сервер](../developer/mcp_server.md).

#### **11 ресурсов только для чтения (`spectroview://`)** { #11-read-only-resources-spectroview }

- `application/state`, `workspace/current`, `datasets`, `dataframes/detail`
- `graphs/current`, `graphs/detail`, `styles_and_recipes`, `capabilities`
- `fit/current`, `fit/results`, `skills`

*(Встроенный ИИ-чат читает их через инструмент `get_context(uri=...)`.)*

#### **3 промпта рабочих процессов** { #3-workflow-prompts }

- `spectrum_fitting_workflow` — осмотр → предобработка → подгонка → отчёт.
- `hyperspectral_map_workflow` — загрузка карты → пакетная подгонка → Графики → экспорт.
- `publication_plotting_workflow` — сборка многопанельной фигуры и экспорт.

---

### **3. Подключение внешних ИИ-клиентов** { #3-connecting-external-ai-harnesses }

#### **Шаг 1: Включение локального MCP-сервера** { #step-1-enable-the-local-mcp-server }

1. Откройте **Настройки** (Settings, `Ctrl + Shift + S`) → **Настройки ИИ**.
2. В разделе **Локальный MCP-сервер** включите **Enable local Model Context Protocol (MCP) endpoint**.
3. Оставьте порт **`8765`** (или выберите свободный порт в диапазоне `1024–65535`).
4. Нажмите **Сохранить** (Save) — адрес `http://127.0.0.1:8765/mcp` станет доступен сразу.

Держите SPECTROview открытым на время работы клиента.

#### **Шаг 2: Настройка клиента** { #step-2-configure-your-client }

=== "Claude Code"

    ```bash
    claude mcp add --transport http spectroview http://127.0.0.1:8765/mcp
    ```

=== "Claude Desktop / Antigravity / Cursor"

    ```json
    {
      "mcpServers": {
        "spectroview": {
          "url": "http://127.0.0.1:8765/mcp"
        }
      }
    }
    ```

=== "VS Code (MCP)"

    ```json
    {
      "servers": {
        "spectroview": {
          "type": "http",
          "url": "http://127.0.0.1:8765/mcp"
        }
      }
    }
    ```

=== "Generic Streamable HTTP"

    ```text
    Transport: Streamable HTTP
    URL:       http://127.0.0.1:8765/mcp
    Host:      127.0.0.1 or localhost only
    ```

---

### **4. Примеры сценариев MCP** { #4-practical-mcp-workflow-examples }

#### **Пример A — Автоматическая подгонка одного спектра** { #example-a-automated-single-spectrum-fit }

1. `load_files(workspace="spectra", file_paths=["/path/to/MoS2_Raman.spc"])`
2. `detect_peaks(dataset_id="spectra:MoS2_Raman", xmin=330, xmax=490)`
3. `set_fit_configuration(workspace="spectra", baseline={"mode": "Linear", "is_subtracted": True}, peaks=[{"model": "Lorentzian", "x0": 384.5}, {"model": "Lorentzian", "x0": 404.0}])`
4. `fit_spectrum(workspace="spectra", wait=True)`
5. `get_fit_results(workspace="spectra", collect=True)`

#### **Пример B — Сопоставление пиков с пользовательской базой** { #example-b-peak-matching-against-a-user-skill-database }

1. `detect_peaks(dataset_id="spectra:unknown_sample")` → возвращает `[384.8, 403.5, 520.9]`.
2. `query_skill_resource(skill_name="my-raman-database", resource="data/reference_peaks.csv", target_values=[384.8, 403.5, 520.9], tolerance=3.0)` → возвращает совпадения, отсортированные по минимальному `|_delta|`.

#### **Пример C — Пакетная подгонка, анализ и многопанельный экспорт** { #example-c-batch-fit-analyze-multi-panel-export }

1. `run_batch_fit_workflow(workspace="maps", peaks=[...], baseline={"mode": "arpls", "is_subtracted": True}, send_to_graphs_as="batch_fit")`
2. `analyze_dataframe(df_name="batch_fit")`
3. `plot_graphs(plots=[...])`
4. `compose_multipanel_figure(graph_ids=[1, 2], output_path="/path/to/fig.pdf", shared_labels=True, show_panel_labels=True, overwrite=False)`

---

### **5. Безопасность и диагностика** { #5-security-troubleshooting }

!!! warning "Локальные ограничения безопасности"
    - Привязка строго к **`127.0.0.1`** — сервер недоступен из локальной сети и интернета.
    - Все инструменты снабжены `ToolAnnotations` (только чтение, изменение, разрушающее действие, запись файла).
    - Инструменты записи не создают родительские папки скрытно и не перезаписывают файлы без `overwrite=true`.

| Симптом | Причина и решение |
|---|---|
| **Отказ в подключении** | Включите **Локальный MCP-сервер** в **Настройки → Настройки ИИ**, нажмите **Сохранить** и не закрывайте SPECTROview. |
| **HTTP 421 Misdirected Request** | Используйте `http://127.0.0.1:<port>/mcp` или `http://localhost:<port>/mcp`. |
| **`APPLICATION_NOT_READY`** | Дождитесь завершения запуска приложения и повторите запрос. |
| **`MAIN_THREAD_TIMEOUT`** | Закройте открытые модальные окна и повторите вызов. |
| **`OVERWRITE_REQUIRED`** | Целевой файл уже существует; явно передайте `overwrite=true` или выберите другой путь. |
| **`SKILL_DISABLED`** | Включите навык обратно во вкладке **Настройки → Навыки ИИ**. |
