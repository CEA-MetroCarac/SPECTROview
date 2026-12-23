---
hide:
  - navigation
  - toc
  - title
---

<p align="center" class="hero-badges">
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/v/spectroview.svg?color=blue&logo=pypi&logoColor=white" alt="Версия PyPI"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/pyversions/spectroview.svg?color=yellow&logo=python&logoColor=white" alt="Версии Python"></a>
    <a href="https://pypi.org/project/spectroview/"><img src="https://img.shields.io/pypi/dm/spectroview.svg?color=green&label=downloads" alt="Загрузки"></a>
    <a href="user_manual/installation/"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="Платформа"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-GPL_v3-lightgrey.svg" alt="Лицензия"></a>
    <a href="https://github.com/CEA-MetroCarac/SPECTROview/stargazers"><img src="https://img.shields.io/github/stars/CEA-MetroCarac/SPECTROview?style=flat&logo=github&color=blue" alt="Звёзды GitHub"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.softx.2026.102862-blue.svg" alt="DOI"></a>
    <a href="https://doi.org/10.1016/j.softx.2026.102862"><img src="https://img.shields.io/badge/Published_in-SoftwareX-orange" alt="SoftwareX"></a>
</p>

<p class="home-lead">
    <b>SPECTROview</b> — приложение с открытым исходным кодом для интерактивной обработки, аппроксимации пиков, многомерного анализа и публикации графиков спектроскопических данных: дискретных 1D-спектров, серий in-situ, гиперспектральных 2D-карт и карт пластин, со встроенным ИИ-чатом и автоматизацией через MCP.
</p>

<div class="home-stats">
    <span class="home-stat">3 рабочие области (Спектры · Карты · Графики)</span>
    <span class="home-stat">8 моделей пиков и затухания</span>
    <span class="home-stat">20 стилей · 10 пресетов</span>
    <span class="home-stat">PCA и NMF (MVA)</span>
    <span class="home-stat">74 инструмента MCP и ИИ-чат</span>
    <span class="home-stat">5 языков · Win / macOS / Linux</span>
</div>

---

### :material-star-shooting: **Ключевые возможности** { #key-features }

<div class="grid cards cards-2col" markdown>

-   :material-speedometer: __Векторизованный движок пакетной аппроксимации (`VBF Engine`)__

    ---

    Пакетный матричный оптимизатор Левенберга — Марквардта с аналитическими якобианами для одновременной аппроксимации больших спектральных серий, 2D-карт и карт пластин, с отображением невязок и сводом результатов в один клик.

-   :material-chart-multiline: __8 моделей пиков и затухания + свои шаблоны__

    ---

    Создавайте, ограничивайте и повторно используйте JSON-шаблоны моделей с профилями **Lorentzian**, **Gaussian**, **Pseudo-Voigt**, **Asymmetric Gaussian/Lorentzian**, **Fano** и моделями затухания TRPL **Single/Bi-Exponential**, а также гибкими базовыми линиями.

-   :material-file-import-outline: __Нативные форматы приборов и метаданные__

    ---

    Прямой бинарный импорт файлов Renishaw WiRE (`.wdf`), HORIBA LabSpec 5/6 (`.ngs`, `.ngc`, `.l6s`, `.l6m`), `.spc`, TRPL `.dat`, табличных `.txt`/`.csv` и листов `.xlsx` с автоматическим извлечением метаданных прибора.

-   :material-matrix: __Многомерный анализ (`PCA` и `NMF`)__

    ---

    Встроенный анализ **PCA** на основе SVD и разложение **NMF** в областях **Спектры** и **Карты**: сводная панель, график каменистой осыпи (<i>scree</i>), нагрузки (<i>loadings</i>), пространственные тепловые карты компонент, графики счетов, невязки и экспорт в Графики (Graphs).

-   :material-chart-bell-curve-cumulative: __Интерактивная работа с 1D, in-situ и 2D-данными__

    ---

    Неразрушающая предобработка (обрезка, базовая линия, сглаживание, калибровка X, нормировка), интерактивные тепловые 2D-карты серий, 3D-ленты спектров, маскирование 2D/wafer-карт по порогу и многоканальные **RGB Live Maps** в реальном времени.

-   :material-chart-scatter-plot: __Графики для публикаций (20 стилей и 10 пресетов)__

    ---

    Выделенная MDI-область построения графиков с 20 стилями (диаграмма рассеяния, ящики с усами, скрипичный график, водопад, контуры, карта пластины, 2D-карта, корреляционная матрица и др.), 10 журнальными пресетами, компоновщиком многопанельных рисунков, двойными/разорванными осями и врезками.

-   :material-robot-happy-outline: __ИИ-чат, локальный MCP-сервер и навыки ИИ__

    ---

    Управляйте областями **Спектры**, **Карты** и **Графики** на естественном языке через встроенный ИИ-чат (локальный Ollama или облачные LLM), настраиваемые **навыки ИИ** или внешние ИИ-клиенты через локальный MCP-сервер (74 инструмента, 11 ресурсов, 3 промпта).

-   :material-earth: __Кроссплатформенное приложение, Python API и 5 языков__

    ---

    Готовые установщики для Windows, macOS (Apple Silicon) и Linux, программный API на Python (`pip install spectroview`), светлая, тёмная и мягкая тёмная темы, а также интерфейс и документация на EN, FR, DE, RU и ZH.

</div>

---

### :material-rocket-launch-outline: **Быстрый старт** { #quick-start }

<div class="quick-start-block" markdown>

=== ":material-laptop: Настольное приложение (рекомендуется)"

    Установка Python не требуется. Скачайте актуальный установщик со страницы [**GitHub Releases**](https://github.com/CEA-MetroCarac/SPECTROview/releases):

    - **Windows**: `Setup.exe` *(стандартный установщик с автообновлением)* или `Portable.zip` *(распакуйте и запустите)*
    - **macOS (Apple Silicon)**: `.dmg` *(M1 и новее — перетащите в Программы)*
    - **Linux**: `.deb` *(Ubuntu / Debian)* или `.AppImage` *(единый исполняемый файл)*

    Пошаговые советы по первому запуску приведены в [Руководстве по установке](user_manual/installation.md).

=== ":material-language-python: Python (pip)"

    Требуется **Python &ge; 3.12**. Установите пакет из PyPI и запустите из терминала:

    ```bash
    pip install spectroview
    spectroview
    ```

    Инструкции по обновлению и сборкам для разработки доступны в [Руководстве по установке](user_manual/installation.md), а сценарии автоматизации — в [Справочнике API](api/index.md).

</div>

---

### :material-image-multiple-outline: **Визуальная галерея** { #visual-showcase }

Каждая иллюстрация ниже экспортирована напрямую из движков визуализации **SPECTROview**. Нажмите на любое превью для просмотра на весь экран.

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Базовая линия, VBF-аппроксимация и невязка](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Базовая линия, VBF-аппроксимация и невязка</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Рамановский спектр CVD-графена с вычитанием базовой линии, многопиковой VBF-деконволюцией (D, G, D', 2D), кривой невязки и полосой шума.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Многоканальные RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Многоканальные RGB Live Maps</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Карты каналов красного, синего и зелёного и отношений спектральных интенсивностей в реальном времени по перетаскиваемым окнам интегрирования.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Карта пластины 200 мм и статистика](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Карта пластины 200 мм и статистика</div>
<span class="viz-badge">Wafer Map</span>
</div>
<p class="viz-card__desc">Пространственное картирование положения пика на кремниевой пластине 200 мм с интерполированными контурами, точками измерений и сводной статистикой.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Многопанельный компоновщик и пресеты стилей](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Многопанельный компоновщик и пресеты</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Компоновка нескольких панелей для публикации со сравнением журнальных пресетов (Nature, Minimal, Classic Serif и Grayscale Print-Ready).</p>
</div>
</div>

</div>

<div class="home-gallery-cta" markdown>
[Открыть все 40 иллюстраций и 15 наборов данных](data_visualization.md){ .md-button .md-button--primary }
</div>

---

### :material-play-circle-outline: **Демонстрации** { #demonstrations }

=== ":material-view-dashboard: Обзор рабочих областей"

    <p align="center">Специализированные рабочие области для дискретных спектров, гиперспектральных карт и визуализации для публикаций.</p>

    <div align="center" markdown>
    ![Общий обзор SPECTROview](assets/overview.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bell-curve: Движок аппроксимации"

    <p align="center">Создавайте пользовательские модели аппроксимации и обрабатывайте множество спектров одновременно с помощью движка VBF.</p>

    <div align="center" markdown>
    ![Демонстрация процесса аппроксимации](assets/fitting.gif){ loading=lazy width="90%" }
    </div>

=== ":material-chart-bar: Графики, готовые к публикации"

    <p align="center">Быстро создавайте графики, готовые к публикации, во встроенной рабочей области «Графики» (Graphs).</p>

    <div align="center" markdown>
    ![Демонстрация построения и визуализации графиков](assets/graphs.gif){ loading=lazy width="90%" }
    </div>

=== ":material-robot-happy-outline: ИИ-агент и MCP"

    <p align="center">Управляйте областями «Спектры», «Карты» и «Графики» на естественном языке через встроенный ИИ-чат или внешние MCP-клиенты.</p>

    <div align="center" markdown>
    ![Демонстрация диалогового ИИ-агента](assets/ai_agent.gif){ loading=lazy width="90%" }
    </div>

---

### :material-book-open-page-variant: **Документация** { #documentation }

<div class="grid cards cards-2col" markdown>

-   [:material-download-circle: **Установка**](user_manual/installation.md)
    <br> Скачайте настольное приложение для Windows, macOS или Linux (Python не требуется) или установите пакет через PyPI (`pip`).

-   [:material-account-hard-hat: **Руководство пользователя**](user_manual/index.md)
    <br> Пошаговые руководства по всем возможностям — от загрузки данных до расширенной аппроксимации и визуализации.

-   [:material-image-multiple-outline: **Визуализация данных**](data_visualization.md)
    <br> Просмотрите 40 нативных иллюстраций для 20 стилей графиков, 10 пресетов и 15 воспроизводимых наборов данных.

-   [:material-matrix: **Многомерный анализ (MVA)**](user_manual/mva.md)
    <br> Выполняйте PCA (SVD) и разложение NMF с графиками <i>scree</i>, нагрузками, тепловыми картами счетов и невязками.

-   [:material-robot-happy-outline: **Функции ИИ**](user_manual/ai_chat.md)
    <br> Управляйте всеми областями через [ИИ-чат](user_manual/ai_chat.md), [инструменты MCP](user_manual/mcp_tools.md) и настраиваемые [навыки ИИ](user_manual/ai_skills.md).

-   [:material-code-tags: **Руководство разработчика**](developer/index.md)
    <br> Обзор архитектуры, внутреннее устройство конвейера обработки данных и рекомендации для разработчиков.

-   [:material-api: **Справочник API**](api/index.md)
    <br> Подробный справочник по всем модулям: обработка спектров, 2D-карты, графики и калькуляторы.

-   [:material-format-list-bulleted: **История изменений**](changelog.md)
    <br> Последние обновления, примечания к релизам, исправления ошибок и анонсы новых возможностей.

</div>

---

### :material-hand-heart-outline: **Благодарности** { #acknowledgements }

Эта работа выполнена в CEA — на Платформе нанохарактеризации (PFNC) — при поддержке программы «Recherche Technologique de Base» Национального исследовательского агентства Франции (ANR).

---

### :material-format-quote-open: **Цитирование** { #citation }

Если вы используете **SPECTROview** в своей работе, пожалуйста, цитируйте:

> Le, Van Hoan. "SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization." *SoftwareX* 35 (September 2026): 102862. [https://doi.org/10.1016/j.softx.2026.102862](https://doi.org/10.1016/j.softx.2026.102862).

??? note "BibTeX"

    ```bibtex
    @article{le2026spectroview,
        title     = {SPECTROview: An Open-Source Application for Interactive
                     Spectroscopic Data Processing, Fitting, and Visualization},
        author    = {Le, Van Hoan},
        journal   = {SoftwareX},
        volume    = {35},
        pages     = {102862},
        year      = {2026},
        month     = sep,
        publisher = {Elsevier},
        doi       = {10.1016/j.softx.2026.102862}
    }
    ```
