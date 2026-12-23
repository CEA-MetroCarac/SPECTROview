---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<div class="sv-trust-bar" data-sv-reveal markdown>
<div class="sv-trust-bar__badges" markdown>
[SoftwareX 2026 · DOI](https://doi.org/10.1016/j.softx.2026.102862){ .sv-pill-link .sv-pill-link--accent }
[PyPI · spectroview](https://pypi.org/project/spectroview/){ .sv-pill-link }
[GPL-3.0](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE){ .sv-pill-link }
[Win · macOS · Linux](user_manual/installation.md){ .sv-pill-link }
[5 языков](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
</div>
<div class="sv-trust-bar__metrics">
<span><strong>3</strong> области</span>
<span><strong>8</strong> моделей</span>
<span><strong>20</strong> стилей</span>
<span><strong>74</strong> инструмента MCP</span>
</div>
</div>

<section class="sv-section" id="sec-engine" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Рабочие области «Спектры» и «Карты»</span>

## Ядро научного анализа { #core-scientific-engine }

<p class="sv-subtitle">Обрабатывайте дискретные 1D-спектры, серии in-situ, гиперспектральные 2D-карты и карты пластин на векторизованной неразрушающей архитектуре, созданной для высокой скорости и воспроизводимости.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="vectorized-batch-fit-vbf-engine" class="sv-card__title">Векторизованная пакетная аппроксимация (VBF Engine)</h3>
<span class="sv-card__badge">8 моделей</span>
</div>
<p class="sv-card__desc">Пакетный матричный оптимизатор Левенберга — Марквардта с аналитическими якобианами одновременно аппроксимирует большие серии и карты пластин с живыми невязками и повторно используемыми JSON-шаблонами.</p>
<div class="sv-switch" role="tablist" aria-label="Примеры аппроксимации VBF">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-vbf-graphene" id="sv-tab-vbf-graphene" data-sv-tab-target="sv-vbf-graphene">Графен (VBF)</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-vbf-trpl" id="sv-tab-vbf-trpl" tabindex="-1" data-sv-tab-target="sv-vbf-trpl">Затухание TRPL</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-vbf-graphene" aria-labelledby="sv-tab-vbf-graphene" data-title="Базовая линия, VBF-аппроксимация и невязка" data-badge="VBF Fit" data-desc="Спектр комбинационного рассеяния графена CVD с вычитанием базовой линии, многопиковой деконволюцией VBF (D, G, D', 2D), кривой невязок и полосой шума." markdown>

![Базовая линия, аппроксимация VBF и невязка](assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-vbf-trpl" aria-labelledby="sv-tab-vbf-trpl" data-title="Биэкспоненциальная аппроксимация TRPL" data-badge="TRPL" data-desc="Кривая времяразрешённой фотолюминесценции в логарифмическом масштабе с биэкспоненциальной моделью и невязками." hidden markdown>

![Биэкспоненциальная аппроксимация TRPL](assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Руководство «Спектры» и «Карты» →](user_manual/spectra_maps.md)
[Архитектура VBF →](developer/vbf_engine.md)
[Открыть ↑](#sv-workbench){ data-sv-wb-jump="spectra" }
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 70ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="native-vendor-formats-series" class="sv-card__title">Нативные форматы приборов и серии</h3>
<span class="sv-card__badge">Без потерь</span>
</div>
<p class="sv-card__desc">Прямой бинарный импорт с автоматическим извлечением метаданных прибора, неразрушающей предобработкой, тепловыми 2D-картами серий и 3D-лентами спектров.</p>
<div class="sv-chip-row">
<span class="sv-chip">.wdf</span>
<span class="sv-chip">.ngs/.ngc</span>
<span class="sv-chip">.l6s/.l6m</span>
<span class="sv-chip">.spc</span>
<span class="sv-chip">.dat</span>
<span class="sv-chip">.txt/.csv</span>
<span class="sv-chip">.xlsx</span>
</div>
<div class="sv-switch" role="tablist" aria-label="Представления спектральных серий">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-series-heat" id="sv-tab-series-heat" data-sv-tab-target="sv-series-heat">2D-тепловая карта</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-series-3d" id="sv-tab-series-3d" tabindex="-1" data-sv-tab-target="sv-series-3d">3D-лента спектров</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-series-heat" aria-labelledby="sv-tab-series-heat" data-title="Режим 2D-тепловой карты серии" data-badge="SpectraViewer" data-desc="Температурная серия фотолюминесценции InGaN в виде непрерывной 2D-тепловой карты интенсивности." markdown>

![Режим 2D-тепловой карты серии](assets/visualization/spectra_heatmap_mode.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-series-3d" aria-labelledby="sv-tab-series-3d" data-title="3D-лента спектров" data-badge="3D-вид" data-desc="Интерактивная 3D-лента температурной серии спектров фотолюминесценции InGaN." hidden markdown>

![3D-лента спектров](assets/visualization/spectra_3d_view.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Поддерживаемые форматы данных →](user_manual/supported_data.md)
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="hyperspectral-wafer-rgb-live-maps" class="sv-card__title">Гиперспектральные карты, пластины и RGB Live Maps</h3>
<span class="sv-card__badge">Онлайн</span>
</div>
<p class="sv-card__desc">Изучайте пространственные сдвиги пиков на 2D-образцах и пластинах 200 мм с пороговым маскированием, интерполированными контурами, встроенной статистикой и перетаскиваемыми окнами RGB.</p>
<div class="sv-switch" role="tablist" aria-label="Режимы пространственного картирования">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-map-rgb" id="sv-tab-map-rgb" data-sv-tab-target="sv-map-rgb">RGB Live Maps</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-wafer" id="sv-tab-map-wafer" tabindex="-1" data-sv-tab-target="sv-map-wafer">Пластина 200 мм</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-map-mask" id="sv-tab-map-mask" tabindex="-1" data-sv-tab-target="sv-map-mask">Маска 2D-карты</button>
</div>
</div>
<div class="sv-card__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-map-rgb" aria-labelledby="sv-tab-map-rgb" data-title="Многоканальные RGB Live Maps" data-badge="Live Maps" data-desc="Карты красного, синего и зелёного каналов и отношений интенсивностей в реальном времени по перетаскиваемым окнам интегрирования." markdown>

![Многоканальные RGB Live Maps](assets/visualization/map_live_rgb_2d.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-wafer" aria-labelledby="sv-tab-map-wafer" data-title="Карта пластины 200 мм и статистика" data-badge="Wafer Map" data-desc="Пространственная карта положения пика на кремниевой пластине 200 мм с интерполированными контурами, маркерами и статистикой." hidden markdown>

![Карта пластины 200 мм и статистика](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-map-mask" aria-labelledby="sv-tab-map-mask" data-title="2D-карта с пороговой маской" data-badge="2D Map" data-desc="Фильтрованная гиперспектральная 2D-карта, выделяющая активные области с помощью интерактивной маски." hidden markdown>

![2D-карта с пороговой маской](assets/visualization/map_2d_masked_area.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Python API для карт →](api/2dmap.md)
[Открыть ↑](#sv-workbench){ data-sv-wb-jump="maps" }
</div>
</article>

<article class="sv-card" data-sv-reveal style="--sv-reveal-delay: 170ms;" markdown>
<div class="sv-card__top" markdown>
<div class="sv-card__head">
<h3 id="multivariate-analysis-pca-nmf" class="sv-card__title">Многомерный анализ (PCA и NMF)</h3>
<span class="sv-card__badge">MVA</span>
</div>
<p class="sv-card__desc">Встроенный анализ <strong>PCA</strong> на основе SVD и разложение <strong>NMF</strong> в областях <strong>Спектры</strong> и <strong>Карты</strong> — с графиком каменистой осыпи (<i>scree</i>), нагрузками (<i>loadings</i>), картами счетов и невязками.</p>
<div class="sv-chip-row">
<span class="sv-chip">SVD PCA</span>
<span class="sv-chip">NMF</span>
<span class="sv-chip">Карты счетов</span>
<span class="sv-chip">Невязки</span>
</div>
</div>
<div class="sv-card__stage sv-card__stage--dark" markdown>
<div class="sv-stage-panel sv-zoomable" data-title="Сводная панель MVA (PCA)" data-badge="PCA &amp; NMF" data-desc="Анализ главных компонент SVD на гиперспектральной карте MoS2: scree plot, нагрузки, пространственная карта PC1 и график счетов." markdown>

![Сводная панель MVA](assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
<div class="sv-card__links" markdown>
[Руководство MVA →](user_manual/mva.md)
[Внутреннее устройство MVA →](developer/mva.md)
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-graphs" markdown>
<div class="sv-split" data-sv-tabs markdown>

<div class="sv-split__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Рабочая область «Графики»</span>

## Графики для публикаций { #publication-ready-graphs }

<p class="sv-subtitle">Выделенная MDI-среда для научных статей и отчётов: переключайте журнальные пресеты на лету, компонуйте многопанельные рисунки и экспортируйте чёткую векторную или растровую графику.</p>

<ul class="sv-feature-list">
<li><strong>20 нативных стилей графиков</strong> — рассеяние, ящики с усами, скрипичный, водопад, контуры, карта пластины, 2D-карта, корреляционная матрица, KDE, ECDF и другие</li>
<li><strong>10 журнальных пресетов</strong> — Nature, Minimal, Classic Serif и Grayscale Print-Ready с предпросмотром</li>
<li><strong>Точные оси и компоновка</strong> — двойные и разорванные оси, врезки масштабирования, аннотации и история отмены/повтора</li>
<li><strong>Воспроизводимый экспорт</strong> — PNG, TIFF, SVG, PDF и EPS до 1200 DPI напрямую из памяти</li>
</ul>

<div class="sv-split__actions" markdown>
[Смотреть все 40 нативных графиков](data_visualization.md){ .sv-btn .sv-btn--surface-primary }
[Руководство по графикам →](user_manual/graphs.md){ .sv-btn .sv-btn--surface-secondary }
[Открыть ↑](#sv-workbench){ .sv-btn .sv-btn--surface-secondary data-sv-wb-jump="graphs" }
</div>
</div>

<div class="sv-spotlight-frame" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-spotlight-frame__bar">
<div class="sv-switch" role="tablist" aria-label="Примеры графиков для публикаций">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-g-presets" id="sv-tab-g-presets" data-sv-tab-target="sv-g-presets">Мультипанель</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-twin" id="sv-tab-g-twin" tabindex="-1" data-sv-tab-target="sv-g-twin">Двойная ось</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-inset" id="sv-tab-g-inset" tabindex="-1" data-sv-tab-target="sv-g-inset">Аннотации и врезка</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-corr" id="sv-tab-g-corr" tabindex="-1" data-sv-tab-target="sv-g-corr">Корреляция</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-g-waterfall" id="sv-tab-g-waterfall" tabindex="-1" data-sv-tab-target="sv-g-waterfall">Водопад</button>
</div>
</div>
<div class="sv-spotlight-frame__stage" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-g-presets" aria-labelledby="sv-tab-g-presets" data-title="Многопанельный компоновщик и пресеты стилей" data-badge="Multi-Panel" data-desc="Многопанельная компоновка, сравнивающая журнальные пресеты Nature, Minimal, Classic Serif и Grayscale Print-Ready." markdown>

![Многопанельный компоновщик и пресеты стилей](assets/visualization/graph_style_presets_multipanel.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-twin" aria-labelledby="sv-tab-g-twin" data-title="Двойные оси и логарифмическая шкала" data-badge="Twin Axes" data-desc="Научный график с двумя осями Y, объединяющий линейную и логарифмическую шкалы." hidden markdown>

![Двойные оси и логарифмическая шкала](assets/visualization/graph_custom_twin_log.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-inset" aria-labelledby="sv-tab-g-inset" data-title="Аннотации и врезка увеличения" data-badge="Inset" data-desc="Детальные выноски и аннотации с увеличенной областью на врезке." hidden markdown>

![Аннотации и врезка увеличения](assets/visualization/graph_custom_annotations_inset.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-corr" aria-labelledby="sv-tab-g-corr" data-title="Корреляционная матрица" data-badge="corr_matrix" data-desc="Аннотированная матрица корреляций, вычисленная по параметрам аппроксимации." hidden markdown>

![Корреляционная матрица](assets/visualization/graph_corr_matrix.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-g-waterfall" aria-labelledby="sv-tab-g-waterfall" data-title="График-водопад" data-badge="waterfall" data-desc="Наглядное сравнение смещённых спектральных профилей для разных условий." hidden markdown>

![График-водопад](assets/visualization/graph_waterfall.png){ loading=lazy decoding=async }

</div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-split sv-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-reveal markdown>
<div class="sv-trace__header">
<span class="sv-trace__endpoint">
<span class="sv-trace__pulse" aria-hidden="true"></span>
<span>MCP-сервер · 127.0.0.1:8765/mcp</span>
</span>
<button type="button" class="sv-trace__pause" aria-label="Поставить анимацию на паузу" aria-pressed="false" data-label-pause="Поставить анимацию на паузу" data-label-play="Воспроизвести анимацию">
<svg class="sv-icon-pause" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-icon-play" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
</div>
<div class="sv-trace__body" markdown>
<div class="sv-trace__prompt">
<span class="sv-trace__prompt-label">Запрос</span>
«Аппроксимируй пики MoS₂ E¹₂g и A₁g на пластине 200 мм и построй диаграмму по зонам.»
</div>
<div class="sv-trace__steps">
<div class="sv-trace__step is-active">
<span class="sv-trace__tag sv-trace__tag--inspect">Inspect</span>
<div class="sv-trace__cmd"><code>detect_peaks(range=[360, 430])</code><span>Скан p95 · найдены 2 моды</span></div>
<span class="sv-trace__ms">42 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--fit">Fit</span>
<div class="sv-trace__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 спектров сошлись · VBF Engine</span></div>
<span class="sv-trace__ms">312 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--map">Map</span>
<div class="sv-trace__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>Статистика по пластине 200 мм</span></div>
<span class="sv-trace__ms">88 ms</span>
</div>
<div class="sv-trace__step">
<span class="sv-trace__tag sv-trace__tag--plot">Plot</span>
<div class="sv-trace__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Передано в память Graphs MDI</span></div>
<span class="sv-trace__ms">64 ms</span>
</div>
</div>
<div class="sv-trace__result" markdown>
<div class="sv-trace__thumb sv-zoomable" data-title="Карта пластины 200 мм и статистика" data-badge="Результат MCP" data-desc="Построено напрямую движком SPECTROview через вызовы инструментов MCP." markdown>

![Результат: карта пластины 200 мм](assets/visualization/map_wafer_200mm_stats.png){ loading=lazy decoding=async }

</div>
<div class="sv-trace__result-text">
<strong>✓ ok: true · средний R² = 0,996</strong>
<span>Без экспорта в CSV. Выполнено внутри живого движка SPECTROview и передано в «Графики».</span>
</div>
</div>
</div>
</div>

<div class="sv-split__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">Спектроскопия с поддержкой ИИ</span>

## Спектроскопия с поддержкой ИИ { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Управляйте областями «Спектры», «Карты» и «Графики» на естественном языке через встроенный ИИ-чат или подключайте внешние ИИ-клиенты к локальному серверу Model Context Protocol (MCP).</p>

<ul class="sv-feature-list">
<li><strong>Встроенный ИИ-чат</strong> — локальные приватные модели <strong>Ollama</strong> или облачные LLM (OpenAI, Anthropic, Gemini, DeepSeek, Mistral, Custom)</li>
<li><strong>Единый каталог MCP</strong> — <strong>74 типизированных инструмента</strong>, 11 ресурсов только для чтения и 3 промпта рабочих процессов</li>
<li><strong>Персональные навыки ИИ</strong> — подключайте лабораторные протоколы аппроксимации и запросы к локальным базам CSV/JSON</li>
<li><strong>Внешние клиенты</strong> — подключение Claude Code, Claude Desktop, Cursor, VS Code или Antigravity одной командой</li>
</ul>

<div class="sv-split__actions" markdown>
[ИИ-чат](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[Инструменты MCP](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[Навыки ИИ](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-quickstart" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Старт за секунды</span>

## Быстрый старт { #quick-start }

<p class="sv-subtitle">Запускайте SPECTROview как автономное настольное приложение без настройки Python или установите пакет со скриптовым API из PyPI.</p>
</div>

<div class="sv-quickstart" markdown>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-qs-card__title">Настольное приложение (рекомендуется)</h3>
<p class="sv-qs-card__desc">Готовые нативные установщики с GitHub Releases — окружение Python не требуется.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (автообновления) или <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 и новее)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) или <code>.AppImage</code></span></li>
</ul>

<div class="sv-qs-card__footer" markdown>
[Скачать из Releases](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Руководство по установке →](user_manual/installation.md)
</div>
</div>

<div class="sv-qs-card" data-sv-reveal style="--sv-reveal-delay: 70ms;" markdown>
<h3 id="python-package-api" class="sv-qs-card__title">Пакет Python и API</h3>
<p class="sv-qs-card__desc">Требуется <strong>Python &ge; 3.12</strong>. Установите из PyPI для запуска приложения или автоматизации анализа.</p>

<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Скопировано">Копировать</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-qs-card__footer" markdown>
[Справочник API →](api/index.md)
[Руководство разработчика →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Разделы документации</span>

## Документация { #documentation }

<p class="sv-subtitle">Переходите к пошаговым руководствам, галерее нативных графиков, описанию архитектуры и публичному Python API.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Установка</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Настольные установщики для Windows, macOS и Linux, а также PyPI.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>Руководство пользователя</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Подробные инструкции от загрузки данных до публикационных графиков.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Визуализация данных</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 нативных рисунков, 20 стилей, 10 пресетов и 15 наборов данных.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Многомерный анализ</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">PCA (SVD) и разложение NMF с пространственными картами счетов.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>Функции ИИ</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">ИИ-чат, 74 локальных инструмента MCP и научные навыки ИИ.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Руководство разработчика</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Архитектура MVVM, устройство SpectraStore и оптимизатор VBF.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>Справочник API</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Модули для спектров, 2D-карт, графиков и калькуляторов.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>История изменений</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Свежие релизы, новые возможности, оптимизации и исправления.</span>
</a>

</div>
</section>

<section class="sv-section sv-section--last" id="sec-citation" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Открытая наука</span>

## Цитирование и благодарности { #citation }
</div>

<div class="sv-closing" data-sv-reveal markdown>
<div class="sv-closing__col" markdown>
<h3 id="cite-spectroview" class="sv-closing__title">Как цитировать SPECTROview</h3>
<blockquote class="sv-cite-quote">
Le, Van Hoan. «SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.» <em>SoftwareX</em> 35 (September 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a>
</blockquote>
<details class="sv-bibtex" markdown>
<summary>BibTeX</summary>
<div class="sv-cmd-box" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="" data-sv-copied="Скопировано">Копировать</button>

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

</div>
</details>
</div>

<div class="sv-closing__col" markdown>
<h3 id="acknowledgements" class="sv-closing__title">Благодарности</h3>
<p class="sv-closing__text">Работа выполнена в CEA — Платформе нанохарактеризации (PFNC) при поддержке программы «Recherche Technologique de Base» Национального исследовательского агентства Франции (ANR).</p>
<div class="sv-closing__links" markdown>
[GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-pill-link }
[PyPI](https://pypi.org/project/spectroview/){ .sv-pill-link }
[Релизы](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-pill-link }
[GPL-3.0](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/LICENSE){ .sv-pill-link }
</div>
</div>
</div>

</section>

</div>
