---
hide:
  - navigation
  - toc
  - title
---

<div class="sv-home" markdown>

<section class="sv-section" id="sec-workspaces" markdown>

<div class="sv-section-header sv-section-header--center" data-sv-reveal markdown>
<span class="sv-eyebrow">Ядро платформы</span>

## Три нативные рабочие области. Единый движок. { #workspaces-overview }

<p class="sv-subtitle">Переходите от исходных бинарных файлов к количественной деконволюции спектров, пространственной метрологии пластин, многомерному анализу и публикационным графикам.</p>
</div>

<div class="sv-bento" markdown>

<article class="sv-card" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 0ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-spectra" class="sv-card__title">Spectra</h3>
<span class="sv-card__badge">Неразрушающий</span>
</div>
<p class="sv-card__desc">Нативный импорт бинарных форматов с метаданными, вычитание базовой линии без изменения исходных массивов и просмотр серий в виде 2D-карт и 3D-лент.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Примеры Spectra">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-sp-fit" id="sv-tab-sp-fit" data-sv-tab-target="sv-sp-fit">Рамановский фит</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-sp-series" id="sv-tab-sp-series" tabindex="-1" data-sv-tab-target="sv-sp-series">2D и 3D серии</button>
</div>
<div class="sv-card__meta-links" markdown>
[Руководство →](user_manual/spectra_maps.md)
[Форматы →](user_manual/supported_data.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Приостановить анимацию форматов" aria-pressed="false" data-label-pause="Приостановить анимацию форматов" data-label-play="Возобновить анимацию форматов">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-format-track">
<span class="sv-format-chip sv-format-chip--accent">.wdf</span>
<span class="sv-format-chip">.ngs / .ngc</span>
<span class="sv-format-chip">.l6s / .l6m</span>
<span class="sv-format-chip">.spc</span>
<span class="sv-format-chip">.dat</span>
<span class="sv-format-chip">.txt / .csv</span>
<span class="sv-format-chip">.xlsx</span>
<span class="sv-format-chip sv-format-chip--accent">.spectra</span>
<span class="sv-format-chip sv-format-chip--accent">.wdf</span>
<span class="sv-format-chip">.ngs / .ngc</span>
<span class="sv-format-chip">.l6s / .l6m</span>
<span class="sv-format-chip">.spc</span>
<span class="sv-format-chip">.dat</span>
<span class="sv-format-chip">.txt / .csv</span>
<span class="sv-format-chip">.xlsx</span>
<span class="sv-format-chip sv-format-chip--accent">.spectra</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-sp-fit" aria-labelledby="sv-tab-sp-fit" data-title="Дефектный CVD-графен — базовая линия и VBF-фит" data-badge="Spectra" data-desc="Вычитание флуоресценции, многопиковая деконволюция Лоренца (D, G, D', 2D) и диагностика невязок." markdown>

![Рамановский фит CVD-графена](../assets/home/showcase_spectra_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-sp-series" aria-labelledby="sv-tab-sp-series" data-title="Температурная серия ФЛ InGaN" data-badge="Серии" data-desc="Тепловая карта 2D и 3D-лента температурной серии фотолюминесценции InGaN (80–320 K)." hidden markdown>

![2D тепловая карта и 3D-лента ФЛ InGaN](../assets/home/showcase_heatmap_3d_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 80ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-maps" class="sv-card__title">Maps</h3>
<span class="sv-card__badge">Онлайн</span>
</div>
<p class="sv-card__desc">Исследуйте пространственные сдвиги пиков на 2D-чешуйках и пластинах 200 мм с контурами, пороговой маскировкой, статистикой и живыми RGB-окнами интегрирования.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Примеры Maps">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-mp-wafer" id="sv-tab-mp-wafer" data-sv-tab-target="sv-mp-wafer">Пластина и MoS₂</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-mp-rgb" id="sv-tab-mp-rgb" tabindex="-1" data-sv-tab-target="sv-mp-rgb">RGB Live Maps</button>
</div>
<div class="sv-card__meta-links" markdown>
[Maps API →](api/2dmap.md)
[Архитектура →](developer/maps.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-mp-wafer" aria-labelledby="sv-tab-mp-wafer" data-title="Пластина Si 200 мм и маскированная карта MoS₂" data-badge="Maps" data-desc="Интерполированный контур напряжений Si 200 мм и маскированная карта положения A₁g для MoS₂." markdown>

![Пластина Si 200 мм и маскированная карта MoS2](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-mp-rgb" aria-labelledby="sv-tab-mp-rgb" data-title="Многоканальные RGB Live Maps" data-badge="RGB Live" data-desc="Пространственные карты Red (E¹₂g), Blue (A₁g) и Green (Si) в реальном времени из окон интегрирования." hidden markdown>

![Многоканальные RGB Live Maps MoS2](../assets/home/showcase_rgb_live_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-tabs style="--sv-reveal-delay: 120ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="workspace-graphs" class="sv-card__title">Graphs</h3>
<span class="sv-card__badge">20 стилей · 10 пресетов</span>
</div>
<p class="sv-card__desc">Составляйте многопанельные рисунки для публикаций в выделенном MDI-окне — двойные оси, врезки, шкалы и журнальные пресеты с живым предпросмотром.</p>
<div class="sv-card__controls" markdown>
<div class="sv-switch" role="tablist" aria-label="Примеры Graphs">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-gr-panel" id="sv-tab-gr-panel" data-sv-tab-target="sv-gr-panel">Мультипанель</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-gr-ui" id="sv-tab-gr-ui" tabindex="-1" data-sv-tab-target="sv-gr-ui">Реальный диалог</button>
</div>
<div class="sv-card__meta-links" markdown>
[40 графиков →](data_visualization.md)
[Руководство →](user_manual/graphs.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-gr-panel" aria-labelledby="sv-tab-gr-panel" data-title="Многопанельный компоновщик Graphs" data-badge="Graphs MDI" data-desc="Четыре публикационные панели по данным SPECTROview: каскад Рамана, зоны пластины, калибровка напряжений и корреляция." markdown>

![Многопанельный компоновщик Graphs](../assets/home/showcase_graphs_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-gr-ui" aria-labelledby="sv-tab-gr-ui" data-title="Окно Customize Graph (тёмная тема)" data-badge="Реальный UI" data-desc="Подлинный диалог Customize Graph в SPECTROview с настройками осей, шкал и разрывов осей." hidden markdown>

![Подлинный диалог Customize Graph SPECTROview](../assets/home/showcase_customize_graph.png){ loading=lazy decoding=async }

</div>
</div>
</article>

<article class="sv-card" data-sv-reveal data-sv-pausable style="--sv-reveal-delay: 180ms;" markdown>
<div class="sv-card__copy" markdown>
<div class="sv-card__head">
<h3 id="scientific-data-processing" class="sv-card__title">Научная обработка данных</h3>
<span class="sv-card__badge">PCA &amp; NMF</span>
</div>
<p class="sv-card__desc">Выявляйте скрытые спектральные фазы с помощью встроенного SVD-PCA и разложения NMF в Spectra и Maps — со scree plot, нагрузками, картами счётов и невязками.</p>
<div class="sv-card__controls" markdown>
<div class="sv-card__meta-links" markdown>
[Руководство MVA →](user_manual/mva.md)
[Внутреннее устройство →](developer/mva.md)
</div>
</div>
</div>
<div class="sv-card__well" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Приостановить анимацию конвейера" aria-pressed="false" data-label-pause="Приостановить анимацию конвейера" data-label-play="Возобновить анимацию конвейера">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-well-strip" aria-hidden="true">
<div class="sv-pipeline">
<span class="sv-pipe-step" style="--step-delay: 0s;">Тензор</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 2s;">База</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 4s;">PCA / NMF</span>
<span class="sv-pipe-arrow">→</span>
<span class="sv-pipe-step" style="--step-delay: 6s;">Экспорт</span>
</div>
</div>
<div class="sv-stage-panel sv-zoomable" data-title="Панель MVA — SVD PCA (карта MoS₂)" data-badge="MVA" data-desc="Анализ главных компонент для гиперспектральной карты MoS₂: scree plot, нагрузки, карта PC1 и диаграмма PC1 vs PC2." markdown>

![Панель MVA SVD PCA](../assets/home/mva_summary_dark.png){ loading=lazy decoding=async }

</div>
</div>
</article>

</div>
</section>

<section class="sv-section" id="sec-fitting" markdown>
<div class="sv-spotlight-split" markdown>

<div class="sv-spotlight__copy" data-sv-reveal markdown>
<span class="sv-eyebrow">Спектральная аппроксимация</span>

## Векторизованный движок VBF { #spectral-fitting }

<p class="sv-subtitle">Аппроксимируйте целые серии и гиперспектральные карты пластин одновременно как плотные тензоры с помощью пакетного оптимизатора Левенберга — Марквардта и аналитических якобианов.</p>

<div class="sv-metrics-row">
<div class="sv-metric"><strong>0,74 с</strong><span>1 520 спектров</span></div>
<div class="sv-metric"><strong>8</strong><span>Аналитических моделей</span></div>
<div class="sv-metric"><strong>0,999</strong><span>Средний R²</span></div>
</div>

<ul class="sv-feature-list">
<li><strong>Модели пиков и затухания</strong> — Лоренц, Гаусс, Псевдо-Войгт, асимметричные Гаусс и Лоренц, Фано и моно-/биэкспоненциальная TRPL</li>
<li><strong>Шаблоны моделей</strong> — фиксируйте параметры, связывайте выражения, задавайте границы и сохраняйте в JSON</li>
<li><strong>Неразрушающий конвейер</strong> — полосы невязок, оценка шума и мгновенный возврат к исходным спектрам</li>
</ul>

<div class="sv-actions-inline" markdown>
[Архитектура VBF →](developer/vbf_engine.md){ .sv-btn .sv-btn--surface-primary }
[Spectra API →](api/spectra.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

<div class="sv-spotlight-panel" data-sv-reveal data-sv-tabs data-sv-pausable style="--sv-reveal-delay: 80ms;" markdown>
<button type="button" class="sv-demo-toggle" aria-label="Приостановить анимацию сходимости" aria-pressed="false" data-label-pause="Приостановить анимацию сходимости" data-label-play="Возобновить анимацию сходимости">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-spotlight-panel__bar">
<div class="sv-switch" role="tablist" aria-label="Примеры аппроксимации">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-fit-mos2" id="sv-tab-fit-mos2" data-sv-tab-target="sv-fit-mos2">MoS₂ / Si</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-trpl" id="sv-tab-fit-trpl" tabindex="-1" data-sv-tab-target="sv-fit-trpl">Затухание TRPL</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-fit-ui" id="sv-tab-fit-ui" tabindex="-1" data-sv-tab-target="sv-fit-ui">Конструктор UI</button>
</div>
</div>
<div class="sv-stage-panel sv-zoomable is-active" role="tabpanel" id="sv-fit-mos2" aria-labelledby="sv-tab-fit-mos2" data-title="Многопиковый VBF-фит MoS₂ / Si" data-badge="VBF Engine" data-desc="Одновременная деконволюция Лоренца для трёх точек карты MoS₂/Si со средним R² = 0,999." markdown>

![Многопиковый VBF-фит MoS2 и Si](../assets/home/hero_spectra.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-trpl" aria-labelledby="sv-tab-fit-trpl" data-title="Биэкспоненциальное затухание TRPL перовскита" data-badge="TRPL" data-desc="Кривая затухания в логарифмическом масштабе с быстрым (τ₁) и медленным (τ₂) временами жизни и взвешенными невязками." hidden markdown>

![Биэкспоненциальный фит TRPL](../assets/home/showcase_trpl_dark.png){ loading=lazy decoding=async }

</div>
<div class="sv-stage-panel sv-zoomable" role="tabpanel" id="sv-fit-ui" aria-labelledby="sv-tab-fit-ui" data-title="Подлинный Fit Model Builder (тёмная тема)" data-badge="Реальный UI" data-desc="Настоящая панель Fit Model Builder с калибровкой Si, базовой линией, таблицей пиков и JSON-рецептами." hidden markdown>

![Подлинный Fit Model Builder SPECTROview](../assets/home/showcase_fit_builder.png){ loading=lazy decoding=async }

</div>
<div class="sv-telemetry" aria-hidden="true">
<div class="sv-telemetry__row">
<span>Пакет тензоров VBF · (1520, 480)</span>
<strong>1 520 / 1 520 · 0,74 с · R² = 0,999</strong>
</div>
<div class="sv-telemetry__track"><div class="sv-telemetry__fill"></div></div>
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-ai" markdown>
<div class="sv-spotlight-split sv-spotlight-split--reverse" markdown>

<div class="sv-trace" data-sv-trace data-sv-tabs data-sv-reveal markdown>
<button type="button" class="sv-demo-toggle" aria-label="Приостановить анимацию трассировки" aria-pressed="false" data-label-pause="Приостановить анимацию трассировки" data-label-play="Возобновить анимацию трассировки">
<svg class="sv-ico-pause" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>
<svg class="sv-ico-play" viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="7,5 19,12 7,19"/></svg>
</button>
<div class="sv-trace__chrome">
<div class="sv-switch" role="tablist" aria-label="Режимы ИИ">
<button type="button" role="tab" class="sv-switch__btn is-active" aria-selected="true" aria-controls="sv-ai-trace-pane" id="sv-tab-ai-trace" data-sv-tab-target="sv-ai-trace-pane">Трасса MCP</button>
<button type="button" role="tab" class="sv-switch__btn" aria-selected="false" aria-controls="sv-ai-chat-pane" id="sv-tab-ai-chat" tabindex="-1" data-sv-tab-target="sv-ai-chat-pane">ИИ-чат и навыки</button>
</div>
<span class="sv-trace__endpoint"><span class="sv-status-dot" aria-hidden="true"></span>127.0.0.1:8765/mcp</span>
</div>

<div class="sv-trace__panel is-active" role="tabpanel" id="sv-ai-trace-pane" aria-labelledby="sv-tab-ai-trace">
<div class="sv-gantt" aria-hidden="true">
<div class="sv-gantt__lane">
<span class="sv-gantt__label">Input</span>
<div class="sv-gantt__rail"><span class="sv-gantt__span sv-gantt__span--input" style="left: 0%; width: 10%;" data-step="0"></span></div>
</div>
<div class="sv-gantt__lane">
<span class="sv-gantt__label">Model</span>
<div class="sv-gantt__rail">
<span class="sv-gantt__span sv-gantt__span--model" style="left: 10%; width: 9%;" data-step="0"></span>
<span class="sv-gantt__span sv-gantt__span--model" style="left: 28%; width: 7%;" data-step="1"></span>
<span class="sv-gantt__span sv-gantt__span--model" style="left: 65%; width: 7%;" data-step="2"></span>
<span class="sv-gantt__span sv-gantt__span--model" style="left: 84%; width: 5%;" data-step="3"></span>
</div>
</div>
<div class="sv-gantt__lane">
<span class="sv-gantt__label">Tools</span>
<div class="sv-gantt__rail">
<span class="sv-gantt__span sv-gantt__span--tool-1 is-active" style="left: 19%; width: 9%;" data-step="0"></span>
<span class="sv-gantt__span sv-gantt__span--tool-2" style="left: 35%; width: 30%;" data-step="1"></span>
<span class="sv-gantt__span sv-gantt__span--tool-3" style="left: 72%; width: 12%;" data-step="2"></span>
<span class="sv-gantt__span sv-gantt__span--tool-4" style="left: 89%; width: 11%;" data-step="3"></span>
</div>
</div>
</div>

<div class="sv-ledger">
<button type="button" class="sv-ledger__row is-active" data-result='{"ok": true, "peaks_found": 2, "modes": ["E1_2g (383.5 cm⁻¹)", "A1g (405.5 cm⁻¹)"]}' data-timing="detect_peaks · 42 ms total (scan: 34 ms, classify: 8 ms)">
<span class="sv-ledger__tag sv-ledger__tag--inspect">Inspect</span>
<span class="sv-ledger__cmd"><code>detect_peaks(range=[360, 430])</code><span>Скан p95 · найдены 2 моды Рамана</span></span>
<span class="sv-ledger__ms">42 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "converged": "49/49", "mean_r2": 0.9962, "engine": "VBF-LM"}' data-timing="run_batch_fit_workflow · 312 ms total (tensorize: 18 ms, solve: 281 ms)">
<span class="sv-ledger__tag sv-ledger__tag--fit">Fit</span>
<span class="sv-ledger__cmd"><code>run_batch_fit_workflow(model="Lorentzian")</code><span>49/49 спектров сошлись</span></span>
<span class="sv-ledger__ms">312 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "param": "Si_Position_cm1", "mean": 519.83, "sigma": 0.23, "zones": 3}' data-timing="get_map_heatmap · 88 ms total (interp: 64 ms, stats: 24 ms)">
<span class="sv-ledger__tag sv-ledger__tag--map">Map</span>
<span class="sv-ledger__cmd"><code>get_map_heatmap(param="center", stats="Zone")</code><span>Статистика пластины 200 мм готова</span></span>
<span class="sv-ledger__ms">88 ms</span>
</button>
<button type="button" class="sv-ledger__row" data-result='{"ok": true, "graph_id": 7, "style": "wafer", "preset": "Nature", "in_memory": true}' data-timing="plot_graph · 64 ms total (render: 52 ms, publish: 12 ms)">
<span class="sv-ledger__tag sv-ledger__tag--plot">Plot</span>
<span class="sv-ledger__cmd"><code>plot_graph(style="wafer", preset="Nature")</code><span>Опубликовано в Graphs MDI</span></span>
<span class="sv-ledger__ms">64 ms</span>
</button>
</div>

<div class="sv-inspector">
<div class="sv-inspector__tabs">
<button type="button" class="sv-inspector__tab is-active" data-insp="result">Result</button>
<button type="button" class="sv-inspector__tab" data-insp="timing">Timing</button>
</div>
<pre class="sv-inspector__body">{"ok": true, "peaks_found": 2, "modes": ["E1_2g (383.5 cm⁻¹)", "A1g (405.5 cm⁻¹)"]}</pre>
</div>
</div>

<div class="sv-trace__panel" role="tabpanel" id="sv-ai-chat-pane" aria-labelledby="sv-tab-ai-chat" hidden markdown>
<div class="sv-chat-preview" markdown>
<div class="sv-chat-bubble sv-chat-bubble--user">
Аппроксимируй карту напряжений пластины Si 200 мм по нашему протоколу и выдели центральный сдвиг.
</div>
<div class="sv-chat-bubble sv-chat-bubble--assistant">
<span class="sv-skill-pill">✓ Skill · si-wafer-metrology.md</span>
<div>Сошлись <strong>49/49</strong> спектров VBF-Лоренца (<strong>средний R² = 0,996</strong>). Среднее положение Si: <strong>519,83 ± 0,23 см⁻¹</strong>; график опубликован в Graphs.</div>
</div>
<div class="sv-chat-media sv-zoomable" data-title="Результат карты Si 200 мм и MoS₂" data-badge="Результат ИИ" data-desc="Результат пространственного анализа, построенный движком SPECTROview в памяти." markdown>

![Результат карты пластины Si 200 мм и MoS2](../assets/home/showcase_maps_wafer_dark.png){ loading=lazy decoding=async }

</div>
</div>
</div>
</div>

<div class="sv-spotlight__copy" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<span class="sv-eyebrow">Функции ИИ</span>

## Спектроскопия с поддержкой ИИ { #ai-assisted-spectroscopy }

<p class="sv-subtitle">Управляйте Spectra, Maps и Graphs на естественном языке через встроенный ИИ-чат или подключайте внешние агенты к локальному серверу MCP.</p>

<ul class="sv-feature-list">
<li><strong>ИИ-чат</strong> — локальные приватные модели <strong>Ollama</strong> или облачные LLM (OpenAI, Anthropic, Gemini, DeepSeek, Mistral)</li>
<li><strong>74 инструмента MCP</strong> — типизированные команды, 11 ресурсов и 3 шаблона рабочих процессов по локальному HTTP</li>
<li><strong>Навыки ИИ</strong> — подключайте лабораторные протоколы и локальные базы CSV/JSON по требованию</li>
<li><strong>Без CSV-экспорта</strong> — агенты работают прямо с массивами в памяти и публикуют графики в Graphs MDI</li>
</ul>

<div class="sv-actions-inline" markdown>
[ИИ-чат](user_manual/ai_chat.md){ .sv-btn .sv-btn--surface-primary }
[Инструменты MCP](user_manual/mcp_tools.md){ .sv-btn .sv-btn--surface-secondary }
[Навыки ИИ](user_manual/ai_skills.md){ .sv-btn .sv-btn--surface-secondary }
</div>
</div>

</div>
</section>

<section class="sv-section" id="sec-dev" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Для разработчиков</span>

## Быстрый старт { #quick-start }

<p class="sv-subtitle">Установите нативное приложение без настройки Python или автоматизируйте обработку напрямую из PyPI.</p>
</div>

<div class="sv-dev-grid" markdown>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 0ms;" markdown>
<h3 id="desktop-app-recommended" class="sv-dev-card__title">Десктопное приложение (рекомендуется)</h3>
<p class="sv-dev-card__desc">Готовые установщики из GitHub Releases — окружение Python не требуется.</p>

<ul class="sv-platform-list">
<li><strong>Windows</strong><span><code>Setup.exe</code> (автообновление) или <code>Portable.zip</code></span></li>
<li><strong>macOS</strong><span>Apple Silicon <code>.dmg</code> (M1 и новее)</span></li>
<li><strong>Linux</strong><span><code>.deb</code> (Ubuntu / Debian) или <code>.AppImage</code></span></li>
</ul>

<div class="sv-dev-card__footer" markdown>
[Скачать релизы](https://github.com/CEA-MetroCarac/SPECTROview/releases){ .sv-btn .sv-btn--surface-primary }
[Инструкция по установке →](user_manual/installation.md)
</div>
</div>

<div class="sv-dev-card" data-sv-reveal style="--sv-reveal-delay: 80ms;" markdown>
<h3 id="python-package-api" class="sv-dev-card__title">Пакет Python и API</h3>
<p class="sv-dev-card__desc">Требуется <strong>Python &ge; 3.12</strong>. Запускайте приложение или автоматизируйте фиттинг и графики из Python.</p>

<div class="sv-cmd-box sv-cmd-box--prompt" markdown>
<button type="button" class="sv-copy-btn" data-sv-copy="pip install spectroview&#10;spectroview" data-sv-copied="Скопировано">Копировать</button>

```bash
pip install spectroview
spectroview
```

</div>

<div class="sv-dev-card__footer" markdown>
[Справочник API →](api/index.md)
[Руководство разработчика →](developer/index.md)
</div>
</div>

</div>
</section>

<section class="sv-section sv-section--tight" id="sec-docs" markdown>

<div class="sv-section-header" data-sv-reveal markdown>
<span class="sv-eyebrow">Разделы</span>

## Документация { #documentation }

<p class="sv-subtitle">Пошаговые руководства, 40 нативных иллюстраций, архитектура MVVM и полный Python API.</p>
</div>

<div class="sv-docs-grid" data-sv-reveal markdown>

<a class="sv-doc-card" href="user_manual/installation/">
<span class="sv-doc-card__title"><span>Установка</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Установщики Windows, macOS и Linux, а также установка из PyPI.</span>
</a>

<a class="sv-doc-card" href="user_manual/">
<span class="sv-doc-card__title"><span>Руководство пользователя</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Полный путь от загрузки данных до публикационных графиков.</span>
</a>

<a class="sv-doc-card" href="data_visualization/">
<span class="sv-doc-card__title"><span>Визуализация данных</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">40 рисунков: 20 стилей, 10 пресетов и 15 наборов данных.</span>
</a>

<a class="sv-doc-card" href="user_manual/mva/">
<span class="sv-doc-card__title"><span>Многомерный анализ</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">SVD-PCA и NMF с пространственными картами счётов.</span>
</a>

<a class="sv-doc-card" href="user_manual/ai_chat/">
<span class="sv-doc-card__title"><span>Функции ИИ</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">ИИ-чат, 74 локальных инструмента MCP и научные навыки.</span>
</a>

<a class="sv-doc-card" href="developer/">
<span class="sv-doc-card__title"><span>Разработчикам</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Архитектура MVVM, SpectraStore и движок VBF.</span>
</a>

<a class="sv-doc-card" href="api/">
<span class="sv-doc-card__title"><span>Справочник API</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Модули для спектров, 2D-карт, графиков и калькуляторов.</span>
</a>

<a class="sv-doc-card" href="changelog/">
<span class="sv-doc-card__title"><span>История изменений</span><span class="sv-doc-card__arrow">→</span></span>
<span class="sv-doc-card__desc">Свежие релизы, новые функции, оптимизации и исправления.</span>
</a>

</div>
</section>

<section class="sv-eco" id="sec-ecosystem" data-sv-reveal markdown>
<div class="sv-eco__grid" aria-hidden="true"></div>
<canvas class="sv-eco__canvas" aria-hidden="true"></canvas>
<div class="sv-eco__orbs" aria-hidden="true"><span></span><span></span><span></span></div>

<div class="sv-eco__content" markdown>
<span class="sv-eyebrow">Открытая наука · GPL-3.0</span>

## Открытая спектроскопия { #citation }

<p class="sv-eco__text">Разработано в CEA — Platform for Nanocharacterisation (PFNC) при поддержке программы ANR «Recherche Technologique de Base». Опубликовано в <em>SoftwareX</em> 35 (2026).</p>

<div class="sv-eco__cta-grid" markdown>
[Открыть на GitHub](https://github.com/CEA-MetroCarac/SPECTROview){ .sv-btn .sv-btn--primary }
[Руководство пользователя](user_manual/index.md){ .sv-btn .sv-btn--secondary }
[40 нативных графиков](data_visualization.md){ .sv-btn .sv-btn--secondary }
[DOI SoftwareX 2026](https://doi.org/10.1016/j.softx.2026.102862){ .sv-btn .sv-btn--secondary }
</div>

<details class="sv-bibtex" markdown>
<summary>Цитировать SPECTROview (BibTeX)</summary>
<div class="sv-bibtex-wrap" markdown>
<p class="sv-cite-line">Le, Van Hoan. “SPECTROview: An Open-Source Application for Interactive Spectroscopic Data Processing, Fitting, and Visualization.” <em>SoftwareX</em> 35 (сентябрь 2026): 102862. <a href="https://doi.org/10.1016/j.softx.2026.102862">doi:10.1016/j.softx.2026.102862</a></p>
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
</div>
</details>
</div>
</section>

</div>
