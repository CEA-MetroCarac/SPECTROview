---
hide:
  - navigation
  - toc
---

# Визуализация данных { #data-visualization }

<div class="viz-hero" markdown>

Изучите полную визуальную галерею **SPECTROview** — от одиночных и наложенных 1D-спектров до гиперспектральных 2D-карт и всех **20 стилей графиков публикационного качества** в рабочей области **Графики** (Graphs).

<div class="viz-stats">
  <span class="viz-stat">3 рабочие области</span>
  <span class="viz-stat">20 стилей графиков</span>
  <span class="viz-stat">10 пресетов стиля</span>
  <span class="viz-stat">Нажмите для увеличения</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-maps-workspaces">Спектры и карты</a>
  <a class="viz-jump-pill" href="#graph-workspace">Графики (20 стилей)</a>
  <a class="viz-jump-pill" href="#built-in-style-presets-themes">Пресеты и темы</a>
</div>

</div>

---

## Рабочие области «Спектры» и «Карты» { #spectra-maps-workspaces }

Рабочие области **Спектры** (Spectra) и **Карты** (Maps) объединяют интерактивный анализ 1D-кривых, наложение нескольких спектров, выбор спектральных диапазонов в реальном времени, 2D-тепловые карты интенсивности и пространственное картирование больших гиперспектральных массивов.

### Одиночные и наложенные спектры { #single-overlaid-spectra }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Одиночный спектр с RGB-маркерами диапазонов](user_manual_images/Spectra_Maps/rgb_spectra_bracketing.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Одиночный спектр и диапазоны RGB</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Одиночный спектр комбинационного рассеяния с перетаскиваемыми красным, синим и зелёным селекторами диапазонов, управляющими вкладкой <strong>Live-карты</strong> (Live Maps) в реальном времени.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9653;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_single_fit.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Аппроксимированный спектр и базовая линия</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Разложение одиночного спектра с отображением исходной кривой, вычтенной базовой линии, отдельных пиков, суммарной подгонки и невязки.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Наложение нескольких спектров](user_manual_images/Spectra_Maps/spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Наложение нескольких спектров</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Одновременное отображение нескольких выбранных спектров карты с ползунками вертикального смещения, автоматической легендой и тёмной темой.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Наложенная серия спектров с градиентной палитрой](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer_0.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Наложение спектральной серии</div>
<span class="viz-badge">Серия</span>
</div>
<p class="viz-card__desc">Упорядоченная поляризационная серия спектров с непрерывной градиентной палитрой для отслеживания изменения интенсивности по шагам измерения.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Сравнение исходных и нормированных спектров](user_manual_images/Spectra_Maps/ex_normalization.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Исходные и нормированные спектры</div>
<span class="viz-badge">Нормировка</span>
</div>
<p class="viz-card__desc">Неразрушающее сравнение исходных кривых (слева) и нормированных по пику спектров (справа) для выявления слабых сдвигов полос.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-тепловая карта интенсивности спектральной серии](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Режим 2D-тепловой карты</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Непрерывная 2D-карта интенсивности, построенная непосредственно из серии спектров в SpectraViewer с разбором параметров оси Y и сглаженной интерполяцией.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Кривые изменения RGB Live Spectra](user_manual_images/Spectra_Maps/rgb_live_spectra.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Вариации RGB (Live-спектры)</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Три синхронизированных 1D-графика отслеживают интегральную интенсивность выбранной серии спектров в красном, синем и зелёном интервалах.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9633;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_3d_view.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Интерактивный 3D-вид спектров</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Интерактивное 3D-представление со спектральной осью (X), индексом или параметром серии (Y) и интенсивностью (Z) со свободным вращением камеры.</p>
</div>
</div>

</div>

### 2D-спектральные карты { #2d-spectral-maps }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Обзор рабочей области Карты со спектрами и 2D-тепловой картой](paper/fig2.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Обзор рабочей области «Карты»</div>
<span class="viz-badge">Maps Workspace</span>
</div>
<p class="viz-card__desc">Полный гиперспектральный рабочий процесс: наложенные спектры MoS<sub>2</sub>, конструктор модели VBF и интерактивная 2D-карта амплитуды.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Пространственная 2D-тепловая карта в MapViewer](user_manual_images/Spectra_Maps/heatmap.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Пространственная 2D-тепловая карта</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Пространственная 2D-карта высокого разрешения с интегральной интенсивностью или любым подобранным параметром пика на сетке сканирования.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Маскированная 2D-карта параметров](user_manual_images/Spectra_Maps/masked_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Маскированная 2D-карта параметров</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Пороговая числовая маска выделяет чешуйку MoS<sub>2</sub>, отфильтровывая пиксели подложки на карте интегральной площади пика.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Многоканальные RGB Live-карты](user_manual_images/Spectra_Maps/rgb_live_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Многоканальные RGB Live-карты</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Красная, синяя и зелёная 2D-карты рядом друг с другом мгновенно обновляются при перемещении границ диапазонов на спектре.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9472;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/maps_1d_profile.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">1D-линейный профиль / скан</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">Автоматическое определение коллинеарных точек переключает Live-карты в режим наложенных 1D-профилей по X, Y или расстоянию с нормировкой.</p>
</div>
</div>

</div>

---

## Рабочая область «Графики» { #graph-workspace }

Рабочая область **Графики** поддерживает **20 стилей визуализации**, работающих на едином движке отрисовки для настольного приложения, публичного Python API (`spectroview.api.graphs`) и инструментов MCP. Каждый стиль ниже соответствует реестру в `spectroview/model/graphs/plot_registry.py`.

<div class="viz-grid" markdown>

<div class="viz-card viz-card--featured" markdown>
<div class="viz-card__media" markdown>

![Витрина нескольких графиков в рабочей области Графики](paper/fig6.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Витрина нескольких графиков (рабочая область «Графики»)</div>
<span class="viz-badge">MDI Workspace</span>
</div>
<p class="viz-card__desc">Несколько интерактивных окон MDI — диаграммы размаха, карты пластин, гистограммы, точечные и диаграммы рассеяния — с живой фильтрацией, единым стилем и экспортом.</p>
</div>
</div>

</div>

### Стандартные и XY-графики { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9679;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_point.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Точечный</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Статистический точечный график со средними значениями, планками погрешностей (CI95, SD, SEM), смещением групп и соединением точек.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8943;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Диаграмма рассеяния</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Отдельные наблюдения (X, Y) с цветовой группировкой по Z, несколькими рядами Y, индивидуальными маркерами и дополнительными осями.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9585;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Линия</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Соединённый линейный график с поддержкой нескольких рядов Y, группировки по Z, стилей линий и доверительных интервалов или планок погрешностей.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9702;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Линия + точки</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Сочетание линий и маркеров отдельных точек — оптимально для калибровочных кривых, упорядоченных рядов и сравнений.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9605;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_bar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Столбчатая диаграмма</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Группированная, накопленная, вертикальная или горизонтальная столбчатая диаграмма с настройкой ширины, прозрачности и погрешностей.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9496;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_step.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Ступенчатый график</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Кусочно-постоянный ступенчатый график с выравниванием (<code>pre</code>, <code>mid</code>, <code>post</code>) и необязательной заливкой для биннированных спектров и порогов.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9532;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_errorbar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Планки погрешностей</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Ряды данных с явными числовыми столбцами неопределённости <code>yerr</code>/<code>xerr</code> или агрегированными планками SD, SEM и CI95.</p>
</div>
</div>

</div>

### Статистические графики и распределения { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_box.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Диаграмма размаха</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Пятичисловая сводка распределения по категориям X и группам Z с опциями выреза медианы и отображения выбросов.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9671;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_violin.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Скрипичная диаграмма</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Сглаженные оценки плотности распределения по категориям X с необязательной группировкой Z и внутренними квартилями.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9607;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_histogram.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Гистограмма</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Одномерная гистограмма X с настраиваемым числом интервалов, группировкой Z, наложением KDE, ступенчатым контуром, плотностью и CDF.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8767;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_kde.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Плотность (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Гладкая одномерная ядерная оценка плотности X с группировкой по цвету, настройкой ширины окна и заливкой области под кривой.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8721;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_ecdf.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Точная эмпирическая функция распределения X без биннинга с дополнительным режимом (1 &minus; F(x)) и группировкой по Z.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8942;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_strip.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Полосковый график</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Категориальный точечный график с детерминированным горизонтальным джиттером и разделением групп Z для наглядного показа разброса данных.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9638;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_hist2d.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D-гистограмма</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Прямоугольная или гексагональная (hexbin) 2D-гистограмма плотности для больших двумерных наборов (X, Y) без переналожения точек.</p>
</div>
</div>

</div>

### Спектроскопия и многомерный анализ { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8599;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_trendline.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Линия тренда</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Диаграмма рассеяния с полиномиальной регрессией (степени 1–10), фиксацией точки привязки, аналитической полосой 95% CI и блоком уравнений.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8779;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_waterfall.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Каскадный график</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Вертикально смещённые спектральные кривые из широких multi-Y столбцов или таблиц с группировкой по Z и автоматическим шагом смещения.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9641;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_corr_matrix.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title"><strong>Матрица корреляции</strong> (Correlation Matrix)</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Аннотированная тепловая карта корреляций (Пирсон, Спирмен или Кендалл) по выбранным столбцам Y или всем числовым столбцам набора.</p>
</div>
</div>

</div>

### Пространственные графики и карты { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9673;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_wafer.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Пластина (Wafer)</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Круглая тепловая карта полупроводниковой пластины с настройкой диаметра (мм), линейной/логарифмической/центрированной шкалой и статистикой.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_2dmap.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D-карта</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Регулярная 2D-тепловая карта по уникальным координатам (X, Y) с раскраской по Z, билинейным сглаживанием и расходящимися палитрами.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9678;</span>
<span class="viz-placeholder__label">Скриншот ожидается</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_contour.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Контурная карта</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Заполненная или линейная карта изолиний для регулярных сеток и нерегулярных наборов точек (X, Y, Z) с подписями уровней.</p>
</div>
</div>

</div>

---

## Встроенные пресеты стиля и темы { #built-in-style-presets-themes }

Любой график можно оформить в один клик с помощью **10 встроенных пресетов** из `spectroview/model/graphs/style_presets.py`, сохраняя визуальный стиль отдельно от привязки данных и аннотаций.

| Пресет | Тема | Палитра | Описание |
|---|---|---|---|
| `spectroview_light` | Светлая | `default` | Чистый светлый аналитический стиль SPECTROview по умолчанию. |
| `spectroview_dark` | Тёмная | `tol_bright` | Тёмная тема SPECTROview с тонкой пунктирной сеткой и палитрой Tol Bright. |
| `publication` | Светлая | `publication_nature` | Светлый публикационный стиль с внутренними основными и малыми делениями в духе Nature. |
| `minimal` | Светлая | `tol_muted` | Минималистичный стиль без верхних/правых рамок, с лёгкой сеткой, легендой без рамки и Tol Muted. |
| `classic_scientific` | Светлая | `Dark2` | Классический стиль с засечками в стиле учебников и APS, замкнутой рамкой и палитрой Dark2. |
| `presentation` | Светлая | `tol_bright` | Контрастный стиль для слайдов с крупными шрифтами, толстыми линиями и яркой палитрой. |
| `high_contrast` | Светлая | `high_contrast` | Высококонтрастный доступный стиль с утолщёнными осями и различимыми цветами. |
| `grayscale` | Светлая | `grayscale` | Готовый к печати монохромный стиль с засечками и разделёнными по яркости оттенками серого. |
| `colorblind_safe` | Светлая | `okabe_ito` | Палитра Okabe-Ito для людей с нарушениями цветовосприятия и чистой сеткой. |
| `dark_presentation` | Тёмная | `okabe_ito` | Чёткий стиль для презентаций на тёмном фоне с цветами Okabe-Ito. |

Подробные пошаговые руководства и примеры Python-скриптов доступны здесь:

- [Рабочие области «Спектры» и «Карты»](user_manual/spectra_maps.md) — интерактивные просмотрщики, нормировка, тепловые карты, 3D-вид и Live-карты.
- [Рабочая область «Графики»](user_manual/graphs.md) — диалог настройки, шаблоны стилей, фильтрация данных и статистические формулы.
- [Справочник API: Визуализация данных («Графики»)](api/graphs.md) — программное построение всех 20 стилей через `spectroview.api.graphs`.
