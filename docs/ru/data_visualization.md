---
hide:
  - navigation
  - toc
---

# Визуализация данных { #data-visualization }

<div class="viz-hero" markdown>

Изучите полную визуальную витрину **SPECTROview** — на основе выделенной коллекции воспроизводимых синтетических научных наборов данных и **40 нативных рисунков**, экспортированных напрямую из модулей рендеринга **Spectra Viewer**, **Map Viewer** и **Graph Workspace**.

<div class="viz-stats">
  <span class="viz-stat">3 рабочие области</span>
  <span class="viz-stat">40 нативных рисунков</span>
  <span class="viz-stat">20 стилей графиков</span>
  <span class="viz-stat">10 пресетов стилей</span>
  <span class="viz-stat">15 выделенных наборов</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-viewer">Spectra Viewer (8)</a>
  <a class="viz-jump-pill" href="#map-viewer">Map Viewer (8)</a>
  <a class="viz-jump-pill" href="#graph-workspace">Графики (20 стилей)</a>
  <a class="viz-jump-pill" href="#advanced-customization-style-presets">Настройка и пресеты</a>
  <a class="viz-jump-pill" href="#dedicated-datasets-coverage-matrix">Данные и матрица покрытия</a>
</div>

</div>

---

## Spectra Viewer { #spectra-viewer }

**Spectra Viewer** (`VSpectraViewer`) поддерживает интерактивный просмотр 1D-спектров, наложение серий, неразрушающую нормализацию, логарифмическую шкалу, базовую линию и разложение VBF, цветовые шкалы по токенам из имён файлов, 2D-тепловые карты интенсивности, 3D-ленты и RGB-кривые вариации в реальном времени (`VLiveMaps`). Каждый рисунок ниже создан напрямую в **SPECTROview** по выделенным наборам данных из `docs/assets/datasets/spectra/`.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Напряжённый спектр КР MoS2/Si с диапазонами RGB](../assets/visualization/spectra_single_raman_brackets.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Одиночный спектр и диапазоны RGB</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Спектр КР напряжённой гетероструктуры MoS<sub>2</sub>/Si (моды E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA(M) и Si) с перетаскиваемыми окнами интегрирования R, B и G для Live Maps.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt)</div>
<div class="viz-card__meta-item">**Параметры:** Light Mode · R [374–394], B [396–416], G [510–532] cm<sup>−1</sup></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Спектр КР дефектного CVD-графена с базовой линией arPLS, подгонкой VBF и невязкой](../assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Базовая линия, VBF-подгонка и невязка</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Спектр дефектного CVD-графена с сильной широкополосной флуоресценцией, базовой линией arPLS, четырьмя перекрывающимися пиками (D, G, D', 2D), кривой невязки и уровнем шума (R<sup>2</sup> = 0.9971).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>raw</code>, <code>bestfit</code>, <code>bestfit_colorful</code>, <code>show_peak_label</code>, <code>residual</code>, <code>noise_level</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Биэкспоненциальное затухание TRPL перовскита в логарифмическом масштабе точками](../assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Лог-шкала и стиль точек (TRPL)</div>
<span class="viz-badge">DecayBiExp</span>
</div>
<p class="viz-card__desc">Временно-разрешённая фотолюминесценция перовскита в диапазоне четырёх порядков в точечном режиме на логарифмической оси Y с нативной аппроксимацией VBF <code>DecayBiExp</code> (R<sup>2</sup> = 0.9999).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>xaxis='Time (ns)'</code> · <code>yscale='Log'</code> · <code>plotstyle='dot'</code> · <code>grid=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Температурная серия ФЛ InGaN/GaN со сдвигом по Y и цветовой шкалой](../assets/visualization/spectra_overlay_waterfall_shift.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Наложение серии и сдвиг по Y</div>
<span class="viz-badge">Token Colorbar</span>
</div>
<p class="viz-card__desc">Девять спектров ФЛ квантовой ямы InGaN/GaN (80–320 K), сдвинутых по вертикали ползунком Y, демонстрирующих красное смещение Варшни, уширение и шкалу из токенов имён файлов.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>DEFAULT_COLORS</code> · <code>slider_y_shift=22</code> · <code>legend_colorbar=True</code> (токен <code>080K</code>)</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Сравнение исходных и нормированных спектров ФЛ InGaN](../assets/visualization/spectra_normalization_comparison.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Исходные vs. нормированные спектры</div>
<span class="viz-badge">Normalization</span>
</div>
<p class="viz-card__desc">Неразрушающее сравнение исходной серии ФЛ (слева) и нормированной по максимуму (справа), выявляющее смещение и гашение локализованного экситона без изменения данных.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>DEFAULT_COLORS</code> · <code>btn_norm=False</code> vs. <code>btn_norm=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-тепловая карта серии ФЛ InGaN в SpectraViewer](../assets/visualization/spectra_heatmap_mode.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Режим 2D-тепловой карты интенсивности</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Непрерывная 2D-карта интенсивности, построенная прямо по серии из 9 спектров ФЛ в SpectraViewer с интерполированной осью Y по температурным токенам имён файлов.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>heatmap=True</code> · <code>heatmap_interp=300</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Интерактивный 3D-вид серии ФЛ InGaN в SpectraViewer](../assets/visualization/spectra_3d_view.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Интерактивный 3D-вид спектров</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Векторизованный 3D-график с длиной волны (X), извлечённой температурой (Y) и интенсивностью ФЛ (Z), поддерживающий свободное вращение через <code>FastLine3DCollection</code>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>view_3d=True</code> · <code>elev=24°</code> · <code>azim=−58°</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![RGB-кривые вариации Live Maps для серии ФЛ InGaN](../assets/visualization/spectra_live_rgb_variation.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">RGB-вариации серии в реальном времени</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Три синхронизированные 1D-панели, отслеживающие интегральную интенсивность свободного экситона (красный), локализованного плеча (синий) и их отношение R/B (зелёный).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Параметры:** R [435–452], B [456–478] nm · G = отношение R/B</div>
</div>
</div>
</div>

</div>

---

## Map Viewer { #map-viewer }

**Map Viewer** (`VMapViewer`) и **Live Maps** (`VLiveMaps`) отображают регулярные 2D-гиперспектральные сетки, круглые пластины с разреженными точками, коллинеарные 1D-профили, билинейное сглаживание, пороговые маски, параметры VBF-подгонки, сводную статистику и интерактивные сечения по двум точкам.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-карта интегральной интенсивности островка MoS2](../assets/visualization/map_2d_intensity.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D-карта пространственной интенсивности</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Пиковая интенсивность КР в окне оптических фононов MoS<sub>2</sub> на реальном экспериментальном скане 40 × 38 (15,6 × 14,8 µm, шаг 0,4 µm) со встроенным фильтром выбросов, подавляющим космический пик.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>2Dmap</code> · <code>Intensity</code> · X [375–415] cm<sup>−1</sup> · <code>jet</code> · фильтр выбросов</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Карта положения подогнанного пика A1g MoS2](../assets/visualization/map_2d_peak_position.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Карта положения пика (VBF)</div>
<span class="viz-badge">VBF Map</span>
</div>
<p class="viz-card__desc">Карта положения центра пика A<sub>1g</sub> на экспериментальном островке CVD MoS<sub>2</sub> (~403,6–404,5 cm<sup>−1</sup>), выявляющая лёгкое смещение вдоль левого края при замаскированной подложке.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>x0_A1g</code> · маска <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Сглаженная карта FWHM A1g экспериментального MoS2](../assets/visualization/map_2d_fwhm_smoothed.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Сглаженная карта FWHM</div>
<span class="viz-badge">Smoothing</span>
</div>
<p class="viz-card__desc">Билинейно сглаженная карта полуширины A<sub>1g</sub> (~3,8–5,2 cm<sup>−1</sup>), показывающая локальные вариации кристалличности по экспериментальному монослою при замаскированной подложке.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>fwhm_A1g</code> · <code>Smoothing=True</code> · маска <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Маскированная карта амплитуды A1g MoS2](../assets/visualization/map_2d_masked_area.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Карта амплитуды с пороговой маской</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Числовая пороговая маска (<code>ampli_A1g &gt; 80</code>) делает пиксели подложки прозрачными (NaN), фокусируя цветовой контраст исключительно на экспериментальном островке MoS<sub>2</sub> (80–480 отсчётов).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Параметры:** <code>ampli_A1g</code> · маска <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Интерактивный выбор 2 точек и наложение профиля сечения](../assets/visualization/map_2d_selection_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Выбор пикселей и наложение профиля</div>
<span class="viz-badge">Cross-Section</span>
</div>
<p class="viz-card__desc">Выбор любых двух пикселей на 2D-карте рисует красные рамки, пунктирную линию и профиль амплитуды непосредственно над сечением экспериментального островка MoS<sub>2</sub>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Параметры:** точки <code>(1760.2, 68.9)</code> &amp; <code>(1772.2, 68.9)</code> · маска <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Карта пластины Si 200 мм (49 тчк) с положением пика VBF и статистикой](../assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Карта пластины 200 мм и статистика</div>
<span class="viz-badge">Wafer_200mm</span>
</div>
<p class="viz-card__desc">Полярная карта на 49 точек (схема 1 + 8 + 16 + 24, как в <code>wafers_NEW.maps</code>), интерполированная в круглый контур 200 мм с маркерами сайтов, стандартной палитрой <code>jet</code>, радиальным градиентом, термическим очагом и блоком статистики.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>Wafer_200mm</code> · <code>x0_Si</code> · <code>show_stats=True</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Многоканальные 2D RGB Live-карты MoS2 и подложки Si](../assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Многоканальные RGB Live-карты</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Три синхронизированные тепловые карты, мгновенно обновляющиеся при перетаскивании диапазонов по полосам E<sub>2g</sub><sup>1</sup> (красный), A<sub>1g</sub> (синий) и их отношению E<sub>2g</sub><sup>1</sup> / A<sub>1g</sub> (зелёный) на реальной карте MoS<sub>2</sub>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Параметры:** R [378–392], B [398–412] cm<sup>−1</sup> · G = отношение R/B</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![1D-линейный профиль гетероперехода в Live Maps](../assets/visualization/maps_1d_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">1D-линейное сканирование / профиль</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">Автоматическое определение коллинеарности переключает Live Maps в режим 1D-профилей по гетеропереходу Si / Si<sub>0,7</sub>Ge<sub>0,3</sub> / Si с кривыми Si–Si, Si–Ge и отношением R/B.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv)</div>
<div class="viz-card__meta-item">**Параметры:** R [510–530], B [395–418] cm<sup>−1</sup> · G = отношение R/B</div>
</div>
</div>
</div>

</div>

---

## Рабочая область «Графики» { #graph-workspace }

Рабочая область **«Графики»** (Graphs, `VGraph`) предоставляет **20 зарегистрированных стилей** из `spectroview/model/graphs/plot_registry.py`, единых для GUI, Python API (`spectroview.api.graphs`) и инструментов MCP.

### Стандартные и XY-графики { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Точечный график: площадь пика Si по зонам и рецептам](../assets/visualization/graph_point.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Статистический точечный график средних значений с 95-% доверительными интервалами, смещением категорий и соединительными линиями по радиальным зонам пластины.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>error_bar_type='ci95'</code> · <code>join=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Диаграмма рассеяния: положение пика КР Si от FWHM](../assets/visualization/graph_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Scatter</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Отдельные наблюдения (X, Y), окрашенные по категории Z (радиальная зона), выявляющие обратную связь между положением пика и уширением линии.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>scatter_size=42</code> · <code>alpha=0.82</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Линейный график: положение пика Si по слотам пластин](../assets/visualization/graph_line.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Линейные тренды средних значений по шести слотам пластин, сгруппированные по рецептам (As-Grown и Rapid Anneal) с автоматическими 95-% доверительными интервалами.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>error_bar_type='ci95'</code> · <code>DEFAULT_COLORS</code> · <code>line_width=2.0</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Линия + точки: ширина линии Si по слотам и зонам](../assets/visualization/graph_line_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line + Scatter</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Сочетание соединённых линий и дискретных маркеров, подчёркивающее изменение ширины линии от слота к слоту в зонах Center, Mid и Edge.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>DEFAULT_COLORS</code> · <code>line_width=1.8</code> · <code>scatter_size=55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Столбчатая диаграмма: средняя амплитуда Si по квадрантам и зонам](../assets/visualization/graph_bar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Bar</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Сгруппированная столбчатая диаграмма средней амплитуды КР Si по квадрантам и радиальным зонам с планками стандартного отклонения (±1σ).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>show_bar_plot_error_bar=True</code> · <code>sd</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Ступенчатый график: профиль дифракции XRD (0002)](../assets/visualization/graph_step.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Step</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Кусочно-постоянные ступенчатые кривые для сравнения рефлексов Брэгга XRD (0002) GaN/AlN/Сапфир до и после отжига с полупрозрачной заливкой.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>step_where='mid'</code> · <code>step_fill=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Планки погрешностей: калибровка напряжений КР с ошибками по X и Y](../assets/visualization/graph_errorbar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Error Bar</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Калибровочные зависимости с одновременным отображением явных числовых погрешностей <code>xerr</code> и <code>yerr</code> для Si (100), Si (111) и SiGe 20 %.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>xerr_col</code> &amp; <code>yerr_col</code> · <code>connect=True</code></div>
</div>
</div>
</div>

</div>

### Статистика и распределения { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Ящик с усами: распределение FWHM Si по квадрантам и зонам](../assets/visualization/graph_box.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Box</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Сводка с вырезами медианы для сравнения разброса FWHM Si по квадрантам и радиальным зонам с отображением выбросов.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>box_notch=False</code> · <code>box_show_fliers=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Скрипичная диаграмма: распределение двухосных напряжений по зонам](../assets/visualization/graph_violin.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Violin</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Сглаженные ядерной оценкой плотности скрипки раскрывают бимодальные и асимметричные распределения напряжений по зонам и рецептам с внутренними квартилями.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>violin_show_box=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Гистограмма с KDE: положение пика Si по рецептам](../assets/visualization/graph_histogram.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Histogram</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Одномерная гистограмма частот по рецептам с полупрозрачными столбцами и кривыми KDE; также доступны ступенчатый, плотностный, составной и CDF режимы.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>hist_bins=24</code> · <code>hist_kde=True</code> · <code>alpha=0.55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![KDE-график: ядерная оценка плотности напряжений по зонам](../assets/visualization/graph_kde.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Density (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Гладкая заполненная оценка плотности, разделяющая растягивающие и сжимающие напряжения в зонах Center, Mid и Edge с настраиваемой шириной окна.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>kde_fill=True</code> · <code>kde_bw_adjust=0.9</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![График ECDF: эмпирическая функция распределения положения Si](../assets/visualization/graph_ecdf.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Точная функция распределения без разбиения на корзины для сравнения пластин As-Grown и Rapid Anneal и быстрой оценки квантилей и сдвига процесса.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>line_width=2.1</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Strip-график: отдельные измерения амплитуды Si по зонам и квадрантам](../assets/visualization/graph_strip.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Категориальный график с детерминированным горизонтальным джиттером и разделением по цвету Z, показывающий все исходные измерения за сводной статистикой.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>strip_jitter=0.22</code> · <code>DEFAULT_COLORS</code> · <code>alpha=0.78</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-гистограмма (Hexbin): плотность положения Si от FWHM](../assets/visualization/graph_hist2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Histogram</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Гексагональное двумерное разбиение (доступен и прямоугольный режим) для наглядного отображения больших облаков (X, Y) без перенасыщения точками.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>hist2d_mode='hexbin'</code> · <code>bins=16</code> · <code>jet</code></div>
</div>
</div>
</div>

</div>

### Спектроскопия и многомерные графики { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Линия тренда: линейная калибровка напряжений КР с 95-% ДИ и уравнениями](../assets/visualization/graph_trendline.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Trendline</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Полиномиальная регрессия (степени 1–10) с 95-% доверительными полосами, опциональной точкой привязки и блоком с уравнениями и значениями R<sup>2</sup>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>order=1</code> · <code>show_ci=True</code> · <code>show_eq_box=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Каскадный график Waterfall: серия КР MoS2 от числа слоёв](../assets/visualization/graph_waterfall.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Waterfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Вертикально смещённые спектры от монослоя до объёмного MoS<sub>2</sub> с полупрозрачной заливкой, демонстрирующие противоположный сдвиг мод E<sub>2g</sub><sup>1</sup> и A<sub>1g</sub>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>waterfall_fill=True</code> · <code>DEFAULT_COLORS</code> · автосдвиг</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Матрица корреляции Пирсона для параметров подгонки Si](../assets/visualization/graph_corr_matrix.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Correlation Matrix</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Аннотированная тепловая карта корреляции Пирсона (также поддерживаются Спирмен и Кендалл) между положением, FWHM, амплитудой, площадью, напряжением и температурой.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>corr_method='pearson'</code> · <code>corr_annotate=True</code> · <code>x_rot=30</code></div>
</div>
</div>
</div>

</div>

### Пространственные и картографические графики { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Карта пластины 200 мм: двухосные напряжения](../assets/visualization/graph_wafer.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Круглая тепловая карта пластины 200 мм, интерполированная по 49 полярным точкам (как в <code>wafers_NEW.maps</code>) с маркерами сайтов, стандартной палитрой <code>jet</code> и статистикой (Mean, 3σ, Min, Max).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>Slot_1</code> · <code>wafer_size=200</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-карта: расщепление мод MoS2 по сетке VBF](../assets/visualization/graph_2dmap.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Map</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Регулярная 2D-карта реального расщепления мод КР (Δω = A<sub>1g</sub> − E<sub>2g</sub><sup>1</sup> ≈ 19,0–19,7 cm<sup>−1</sup>), экспортированного из <code>2_MoS2_map.txt</code>, с билинейным сглаживанием.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>heatmap_smoothing=True</code> · <code>zmin=18.9</code> · <code>zmax=19.8</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Контурная карта: изолинии напряжений пластины 200 мм](../assets/visualization/graph_contour.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Заполненная контурная карта по нерегулярным точкам (X, Y, Z) с 12 подписанными уровнями, отображающими радиальный градиент и термический очаг.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>contour_levels=12</code> · <code>filled=True</code> · <code>labels=True</code></div>
</div>
</div>
</div>

</div>

---

## Расширенная настройка и пресеты стилей { #advanced-customization-style-presets }

Каждый график `MGraph` поддерживает дополнительные оси (`y2`, `y3`, `x2`), шкалы linear/log/symlog, заголовки и подзаголовки, управление рамками/делениями/сеткой, интерактивные аннотации (`vline`, `hline`, `vspan`, `hspan`, `box`, `arrow`, `text`, `callout`), врезки масштабирования, разрывы осей X/Y, пресеты в один клик и многопанельный компоновщик (`compose_multipanel_figure_from_widgets`).

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Двойная ось Y: интенсивность ФЛ (лог-шкала) и ширина запрещённой зоны Варшни](../assets/visualization/graph_custom_twin_log.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Двойные оси, лог-шкала и подзаголовок</div>
<span class="viz-badge">y2 + ylogscale</span>
</div>
<p class="viz-card__desc">Одновременный вывод температурного гашения ФЛ на три порядка (левая логарифмическая ось Y) и сужения запрещённой зоны Варшни (правая ось <code>y2</code>) с подзаголовком и внутренними делениями.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>ylogscale=True</code> · <code>y2='Bandgap_eV'</code> · <code>tick_direction='in'</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 1L и Bulk с аннотациями span, line, callout и врезкой увеличения](../assets/visualization/graph_custom_annotations_inset.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Аннотации и врезка масштабирования</div>
<span class="viz-badge">Inset + Callout</span>
</div>
<p class="viz-card__desc">Сочетает полупрозрачную полосу (<code>vspan</code>), опорную линию (<code>vline</code>), выноску со стрелкой (<code>callout</code>) и связанную увеличенную врезку дублета E<sub>2g</sub><sup>1</sup>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>inset_enabled=True</code> · <code>inset_xmin=377</code> · <code>inset_xmax=391</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Широкий спектр КР Si и графена с разрывом оси X](../assets/visualization/graph_custom_broken_axis.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Разрыв оси X</div>
<span class="viz-badge">axis_breaks</span>
</div>
<p class="viz-card__desc">Разделяет широкий спектр КР на пустом участке (600–1250 cm<sup>−1</sup>) диагональными метками, чтобы пик Si (~520 cm<sup>−1</sup>) и полосы D/G графена заполняли всё поле рисунка.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>axis_breaks={'x': {'start': 600, 'end': 1250}}</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Многопанельный рисунок 2x2 со сравнением четырёх пресетов стилей](../assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Многопанельная компоновка и пресеты</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Четыре одинаковых калибровочных графика в пресетах (<code>publication</code>, <code>minimal</code>, <code>classic_scientific</code>, <code>grayscale</code>), собранные в единую сетку с общими осями и метками панелей.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Набор данных:** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Параметры:** <code>compose_multipanel_figure_from_widgets(rows=2, cols=2)</code></div>
</div>
</div>
</div>

</div>

### Справочник встроенных пресетов стилей { #built-in-style-presets-themes }

Все **10 встроенных пресетов стилей** заданы в `spectroview/model/graphs/style_presets.py` и полностью отделяют оформление от привязки данных и аннотаций:

| Пресет | Тема | Палитра | Описание |
|---|---|---|---|
| `spectroview_light` | Светлая | `default` | Стандартный светлый аналитический стиль SPECTROview. |
| `spectroview_dark` | Тёмная | `tol_bright` | Тёмная тема SPECTROview с тонкой пунктирной сеткой и Tol Bright. |
| `publication` | Светлая | `publication_nature` | Журнальный стиль с внутренними делениями и палитрой в духе Nature. |
| `minimal` | Светлая | `tol_muted` | Минималистичный стиль без верхних/правых рамок и палитрой Tol Muted. |
| `classic_scientific` | Светлая | `Dark2` | Классический академический стиль с засечками и палитрой Dark2. |
| `presentation` | Светлая | `tol_bright` | Высокая читаемость для презентаций: крупные шрифты и толстые линии. |
| `high_contrast` | Светлая | `high_contrast` | Контрастный стиль повышенной доступности с усиленными осями. |
| `grayscale` | Светлая | `grayscale` | Чёрно-белый стиль для печати с различимыми градациями серого. |
| `colorblind_safe` | Светлая | `okabe_ito` | Безопасная для дальтонизма палитра Okabe-Ito с аккуратной сеткой. |
| `dark_presentation` | Тёмная | `okabe_ito` | Контрастный тёмный стиль для слайдов с палитрой Okabe-Ito. |

---

## Выделенные наборы данных и матрица покрытия { #dedicated-datasets-coverage-matrix }

Все наборы ниже расположены в `docs/assets/datasets/` (отдельно от `examples/`), занимают менее 1 МБ и воспроизводятся детерминированно командой:

```bash
QT_QPA_PLATFORM=offscreen python3 scripts/generate_doc_visualization_assets.py
```

Точные положения пиков, ширины линий, базовые линии, физические зависимости и уровни шума записаны в [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json).

### Коллекция наборов данных { #dataset-collection }

| Набор данных | Область | Научный сценарий | Формат и размер |
|---|---|---|---|
| [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt) | Spectra | Напряжённый спектр КР MoS<sub>2</sub>/Si (E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA, Si) | 2-кол TSV · 500 тчк |
| [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt) | Spectra | Дефектный CVD-графен + сильная флуоресценция | 2-кол TSV · 750 тчк |
| [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt) | Spectra | Серия ФЛ InGaN/GaN, 9 спектров (80–320 K, токены) | 9 × TSV · 320 тчк |
| [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt) | Spectra | Биэкспоненциальное затухание TRPL (4 декады) | 2-кол TSV · 320 тчк |
| [gaas_si_fano_asymmetric.txt](../assets/datasets/spectra/gaas_si_fano_asymmetric.txt) | Spectra | Асимметричный резонанс Фано в p-легированном Si | 2-кол TSV · 350 тчк |
| [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt) | Maps | Реальная экспериментальная карта КР CVD MoS<sub>2</sub> 40 × 38 (`examples/`) | Tab-карта · 1 520 × 575 |
| [mos2_flake_hyperspectral_map.csv](../assets/datasets/maps/mos2_flake_hyperspectral_map.csv) | Maps | Синтетический островок MoS<sub>2</sub> 24 × 24 (монослой, бислой и граница) | Карта `;` · 576 × 130 |
| [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv) | Maps | Пластина Si 200 мм (полярная сетка 49 тчк, `wafers_NEW.maps`) | Карта `;` · 49 × 75 |
| [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv) | Maps | Коллинеарный 1D-скан Si / Si<sub>0,7</sub>Ge<sub>0,3</sub> / Si | Карта `;` · 45 × 110 |
| [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv) | Graphs | Метрология партий (6 слотов × 49 тчк, 3 зоны, 4 квадранта, 2 рецепта) | CSV · 294 × 14 |
| [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv) | Graphs | Калибровка напряжений КР с ошибками по X и Y | CSV · 36 × 5 |
| [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv) | Graphs | Профиль XRD (0002) до и после отжига | CSV · 180 × 3 |
| [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv) | Graphs | Серия КР MoS<sub>2</sub> по толщине (1L–Bulk) | CSV · 260 × 6 |
| [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv) | Graphs | Реальная сетка Δω MoS<sub>2</sub> из VBF-подгонки `2_MoS2_map.txt` | CSV · 1 520 × 8 |
| [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv) | Graphs | Интенсивность ФЛ (3 декады) и ширина зоны Варшни | CSV · 16 × 5 |
| [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv) | Graphs | Широкий диапазон КР с пустым окном (600–1250 cm<sup>−1</sup>) | CSV · 420 × 3 |
| [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json) | Метаданные | Seed, аналитические параметры пиков, модели и шум | JSON · 8.3 KB |

### Матрица покрытия возможностей { #feature-coverage-matrix }

| Рабочая область | Функция визуализации | Набор данных | Рисунок |
|---|---|---|---|
| Spectra Viewer | Одиночный спектр и диапазоны RGB | `silicon_mos2_single_raman.txt` | `spectra_single_raman_brackets.png` |
| Spectra Viewer | Исходный спектр, arPLS, пики VBF, подписи, невязка и шум | `graphene_defect_raman_with_bg.txt` | `spectra_raw_baseline_fit_residual.png` |
| Spectra Viewer | Лог-шкала Y, точечный стиль и подгонка `DecayBiExp` | `perovskite_trpl_decay.txt` | `spectra_trpl_log_dot_fit.png` |
| Spectra Viewer | Наложение, сдвиг по Y и шкала по токенам | `gan_pl_temperature_series/` | `spectra_overlay_waterfall_shift.png` |
| Spectra Viewer | Неразрушающая нормализация по максимуму | `gan_pl_temperature_series/` | `spectra_normalization_comparison.png` |
| Spectra Viewer | Режим 2D-тепловой карты интенсивности | `gan_pl_temperature_series/` | `spectra_heatmap_mode.png` |
| Spectra Viewer | Интерактивный 3D-вид спектров | `gan_pl_temperature_series/` | `spectra_3d_view.png` |
| Spectra Viewer | Live Maps 1D RGB-серии и отношение R/B | `gan_pl_temperature_series/` | `spectra_live_rgb_variation.png` |
| Map Viewer | 2D-тепловая карта пиковой интенсивности (с фильтром выбросов) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_intensity.png` |
| Map Viewer | Карта положения пика VBF | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_peak_position.png` |
| Map Viewer | Билинейно сглаженная карта FWHM | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_fwhm_smoothed.png` |
| Map Viewer | Пороговое маскирование (удаление подложки) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_masked_area.png` |
| Map Viewer | Интерактивный выбор 2 точек и профиль | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_selection_profile.png` |
| Map Viewer | Круглая карта пластины 200 мм (49 тчк) + статистика | `si_wafer_200mm_strain_map.csv` | `map_wafer_200mm_stats.png` |
| Map Viewer | Многоканальные 2D RGB Live-карты | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_live_rgb_2d.png` |
| Map Viewer | Автоматический коллинеарный 1D-профиль | `heterojunction_linescan_profile.csv` | `maps_1d_profile.png` |
| Graph Workspace | Все 20 стилей из `PLOT_STYLES` | `graphs/*.csv` | `graph_<style>.png` (20 рис.) |
| Graph Workspace | Двойные оси (`y2`), лог-шкала, подзаголовок и деления | `pl_temperature_dual_axis.csv` | `graph_custom_twin_log.png` |
| Graph Workspace | Аннотации (`vspan`, `vline`, `callout`) и врезка zoom | `mos2_raman_waterfall_series.csv` | `graph_custom_annotations_inset.png` |
| Graph Workspace | Разрыв оси X на пустых участках | `graphene_si_wide_raman.csv` | `graph_custom_broken_axis.png` |
| Graph Workspace | Многопанельная компоновка и пресеты стилей | `calibration_raman_stress_errors.csv` | `graph_style_presets_multipanel.png` |

!!! note "Примечание по аудиту графиков с областями"
    В SPECTROview нет отдельного типа `area` в `PLOT_STYLES`; заливка области встроена напрямую в `step` (`step_fill=True`), `kde` (`kde_fill=True`), `waterfall` (`waterfall_fill=True`) и `trendline` (`trendline_show_ci=True`).

Подробные руководства и программное управление:

- [Рабочие области «Спектры» и «Карты»](user_manual/spectra_maps.md) — просмотрщики, нормализация, режим карты, 3D-вид и Live Maps.
- [Рабочая область «Графики»](user_manual/graphs.md) — настройка графиков, шаблоны стилей, фильтрация и статистика.
- [Справочник API: визуализация данных (Graphs)](api/graphs.md) — создание всех 20 стилей графиков через `spectroview.api.graphs`.
