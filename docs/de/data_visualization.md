---
hide:
  - navigation
  - toc
---

# Datenvisualisierung { #data-visualization }

<div class="viz-hero" markdown>

Entdecken Sie die vollständige visuelle Galerie von **SPECTROview** — basierend auf einer eigenen Sammlung reproduzierbarer synthetischer Forschungsdatensätze und **40 nativen Abbildungen**, die direkt aus den Rendering-Engines **Spectra Viewer**, **Map Viewer** und **Graph Workspace** exportiert wurden.

<div class="viz-stats">
  <span class="viz-stat">3 Arbeitsbereiche</span>
  <span class="viz-stat">40 native Abbildungen</span>
  <span class="viz-stat">20 Diagrammstile</span>
  <span class="viz-stat">10 Stil-Voreinstellungen</span>
  <span class="viz-stat">15 eigene Datensätze</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-viewer">Spectra Viewer (8)</a>
  <a class="viz-jump-pill" href="#map-viewer">Map Viewer (8)</a>
  <a class="viz-jump-pill" href="#graph-workspace">Diagramme (20 Stile)</a>
  <a class="viz-jump-pill" href="#advanced-customization-style-presets">Anpassung &amp; Presets</a>
  <a class="viz-jump-pill" href="#dedicated-datasets-coverage-matrix">Datensätze &amp; Matrix</a>
</div>

</div>

---

## Spectra Viewer { #spectra-viewer }

Der **Spectra Viewer** (`VSpectraViewer`) unterstützt interaktive 1D-Spektrenprüfung, Mehrfach-Überlagerungen, zerstörungsfreie Normalisierung, logarithmische Skalierung, Basislinien- und VBF-Entfaltungsoverlays, Farbbalken aus Dateinamen-Tokens, 2D-Intensitäts-Heatmaps, 3D-Spektrenbänder sowie Echtzeit-RGB-Verlaufskurven (`VLiveMaps`). Jede Abbildung unten wurde nativ in **SPECTROview** aus den Dokumentationsdatensätzen unter `docs/assets/datasets/spectra/` erzeugt.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Verspanntes MoS2/Si-Raman-Spektrum mit RGB-Bereichsmarkierungen](../assets/visualization/spectra_single_raman_brackets.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Einzelspektrum &amp; RGB-Bereichsmarkierungen</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Verspanntes MoS<sub>2</sub>/Si-Heterostruktur-Raman-Spektrum (E<sub>2g</sub><sup>1</sup>-, A<sub>1g</sub>-, 2LA(M)- und Si-Moden) mit verschiebbaren roten, blauen und grünen Integrationsfenstern für die <strong>Live-Karten</strong> (Live Maps).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt)</div>
<div class="viz-card__meta-item">**Konfig:** Light Mode · R [374–394], B [396–416], G [510–532] cm<sup>−1</sup></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Defektes CVD-Graphen-Raman mit arPLS-Basislinie, VBF-Fit und Residuum](../assets/visualization/spectra_raw_baseline_fit_residual.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Basislinie, VBF-Fit &amp; Residuum</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Defektes CVD-Graphen-Spektrum mit starker Breitband-Fluoreszenz, arPLS-Basislinie, vier überlappenden entfalteten Peaks (D, G, D', 2D), Residuum und erkanntem Rauschniveau (R<sup>2</sup> = 0.9971).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>raw</code>, <code>bestfit</code>, <code>bestfit_colorful</code>, <code>show_peak_label</code>, <code>residual</code>, <code>noise_level</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Bi-exponentieller Perowskit-TRPL-Zerfall auf Log-Skala im Punktstil](../assets/visualization/spectra_trpl_log_dot_fit.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Log-Skala &amp; Punktstil (TRPL)</div>
<span class="viz-badge">DecayBiExp</span>
</div>
<p class="viz-card__desc">Zeitaufgelöste Photolumineszenz eines Bleihalogenid-Perowskits über vier Größenordnungen im Punktstil auf logarithmischer Y-Achse mit nativem VBF-<code>DecayBiExp</code>-Fit (R<sup>2</sup> = 0.9999).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>xaxis='Time (ns)'</code> · <code>yscale='Log'</code> · <code>plotstyle='dot'</code> · <code>grid=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![InGaN/GaN-QW-PL-Temperaturserie mit Y-Versatz und Token-Farbbalken](../assets/visualization/spectra_overlay_waterfall_shift.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Mehrfach-Überlagerung &amp; Y-Versatz</div>
<span class="viz-badge">Token Colorbar</span>
</div>
<p class="viz-card__desc">Neun temperaturabhängige InGaN/GaN-Quantenfilm-PL-Spektren (80–320 K), gestapelt über den vertikalen Y-Versatzregler mit Varshni-Rotverschiebung, thermischer Verbreiterung und automatischem Token-Farbbalken.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>DEFAULT_COLORS</code> · <code>slider_y_shift=22</code> · <code>legend_colorbar=True</code> (Token <code>080K</code>)</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Vergleich roher und peak-normalisierter InGaN-PL-Spektren](../assets/visualization/spectra_normalization_comparison.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Rohdaten vs. Normalisierung</div>
<span class="viz-badge">Normalization</span>
</div>
<p class="viz-card__desc">Zerstörungsfreier Darstellungsvergleich der rohen PL-Serie (links) mit peak-normalisierten Kurven (rechts), der Verschiebung und Auslöschung der lokalisierten Exzitonen-Schulter ohne Datenänderung zeigt.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>DEFAULT_COLORS</code> · <code>btn_norm=False</code> vs. <code>btn_norm=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-Heatmap-Modus im SpectraViewer für die InGaN-PL-Temperaturserie](../assets/visualization/spectra_heatmap_mode.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D-Intensitäts-Heatmap-Modus</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Kontinuierliche 2D-Intensitätskarte direkt aus der 9-Spektren-PL-Serie im SpectraViewer mit interpolierter Y-Achse aus automatisch erkannten Temperatur-Tokens der Dateinamen.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>heatmap=True</code> · <code>heatmap_interp=300</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Interaktive 3D-Spektrenansicht der InGaN-PL-Temperaturserie](../assets/visualization/spectra_3d_view.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Interaktive 3D-Spektrenansicht</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Vektorisiertes 3D-Band mit Wellenlänge (X), extrahierter Temperatur (Y) und PL-Intensität (Z) sowie freier Orbit-Rotation über <code>FastLine3DCollection</code>.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>view_3d=True</code> · <code>elev=24°</code> · <code>azim=−58°</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![RGB-Live-Variationskurven für die InGaN-PL-Serie](../assets/visualization/spectra_live_rgb_variation.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">RGB-Live-Serienvariation</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Drei synchronisierte 1D-Variationspanel verfolgen die integrierte Intensität des freien Exzitons (Rot), der lokalisierten Schulter (Blau) und deren Live-R/B-Verhältnis (Grün) über die Temperaturserie.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt)</div>
<div class="viz-card__meta-item">**Konfig:** R [435–452], B [456–478] nm · G = R/B-Verhältnis</div>
</div>
</div>
</div>

</div>

---

## Map Viewer { #map-viewer }

Der **Map Viewer** (`VMapViewer`) und die **Live-Karten** (`VLiveMaps`) visualisieren reguläre 2D-Hyperspektralgitter, gestreute runde Halbleiter-Wafer, kollineare 1D-Linienscans, bilineare Glättung, Schwellenwert-Masken, VBF-gefittete Peak-Parameter, Statistik-Boxen und interaktive 2-Punkt-Querschnitte.

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-Intensitätskarte des MoS2-Flakes](../assets/visualization/map_2d_intensity.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D-Intensitätskarte</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Maximale Raman-Intensität im optischen MoS<sub>2</sub>-Phononenfenster über den realen experimentellen 40 × 38 Scan (15,6 × 14,8 µm, 0,4 µm Schrittweite), mit integriertem Ausreißerfilter zur Unterdrückung eines kosmischen Spikes.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>2Dmap</code> · <code>Intensity</code> · X [375–415] cm<sup>−1</sup> · <code>jet</code> · Ausreißerfilter</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Karte der gefitteten A1g-Peakposition von MoS2](../assets/visualization/map_2d_peak_position.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Gefittete Peakpositionskarte</div>
<span class="viz-badge">VBF Map</span>
</div>
<p class="viz-card__desc">Räumliche Karte der VBF-gefitteten A<sub>1g</sub>-Peakposition über dem experimentellen CVD-MoS<sub>2</sub>-Flake (~403,6–404,5 cm<sup>−1</sup>) mit subtiler Versteifung am linken Rand bei maskiertem Substrat.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>x0_A1g</code> · Maske <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Geglättete experimentelle MoS2-A1g-FWHM-Karte](../assets/visualization/map_2d_fwhm_smoothed.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Geglättete FWHM-Karte</div>
<span class="viz-badge">Smoothing</span>
</div>
<p class="viz-card__desc">Bilinear interpolierte A<sub>1g</sub>-Linienbreitenkarte (~3,8–5,2 cm<sup>−1</sup>), die lokale Kristallinitätsvariationen im experimentellen Monolagen-Flake bei maskiertem Substrat zeigt.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>fwhm_A1g</code> · <code>Smoothing=True</code> · Maske <code>ampli_A1g &gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Maskierte MoS2-A1g-Amplitudenkarte](../assets/visualization/map_2d_masked_area.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Schwellenwert-maskierte Amplitudenkarte</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Numerische Maskierung (<code>ampli_A1g &gt; 80</code>) setzt reine Substratpixel auf transparentes NaN, sodass der Farbkontrast ausschließlich auf dem experimentellen MoS<sub>2</sub>-Flake (80–480 Counts) liegt.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Konfig:** <code>ampli_A1g</code> · Maske <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Interaktive 2-Punkt-Auswahl mit überlagertem Querschnittsprofil](../assets/visualization/map_2d_selection_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Pixelauswahl &amp; Profil-Overlay</div>
<span class="viz-badge">Cross-Section</span>
</div>
<p class="viz-card__desc">Die Auswahl zweier Pixel auf einer 2D-Karte zeichnet rote Markierungsrahmen, eine gestrichelte Linie und das zugehörige Amplitudenprofil direkt über den Schnitt durch den experimentellen MoS<sub>2</sub>-Flake.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Konfig:** Punkte <code>(1760.2, 68.9)</code> &amp; <code>(1772.2, 68.9)</code> · Maske <code>&gt; 80</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![200 mm Si-Waferkarte (49 Pkt) mit VBF-Peakposition und Statistikbox](../assets/visualization/map_wafer_200mm_stats.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">200 mm Waferkarte &amp; Statistikbox</div>
<span class="viz-badge">Wafer_200mm</span>
</div>
<p class="viz-card__desc">Gestreute polare 49-Punkt-Waferkarte (1 + 8 + 16 + 24 Muster passend zu <code>wafers_NEW.maps</code>), interpoliert auf einem runden 200-mm-Umriss mit Messpunktmarkierungen, Standard-Farbskala <code>jet</code>, radialem Spannungsgradienten, thermischem Hotspot und Statistik-Overlay.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>Wafer_200mm</code> · <code>x0_Si</code> · <code>show_stats=True</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Mehrkanal-RGB-Live-Karten des MoS2-Flakes und Si-Substrats](../assets/visualization/map_live_rgb_2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Mehrkanal-RGB-Live-Karten</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Drei synchronisierte räumliche Heatmaps, die sich beim Verschieben der Spektralbereichs-Auswahlen über E<sub>2g</sub><sup>1</sup> (Rot), A<sub>1g</sub> (Blau) und ihr Live-Verhältnis E<sub>2g</sub><sup>1</sup> / A<sub>1g</sub> (Grün) auf der realen MoS<sub>2</sub>-Karte sofort aktualisieren.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt)</div>
<div class="viz-card__meta-item">**Konfig:** R [378–392], B [398–412] cm<sup>−1</sup> · G = R/B-Verhältnis</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![1D-Heteroübergang-Linienscanprofil in Live Maps](../assets/visualization/maps_1d_profile.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">1D-Linienscan / Profilkarte</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">Die automatische Kollinearitätserkennung schaltet Live Maps in 1D-Profile über einen Si / Si<sub>0,7</sub>Ge<sub>0,3</sub> / verspannten Si-Heteroübergang um und zeigt Si–Si, Si–Ge sowie das Live-R/B-Verhältnis.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv)</div>
<div class="viz-card__meta-item">**Konfig:** R [510–530], B [395–418] cm<sup>−1</sup> · G = R/B-Verhältnis</div>
</div>
</div>
</div>

</div>

---

## Arbeitsbereich Diagramme { #graph-workspace }

Der Arbeitsbereich **Diagramme** (Graphs, `VGraph`) bietet **20 registrierte Diagrammstile** aus `spectroview/model/graphs/plot_registry.py`, die identisch in Desktop-GUI, Python-API (`spectroview.api.graphs`) und MCP-Werkzeugen verwendet werden.

### Standard- & XY-Diagramme { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Punktdiagramm: Si-Peakfläche nach Zone und Rezept](../assets/visualization/graph_point.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Point</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Statistisches Punktdiagramm mit Gruppenmittelwerten, 95-%-Konfidenzintervallen, Hue-Ausweichversatz und Verbindungslinien über radiale Wafer-Zonen.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>error_bar_type='ci95'</code> · <code>join=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Streudiagramm: Si-Raman-Position gegen FWHM](../assets/visualization/graph_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Scatter</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Einzelne (X, Y)-Messpunkte, eingefärbt nach kategorialer Z-Gruppe (radiale Zone), zeigen die inverse Korrelation zwischen Peakposition und Linienverbreiterung.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>scatter_size=42</code> · <code>alpha=0.82</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Liniendiagramm: Si-Peakposition über Wafer-Slots](../assets/visualization/graph_line.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Verbundene Mittelwert-Verläufe über sechs Wafer-Slots, gruppiert nach Prozessrezept (As-Grown vs. Rapid Anneal) mit automatischen 95-%-Konfidenzintervallen.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>error_bar_type='ci95'</code> · <code>DEFAULT_COLORS</code> · <code>line_width=2.0</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Linie + Punkte: Si-FWHM über Wafer-Slots nach Zone](../assets/visualization/graph_line_scatter.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Line + Scatter</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Kombination aus Verbindungslinien und diskreten Punkten zur Verdeutlichung der Slot-zu-Slot-Entwicklung der Linienbreite in Center, Mid und Edge.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>DEFAULT_COLORS</code> · <code>line_width=1.8</code> · <code>scatter_size=55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Balkendiagramm: mittlere Si-Amplitude nach Quadrant und Zone](../assets/visualization/graph_bar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Bar</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Gruppiertes Balkendiagramm der mittleren Si-Raman-Amplitude nach Wafer-Quadrant und radialer Zone mit Standardabweichungs-Fehlerbalken (±1σ).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>show_bar_plot_error_bar=True</code> · <code>sd</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Stufendiagramm: gebinntes XRD-(0002)-Beugungsprofil](../assets/visualization/graph_step.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Step</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Stückweise konstante Stufenkurven zum Vergleich der gebinnten GaN/AlN/Saphir-XRD-(0002)-Reflexe vor und nach dem Tempern mit transparenter Flächenfüllung.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>step_where='mid'</code> · <code>step_fill=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Fehlerbalken: Raman-Spannungskalibrierung mit X- und Y-Unsicherheiten](../assets/visualization/graph_errorbar.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Error Bar</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Kalibrierungsreihen mit gleichzeitigen expliziten numerischen Unsicherheitsspalten <code>xerr</code> und <code>yerr</code> für Si (100), Si (111) und SiGe 20 %.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>xerr_col</code> &amp; <code>yerr_col</code> · <code>connect=True</code></div>
</div>
</div>
</div>

</div>

### Statistische & Verteilungsdiagramme { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Boxplot: Si-FWHM-Verteilung nach Quadrant und Zone](../assets/visualization/graph_box.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Box</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Gekerbte Fünf-Punkte-Zusammenfassung der Si-FWHM-Streuung nach Quadrant und Zone mit eingeblendeten Ausreißern zur Identifikation lokaler Verbreiterung.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>box_notch=False</code> · <code>box_show_fliers=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Violindiagramm: biaxiale Spannungsverteilung nach Zone und Rezept](../assets/visualization/graph_violin.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Violin</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Kerndichte-geglättete Violinen zeigen bimodale und schiefe Spannungsverteilungen pro Wafer-Zone und Temperaturrezept mit inneren Quartilbalken.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>violin_show_box=True</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Histogramm mit KDE: Si-Peakposition nach Rezept](../assets/visualization/graph_histogram.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Histogram</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Univariate Häufigkeitsverteilung nach Rezept mit halbtransparenten Bins und überlagerter KDE-Kurve; unterstützt zudem Stufen-, Dichte-, Stapel- und CDF-Modus.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>hist_bins=24</code> · <code>hist_kde=True</code> · <code>alpha=0.55</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![KDE-Diagramm: Kerndichteschätzung der Wafer-Spannung nach Zone](../assets/visualization/graph_kde.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Density (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Gefüllte Kerndichteschätzung zur Trennung von Zug- und Druckspannungen über Center, Mid und Edge mit anpassbarer Bandbreitenskala.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>kde_fill=True</code> · <code>kde_bw_adjust=0.9</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![ECDF-Diagramm: empirische Verteilungsfunktion der Si-Peakposition](../assets/visualization/graph_ecdf.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Exakte, bin-freie empirische Verteilungsfunktion zum direkten Vergleich von As-Grown- und Rapid-Anneal-Wafern für Perzentile und Prozessverschiebungen.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>line_width=2.1</code> · <code>DEFAULT_COLORS</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Strip-Diagramm: einzelne Si-Amplitudenbeobachtungen nach Zone und Quadrant](../assets/visualization/graph_strip.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Kategoriales Strip-Diagramm mit deterministischem horizontalem Jitter und Hue-Versatz zur Sichtbarmachung aller Rohmesswerte hinter den Kennzahlen.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>strip_jitter=0.22</code> · <code>DEFAULT_COLORS</code> · <code>alpha=0.78</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-Histogramm (Hexbin): Dichte Si-Position gegen FWHM](../assets/visualization/graph_hist2d.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Histogram</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Hexagonales 2D-Dichtebinning (auch rechteckig verfügbar) zur übersichtlichen Darstellung großer (X, Y)-Punktwolken ohne Überdeckung.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>hist2d_mode='hexbin'</code> · <code>bins=16</code> · <code>jet</code></div>
</div>
</div>
</div>

</div>

### Spektroskopie- & multivariate Diagramme { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Trendlinie: lineare Raman-Spannungskalibrierung mit 95-%-KI und Gleichungen](../assets/visualization/graph_trendline.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Trendline</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Polynomielle Regression (Grad 1–10) mit 95-%-Konfidenzbändern pro Material, optionalem Ankerpunkt und automatischer Gleichungsbox inklusive R<sup>2</sup>-Werten.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>order=1</code> · <code>show_ci=True</code> · <code>show_eq_box=True</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Wasserfalldiagramm: schichtabhängige MoS2-Raman-Serie](../assets/visualization/graph_waterfall.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Waterfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Vertikal versetzte Multi-Y-Spektren von Monolage bis Volumen-MoS<sub>2</sub> mit transparenter Flächenfüllung zur Veranschaulichung der gegenläufigen E<sub>2g</sub><sup>1</sup>- und A<sub>1g</sub>-Verschiebung.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>waterfall_fill=True</code> · <code>DEFAULT_COLORS</code> · Auto-Versatz</div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Korrelationsmatrix: Pearson-Korrelation der Si-Fitparameter](../assets/visualization/graph_corr_matrix.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Correlation Matrix</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Annotierte Pearson-Korrelations-Heatmap (Spearman und Kendall ebenfalls unterstützt) über Peakposition, FWHM, Amplitude, Fläche, Spannung und Temperatur.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>corr_method='pearson'</code> · <code>corr_annotate=True</code> · <code>x_rot=30</code></div>
</div>
</div>
</div>

</div>

### Räumliche & Kartendiagramme { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Wafer-Karte: biaxiale Spannungskarte 200 mm Wafer](../assets/visualization/graph_wafer.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Kreisförmige 200-mm-Halbleiter-Waferkarte über 49 polaren Messpunkten (passend zu <code>wafers_NEW.maps</code>) mit Messpunktmarkierungen, Standard-Farbskala <code>jet</code> und Statistikfußzeile (Mean, 3σ, Min, Max).</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>Slot_1</code> · <code>wafer_size=200</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-Karte: MoS2-Modenaufspaltung aus VBF-gefittetem Gitter](../assets/visualization/graph_2dmap.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">2D Map</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Reguläre 2D-Heatmap über eindeutigen (X, Y)-Koordinaten mit der realen VBF-gefitteten Modenaufspaltung (Δω = A<sub>1g</sub> − E<sub>2g</sub><sup>1</sup> ≈ 19,0–19,7 cm<sup>−1</sup>) aus <code>2_MoS2_map.txt</code> mit bilinearer Glättung.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>heatmap_smoothing=True</code> · <code>zmin=18.9</code> · <code>zmax=19.8</code> · <code>jet</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Konturkarte: Iso-Spannungslinien auf 200 mm Wafer](../assets/visualization/graph_contour.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Contour</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Gefüllte Iso-Spannungs-Konturkarte direkt aus unregelmäßigen (X, Y, Z)-Waferpunkten mit 12 beschrifteten Höhenlinien für radialen Gradienten und Hotspot.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>contour_levels=12</code> · <code>filled=True</code> · <code>labels=True</code></div>
</div>
</div>
</div>

</div>

---

## Erweiterte Anpassung & Stil-Voreinstellungen { #advanced-customization-style-presets }

Jedes `MGraph`-Diagramm unterstützt sekundäre/tertiäre Achsen (`y2`, `y3`, `x2`), lineare/log/symlog-Skalen, Titel und Untertitel, Achsenrahmen/Ticks/Raster, interaktive Annotationen (`vline`, `hline`, `vspan`, `hspan`, `box`, `arrow`, `text`, `callout`), Zoom-Insets, unterbrochene X/Y-Achsen, Ein-Klick-Presets und Multi-Panel-Komposition (`compose_multipanel_figure_from_widgets`).

<div class="viz-grid viz-grid--2col" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Doppelte Y-Achse: PL-Intensität (Log-Skala) und Varshni-Bandlücke](../assets/visualization/graph_custom_twin_log.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Doppelachsen, Log-Skala &amp; Untertitel</div>
<span class="viz-badge">y2 + ylogscale</span>
</div>
<p class="viz-card__desc">Gleichzeitige Darstellung thermischer PL-Löschung über drei Dekaden (linke log-Y-Achse) und der Varshni-Bandlückenabnahme (rechte <code>y2</code>-Achse) mit Untertitel, gepunktetem Raster und nach innen gerichteten Ticks.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>ylogscale=True</code> · <code>y2='Bandgap_eV'</code> · <code>tick_direction='in'</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![MoS2 1L vs Bulk mit Span-, Linien-, Callout-Annotationen und Zoom-Inset](../assets/visualization/graph_custom_annotations_inset.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Annotationen &amp; Zoom-Inset</div>
<span class="viz-badge">Inset + Callout</span>
</div>
<p class="viz-card__desc">Kombiniert eine halbtransparente vertikale Markierung (<code>vspan</code>), Referenzlinie (<code>vline</code>), beschrifteten Pfeil (<code>callout</code>) und einen verknüpften Zoom-Ausschnitt auf das E<sub>2g</sub><sup>1</sup>-Dublett.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>inset_enabled=True</code> · <code>inset_xmin=377</code> · <code>inset_xmax=391</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Breites Si- und Graphen-Raman-Spektrum mit unterbrochener X-Achse](../assets/visualization/graph_custom_broken_axis.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Unterbrochene X-Achse</div>
<span class="viz-badge">axis_breaks</span>
</div>
<p class="viz-card__desc">Teilt eine breite Raman-Messung über das flache signalarme Fenster (600–1250 cm<sup>−1</sup>) mit diagonalen Bruchmarkierungen, sodass Si-Peak (~520 cm<sup>−1</sup>) und Graphen-D/G-Banden optimal sichtbar sind.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>axis_breaks={'x': {'start': 600, 'end': 1250}}</code></div>
</div>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2x2-Multi-Panel-Abbildung zum Vergleich von vier Stil-Voreinstellungen](../assets/visualization/graph_style_presets_multipanel.png){ loading=lazy }

</div>
<div class="viz-card__body" markdown>
<div class="viz-card__header">
<div class="viz-card__title">Multi-Panel-Composer &amp; Stil-Presets</div>
<span class="viz-badge">Multi-Panel</span>
</div>
<p class="viz-card__desc">Vier identische Kalibrierungsdiagramme in integrierten Voreinstellungen (<code>publication</code>, <code>minimal</code>, <code>classic_scientific</code>, <code>grayscale</code>), nativ mit gemeinsamen Außenachsen und Panel-Buchstaben zusammengestellt.</p>
<div class="viz-card__meta" markdown>
<div class="viz-card__meta-item" markdown>**Datensatz:** [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv)</div>
<div class="viz-card__meta-item">**Konfig:** <code>compose_multipanel_figure_from_widgets(rows=2, cols=2)</code></div>
</div>
</div>
</div>

</div>

### Übersicht der integrierten Stil-Voreinstellungen { #built-in-style-presets-themes }

Alle **10 integrierten Stil-Voreinstellungen** sind in `spectroview/model/graphs/style_presets.py` definiert und trennen das Erscheinungsbild strikt von Datenbindungen und Annotationen:

| Voreinstellung | Thema | Farbpalette | Beschreibung |
|---|---|---|---|
| `spectroview_light` | Hell | `default` | Standardmäßiger heller SPECTROview-Analysestil. |
| `spectroview_dark` | Dunkel | `tol_bright` | Dunkles SPECTROview-Thema mit feinem gepunktetem Gitter und Tol Bright. |
| `publication` | Hell | `publication_nature` | Publikationsreifer Stil mit nach innen gerichteten Ticks und Nature-Farben. |
| `minimal` | Hell | `tol_muted` | Minimalistischer Stil ohne obere/rechte Achse, dezentes Raster und Tol Muted. |
| `classic_scientific` | Hell | `Dark2` | Klassischer Serif-Lehrbuch-/APS-Stil mit geschlossenem Rahmen und Dark2. |
| `presentation` | Hell | `tol_bright` | Gut lesbarer Folienstil mit großen Schriften und kräftigen Linien. |
| `high_contrast` | Hell | `high_contrast` | Barrierefreier Stil mit dicken Achsenlinien und hohen Kontrasten. |
| `grayscale` | Hell | `grayscale` | Druckfertiger Monochrom-Stil mit Serifenschrift und Graustufen. |
| `colorblind_safe` | Hell | `okabe_ito` | Farbenblindenfreundliche Okabe-Ito-Palette mit klarem Raster. |
| `dark_presentation` | Dunkel | `okabe_ito` | Gut lesbarer dunkler Folienstil mit Okabe-Ito-Farben. |

---

## Eigene Datensätze & Abdeckungsmatrix { #dedicated-datasets-coverage-matrix }

Alle nachstehenden Datensätze liegen unter `docs/assets/datasets/` (vollständig getrennt von `examples/`), umfassen zusammen unter 1 MB und sind deterministisch reproduzierbar über:

```bash
QT_QPA_PLATFORM=offscreen python3 scripts/generate_doc_visualization_assets.py
```

Exakte analytische Peakpositionen, Linienbreiten, Basislinien, physikalische Zusammenhänge und Rauschpegel sind in [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json) dokumentiert.

### Datensatzsammlung { #dataset-collection }

| Datensatz | Arbeitsbereich | Wissenschaftliches Szenario | Format &amp; Umfang |
|---|---|---|---|
| [silicon_mos2_single_raman.txt](../assets/datasets/spectra/silicon_mos2_single_raman.txt) | Spectra | Verspanntes MoS<sub>2</sub>/Si-Raman-Spektrum (E<sub>2g</sub><sup>1</sup>, A<sub>1g</sub>, 2LA, Si) | 2-Spalten-TSV · 500 Pkt |
| [graphene_defect_raman_with_bg.txt](../assets/datasets/spectra/graphene_defect_raman_with_bg.txt) | Spectra | Defektes CVD-Graphen + starke Fluoreszenz | 2-Spalten-TSV · 750 Pkt |
| [InGaN_PL_080K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_080K.txt) – [InGaN_PL_320K.txt](../assets/datasets/spectra/gan_pl_temperature_series/InGaN_PL_320K.txt) | Spectra | 9-Spektren InGaN/GaN-QW-PL-Serie (80–320 K Dateinamen-Tokens) | 9 × TSV · 320 Pkt |
| [perovskite_trpl_decay.txt](../assets/datasets/spectra/perovskite_trpl_decay.txt) | Spectra | Bi-exponentieller Perowskit-TRPL-Zerfall (4 Dekaden) | 2-Spalten-TSV · 320 Pkt |
| [gaas_si_fano_asymmetric.txt](../assets/datasets/spectra/gaas_si_fano_asymmetric.txt) | Spectra | Asymmetrische Fano-Resonanz in stark p-dotiertem Si | 2-Spalten-TSV · 350 Pkt |
| [2_MoS2_map.txt](https://github.com/CEA-MetroCarac/SPECTROview/blob/main/examples/fit_benchmarking_data/2_MoS2_map.txt) | Maps | Reale experimentelle 40 × 38 CVD-MoS<sub>2</sub>-Raman-Karte (`examples/`) | Tab-Karte · 1 520 × 575 |
| [mos2_flake_hyperspectral_map.csv](../assets/datasets/maps/mos2_flake_hyperspectral_map.csv) | Maps | Synthetischer 24 × 24 MoS<sub>2</sub>-Flake (Monolage, Doppellage &amp; Korngrenze) | Semikolon-Karte · 576 × 130 |
| [si_wafer_200mm_strain_map.csv](../assets/datasets/maps/si_wafer_200mm_strain_map.csv) | Maps | 200-mm-Si-Wafer (polares 49-Punkt-Muster, `wafers_NEW.maps`) | Semikolon-Karte · 49 × 75 |
| [heterojunction_linescan_profile.csv](../assets/datasets/maps/heterojunction_linescan_profile.csv) | Maps | Kollinearer 1D-Linienscan Si / Si<sub>0,7</sub>Ge<sub>0,3</sub> / Si | Semikolon-Karte · 45 × 110 |
| [wafer_metrology_multi_lot.csv](../assets/datasets/graphs/wafer_metrology_multi_lot.csv) | Graphs | Multi-Lot-Wafer-Metrologie (6 Slots × 49 Punkte, 3 Zonen, 4 Quadranten, 2 Rezepte) | CSV-Tabelle · 294 × 14 |
| [calibration_raman_stress_errors.csv](../assets/datasets/graphs/calibration_raman_stress_errors.csv) | Graphs | Raman-Spannungskalibrierung mit X- &amp; Y-Fehlerspalten | CSV-Tabelle · 36 × 5 |
| [xrd_binned_diffraction.csv](../assets/datasets/graphs/xrd_binned_diffraction.csv) | Graphs | Gebinntes XRD-(0002)-Profil (as-dep vs. annealed) | CSV-Tabelle · 180 × 3 |
| [mos2_raman_waterfall_series.csv](../assets/datasets/graphs/mos2_raman_waterfall_series.csv) | Graphs | Schichtabhängige MoS<sub>2</sub>-Raman-Serie (1L bis Bulk) | CSV-Tabelle · 260 × 6 |
| [mos2_fitted_2d_grid.csv](../assets/datasets/graphs/mos2_fitted_2d_grid.csv) | Graphs | Reales VBF-gefittetes Δω-Gitter aus `2_MoS2_map.txt` | CSV-Tabelle · 1 520 × 8 |
| [pl_temperature_dual_axis.csv](../assets/datasets/graphs/pl_temperature_dual_axis.csv) | Graphs | PL-Intensität (3 Dekaden) &amp; Varshni-Bandlücke vs. T | CSV-Tabelle · 16 × 5 |
| [graphene_si_wide_raman.csv](../assets/datasets/graphs/graphene_si_wide_raman.csv) | Graphs | Breiter Raman-Bereich mit ruhiger Zone (600–1250 cm<sup>−1</sup>) | CSV-Tabelle · 420 × 3 |
| [ground_truth_parameters.json](../assets/datasets/ground_truth_parameters.json) | Metadaten | Seed, analytische Peakparameter, Modelle &amp; Rauschen | JSON · 8.3 KB |

### Abdeckungsmatrix der Funktionen { #feature-coverage-matrix }

| Arbeitsbereich | Visualisierungsfunktion | Datensatz | Abbildung |
|---|---|---|---|
| Spectra Viewer | Einzelspektrum &amp; RGB-Bereichsmarkierungen | `silicon_mos2_single_raman.txt` | `spectra_single_raman_brackets.png` |
| Spectra Viewer | Rohdaten, arPLS-Basislinie, VBF-Peaks, Labels, Residuum &amp; Rauschen | `graphene_defect_raman_with_bg.txt` | `spectra_raw_baseline_fit_residual.png` |
| Spectra Viewer | Logarithmische Y-Achse, Punktstil &amp; `DecayBiExp`-Fit | `perovskite_trpl_decay.txt` | `spectra_trpl_log_dot_fit.png` |
| Spectra Viewer | Mehrfach-Überlagerung, Y-Versatz &amp; Token-Farbbalken | `gan_pl_temperature_series/` | `spectra_overlay_waterfall_shift.png` |
| Spectra Viewer | Zerstörungsfreie Peak-Normalisierung | `gan_pl_temperature_series/` | `spectra_normalization_comparison.png` |
| Spectra Viewer | 2D-Intensitäts-Heatmap-Modus | `gan_pl_temperature_series/` | `spectra_heatmap_mode.png` |
| Spectra Viewer | Interaktive 3D-Spektrenansicht | `gan_pl_temperature_series/` | `spectra_3d_view.png` |
| Spectra Viewer | Live Maps 1D-RGB-Serien &amp; R/B-Verhältnis | `gan_pl_temperature_series/` | `spectra_live_rgb_variation.png` |
| Map Viewer | 2D-Peak-Intensitäts-Heatmap (mit Ausreißerfilter) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_intensity.png` |
| Map Viewer | VBF-gefittete Peakpositionskarte | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_peak_position.png` |
| Map Viewer | Bilinear geglättete FWHM-Karte | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_fwhm_smoothed.png` |
| Map Viewer | Schwellenwert-Maskierung (Substratentfernung) | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_masked_area.png` |
| Map Viewer | Interaktive 2-Punkt-Auswahl &amp; Profil-Overlay | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_2d_selection_profile.png` |
| Map Viewer | Runde 200-mm-Waferkarte (49 Pkt) + Statistikbox | `si_wafer_200mm_strain_map.csv` | `map_wafer_200mm_stats.png` |
| Map Viewer | Mehrkanal-2D-RGB-Live-Karten | `examples/fit_benchmarking_data/2_MoS2_map.txt` | `map_live_rgb_2d.png` |
| Map Viewer | Automatischer kollinearer 1D-Linienscan | `heterojunction_linescan_profile.csv` | `maps_1d_profile.png` |
| Graph Workspace | Alle 20 registrierten `PLOT_STYLES` | `graphs/*.csv` | `graph_<style>.png` (20 Abbildungen) |
| Graph Workspace | Doppelachsen (`y2`), Log-Skala, Untertitel &amp; Ticks | `pl_temperature_dual_axis.csv` | `graph_custom_twin_log.png` |
| Graph Workspace | Annotationen (`vspan`, `vline`, `callout`) &amp; Zoom-Inset | `mos2_raman_waterfall_series.csv` | `graph_custom_annotations_inset.png` |
| Graph Workspace | Unterbrochene X-Achse über ruhige Bereiche | `graphene_si_wide_raman.csv` | `graph_custom_broken_axis.png` |
| Graph Workspace | Multi-Panel-Composer &amp; integrierte Stil-Presets | `calibration_raman_stress_errors.csv` | `graph_style_presets_multipanel.png` |

!!! note "Audit-Hinweis zu Flächendiagrammen"
    SPECTROview registriert keinen eigenständigen Typ `area` in `PLOT_STYLES`; gefüllte Flächen sind direkt in `step` (`step_fill=True`), `kde` (`kde_fill=True`), `waterfall` (`waterfall_fill=True`) und `trendline` (`trendline_show_ci=True`) integriert.

Für Schritt-für-Schritt-Anleitungen und Skripting siehe:

- [Arbeitsbereiche Spektren & Karten](user_manual/spectra_maps.md) — interaktive Viewer, Normalisierung, Heatmap-Modus, 3D-Ansicht und Live-Karten.
- [Arbeitsbereich Diagramme](user_manual/graphs.md) — Anpassungsdialog, Stilvorlagen, Datenfilterung und statistische Formeln.
- [API-Referenz: Datenvisualisierung (Diagramme)](api/graphs.md) — alle 20 Diagrammstile programmatisch mit `spectroview.api.graphs` erstellen.
