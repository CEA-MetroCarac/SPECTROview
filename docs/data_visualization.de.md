---
hide:
  - navigation
  - toc
---

# Datenvisualisierung { #data-visualization }

<div class="viz-hero" markdown>

Entdecken Sie die vollständige visuelle Galerie von **SPECTROview** — von einzelnen und überlagerten 1D-Spektren über hyperspektrale 2D-Karten bis hin zu allen **20 publikationsreifen Diagrammstilen** im Arbeitsbereich **Diagramme** (Graphs).

<div class="viz-stats">
  <span class="viz-stat">3 Arbeitsbereiche</span>
  <span class="viz-stat">20 Diagrammstile</span>
  <span class="viz-stat">10 Stil-Voreinstellungen</span>
  <span class="viz-stat">Klicken zum Vergrößern</span>
</div>

<div class="viz-jump-links">
  <a class="viz-jump-pill" href="#spectra-maps-workspaces">Spektren &amp; Karten</a>
  <a class="viz-jump-pill" href="#graph-workspace">Diagramme (20 Stile)</a>
  <a class="viz-jump-pill" href="#built-in-style-presets-themes">Stile &amp; Themen</a>
</div>

</div>

---

## Arbeitsbereiche Spektren & Karten { #spectra-maps-workspaces }

Die Arbeitsbereiche **Spektren** (Spectra) und **Karten** (Maps) vereinen interaktive 1D-Kurvenanalyse, Mehrfach-Überlagerungen, Echtzeit-Spektralbereichsauswahl, 2D-Intensitäts-Heatmaps und räumliche Kartierung großer hyperspektraler Datensätze.

### Einzelne & überlagerte Spektren { #single-overlaid-spectra }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Einzelspektrum mit RGB-Bereichsmarkierungen](user_manual_images/Spectra_Maps/rgb_spectra_bracketing.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Einzelspektrum &amp; Bereichsmarkierungen</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Einzelnes Raman-Spektrum mit verschiebbaren roten, blauen und grünen Spektralbereichs-Auswahlen zur Echtzeit-Steuerung der <strong>Live-Karten</strong> (Live Maps).</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9653;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_single_fit.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Gefittetes Einzelspektrum &amp; Basislinie</div>
<span class="viz-badge">VBF Fit</span>
</div>
<p class="viz-card__desc">Entfaltetes Einzelspektrum mit Rohkurve, abgezogener Basislinie, einzelnen Peak-Komponenten, Summen-Fitkurve und Residuum.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Mehrere überlagerte Spektren](user_manual_images/Spectra_Maps/spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Mehrere überlagerte Spektren</div>
<span class="viz-badge">SpectraViewer</span>
</div>
<p class="viz-card__desc">Gleichzeitige Überlagerung mehrerer ausgewählter Kartenspektren mit vertikalen Versatzreglern, automatischer Legende und dunklem Thema.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Überlagerte Spektrenserie mit Farbverlauf](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer_0.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Überlagerte Spektrenserie</div>
<span class="viz-badge">Serie</span>
</div>
<p class="viz-card__desc">Geordnete Polarisations-Rotationsserie in einer kontinuierlichen Farbpalette zur Verfolgung der Intensitätsentwicklung über alle Messschritte.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Vergleich roher und normierter Spektren](user_manual_images/Spectra_Maps/ex_normalization.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Rohe vs. normierte Spektren</div>
<span class="viz-badge">Normierung</span>
</div>
<p class="viz-card__desc">Zerstörungsfreier Direktvergleich roher Intensitätskurven (links) und auf das Maximum normierter Spektren (rechts) zum Erkennen feiner Peak-Verschiebungen.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![2D-Intensitäts-Heatmap einer Spektrenserie](user_manual_images/Spectra_Maps/heatmap_plot_for_spectraviewer.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D-Intensitäts-Heatmap-Modus</div>
<span class="viz-badge">Heatmap Mode</span>
</div>
<p class="viz-card__desc">Kontinuierliche 2D-Intensitätskarte direkt aus einer Spektrenserie im SpectraViewer mit automatischer Y-Achsen-Erkennung und glatter Interpolation.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![RGB Live Spectra Verlaufskurven](user_manual_images/Spectra_Maps/rgb_live_spectra.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">RGB-Verlaufskurven (Live-Spektren)</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Drei synchronisierte 1D-Verlaufskurven verfolgen die integrierte Intensität der ausgewählten Serie im roten, blauen und grünen Intervall.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9633;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/spectra_3d_view.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Interaktive 3D-Spektrenansicht</div>
<span class="viz-badge">3D View</span>
</div>
<p class="viz-card__desc">Interaktive 3D-Darstellung mit Spektralachse (X), Serienindex oder Dateinamen-Parameter (Y) und Intensität (Z) bei freier Kameranavigation.</p>
</div>
</div>

</div>

### 2D-Spektralkarten { #2d-spectral-maps }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Übersicht des Arbeitsbereichs Karten mit Spektren und 2D-Heatmap](paper/fig2.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Übersicht Arbeitsbereich Karten</div>
<span class="viz-badge">Maps Workspace</span>
</div>
<p class="viz-card__desc">Vollständiger hyperspektraler Workflow aus überlagerten MoS<sub>2</sub>-Raman-Spektren, VBF-Modell-Builder und interaktiver 2D-Amplitudenkarte.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Räumliche 2D-Heatmap im MapViewer](user_manual_images/Spectra_Maps/heatmap.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Räumliche 2D-Heatmap</div>
<span class="viz-badge">MapViewer</span>
</div>
<p class="viz-card__desc">Hochauflösende räumliche 2D-Heatmap der integrierten Spektralintensität oder eines beliebigen gefitteten Peak-Parameters über dem Raster.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Maskierte 2D-Parameterkarte](user_manual_images/Spectra_Maps/masked_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Maskierte 2D-Parameterkarte</div>
<span class="viz-badge">Mask Filter</span>
</div>
<p class="viz-card__desc">Numerische Schwellenwert-Maskierung isoliert die MoS<sub>2</sub>-Flocke, indem Substrat-Pixel aus der gefitteten Flächenkarte ausgeblendet werden.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-card__media" markdown>

![Mehrkanalige RGB-Live-Karten](user_manual_images/Spectra_Maps/rgb_live_map.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Mehrkanalige RGB-Live-Karten</div>
<span class="viz-badge">Live Maps</span>
</div>
<p class="viz-card__desc">Nebeneinander dargestellte rote, blaue und grüne 2D-Heatmaps, die sich sofort beim Verschieben der Bereichsmarkierungen im Spektrum aktualisieren.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9472;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/maps_1d_profile.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">1D-Linienscan / Profilkarte</div>
<span class="viz-badge">1D Profile</span>
</div>
<p class="viz-card__desc">Automatische Kollinearitäts-Erkennung schaltet Live-Karten auf überlagerte 1D-Profile entlang X, Y oder Distanz mit optionaler Normierung um.</p>
</div>
</div>

</div>

---

## Arbeitsbereich Diagramme { #graph-workspace }

Der Arbeitsbereich **Diagramme** bietet **20 unterstützte Diagrammstile** auf Basis einer einheitlichen Rendering-Engine, die von Desktop-GUI, öffentlicher Python-API (`spectroview.api.graphs`) und MCP-Tools gemeinsam genutzt wird. Alle aufgeführten Stile entsprechen der maßgeblichen Registry in `spectroview/model/graphs/plot_registry.py`.

<div class="viz-grid" markdown>

<div class="viz-card viz-card--featured" markdown>
<div class="viz-card__media" markdown>

![Multi-Diagramm-Übersicht des Arbeitsbereichs Diagramme](paper/fig6.png){ loading=lazy }

</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Multi-Diagramm-Übersicht (Arbeitsbereich Diagramme)</div>
<span class="viz-badge">MDI Workspace</span>
</div>
<p class="viz-card__desc">Mehrere interaktive MDI-Diagrammfenster — darunter Boxplot, Wafer, Histogramm, Punkt- und Streudiagramm — mit Live-Filterung, einheitlichen Stilen und Publikationsexport.</p>
</div>
</div>

</div>

### Standard- & XY-Diagramme { #standard-xy-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9679;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_point.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Punkt</div>
<span class="viz-badge">point</span>
</div>
<p class="viz-card__desc">Statistisches Punktdiagramm mit Mittelwerten, optionalen Fehlerbalken (CI95, SD, SEM), Gruppenversatz und Verbindungslinien.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8943;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Streudiagramm</div>
<span class="viz-badge">scatter</span>
</div>
<p class="viz-card__desc">Einzelbeobachtungen (X, Y) mit kategorischer Z-Farbgruppierung, Multi-Y-Reihen, individuellen Markern und Zweitachsen.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9585;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Linie</div>
<span class="viz-badge">line</span>
</div>
<p class="viz-card__desc">Verbundenes Liniendiagramm mit Multi-Y-Unterstützung, Z-Gruppierung, wählbaren Linienstilen sowie Fehlerbändern oder Fehlerbalken.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9702;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_line_scatter.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Linie + Punkte</div>
<span class="viz-badge">line_scatter</span>
</div>
<p class="viz-card__desc">Kombinierte Linien und diskrete Datenpunktmarker, ideal für Kalibrierkurven, geordnete Messreihen und Vergleichsdarstellungen.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9605;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_bar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Balken</div>
<span class="viz-badge">bar</span>
</div>
<p class="viz-card__desc">Gruppiertes, gestapeltes, vertikales oder horizontales Balkendiagramm mit einstellbarer Breite, Transparenz und Fehlerbalken.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9496;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_step.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Stufe</div>
<span class="viz-badge">step</span>
</div>
<p class="viz-card__desc">Stückweise konstantes Stufendiagramm mit Ausrichtung (<code>pre</code>, <code>mid</code>, <code>post</code>) und optionaler Flächenfüllung für gebinnte Spektren oder Schwellenwerte.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9532;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_errorbar.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Fehlerbalken</div>
<span class="viz-badge">errorbar</span>
</div>
<p class="viz-card__desc">Datenreihen mit expliziten numerischen <code>yerr</code>/<code>xerr</code>-Spalten oder aggregierten SD-, SEM- und CI95-Unsicherheitsbalken.</p>
</div>
</div>

</div>

### Statistische Diagramme & Verteilungen { #statistical-distribution-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_box.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Boxplot</div>
<span class="viz-badge">box</span>
</div>
<p class="viz-card__desc">Fünf-Zahlen-Zusammenfassung gruppiert nach X-Kategorie und optionaler Z-Farbe mit Kerbe und Ausreißer-Anzeige.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9671;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_violin.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Violine</div>
<span class="viz-badge">violin</span>
</div>
<p class="viz-card__desc">Kerndichtegeschätzte Verteilungen über X-Kategorien mit optionaler Z-Gruppierung und eingebetteten Quartils-Boxmarkern.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9607;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_histogram.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Histogramm</div>
<span class="viz-badge">histogram</span>
</div>
<p class="viz-card__desc">Univariate Verteilung von X mit einstellbaren Bins, Z-Gruppierung, optionaler KDE-Kurve, Stufenkontur, Dichte, Stapelung und CDF-Modus.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8767;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_kde.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Dichte (KDE)</div>
<span class="viz-badge">kde</span>
</div>
<p class="viz-card__desc">Glatte univariate Kerndichteschätzung für X mit Gruppierung nach Farbton, anpassbarer Bandbreite und optionaler Flächenfüllung.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8721;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_ecdf.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">ECDF</div>
<span class="viz-badge">ecdf</span>
</div>
<p class="viz-card__desc">Exakte, bin-freie empirische Verteilungsfunktion von X mit optionaler komplementärer Darstellung (1 &minus; F(x)) und Z-Gruppierung.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8942;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_strip.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Strip</div>
<span class="viz-badge">strip</span>
</div>
<p class="viz-card__desc">Kategorisches Punktestreifen-Diagramm mit deterministischem horizontalem Jitter und optionalem Z-Versatz zur Darstellung einzelner Messwerte.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9638;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_hist2d.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D-Histogramm</div>
<span class="viz-badge">hist2d</span>
</div>
<p class="viz-card__desc">Rechteckiges oder hexagonales 2D-Dichtehistogramm für große bivariate (X, Y)-Datensätze ohne Überlagerung einzelner Punkte.</p>
</div>
</div>

</div>

### Spektroskopie & Multivariate Diagramme { #spectroscopy-multivariate-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8599;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_trendline.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Trendlinie</div>
<span class="viz-badge">trendline</span>
</div>
<p class="viz-card__desc">Streudiagramm mit polynomieller Regression (Grad 1–10), optionalem Ankerpunkt, analytischem 95-%-Konfidenzband und Gleichungsbox.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#8779;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_waterfall.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Wasserfall</div>
<span class="viz-badge">waterfall</span>
</div>
<p class="viz-card__desc">Vertikal versetzte Spektrenkurven aus breiten Multi-Y-Spalten oder Z-gruppierten Tabellen mit automatischem oder benutzerdefiniertem Abstand.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9641;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_corr_matrix.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title"><strong>Korrelationsmatrix</strong> (Correlation Matrix)</div>
<span class="viz-badge">corr_matrix</span>
</div>
<p class="viz-card__desc">Annotierte Korrelations-Heatmap (Pearson, Spearman oder Kendall) über ausgewählte Y-Spalten oder alle numerischen Spalten eines Datensatzes.</p>
</div>
</div>

</div>

### Räumliche Diagramme & Kartierungen { #spatial-mapping-plots }

<div class="viz-grid" markdown>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9673;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_wafer.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Wafer</div>
<span class="viz-badge">wafer</span>
</div>
<p class="viz-card__desc">Kreisförmige Halbleiter-Wafer-Heatmap mit wählbarem Durchmesser (mm), linearer/logarithmischer/zentrierter Farbskala und Statistik-Overlay.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9635;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_2dmap.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">2D-Karte</div>
<span class="viz-badge">2Dmap</span>
</div>
<p class="viz-card__desc">Reguläre 2D-Heatmap über eindeutigen (X, Y)-Koordinaten mit Z-Farbskala, optionaler bilinearer Glättung und divergierenden Farbkarten.</p>
</div>
</div>

<div class="viz-card" markdown>
<div class="viz-placeholder">
<span class="viz-placeholder__icon" aria-hidden="true">&#9678;</span>
<span class="viz-placeholder__label">Screenshot ausstehend</span> <code class="viz-placeholder__file">docs/assets/visualization/graph_contour.png</code>
</div>
<div class="viz-card__body">
<div class="viz-card__header">
<div class="viz-card__title">Kontur</div>
<span class="viz-badge">contour</span>
</div>
<p class="viz-card__desc">Gefüllte oder linienbasierte Höhenlinienkarte für regelmäßige Raster und unregelmäßige (X, Y, Z)-Punktwolken mit optionaler Beschriftung.</p>
</div>
</div>

</div>

---

## Integrierte Stil-Voreinstellungen & Themen { #built-in-style-presets-themes }

Jedes Diagramm lässt sich mit einem Klick über die **10 integrierten Stil-Voreinstellungen** aus `spectroview/model/graphs/style_presets.py` neu formatieren, ohne Datenbindungen oder Annotationen zu verändern.

| Voreinstellung | Thema | Farbpalette | Beschreibung |
|---|---|---|---|
| `spectroview_light` | Hell | `default` | Standardmäßiger, klarer heller Analysestil von SPECTROview. |
| `spectroview_dark` | Dunkel | `tol_bright` | Dunkles SPECTROview-Thema mit dezenter gepunkteter Gitternetzlinie und Tol-Bright-Palette. |
| `publication` | Hell | `publication_nature` | Publikationsreifer heller Stil mit nach innen gerichteten Haupt- und Nebenticks im Nature-Stil. |
| `minimal` | Hell | `tol_muted` | Minimalistischer Stil ohne obere/rechte Achsen, mit dezentem Gitter, rahmenloser Legende und Tol Muted. |
| `classic_scientific` | Hell | `Dark2` | Klassischer Serif-Lehrbuch-/APS-Stil mit umschlossenen Innenticks und Dark2-Palette. |
| `presentation` | Hell | `tol_bright` | Gut lesbarer Folienstil mit großen Schriften, dicken Linien und kräftigen Farben. |
| `high_contrast` | Hell | `high_contrast` | Barrierefreier, kontrastreicher Stil mit starken Achsenrahmen und klaren Farben. |
| `grayscale` | Hell | `grayscale` | Druckreifer Monochromstil mit Serifenschriften und helligkeitsgetrennten Grautönen. |
| `colorblind_safe` | Hell | `okabe_ito` | Farbenblindheitsfreundliche Okabe-Ito-Palette mit aufgeräumtem Gitter. |
| `dark_presentation` | Dunkel | `okabe_ito` | Gut lesbarer Folienstil auf dunklem Hintergrund mit Okabe-Ito-Farben. |

Für Schritt-für-Schritt-Anleitungen und Python-Skripte siehe:

- [Arbeitsbereiche Spektren & Karten](user_manual/spectra_maps.md) — interaktive Viewer, Normierung, Heatmap-Modus, 3D-Ansicht und Live-Karten.
- [Arbeitsbereich Diagramme](user_manual/graphs.md) — Anpassungsdialog, Stilvorlagen, Datenfilterung und statistische Formeln.
- [API-Referenz: Datenvisualisierung (Diagramme)](api/graphs.md) — alle 20 Diagrammstile programmatisch mit `spectroview.api.graphs` erstellen.
