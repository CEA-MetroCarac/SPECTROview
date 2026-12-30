# **Multivariate Analyse (MVA) Raman-spektroskopischer Daten** { #multivariate-analysis-mva-of-raman-spectroscopic-data }

Dieses Dokument bietet einen technischen Überblick über die in `SPECTROview` implementierten Funktionen zur multivariaten Analyse (MVA).

## **Architektur** { #architecture }

Die MVA-Funktion folgt dem Architekturmuster MVVM (Model-View-ViewModel):

- **Model** (`spectroview/model/analysis/m_mva.py`, `spectroview/model/analysis/m_cls.py`): Enthält die mathematische Kernlogik der MVA-Verfahren — Klassische Methode der kleinsten Quadrate (CLS / E-CLS), Hauptkomponentenanalyse (PCA) und nicht-negative Matrixfaktorisierung (NMF). `m_cls.py` bietet eine reine NumPy-vektorisierte Schur-Komplement-E-CLS-Engine mit orthonormaler Legendre-Basislinienprojektion, hybridem Gram-Matrix-Koordinatenabstieg (HALS) samt verzögertem `scipy.optimize.nnls`-Active-Set-Fallback, $O(K^2)$-Spur-Metriken für Residuum/$R^2$/$\Delta\%$ sowie VIF-Kollinearitätsdiagnostik. `m_mva.py` definiert zudem die Persistenz-Dataclasses (`MVAResultEntry`, `MapMVAState`) und die `allow_pickle=False`-Serialisierungshilfen (`serialize_map_mva_state`, `deserialize_map_mva_state`, `serialize_cls_references`, `deserialize_cls_references`), die auf `MapData.mva_state` und `SpectraStore.mva_cls_references` gespeichert werden. Verwendet standardmäßige numerische Bibliotheken (`numpy`, `scipy`) ohne zusätzliche Abhängigkeiten wie `scikit-learn`.
- **ViewModel** (`spectroview/viewmodel/analysis/vm_mva.py`, `spectroview/viewmodel/analysis/vm_mva_thread.py`): Orchestriert den Datenfluss. Es extrahiert vorverarbeitete Daten aus den aktiven Spektren, ruft das Model zur Berechnung auf (Läufe oberhalb von `ASYNC_ELEMENTS_THRESHOLD = 250_000` Elementen werden an den Hintergrund-`QThread`-Worker `MVAThread` ausgelagert), speichert Ergebnisse zwischen, verwaltet CLS-Referenzspektren aus der aktiven Auswahl im `Spectra Viewer` (bzw. dem gemittelten Spektrum bei aktiviertem **Ausgewählte Spektren mitteln**) sowie externen Dateien über `m_io`, übergibt CLS-Kartenmetriken an `Map Viewer`, synthetisiert nicht-destruktiv summierte/subtrahierte Datensätze und berechnet Rekonstruktionsfehler pro Spektrum.
- **View** (`spectroview/view/components/lower_tabs/mva/`: `v_mva.py`, `v_cls_controls.py`, `v_mva_plots.py`, `v_mva_options.py`): Stellt die Benutzeroberfläche mit einem 7-Tab-Plotbereich (**Zusammenfassung** (Summary), **Spektren-Fit** (Spectrum Fit), **Scree-Plot** (Scree Plot), **Ladungen (Loadings)**, **Heatmap**, **Scores** und **Residuen** (Residuals)), interaktiven Parameter- und CLS-Referenzsteuerelementen (`VCLSControls`) sowie einer unten platzierten, an das Theme angepassten Steuerleiste (Zurücksetzen/Home, Verschieben, Zoomen, Live-Koordinaten, Kopieren in die Zwischenablage / `Ctrl + Click` TSV-Daten und Exportieren) für jeden Plot bereit.

## **Algorithmische Implementierung** { #algorithm-implementation }

Die CLS-Engine nutzt Schur-Komplement-Legendre-Projektion und gebündelten Gram-Matrix-HALS/NNLS, während die PCA-Implementierung in `SPECTROview` die Singulärwertzerlegung (SVD) auf mittelwertzentrierten Daten verwendet.

### **Visualisierungserweiterungen** { #visualization-enhancements }

`SPECTROview` verfügt über eine umfassende Tab-Oberfläche zur Visualisierung der Ergebnisse:

- **Zusammenfassung**: 2×2-Dashboard mit Spektren-Fit-/Fehlerübersicht (CLS), Scree-Plot (nur PCA), Ladungen und primären Score-/Diagnose-Projektionen
- **Spektren-Fit** (nur CLS): Gestapelte Überlagerung aus Messspektrum, Rekonstruktion, Basislinie und Einzelkomponenten mit synchronisiertem Residuen-Panel, $R^2$-/$\Delta\%$-Kennzahl und `◀ / ▶`-Navigation
- **Scree-Plot** (nur PCA): Balkendiagramm der Einzelvarianz + kumulative Kurve
- **Ladungen**: Überlagerte spektrale Ladungsprofile mit Flächenfüllung unter der Kurve zur besseren Übersichtlichkeit
- **Heatmap**: Räumliche 2D-Karte der Scores (sowie CLS-Karten für `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²` und `Dominant Component`), gerendert via `pcolormesh` (reguläre Raster), `PatchCollection` (irreguläre Raster ≤ 2.000 Punkte) oder `scatter` (große irreguläre Raster); verwendet `map_selection.MapCanvasSelector` für Klick-, `Ctrl + Click`- und Rahmenauswahl mit bidirektionaler Synchronisierung mit `Map Viewer`, `Live Maps`, `Scores` und `Spectra Viewer`
- **Scores**: 2D-Streudiagramm mit Achsenauswahl; verwendet `MapCanvasSelector` und `resolve_index_selection` für Klick-, `Ctrl + Click`- und Rahmenauswahl samt bidirektionaler Synchronisierung und gedimmten nicht ausgewählten Punkten über CLS, PCA und NMF
- **Spectra-Viewer-Überlagerung**: Bei Auswahl eines einzelnen Spektrums und aktivem **Im Spectra Viewer überlagern** erstellt `VMMVA.build_spectrum_overlay()` ein methodentreues Beitrags-Payload (`MMVA.reconstruct_pca_spectrum`, `MMVA.reconstruct_nmf_spectrum` oder `MCLS.reconstruct_spectrum`), das in `VSpectraViewer` (`v_plot_1d.py`) samt farbcodierter `AnchoredOffsetbox` im LabSpec6-Stil dargestellt wird
- **Residuen**: Rekonstruktionsfehler pro Spektrum zur Beurteilung der Modellqualität

## **Implementierte Methoden** { #implemented-methods }

### **1. Klassische Methode der kleinsten Quadrate (CLS)** { #1-classical-least-squares-cls }

CLS modelliert jedes gemessene Spektrum als Linearkombination bekannter reiner Referenzspektren (Loadings) zuzüglich einer optionalen glatten Polynom-Basislinie (Extended CLS / E-CLS):

$$Y \approx C L + B P^T$$

- **Implementierungsdetails** (`m_cls.py`): Projiziert sowohl die Datenmatrix $Y$ als auch die normierten Referenzspektren $L$ mittels Schur-Komplement orthogonal aus einer diskreten orthonormalen Legendre-Polynombasis $P$ (Ordnungen `0..4`) heraus und entkoppelt so die Basislinie von der Gram-Matrix der Komponenten. Bei nicht-negativen Fits (`non_negative=True`) arbeitet ein schneller vektorisierter Batch-Gram-Matrix-Koordinatenabstieg (HALS) mit verzögertem Lawson–Hanson-Active-Set-Fallback (`scipy.optimize.nnls`) für seltene nicht konvergierte Zeilen. Kleine Batches (`N <= 16`) berechnen das Residuum direkt, um Auslöschung auf hohem Untergrund zu vermeiden, während große Hyperspektralkarten die $O(K^2)$-Spuridentität nutzen.
- **Quellen für Referenzspektren**:
  - **Ausgewählte Spektren** (`+ Add selected spectra`): Übernimmt das bzw. die aktuell im `VSpectraViewer` dargestellten ausgewählten Spektren über `get_plotted_spectra_snapshot()`. Ist **Ausgewählte Spektren mitteln** aktiv, wird das gemittelte Spektrum als einzelne Referenz hinzugefügt.
  - Externe Spektraldateien über `m_io` (Datei-öffnen-Schaltfläche).
- **Parameter**:
  - *Spektralbereich* (Optionsfelder **Volle Überlappung** / **Zoom nutzen**): *Volle Überlappung* (Standard) schneidet Referenzen und Daten automatisch bei ausgeblendeten `Min`/`Max`-Feldern; *Zoom nutzen* blendet `Min`/`Max` ein und übernimmt die aktuellen X-Grenzen aus `Spectra Viewer`.
  - *Reference normalization* (**Ref.-Norm.**): `Max = 1` (`"max"`, Standard), `L2-Norm = 1` (`"l2"`), `Fläche = 1` (`"area"`) oder `Keine (Rohdaten)` (`"none"`).
  - **Scores normieren (%)** (Normalize scores (%)): Skaliert die Ergebnisse pro Spektrum auf Prozentwerte mit Summe 100 % (`raw_scores` bleiben für Rekonstruktion/Synthese erhalten).
  - **Nicht-negative Scores (NNLS)** (Non-negative scores (NNLS)): Erzwingt physikalisch nicht-negative Komponentengewichte.
  - **Einzelne dominante Komponente** (Single dominant component): Winner-take-all-Zuordnung zur einzelnen Referenz mit dem kleinsten Residuum.
  - **Simultane Basislinie** / **Grad:** (`0..4`, Standard: ein, Grad `1`): Orthonormale Legendre-Basislinie.
  - *Ridge α* (nur API / `CLSConfig.ridge_alpha`): Optionale Tikhonov-Regularisierung der projizierten Gram-Matrix zur Stabilisierung stark überlappender Referenzen.
- **Kartenintegration & nicht-destruktive Synthese**:
  - **An Map Viewer senden** (Push to Map Viewer, Arbeitsbereich `Maps`): Führt `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct` und `CLS_R2` anhand gerundeter `(Filename, X, Y)`-Schlüssel in `df_fit_results` zusammen, ohne bestehende VBF-Spalten zu überschreiben.
  - *Sum / Subtract Selected Components*: Erzeugt einen neuen abgeleiteten Datensatz (nicht-destruktiv im Arbeitsbereich ergänzt), der entweder die Summe der gewählten Komponenten oder das Residuum nach deren Subtraktion enthält.
- **Visualisierungen**:
  - *Zusammenfassung*: Übersicht der Referenzen, Score-Verteilung und Fit-Fehlerstatistiken.
  - *Spektren-Fit*: Gestapelte Darstellung (Messwert, Summe, Basislinie, Komponenten) samt Residuen-Subplot mit `R²`- und `Δ%`-Kennzahl.
  - *Ladungen*: Normierte Referenzspektren mit benutzerdefinierten Farben und Bezeichnungen.
  - *Heatmap*: Komponentenscores sowie `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²` und `Dominant Component`.
  - *Heatmap* & *Scores*: Klick auf einen Punkt oder Pixel synchronisiert das zugehörige Spektrum mit `Spectra Viewer` (und in `Maps` mit `Map Viewer`) und wechselt zu *Spektren-Fit*.

### **2. Hauptkomponentenanalyse (PCA)** { #2-principal-component-analysis-pca }

Die PCA ist ein Verfahren zur Dimensionsreduktion, das Spektren so in ein neues Koordinatensystem transformiert, dass die größte Varianz jeder Projektion der Daten auf der ersten Koordinate (der ersten Hauptkomponente) liegt.

- **Implementierungsdetails**: Implementiert mittels Singulärwertzerlegung (`numpy.linalg.svd`) auf optional mittelwertzentrierten Daten.
- **Parameter**:
  - **Komponenten** (Components): Anzahl der beizubehaltenden Hauptkomponenten (2–50).
  - **Mittelwertzentrierung** (Mean centering): Legt fest, ob das mittlere Spektrum vor der SVD subtrahiert wird (Standard: aktiviert). Dies ist gängige Praxis bei der spektralen PCA.
- **Visualisierungen**:
  - *Zusammenfassung*: 2×2-Übersichts-Dashboard, das Scree-Plot, Ladungen und primäre Score-Paare kombiniert.
  - *Scree-Plot*: Zeigt den Prozentsatz der durch jede Hauptkomponente erklärten Varianz sowie die kumulative Varianz an.
  - *Ladungen*: Visualisiert den spektralen Beitrag zu jeder Hauptkomponente, mit dem Prozentsatz der erklärten Varianz in der Legende.
  - *Heatmap*: Räumlicher 2D-Score-Plot für eine auswählbare Komponente, wenn `(x, y)`-Koordinaten in den Spektrennamen kodiert sind.
  - *Scores*: Stellt ein 2D-Streudiagramm der auf die Hauptkomponenten projizierten Spektren mit interaktiver Achsenauswahl bereit.
  - *Residuen*: $L_2$-Rekonstruktionsfehler pro Spektrum zur Beurteilung der Modellqualität.

### **3. Nicht-negative Matrixfaktorisierung (NMF)** { #3-non-negative-matrix-factorization-nmf }

Die NMF faktorisiert die Datenmatrix in zwei nicht-negative Matrizen (üblicherweise $W$ und $H$). Dies ist für spektroskopische Daten besonders nützlich, da es additive, nicht-negative Komponenten liefert, die häufig physikalischen Reinkomponenten (*Endmembers*) entsprechen.

- **Implementierungsdetails**: Verwendet die multiplikativen Aktualisierungsregeln nach Lee & Seung. Dabei werden die Matrizen iterativ aktualisiert, um die Frobenius-Norm des Rekonstruktionsfehlers zu minimieren.
- **Parameter**:
  - **Komponenten**: Anzahl der aus dem Datensatz zu extrahierenden nicht-negativen Komponenten (bzw. Endmembers).
  - **Max. Iterationen** (Max Iterations): Maximale Anzahl multiplikativer Aktualisierungsiterationen, die der Algorithmus ausführen darf. Konvergiert der Algorithmus nicht innerhalb dieses Limits, wird er beendet.
  - **Toleranz** (Tolerance): Die Konvergenzschwelle. Der Algorithmus bricht vorzeitig ab, wenn die relative Änderung des Rekonstruktionsfehlers zwischen aufeinanderfolgenden Iterationen unter diesen Wert fällt.
  - **Zufalls-Seed** (Random Seed): Startwert für den Zufallszahlengenerator zur Initialisierung der Matrizen. Ein fester Seed stellt sicher, dass die NMF-Ergebnisse über verschiedene Durchläufe hinweg reproduzierbar sind (Standard: 42).
- **Visualisierungen**:
  - *Zusammenfassung*: Übersichts-Dashboard der Ladungen und der primären NMF-Score-Projektionen.
  - *Ladungen*: Zeigt die nicht-negativen spektralen Komponenten (Endmembers) an.
  - *Heatmap*: Räumliche 2D-Häufigkeitskarte für eine auswählbare NMF-Komponente, sofern `(x, y)`-Koordinaten in den Spektrennamen vorhanden sind.
  - *Scores*: Bietet ein 2D-Streudiagramm der Konzentrationen bzw. Anteile dieser Komponenten im gesamten Datensatz.
  - *Residuen*: $L_2$-Rekonstruktionsfehler pro Spektrum.

> **Warum besitzt NMF keinen Scree-Plot?**  
> Im Gegensatz zur PCA, die orthogonale Komponenten strikt nach der maximal erklärten Varianz ordnet, ermittelt die NMF nicht-orthogonale, additive Komponenten (Endmembers), die sich überlagern. Da NMF-Komponenten weder orthogonal sind noch sequenziell nach Varianz geordnet werden, lässt sich für jede einzelne Komponente kein isolierter Prozentsatz der „erklärten Varianz“ berechnen. Zur Bewertung eines NMF-Modells sollten Sie den Plot **Residuen** zur Beurteilung der Rekonstruktionsqualität sowie die **Ladungen** heranziehen, um sicherzustellen, dass die Komponenten physikalisch sinnvollen Spektren entsprechen.

## **Benutzeroberfläche** { #user-interface }

Die MVA-Ansicht verwendet ein zweigeteiltes Panel-Layout:

### **Linkes Panel (Steuerelemente)** { #left-panel-controls }

- **Methodenauswahl**: Optionsfelder (Radio-Buttons) zum Umschalten zwischen `CLS` (Standard), `PCA` und `NMF`.
- **Parametergruppen**: Separate Gruppenfelder für CLS- (`VCLSControls`: Referenztabelle mit Live-Überlappungs-/VIF-Diagnose, Solver-Optionen und **Karte & Synthese** (Map & Synthesis)), PCA- und NMF-Parameter, die jeweils nur die für die gewählte Methode relevanten Steuerelemente anzeigen.
- **Schaltflächen „Analyse starten“ und „Zurücksetzen“** (Run Analysis / Reinit): Führt die Analyse aus (große Matrizen werden an `MVAThread` übergeben); **Zurücksetzen** (`btn_reinit` / `reinit_requested`, auch während eines Laufs aktiv) bricht laufende Jobs ab und löscht explizit die persistierten und angezeigten MVA-Ergebnisse der aktuellen Karte über `vm_mva.clear_results()` (sendet `results_cleared`, um `v_mva` und die Überlagerung zu leeren), während Ergebnisse anderer Karten, Kartenkontext und CLS-Referenzen erhalten bleiben.
- **Exportbereich**: Sendet die Scores (sofern vorhanden samt räumlicher `(X, Y)`-Koordinaten) an den Arbeitsbereich **Diagramme** (`Graphs`).

### **Rechtes Panel (Plot-Tabs)** { #right-panel-tabbed-plots }

Jeder Plot-Typ belegt einen eigenen Tab in einem `QTabWidget`:

- **Zusammenfassung**: Kombiniertes Übersichtsraster (Spektren-Fit-/Fehlerübersicht [CLS], Scree-Plot [PCA], Ladungen und primäre Score-/Diagnose-Projektionen).
- **Spektren-Fit** (nur CLS): Einzelspektrum-Zerlegung mit Residuen-Panel und `◀ / ▶`-Navigation.
- **Scree-Plot** (nur PCA): Erklärte Varianz pro Komponente.
- **Ladungen**: Spektrale Ladungs-/Referenzprofile.
- **Heatmap**: Räumliche 2D-Karte der Scores oder CLS-Fehler-/Dominanzmetriken mit synchronisierter Klick-, `Ctrl + Click`- und Rahmenauswahl für CLS, PCA und NMF (erfordert `(x, y)`-Koordinaten).
- **Scores**: Interaktives 2D-Streudiagramm mit Achsenauswahl und synchronisierter Klick-, `Ctrl + Click`- und Rahmenauswahl für CLS, PCA und NMF.
- **Residuen**: Rekonstruktionsqualität pro Spektrum.

Jeder Tab enthält eine unten platzierte, an das Theme angepasste Steuerleiste (gestützt auf eine ausgeblendete `matplotlib`-`NavigationToolbar2QT`) zum Zurücksetzen (Home), Verschieben (Pan), Zoomen, Anzeigen der Live-Koordinaten, Öffnen des Zahnradmenüs **Weitere Ansichtsoptionen** (`MVAOptionsMenuMixin` in `lower_tabs/mva/v_mva_options.py`), Kopieren in die Zwischenablage (`Ctrl + Click` kopiert Excel-kompatible TSV-Daten) und Exportieren der Abbildung. Alle Plots verwenden standardmäßig `DEFAULT_COLORS` und Heatmaps standardmäßig die Farbskala `jet`; wählbar sind Farbpaletten (`get_colors_for_palette`), Heatmap-Farbskalen, helles/dunkles Plot-Theme, X-Achsen-Einheiten, Linienbreite, Punktgröße, Legenden-Anzeige/Außenplatzierung, Ladungsflächenfüllung, Gitternetzlinien, **Ausreißer entfernen** (`remove_outlier`, standardmäßig aktiv für kontinuierliche Heatmaps über `map_selection.remove_map_outliers`, für diskrete `Dominant Component`-IDs übersprungen; nutzt `adjustable="box"` wie `VMapViewer` ohne Matplotlib-Warnung zu fixierten Achsengrenzen) sowie Größe und Theme kopierter Abbildungen.

## **Datenpipeline** { #data-pipeline }

1. **Auswahl**: Die MVA arbeitet ausschließlich mit den *aktiven* (angehakten) Spektren im Arbeitsbereich von `SPECTROview`. `CLS` läuft bereits ab 1 aktivem Spektrum (`N >= 1`) mit mindestens einer aktivierten Referenz, während `PCA` und `NMF` mindestens 2 aktive Spektren (`N >= 2`) erfordern.
2. **Vorverarbeitung**: `VMMVA` bezieht die Daten direkt aus `SpectraStore` (`md.Y` bei vorverarbeiteten Daten, mit Rückfall auf `md.Y0` für Rohdaten) und arbeitet somit auf Daten, die bereits vom Benutzer konfigurierte Vorverarbeitungsschritte (`baseline`-Subtraktion, Zuschneiden, X-Korrektur) durchlaufen haben.
3. **Interpolation**: Weisen die ausgewählten Spektren (oder CLS-Referenzspektren) unterschiedliche Wellenzahlachsen auf, werden sie automatisch auf den gemeinsamen Überlappungsbereich beschnitten und auf ein einheitliches Raster (das Raster des aktiven Datensatzes) interpoliert.
4. **Persistenz, Synchronisierung & Überlagerung**: Im `Maps`-Modus speichert jedes `MapData.mva_state` (`MapMVAState`, nicht in `_VERSIONED_FIELDS`) die Ergebnisse unabhängig pro Methode (`cls`, `pca`, `nmf`), und CLS-Referenzen werden arbeitsbereichsweit auf `SpectraStore.mva_cls_references` gespiegelt. Im `Spectra`-Modus bleiben Ergebnisse pro Methode in `VMMVA._spectra_mva_state` erhalten. Kartenwechsel, Umschalten der Methode (`VMVA.method_changed` → `VMMVA.set_active_method()`) oder Klicks auf freie Flächen in `VMapsList` zerstören gespeicherte Ergebnisse nie; `VMMVA` stellt passende Einträge ohne Neuberechnung still über `status_updated` wieder her, während `VMVA` die zugehörigen Parameter-Widgets synchronisiert (`_set_method_checked_silently()`, `_apply_payload_params()`, `VCLSControls.apply_config()`), oder sendet `results_cleared`, sodass nicht berechnete Karten/Methoden Platzhalter anzeigen. Beim Speichern eines `.maps`-Arbeitsbereichs (sowohl über `SpectraPersistenceMixin.save_work()` als auch `service_datasets.save_workspace()`) werden `mva_state` und `mva_cls_references` mit `allow_pickle=False` serialisiert; `data_matrix` wird beim Laden rekonstruiert, ohne Rohspektren doppelt zu speichern (mit sauberem Rückfall, wenn `data_matrix` in Spectrum Fit, Summary oder der TSV-Kopie von CLS `None` ist). `VMMVA.set_store()` spiegelt CLS-Referenzen nur auf dieselbe Store-Instanz, sodass geladene `mva_cls_references` vor `sync_from_store(..., load_cls_refs=True)` nicht überschrieben werden. Ältere `.maps`-Dateien ohne MVA-Daten sowie beschädigte `mva_state`-Einträge laden fehlerfrei. Arbeitsbereiche führen `selected_fnames` als einzige Quelle der Wahrheit. Externe Synchronisierungshilfen (`VMVA.set_selected_fnames`, `VMapViewer.set_selected_points`, `VLiveMaps.set_selected_points`, `VSpectraList.set_selected_fnames`) arbeiten strikt still, um rekursive Signalschleifen zu vermeiden, zusätzlich abgesichert durch `_syncing_mva_selection`.
5. **Export**: Die Ergebnisse (Komponentengewichte und Fit-Gütemetriken bei CLS, Scores bei PCA bzw. $W$-Matrix bei NMF) können zur weiteren Visualisierung samt räumlicher `(X, Y)`-Koordinaten (sofern vorhanden) direkt in den Arbeitsbereich **Diagramme** exportiert werden.

## **Zitierung und Referenzen** { #citations-and-references }

Wenn Sie diese Funktionen nutzen, um Ergebnisse für eine Publikation zu erzeugen, bitten wir Sie, die entsprechende Fachliteratur zu den implementierten Algorithmen zu zitieren:

[1] **CLS-/Active-Set-NNLS-Algorithmus**: Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).

[2] **PCA-Algorithmus**: Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.

[3] **NMF-Algorithmus**: Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
