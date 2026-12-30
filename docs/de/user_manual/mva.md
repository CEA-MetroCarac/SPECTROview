## **Multivariate Analyse (MVA)** { #multivariate-analysis-mva }

**SPECTROview** bietet integrierte Werkzeuge zur multivariaten Analyse (MVA), die bequem über den speziellen Tab **Multivariate Analyse (MVA)** (Multivariate Analysis (MVA)) sowohl im Arbeitsbereich **Spektren** (`Spectra`) als auch im Arbeitsbereich **Karten** (`Maps`) zugänglich sind.

> **Hinweis**: `CLS` (Standard) kann bereits ab 1 aktivem Spektrum (`N >= 1`) mit mindestens einem aktivierten Referenzspektrum ausgeführt werden, während `PCA` und `NMF` mindestens 2 aktive Spektren erfordern.

### **1. Unterstützte Algorithmen** { #1-supported-algorithms }

#### **1.1. Klassische Methode der kleinsten Quadrate (CLS)** { #11-classical-least-squares-cls }

Ein überwachtes Mischungs-Fit-Verfahren, das den Beitrag bekannter reiner Referenzspektren (Loadings) in jedem gemessenen Spektrum quantifiziert — optional zusammen mit einer simultan angepassten Polynom-Basislinie (Extended CLS / E-CLS).

- **Referenzspektren (Loadings)** (Reference Spectra (Loadings)): Fügen Sie ein oder mehrere reine Referenzspektren hinzu über:
    - **+ Ausgewählte Spektren** (+ Add selected spectra): Übernimmt das bzw. die aktuell im `Spectra Viewer` dargestellten ausgewählten Spektren. Ist **Ausgewählte Spektren mitteln** (Average selected spectra) im Viewer aktiv, wird das gemittelte Spektrum als einzelne Referenz hinzugefügt.
    - *Load Files...* *(Datei-öffnen-Symbol)*: Lädt externe Spektraldateien über `m_io` von der Festplatte (TXT, CSV, WDF, SPC, L6S, NGS, DAT).
    - Ein Live-Überlappungs- und **VIF**-Badge (*Variance Inflation Factor*) warnt, falls die Referenzen zu wenig überlappen oder stark kollinear sind.
- **CLS-Parameter** (CLS Parameters, *von oben nach unten*):

    - **Spektralbereich** (Optionsfelder **Volle Überlappung** (Full overlap) / **Zoom nutzen** (Use Zoom), Standard: *Volle Überlappung*):
        - *Volle Überlappung*: Begrenzt den Fit automatisch auf den maximalen gemeinsamen Bereich von Zielspektren und allen aktiven Referenzen (keine Extrapolation). Die Felder **Min:** und **Max:** bleiben dabei zugunsten eines kompakten Layouts ausgeblendet.
        - *Zoom nutzen*: Blendet **Min:** und **Max:** ein und übernimmt die aktuellen X-Achsengrenzen aus dem `Spectra Viewer`. Ein erneuter Klick aktualisiert den Bereich nach dem Zoomen; Werte lassen sich zudem manuell anpassen.
    - **Ref.-Norm.** (Ref. norm., Standard: **Max = 1**): Skaliert jede aktive Referenz $L_k$ *vor* der Lösung von $y \approx \sum_k c_k L_k + b$ innerhalb des gewählten Bereichs, damit die Scores vergleichbar bleiben. Ist **Scores normieren (%)** deaktiviert, zeigen die Achsen des **Scores**-Plots direkt diese Amplituden $c_k$; ihre Zahlenskala hängt also direkt von **Ref.-Norm.** ab, und die radiale Streuung spiegelt Gesamtintensitäts-, Dicken- oder Fokusänderungen wider:
        - **Max = 1** *(Standard)*: Teilt jede Referenz durch ihr maximales Absolutsignal ($\max |L_k|$). Scores drücken relative **Peakhöhen-Beiträge** aus.
        - **L2-Norm = 1** (L2 Norm = 1): Normiert jede Referenz auf die euklidische Einheitsnorm ($\|L_k\|_2 = 1$). Gleicht die spektrale Energie schmaler Peaks und breiter Banden aus und liefert die beste **numerische Konditionierung**.
        - **Fläche = 1** (Area = 1): Teilt jede Referenz durch ihre integrierte Absolutfläche ($\int |L_k(x)|\,dx$). Scores spiegeln **integrierte Intensitätsanteile** wider, oft ideal bei flächenproportionalen Stoffmengen.
        - **Keine (Rohdaten)** (None (Raw)): Belässt die Rohintensitäten unverändert. Geeignet, wenn Referenzen und Proben unter identischen Messbedingungen aufgenommen wurden (`1.0` = reine Standardintensität).
    - **Scores normieren (%)** (Normalize scores (%), Standard: aus): Prozentuale Normierung nach dem Fit ($s_k(\%) = 100 \times c_k / \sum_j c_j$), die Gesamtintensitätsschwankungen herauskürzt, sodass die angezeigten Scores pro Spektrum Summe `100 %` ergeben. Rekonstruktion, Residuen und Synthese behalten stets die physikalischen Rohamplituden (`raw_scores`). Bei **2 Referenzen** ($K = 2$) gilt für jedes Spektrum $A(\%) + B(\%) = 100\%$, weshalb der 2D-**Scores**-Plot mathematisch exakt auf die Diagonale $B(\%) = 100 - A(\%)$ zusammenfällt; ab **3 Referenzen** ($K \ge 3$) spannen die Punkte das Dreieck $A(\%) + B(\%) \le 100\%$ auf. Lassen Sie die Option für 2-Komponenten-**Scores**-Plots mit Intensitätsinformation deaktiviert und aktivieren Sie sie für intensitätsinvariante `0–100 %`-**Heatmaps** oder Mischungsanteile ab 3 Komponenten.
    - **Nicht-negative Scores (NNLS)** (Non-negative scores (NNLS), Standard: ein): Erzwingt $c_k \ge 0$ mittels Non-Negative Least Squares für physikalisch gültige additive Mischungen. Nur für explorative unbeschränkte OLS-Analysen deaktivieren.
    - **Einzelne dominante Komponente** (Single dominant component, Standard: aus): Ordnet jedes Spektrum ausschließlich der Referenz mit dem kleinsten Residuum zu (alle übrigen Scores = `0`), ideal für phasenreine Domänenkarten.
    - **Simultane Basislinie** (Simultaneous baseline) & **Grad:** (Ord:, `0–4`, Standard: ein, Grad `1`): Passt pro Spektrum simultan eine orthonormale Legendre-Polynom-Basislinie an (`0` = Offset, `1` = linear, `2` = quadratisch, `3–4` = glatte Drift höherer Ordnung). Halten Sie den Grad niedrig, um breite Banden nicht zu absorbieren, und deaktivieren Sie die Option bei bereits basislinienkorrigierten Spektren.
- **Karte & Synthese** (Map & Synthesis):
    - **An Map Viewer senden** (Push to Map Viewer, *in `Maps`*): Führt `CLS_<Ref>`, `CLS_RMSE`, `CLS_ErrorPct` und `CLS_R2` in die Fit-Ergebnistabelle ein, sodass sie im `Map Viewer` als 2D-/Wafer-Heatmaps erscheinen.
    - *Sum Selected Components* / *Subtract Selected Components*: Erzeugt nicht-destruktiv einen neuen abgeleiteten Datensatz mit der rekonstruierten Summe der gewählten Komponenten oder dem Residuum nach deren Subtraktion.
- **Verfügbare Visualisierungen**: Übersichts-Dashboard, Referenz-Ladungen, **Spektren-Fit** (Spectrum Fit: gestapelte Überlagerung von Messwert/Summe/Basislinie/Komponenten mit Residuen-Panel und `◀ / ▶`-Navigation), räumliche 2D-Komponenten- und Fit-Fehler-Heatmaps, Scores und Residuen.

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_cls_spectrum_fit.png" alt="CLS Spektren-Fit einer MoS2-Flocke auf Si-Substrat" width="900"><br>
  <i>CLS-<strong>Spektren-Fit</strong> eines gemischten MoS₂-auf-Si-Pixels aus <code>examples/fit_benchmarking_data/2_MoS2_map.txt</code> mit zwei Referenzen (<code>MoS2</code> rot, <code>Si</code> grün) und simultaner linearer Basislinie (<code>R² = 0.996</code>, <code>Δ(%) = 5.27%</code>).</i>
</div>

#### **1.2. Hauptkomponentenanalyse (PCA)** { #12-principal-component-analysis-pca }

Ein statistisches Verfahren, das komplexe spektrale Datensätze orthogonal transformiert und deren Dimensionalität reduziert, um die wichtigsten Varianzmuster sichtbar zu machen. Die Implementierung basiert auf der Singulärwertzerlegung (SVD).

- **Parameter**:
    - **Komponenten** (Components, 2–50, Standard: `5`): Anzahl der beizubehaltenden Hauptkomponenten.
    - **Mittelwertzentrierung** (Mean centering, ein/aus): Legt fest, ob das mittlere Spektrum vor der Analyse subtrahiert wird. Standard: ein.
- **Verfügbare Visualisierungen**: Übersichts-Dashboard, Scree-Plots (erklärte Varianz), Ladungsprofile der Hauptkomponenten, räumliche 2D-Komponenten-Heatmap, Score-Plots sowie Plots des Rekonstruktionsfehlers (Residuen).

#### **1.3. Nicht-negative Matrixfaktorisierung (NMF)** { #13-non-negative-matrix-factorization-nmf }

Ein leistungsfähiger Zerlegungsalgorithmus, der die Spektraldaten in einzelne, additive, nicht-negative Komponenten zerlegt, die häufig reinen chemischen Komponenten (*Endmembers*) entsprechen.

- **Parameter**:
    - **Komponenten** (2–50, Standard: `5`): Anzahl der zu extrahierenden nicht-negativen Komponenten.
    - **Max. Iterationen** (Max Iterations, 50–5000, Standard: `500`): Maximale Anzahl der Aktualisierungsiterationen.
    - **Toleranz** (Tolerance, Standard: `1e-4`): Konvergenzschwelle für den vorzeitigen Abbruch.
    - **Zufalls-Seed** (Random Seed, Standard: `42`): Startwert für reproduzierbare Ergebnisse.
- **Verfügbare Visualisierungen**: Übersichts-Dashboard, Komponenten-Ladungen, räumliche 2D-Komponenten-Heatmap, Score-Plots sowie Plots des Rekonstruktionsfehlers (Residuen).

> **Warum gibt es bei der NMF keinen Scree-Plot?**  
> Im Gegensatz zur PCA, die orthogonale Komponenten streng nach dem Maximum der von ihnen erklärten Varianz ordnet, ermittelt die NMF nicht-orthogonale, additive Komponenten (*Endmembers*), die sich überlagern. Da NMF-Komponenten weder orthogonal noch sequenziell nach der Varianz geordnet sind, lässt sich für jede einzelne Komponente kein isolierter Prozentsatz an „erklärter Varianz“ berechnen. Nutzen Sie zur Bewertung eines NMF-Modells den Plot **Residuen** (Residuals), um die Rekonstruktionsqualität zu prüfen, sowie die **Ladungen (Loadings)**, um sicherzustellen, dass die Komponenten physikalisch sinnvollen Spektren entsprechen.

------

### **2. Benutzeroberfläche** { #2-user-interface }

Der Tab **Multivariate Analyse (MVA)** verfügt über ein **zweigeteiltes Layout**:

#### **2.1. Linkes Panel – Steuerelemente** { #21-left-panel-controls }

- **Methodenauswahl**: Wählen Sie über die Optionsfelder zwischen `CLS` (Standard), `PCA` und `NMF`.
- **Parameter-Steuerelemente**: Alle anpassbaren Parameter stehen als interaktive Bedienelemente der Benutzeroberfläche (Zahlenfelder, Kontrollkästchen, Referenztabelle) zur Verfügung. Es werden jeweils nur die für die gewählte Methode relevanten Steuerelemente angezeigt.
- **Start-Schaltfläche**: Klicken Sie auf ▶ **Analyse starten** (Run Analysis), um die Analyse mit den aktuellen Parametern auszuführen (große Karten laufen automatisch im Hintergrundthread). Über die danebenliegende Schaltfläche **Zurücksetzen** (*Reinit*) können Sie einen laufenden Auftrag abbrechen und die MVA-Ergebnisse, Diagramme, Auswahlen sowie `Spectra Viewer`-Überlagerungen der aktuellen Karte explizit löschen (Ergebnisse anderer Karten, geladene Daten und Ihre CLS-Referenzen bleiben erhalten).
- **Export**: Senden Sie die Ergebnisse (Scores, sofern vorhanden samt räumlicher `(X, Y)`-Koordinaten) zur weiteren Auswertung an den Arbeitsbereich **Diagramme** (`Graphs`).

#### **2.2. Rechtes Panel – Diagramm-Tabs** { #22-right-panel-tabbed-plots }

Die Ergebnisse werden in mehreren Tabs dargestellt, die jeweils über eine unten platzierte, an das Theme angepasste Steuerleiste verfügen (Zurücksetzen/Home, Verschieben, Zoomen, Live-Koordinaten, Kopieren in die Zwischenablage / `Ctrl + Click` TSV-Daten und Exportieren):

| Tab | CLS | PCA | NMF | Beschreibung |
|-----|-----|-----|-----|--------------|
| **Zusammenfassung** (Summary) | ✅ | ✅ | ✅ | Kombiniertes Übersichts-Dashboard mit Spektren-Fit-/Fehlerübersicht [CLS], Scree-Plot [PCA], Ladungen und Scores |
| **Spektren-Fit** (Spectrum Fit) | ✅ | - | - | Einzelspektrum-Überlagerung (Messwert, Summe, Basislinie, Komponenten) mit Residuen-Subplot und `◀ / ▶`-Navigation |
| **Scree-Plot** (Scree Plot) | - | ✅ | - | Balkendiagramm der erklärten Varianz pro Komponente mit kumulativer Kurve |
| **Ladungen (Loadings)** | ✅ | ✅ | ✅ | Spektrale Ladungs- oder Referenzprofile überlagert auf der Wellenzahlachse |
| **Heatmap** | ✅ | ✅ | ✅ | Räumliche 2D-Score-Karte mit Klick-, `Ctrl + Click`- und Rahmenauswahl synchronisiert mit `Map Viewer`, `Scores` und `Spectra Viewer` sowie CLS-Karten für `Fit Error (RMSE)`, `Fit Error (%)`, `1 - R²` und `Dominant Component` *(bei `(x, y)`-Koordinaten)* |
| **Scores** | ✅ | ✅ | ✅ | 2D-Streudiagramm mit wählbaren Komponenten für die X-/Y-Achse sowie Klick-, `Ctrl + Click`- und Rahmenauswahl synchronisiert mit `Map Viewer`, `Heatmap` und `Spectra Viewer` |
| **Residuen** | ✅ | ✅ | ✅ | Rekonstruktionsfehler pro Spektrum zur Bewertung der Modellqualität |

### **3. Tipps** { #3-tips }

- Prüfen Sie in **CLS** einzelne Spektren im Tab **Spektren-Fit**, um Komponentenzerlegung und Residuen zu kontrollieren; schalten Sie **Komponenten** (Components), **Summe** (Sum), **Basislinie** (Baseline) und **Residuum** (Residual) bei Bedarf um.
- Klicken Sie, halten Sie `Ctrl + Click` oder ziehen Sie ein Auswahlrechteck auf **Heatmap** oder **Scores** (bei **CLS**, **PCA** oder **NMF**), um ein oder mehrere Spektren/Pixel auszuwählen. Die Auswahl bleibt bidirektional synchronisiert zwischen `Map Viewer` (einschließlich abgekoppelter Fenster), `Live Maps`, MVA-**Heatmap**, MVA-**Scores** und `Spectra Viewer` (sowie **Spektren-Fit** bei CLS). Ausgewählte Pixel erhalten einen roten Rahmen; ausgewählte Score-Punkte werden hervorgehoben, nicht ausgewählte gedimmt.
- Wenn ein **einzelnes Spektrum/Pixel** ausgewählt und **Im Spectra Viewer überlagern** (Overlay in Spectra Viewer) aktiviert ist (Standard: ein), blendet `Spectra Viewer` automatisch die MVA-Loading-/Komponentenbeiträge, die Rekonstruktion (`Sum Fit` / `Reconstruction`), optional **Basislinie** (CLS) oder **Mittelwert** (PCA) sowie ein kompaktes farbcodiertes Infofeld mit Scores, `R²` und `Δ(%)` ein:
  - **CLS**: überlagert jede skalierte Referenz (`raw_scores[i, k] * loadings_aligned[k]`, bei aktiver Basislinie darauf bezogen) plus `Sum Fit`.
  - **PCA**: überlagert den `Mean`-Verlauf (bei aktiver Mittelwertzentrierung) und vorzeichenbehaftete Komponentenbeiträge (`scores[i, k] * loadings[k]`) um null sowie die vollständige Rekonstruktion.
  - **NMF**: überlagert nicht-negative additive Komponenten (`W[i, k] * H[k]`) und die vollständige Rekonstruktion.
  - Bei Mehrfachauswahl wird die Einzelspektrum-Überlagerung automatisch ausgeblendet. MVA-Ergebnisse werden unabhängig pro Karte und Methode (`CLS`, `PCA`, `NMF`) gespeichert: Kartenwechsel, Methodenwechsel oder Klicks auf freie Flächen in der Kartenliste löschen vorhandene Ergebnisse nicht, sondern stellen beim Zurückkehren sowohl die Plots als auch die gespeicherten Methodenparameter ohne Neuberechnung wieder her (inklusive Speichern/Öffnen in `.maps`-Arbeitsbereichen samt CLS-Referenzen bei voller Kompatibilität zu älteren `.maps`-Dateien). Selbst wenn sich die Spektraldimension einer Karte später ändert, bleiben gespeicherte CLS-Scores und -Loadings fehlerfrei anzeigbar. Nutzen Sie **Zurücksetzen**, um die MVA-Ergebnisse der aktuellen Karte explizit zu löschen.

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_cls_heatmap_overlay.png" alt="Synchronisierte CLS-Heatmap-Auswahl und Überlagerung im Spectra Viewer" width="900"><br>
  <i>Modern Gray — Einzelnes MoS₂-auf-Si-Pixel in der CLS-<strong>Heatmap</strong> ausgewählt, synchronisiert mit <code>Map Viewer</code> (roter Rahmen) und im <code>Spectra Viewer</code> mit skalierten <code>MoS2</code>-/<code>Si</code>-Loadings, <code>Baseline</code>, <code>Sum Fit</code> und farbcodiertem Infofeld überlagert.</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_scores_multiselect_sync.png" alt="Mehrfachauswahl im CLS-Scores-Plot synchronisiert mit Map Viewer und Spectra Viewer" width="900"><br>
  <i>Modern Gray — Mehrfachauswahl im CLS-<strong>Scores</strong>-Plot (<code>MoS2</code> vs <code>Si</code>), die den Flockenbereich im <code>Map Viewer</code> hervorhebt und alle zugehörigen Spektren im <code>Spectra Viewer</code> anzeigt (Einzelspektrum-Überlagerung automatisch ausgeblendet).</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/MVA/mva_pca_heatmap_overlay.png" alt="PCA-Heatmap-Auswahl und vorzeichenbehaftete Loading-Überlagerung im Spectra Viewer" width="900"><br>
  <i>Modern Gray — PCA (3 Komponenten, mittelwertzentriert) auf derselben MoS₂-auf-Si-Karte mit <code>PC1</code>-Score-Karte, vorzeichenbehafteten <code>PC1</code>/<code>PC2</code>/<code>PC3</code>-Beiträgen, gepunktetem <code>Mean</code> und <code>Reconstruction</code> im <code>Spectra Viewer</code>.</i>
</div>

- Beachten Sie das Live-Überlappungs- und **VIF**-Badge beim Hinzufügen von CLS-Referenzen: Hohe VIF-Werte deuten auf stark überlappende Referenzen hin, bei denen ein engerer X-Bereich über **Zoom nutzen**, ein kleinerer Basislinien-**Grad** oder das Entfernen kollinearer Referenzen die Scores stabilisiert (`ridge_alpha` steht zusätzlich über die Python-API / `CLSConfig` bereit).
- Nutzen Sie **An Map Viewer senden** (`Maps`) für volle Wafer-/Profil-Werkzeuge auf CLS-Karten oder *Subtract Selected Components*, um einen bekannten Substrat- oder Untergrundanteil ohne Änderung der Originaldaten zu subtrahieren.
- Nutzen Sie den **Scree-Plot** (PCA), um die optimale Anzahl an Komponenten zu bestimmen (achten Sie auf den deutlichen Knick bzw. „Ellenbogen“ in der kumulativen Varianzkurve).
- Das Diagramm **Ladungen (Loadings)** zeigt, welche spektralen Merkmale am stärksten zur jeweiligen Komponente beitragen.
- Der Tab **Heatmap** visualisiert, wo sich der Score einer gewählten Komponente in den räumlichen `(x, y)`-Kartenkoordinaten konzentriert.
- Der Plot **Scores** macht Gruppierungen und Ausreißer in Ihrem Datensatz sichtbar.
- Der Tab **Residuen** hilft dabei, Spektren zu identifizieren, die vom Modell nur unzureichend rekonstruiert werden.
- Jeder Diagramm-Tab enthält eine **an das Theme angepasste untere Symbolleiste** zum Zurücksetzen der Ansicht (Home), Verschieben (Pan), Zoomen, Anzeigen der Live-Koordinaten, Öffnen von **Weitere Ansichtsoptionen** (Zahnradmenü: helles/dunkles Plot-Theme, X-Achsen-Einheit, Farbpalette standardmäßig `DEFAULT_COLORS`, Heatmap-Farbskala standardmäßig `jet`, Linienbreite, Punktgröße, Legende ein/aus/außerhalb, Ladungsfläche füllen, Gitternetz, **Ausreißer entfernen** (*Remove Outlier*, standardmäßig aktiv für Heatmaps), Kopiergröße/-theme und Zurücksetzen), Kopieren in die Zwischenablage (`Ctrl + Click` bzw. `Cmd + Click` unter macOS kopiert Excel-kompatible TSV-Daten) und Exportieren der Abbildungen (PNG, SVG, PDF, TIFF, EPS).

-----

### **4. Zitation und Literaturhinweise** { #4-citations-and-references }

Wenn Sie diese MVA-Funktionen nutzen, um Ergebnisse für eine Publikation zu erzeugen, bitten wir Sie freundlich, die folgenden Fachartikel zu zitieren, welche die zugrunde liegenden Implementierungen und Kernalgorithmen beschreiben:

- **CLS-/Active-Set-NNLS-Algorithmus**: Lawson, C. L., and R. J. Hanson, *Solving Least Squares Problems*, Classics in Applied Mathematics, Vol. 15, SIAM (1995).
- **PCA-Algorithmus**: Wold, S., Esbensen, K., and Geladi, P., "Principal component analysis." *Chemometrics and intelligent laboratory systems* 2.1-3 (1987): 37-52.
- **NMF-Algorithmus**: Lee, Daniel D., and H. Sebastian Seung, "Learning the parts of objects by non-negative matrix factorization." *Nature* 401.6755 (1999): 788-791.
