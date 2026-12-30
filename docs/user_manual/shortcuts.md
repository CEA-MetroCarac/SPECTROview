## **Keyboard Shortcuts & Tips**

### **1. Tooltips Everywhere**

If you are ever unsure what a specific button or parameter does, simply hover your mouse cursor over the GUI element for a moment to reveal a descriptive tooltip.

<div align="center">
  <img src="../assets/user_manual/UI_Overview/Tooltips.gif" alt="Tooltips demonstration" width="600"><br>
</div>

<br>

________

### **2. Tips with `SpectraViewer`**
In the `SpectraViewer`, you can **interact** with the spectra plot using your mouse:

<div align="center">
  <img src="../assets/user_manual/Spectra_Maps/spectraviewer_interactive.gif" alt="SpectraViewer Interactive Controls" width="650">
</div>
<br>

- Use the shortcut key `Ctrl + R` (or `Cmd + R` on macOS) to rescale the spectra plot to fit the visible data.
- You can also use the mouse wheel to adjust Y-axis zoom.

- Adjust the vertical X and Y sliders on the right side of the plot to shift spectra along the X or Y axis for improved visual clarity.
- You can directly click and drag the center point or the width of any peak inside the `SpectraViewer` to adjust its parameters dynamically. This is a much faster way to set up initial parameters for your fit.
- Hover your mouse over a peak to display its parameters (position, width, amplitude).
- Hover the mouse over a peak and right-click to remove it.

- When defining a `baseline` (`Linear` or `Polynomial`), once baseline anchor points are added, you can hover your mouse over an anchor point and right-click to remove it instantly.


<div align="center">
  <img src="../assets/user_manual/Tips_Shortcuts/tip_spectraviewer_2.gif" alt="SpectraViewer Interactive Controls" width="650">
</div>
<br>

- Regardless of the current global theme (dark, gray, or light), you can change the **Plot background** (Light, Gray, or Dark) of the spectra plot in the `View Options` menu. Similarly, when you copy the figure to the clipboard, you can specify the **Copied figure background** (Light, Gray, or Dark) for the copied figure.
- You can show or deactivate best-fit curves or the legend box at any time by clicking the corresponding buttons in the `SpectraViewer` toolbar.
- When the legend box is shown, double-click anywhere inside it to open the batch legend editor. From one dialog you can change the palette, maximum number of legend entries, and the labels and colors of up to 100 selected spectra. **Automatic** colors follow the active palette; manually selected colors remain fixed. Select **OK** to apply all changes or **Cancel** to discard them.


- Under every figure canvas, there is a **Copy** button. Simply click it to copy the plot as a PNG image. Hold `Ctrl` (or `Cmd` on macOS) and click the **Copy** button to copy the raw numerical dataset of the current plot directly to your system clipboard (instead of an image).

________
### **3. Tips with `MapViewer`**

**Extract Profile from 2D Map Plot**: Whenever two distinct points are selected on the 2D map, the intensity profile between these two coordinates is automatically calculated and plotted directly on the heatmap:

<div align="center">
  <img src="../assets/user_manual/Tips_Shortcuts/profil.gif" alt="Map Profile Extraction" width="350"><br>
  <i>The profile is displayed on the map when two points are selected, and it automatically disappears when more than two points are selected.</i>
</div>

<div align="center">
  <img src="../assets/user_manual/Tips_Shortcuts/extract_profil.gif" alt="Export Profile" width="350"><br>
  <i>You can define a profile name in the <code>View Options</code> menu, then click <b>Extract</b> to send it directly to the <code>Graphs</code> workspace for plotting.</i>
</div>

<br>


________

**Quick Re-fit (Warm Starting)**: If a fit does not converge perfectly, you can manually adjust the peak bounds and simply click the **Fit** button again. The engine will "warm-start" using the results of the previous optimization, making subsequent fits drastically faster.

<br>

________

**Handling Complex Column Names**: If you are using the `Data Filter` or `Computed Columns` features and your target column name contains spaces or special characters, you must enclose the column name in backticks (`` ` ``) (e.g., `` `Laser Power` <= 5 ``).

________

### **4. Keyboard Shortcuts in the `Graphs` Workspace**

On macOS, use `Cmd` in place of `Ctrl`.

#### **Global Application Shortcuts**

| Shortcut | Action |
|----------|--------|
| `Ctrl + Shift + A` | Open or focus **AI Chat** |
| `Ctrl + Shift + S` | Open **Settings** |
| `Ctrl + Shift + M` | Open the online **User Manual** |
| `Ctrl + Shift + C` | Open **Quick Calculators** |

#### **Spectra & Maps Shortcuts**

| Shortcut / Action | Action |
|-------------------|--------|
| `Ctrl + R` | Rescale the spectra plot to fit visible data |
| `Ctrl + Z` | Undo the last unvalidated **Cosmic Ray Eraser** stroke |
| `Esc` | Cancel unvalidated **Cosmic Ray Eraser** edits |
| `Ctrl + Click` (bulk buttons) | Apply action (e.g., baseline, fit, reinit, apply model) to all spectra/maps |
| `Ctrl + Click` (**Copy**) | Copy underlying plot data as Excel-ready TSV instead of an image |
| `Left` / `Right` (`Shift + Left` / `Shift + Right`) | Step or extend selected spectrum range in **Line Profile** mode |

#### **Graphs Workspace Shortcuts**

| Shortcut | Action |
|----------|--------|
| `Ctrl + Z` | Undo the last change to the active graph |
| `Ctrl + Shift + Z` | Redo the last undone change |
| `Ctrl + C` | Copy the active graph's figure to the clipboard (as an image) |
| `Ctrl + V` | Paste a previously copied style onto the active graph |
| `Ctrl + E` | Open the **Customize Graph** dialog for the active graph |
| `Ctrl + R` | Rescale the active graph to fit its data |
| `Ctrl + Click` (**Export**) | Batch-export all open graphs at once |

#### **AI Chat Shortcuts**

| Shortcut | Action |
|----------|--------|
| `Enter` | Send message |
| `Shift + Enter` | Insert a newline |

#### **DataFrame Viewer & Editor Shortcuts**

| Shortcut | Action |
|----------|--------|
| `Ctrl + C` | Copy selected cell(s) or range (TSV) |
| `Ctrl + Shift + C` | Copy selection with column headers |
| `Ctrl + V` | Paste TSV data (rectangular or 1-to-many broadcast) |
| `Ctrl + Z` | Undo last table edit |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Redo last undone table edit |
| `Ctrl + F` | Find value in table (substring or regex) |
| `Ctrl + G` | Go to 1-based row, column name, or nearest wavenumber |
| `F2` | Edit current cell inline |
| `Delete` / `Backspace` | Clear selected editable cells |
| `Enter` / `Shift + Enter` | Move selection down / up one row |
| `Ctrl + Arrow` | Jump to next data / NaN boundary or table edge |
| `Ctrl + Home` / `Ctrl + End` | Jump to first / last cell |
