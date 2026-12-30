## **键盘快捷键与技巧** { #keyboard-shortcuts-tips }

### **1. 随处可见的工具提示** { #1-tooltips-everywhere }

如果您不确定某个按钮或参数的具体作用，只需将鼠标指针在该图形界面元素上悬停片刻，即可显示说明性的工具提示。

<div align="center">
  <img src="../../assets/user_manual/UI_Overview/Tooltips.gif" alt="工具提示演示" width="600"><br>
</div>

<br>

________

### **2. `SpectraViewer` 使用技巧** { #2-tips-with-spectraviewer }

在 `SpectraViewer` 中，您可以直接使用鼠标与光谱图进行**交互**：

<div align="center">
  <img src="../../assets/user_manual/Spectra_Maps/spectraviewer_interactive.gif" alt="SpectraViewer 交互控制" width="650">
</div>
<br>

- 使用快捷键 `Ctrl + R`（macOS 上为 `Cmd + R`）将光谱图重新缩放以适配当前可见数据。
- 您也可以使用鼠标滚轮调节 Y 轴缩放比例。

- 调节图表右侧的垂直 X、Y 滑块，可沿 X 轴或 Y 轴平移光谱，使图像显示更加清晰。
- 您可以在 `SpectraViewer` 中直接点击并拖动任意峰的中心点或峰宽，动态调整其参数。这是设置拟合初始参数更快捷的方法。
- 将鼠标悬停在峰上，即可显示该峰的参数（位置、宽度、振幅）。
- 将鼠标悬停在峰上并右键点击，即可将其删除。

- 在定义**线性** (Linear) 或**多项式** (Polynomial) **基线** (baseline) 时，添加基线锚点后，只需将鼠标悬停在某个锚点上并右键点击，即可立即将其移除。

<div align="center">
  <img src="../../assets/user_manual/Tips_Shortcuts/tip_spectraviewer_2.gif" alt="SpectraViewer 交互控制" width="650">
</div>
<br>

- 无论当前全局界面主题是深色、灰色还是浅色，您都可以在 `View Options` 菜单中更改光谱图的**图表背景** (Plot background：浅色、灰色或深色)。同样，将图像复制到剪贴板时，也可以指定**复制图像的背景** (Copied figure background：浅色、灰色或深色)。
- 您可以随时点击 `SpectraViewer` 工具栏中的对应按钮，显示或隐藏最佳拟合曲线和图例框。
- 当图例框处于显示状态时，双击图例框内的任意位置即可打开批量图例编辑器。在同一个对话框中，您可以更改调色板、图例最大条目数，以及最多 100 条所选光谱的标签与颜色。设为**自动** (Automatic) 的颜色会跟随当前调色板；手动选择的颜色则保持固定。点击 **OK** 应用所有更改，或点击 **取消** (Cancel) 放弃更改。

- 每个图表画布下方均设有**复制** (Copy) 按钮。直接点击即可将图表复制为 PNG 图像；按住 `Ctrl`（macOS 上为 `Cmd`）并点击**复制**按钮，则可将当前图表的原始数值数据集（而非图像）直接复制到系统剪贴板。

________

### **3. `MapViewer` 使用技巧** { #3-tips-with-mapviewer }

**从二维图谱提取剖面**：当在二维图谱上选中两个不同的点时，系统会自动计算这两处坐标之间的强度剖面，并直接绘制在热图上：

<div align="center">
  <img src="../../assets/user_manual/Tips_Shortcuts/profil.gif" alt="图谱剖面提取" width="350"><br>
  <i>选中两个点时会在图谱上显示剖面；当选中的点数超过两个时，剖面会自动消失。</i>
</div>

<div align="center">
  <img src="../../assets/user_manual/Tips_Shortcuts/extract_profil.gif" alt="导出剖面" width="350"><br>
  <i>您可以在 <code>View Options</code> 菜单中设置剖面名称，然后点击 <b>Extract</b>，即可将其直接发送至<b>图表</b> (Graphs) 工作区进行绘制。</i>
</div>

<br>

________

**快速重新拟合（热启动）**：如果某次拟合未能完全收敛，您可以手动调整峰边界，然后再次点击**拟合** (Fit) 按钮即可。引擎将利用上一次优化的结果进行“热启动”（warm-start），使后续拟合速度大幅提升。

<br>

________

**处理复杂列名**：如果在使用 `Data Filter` 或 `Computed Columns` 功能时，目标列名包含空格或特殊字符，必须用反引号（`` ` ``）将列名括起来（例如 `` `Laser Power` <= 5 ``）。

________

### **4. 图表工作区中的键盘快捷键** { #4-keyboard-shortcuts-in-the-graphs-workspace }

在 macOS 上请用 `Cmd` 代替 `Ctrl`。

#### **全局应用快捷键** { #global-application-shortcuts }

| 快捷键 | 操作 |
|--------|------|
| `Ctrl + Shift + A` | 打开或聚焦 **AI 对话** |
| `Ctrl + Shift + S` | 打开**设置** |
| `Ctrl + Shift + M` | 打开在线**用户手册** |
| `Ctrl + Shift + C` | 打开**快捷计算器** |

#### **光谱与二维图谱快捷键** { #spectra-maps-shortcuts }

| 快捷键 / 操作 | 操作 |
|---------------|------|
| `Ctrl + R` | 重新缩放光谱图以适配可见数据 |
| `Ctrl + Z` | 撤销上一次未确认的**宇宙射线擦除器** (Cosmic Ray Eraser) 操作 |
| `Esc` | 取消未确认的**宇宙射线擦除器**修改 |
| `Ctrl + Click`（批量按钮） | 对所有光谱/图谱应用操作（如基线、拟合、重置或应用模型） |
| `Ctrl + Click`（**复制**） | 以 Excel 就绪的 TSV 文本复制绘图数据（而非图像） |
| `Left` / `Right`（`Shift + Left` / `Shift + Right`） | 在 **Line Profile** 模式下步进或扩展所选光谱范围 |

#### **图表工作区快捷键** { #graphs-workspace-shortcuts }

| 快捷键 | 操作 |
|--------|------|
| `Ctrl + Z` | 撤销对当前活动图表的上一步更改 |
| `Ctrl + Shift + Z` | 重做上一步已撤销的更改 |
| `Ctrl + C` | 将当前活动图表的图像复制到剪贴板（作为图片） |
| `Ctrl + V` | 将先前复制的样式粘贴到当前活动图表 |
| `Ctrl + E` | 打开当前活动图表的 **Customize Graph** 对话框 |
| `Ctrl + R` | 重新缩放当前活动图表以适配其数据 |
| `Ctrl + Click`（**Export**） | 一次性批量导出所有已打开的图表 |

#### **AI 对话快捷键** { #ai-chat-shortcuts }

| 快捷键 | 操作 |
|--------|------|
| `Enter` | 发送消息 |
| `Shift + Enter` | 插入换行符 |

#### **DataFrame 查看器与编辑器快捷键** { #dataframe-viewer-editor-shortcuts }

| 快捷键 | 操作 |
|--------|------|
| `Ctrl + C` | 复制所选单元格或区域（TSV） |
| `Ctrl + Shift + C` | 连同列标题复制所选区域 |
| `Ctrl + V` | 粘贴 TSV 数据（矩形区域或单值广播填充） |
| `Ctrl + Z` | 撤销上一次表格编辑 |
| `Ctrl + Y` / `Ctrl + Shift + Z` | 重做上一次撤销的编辑 |
| `Ctrl + F` | 在表格中查找值（子串或正则表达式） |
| `Ctrl + G` | 跳转到行号、列名或最近波数列 |
| `F2` | 原地编辑当前单元格 |
| `Delete` / `Backspace` | 清空所选可编辑单元格 |
| `Enter` / `Shift + Enter` | 向下 / 向上移动一行 |
| `Ctrl + Arrow` | 跳转到下一个数据 / NaN 边界或表格边缘 |
| `Ctrl + Home` / `Ctrl + End` | 跳转到第一个 / 最后一个单元格 |
