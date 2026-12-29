## **快捷计算工具** { #quick-calculation-tool }

点击菜单栏 (`Menu Bar`) 中的 **Calculator** 图标，即可打开一组实用计算工具：

![快捷计算工具](../../assets/user_manual/menu_bar/ui_quick_calculation.png)

### **1. 激光光斑尺寸、景深与激光功率密度** { #1-laser-spot-size-depth-of-field-and-laser-power-density }

该工具可估算光学系统的理论衍射极限空间分辨率与光强功率密度：

- **输入参数**：激光波长（$\lambda$，nm）、物镜数值孔径（$\mathrm{NA}$）、工作距离（$\mathrm{WD}$，mm）、折射率（$n$）及激光功率（mW）。
- **输出结果**：
  - **聚焦光斑尺寸**：$\frac{1.22\,\lambda}{\mathrm{NA}}$ (μm)
  - **景深 (DOF)**：$\frac{4 n \lambda}{\mathrm{NA}^2}$ (μm)
  - **视场角 ($2\theta$)**：$2 \arcsin(\mathrm{NA})$ (°)
  - **透镜通光直径**：$2 \cdot \mathrm{WD} \cdot \tan(\arcsin(\mathrm{NA}))$ (mm)
  - **功率密度**：同时以 `kW/cm²`、`mW/μm²` 与 `W/m²` 显示

### **2. 穿透深度** { #2-penetration-depth }

该工具根据材料的消光系数（$k$）计算激光在特定材料中的理论光学吸收系数与穿透深度：

- **输入参数**：激光波长（$\lambda$，nm）与消光系数（$k$）。
- **输出结果**：
  - **吸收系数 ($\alpha$)**：$\frac{4\pi k}{\lambda \times 10^{-7}}$ (cm⁻¹)
  - **穿透深度 ($d$)**：$\frac{\lambda}{4\pi k}$ (nm)
- 内置 `refractiveindex.info` 直达链接，便于查阅材料光学常数（$n$、$k$）。

### **3. 单位换算器** { #3-unit-converter }

一款用于在分析过程中快速换算标准光谱单位的实用工具：

- **绝对换算**：支持**绝对波长**（`nm`）、**能量**（`eV`）与**绝对波数**（`cm⁻¹`）之间的双向换算。
- **相对换算（拉曼位移）**：支持**激光波长（$\lambda_0$，nm）**、**拉曼位移（$\Delta w$，cm⁻¹）**与**散射波长（$\lambda$，nm）**之间的双向换算。

如需在无头脚本中调用，请参阅 [API 参考 — 快捷计算器](../api/calculators.md)。
