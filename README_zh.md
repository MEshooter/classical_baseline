[English](README.md) | 简体中文

# 传统图像处理基线（`ParticleRecog`）

毕业设计课题《基于图像的微米级颗粒自动粒径测量与统计分析》的经典图像处理基线子项目。

当前阶段基于 `Ruhle2021_BAM_TiO2_Agglomerates`（`data/Ruhle2021_BAM_TiO2_Agglomerates/`）实现 **SEM 单模态最小可运行版本（MVP）**。

## 核心流程

1. **读图与标定**：以灰度模式读取 40 张 SEM `.tif` 原图（`convert('L')`），裁切 `[0:704, :]`，采用 `7.344 nm/px`（`0.007344 µm/px`）。
2. **预处理**：背景平坦化（顶帽 / 大尺度高斯减除）+ 保边去噪（中值 / 双边滤波）。
3. **分割对比**：以 Otsu 阈值为基线，对比自适应阈值与 Canny 边缘分割。
4. **粘连分离**：孔洞填充、小噪点过滤、欧氏距离变换（EDT）与标记分水岭。
5. **测量与验证**：计算面积、周长、等效圆直径、Feret 直径、圆度与长宽比，对照 4-连通手工真值评测并用 Fiji 抽查核对。

## 环境依赖

- Python（见 `requirements.txt`：`numpy`, `scipy`, `scikit-image`, `opencv-python`, `pillow`, `pandas`, `matplotlib`, `tifffile`）
- 独立参考工具：Fiji（`../Fiji/fiji-windows-x64.exe`）

```powershell
pip install -r requirements.txt
```

## 文档与 Fiji 宏

- [SEM-Only MVP 工作流程与新手教程文献指南](doc/mvp_workflow_and_tutorials.md)
- [完整版双模态工作流程参考归档](doc/full_workflow_reference.md)
- Fiji 参考宏：[`bam_tio2_sem.ijm`](fiji_macros/bam_tio2_sem.ijm)（TiO₂ SEM）、[`decost_synthetic_powder.ijm`](fiji_macros/decost_synthetic_powder.ijm)（DeCost 合成粉末）
