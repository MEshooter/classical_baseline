[English](README.md) | 简体中文

# 传统图像处理基线（`ParticleRecog`）

毕业设计课题《基于图像的微米级颗粒自动粒径测量与统计分析》的经典图像处理基线子项目。

## 目录结构

```text
classical_baseline/
├── run.py                  # 一键串联 6 阶段总入口
├── configs/                # 扁平数据集配置 JSON 与填写模板 dataset_template.json
├── pipeline/               # 6 个独立阶段模块（roi / preprocess / segment / separate / measure / evaluate）
├── utils/                  # 共享配置加载、安全图像读写与可视化工具
├── fiji_macros/            # Fiji 独立交叉验证宏
├── doc/                    # 流程设计与参考文档
└── outputs/<dataset>/      # 按数据集 -> 任务阶段组织的运行产物
```

## 方法简介

- **ROI 裁切与安全读图**（`crop_roi.py`、`utils/image_io.py`）：按需裁去电镜底部信息栏并保持原始图像模式（规避 `mode='P'` 调色板索引失真）；随后统一转为 8-bit 灰度并归一化前景极性（暗底亮颗粒）。
- **背景校正与保边去噪**（`preprocess.py`）：利用大尺度椭圆核形态学白顶帽（White Top-Hat，或大尺度高斯减除）消除基底光照漂移，再以中值滤波（或双边/高斯滤波）抑制噪声同时保留颗粒边缘。
- **前景分割与形态学清理**（`segment_mask.py`）：除经典全局 `Otsu` 与局部 `Adaptive` 阈值外，针对 SEM 亮边拉高 Otsu 阈值导致暗颗粒漏检的问题，提供最小交叉熵（`Li`）、三类 `Multi-Otsu` 与全自动双阈值滞后分割（`Hysteresis`，Otsu 定核 + Li 连通暗颗粒）；之后执行面积受限孔洞填充（填内部暗心、保留团聚体大空隙）与小噪点剔除。
- **粘连颗粒分离**（`separate_instances.py`）：计算高斯平滑后的欧氏距离变换（`EDT`），通过局部极大值（`watershed_edt`）或 `H-maxima` 抑制伪峰（`watershed_hmax`）生成种子并执行标记控制分水岭（保留 `connected` 连通域作消融对照），输出无损 `uint16` 实例标签图与原图叠加可视化。
- **几何测量与定量评估**（`measure.py`、`evaluate.py`）：通过 `regionprops` 计算单颗粒面积、周长、等效圆直径（ECD）、最大 Feret 直径、圆度与实心度，换算物理尺度并按图/全局统计 $D_{10}/D_{50}/D_{90}$、Span 与 CV；对照 `4`/`8`-连通或 `uint16` 真值评估像素 IoU/Dice、计数 MAE/MAPE、实例级 `IoU ≥ 0.5` P/R/F1 与双样本 KS 分布检验。

## 快速上手

```powershell
conda activate particle-classical
pip install -r requirements.txt

# 一键运行完整 6 阶段流水线
python run.py configs/bam_tio2_sem.json

# 仅重跑部分阶段，或切换分割/分离方法做消融对比
python run.py configs/bam_tio2_sem.json --steps segment,separate,measure,evaluate --seg-method otsu

# 单独运行某个阶段模块
python -m pipeline.evaluate configs/bam_tio2_sem.json
```

接入新数据集时，复制 [`configs/dataset_template.json`](configs/dataset_template.json) 并按其中的 `_guide` 说明修改路径、ROI、物理标定与阶段参数即可。

## 文档与 Fiji 宏

- [SEM-Only MVP 工作流程与新手教程文献指南](doc/mvp_workflow_and_tutorials.md)
- [完整版双模态工作流程参考归档](doc/full_workflow_reference.md)
- Fiji 参考宏：[`bam_tio2_sem.ijm`](fiji_macros/bam_tio2_sem.ijm)（TiO₂ SEM）、[`decost_synthetic_powder.ijm`](fiji_macros/decost_synthetic_powder.ijm)（DeCost 合成粉末）
