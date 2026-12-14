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

## 核心流水线

1. **`crop_roi.py`**：按需裁切 ROI（如去除电镜底部信息栏，完整保留 `mode='P'` 等原始图像模式）。
2. **`preprocess.py`**：安全转 8-bit 灰度、前景极性统一、背景平坦化（`tophat` / `gaussian`）与保边去噪（`median` / `bilateral` / `gaussian`）。
3. **`segment_mask.py`**：二值前景分割（`otsu` / `li` / `multiotsu` / `hysteresis` / `adaptive`）+ 面积受限孔洞填充与噪点剔除。
4. **`separate_instances.py`**：粘连颗粒分离（`connected` / `watershed_edt` / `watershed_hmax`），输出 `uint16` 实例标签图（`labels/`）及原分辨率叠加图（`overlays/`）。
5. **`measure.py`**：单颗粒几何测量（面积、周长、等效圆直径 ECD、最大 Feret 直径、圆度、实心度），按图导出明细 CSV（`particles/`）与全量编号叠加图（`numbered/`），统计 $D_{10}/D_{50}/D_{90}$、Span 与粒径分布图。
6. **`evaluate.py`**：对照真值掩膜（支持 `4`/`8`-连通或 `uint16` 实例 ID）评估像素 IoU/Dice、计数 MAE/MAPE、实例级 P/R/F1、粒径误差与 KS 检验。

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
