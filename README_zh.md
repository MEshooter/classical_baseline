[English](README.md) | 简体中文

# 传统图像处理基线（`ParticleRecog`）

用于微米/亚微米级颗粒自动粒径测量与定量评估的经典图像处理基线流水线。

## 1. 工作流总览（Workflow）

整套流水线由一份扁平 JSON 配置文件驱动，按 6 个解耦阶段顺序执行，所有输出统一归档在 `outputs/<dataset>/<stage>/` 下：

```text
原始图像 ─▶ [1] crop_roi ─▶ [2] preprocess ─▶ [3] segment_mask ─▶ [4] separate_instances ─▶ [5] measure ─▶ [6] evaluate
             (ROI 裁切)      (uint8 灰度)       (0/255 掩膜)         (uint16 标签图)         (CSV / 分布)   (对照真值)
```

1. **ROI 裁切**（`pipeline/crop_roi.py`）：按需裁去电镜底部信息栏，完整保留原始色彩模式与位深。
2. **预处理**（`pipeline/preprocess.py`）：安全转 8-bit 灰度、极性统一、背景平坦化与保边去噪。
3. **前景分割**（`pipeline/segment_mask.py`）：二值分割与形态学清理，输出严格 `0/255` 二值掩膜。
4. **粘连分离**（`pipeline/separate_instances.py`）：切分粘连颗粒，输出无损 `uint16` 实例标签图（`labels/`）与原分辨率叠加图（`overlays/`）。
5. **测量与统计**（`pipeline/measure.py`）：逐颗粒几何测量，按图导出明细表（`particles/`）与编号图（`numbered/`），汇总 $D_{10}/D_{50}/D_{90}$、Span 与粒径分布图。
6. **定量评估**（`pipeline/evaluate.py`）：通过配置中的 `evaluate` 开关自由组合评估项（`pixel_metrics`、`instance_metrics`、`psd_metrics`、`iou_thresh`），自动匹配 `mask_dir` 或 `size_gt` 真值，均未启用时自动跳过。

## 2. 核心步骤方法

- **安全读图与预处理**：通过 Pillow `convert('L')` 安全读取调色板图像（规避 `mode='P'` 调色板索引陷阱），并对 16-bit 图像做线性缩放；统一前景为“暗底亮颗粒”极性后，采用大核形态学白顶帽（White Top-Hat，或大尺度高斯减除）抑制背景照明漂移，再以中值滤波（或双边/高斯滤波）去噪保边。
- **前景分割与形态学清理**：除经典全局 `Otsu` 与局部 `Adaptive` 阈值外，针对 SEM 亮边拉高 Otsu 阈值导致暗颗粒漏检的问题，提供最小交叉熵（`Li`）、三类 `Multi-Otsu` 与全自动双阈值滞后分割（`Hysteresis`，Otsu 定高阈值核 + Li 生长连通暗颗粒）；随后执行面积受限孔洞填充（仅填内部暗心、保留团聚体大空隙）与小噪点剔除。
- **粘连颗粒分离**：计算高斯平滑后的欧氏距离变换（`EDT`），利用局部极大值（`watershed_edt`）或 `H-maxima` 抑制浅伪峰（`watershed_hmax`）提取种子，并为未命中种子的连通域自动补种后执行标记控制分水岭（另保留 `connected` 连通域作为不切分消融基线）。
- **几何计量与定量评估**：基于 `regionprops` 提取面积、周长、等效圆直径（ECD）、最大 Feret 直径、圆度与实心度并换算物理单位（`nm` / `µm`），支持完整颗粒质量筛选（`exclude_border`、`min_area_px`、`min_solidity`、`min_circularity`）；所有评估指标项（`evaluate.pixel_metrics` / `instance_metrics` / `psd_metrics`）及中间与可视化输出（`output.save_intermediate`、`save_overlay`、`save_numbered`、`save_per_image_csv`、`save_eval_visual`、`save_eval_matches`、`preview`）均可通过 JSON 配置自由开关。

## 3. 操作指南

### 环境安装

```powershell
conda activate particle-classical
pip install -r requirements.txt
```

### 目录结构

```text
classical_baseline/
├── run.py                  # 一键串联 6 阶段总入口
├── ablation.py             # 多组合消融对比与报告生成脚本
├── filter_study.py         # 数据集无关的完整颗粒质量筛选对比实验
├── batch_eval.py           # 数据集无关的多子集套组批量运行与跨组评估脚本
├── configs/                # 数据集 / 套组配置 JSON 与填写模板 dataset_template.json
├── pipeline/               # 6 个阶段模块（crop_roi / preprocess / segment_mask / separate_instances / measure / evaluate）
├── utils/                  # 共享配置加载、安全图像读写与可视化工具
└── outputs/<dataset>/      # roi/ -> preprocessed/ -> masks/<seg>/ -> instances/<seg>__<sep>/ -> measurements/ -> eval/
```

### 常用命令

```powershell
# 1. 一键运行完整 6 阶段流水线
python run.py configs/bam_tio2_sem.json

# 2. 仅重跑指定阶段，并切换分割/分离方法做消融对比
python run.py configs/bam_tio2_sem.json --steps segment,separate,measure,evaluate --seg-method otsu --sep-method watershed_hmax

# 3. 新数据集抽样快速验证（`output.*` 与 `save_intermediate` 由 JSON 控制，亦可用 CLI 参数临时覆盖）
python run.py configs/decost_synthetic_powder_a.json --limit 10 --no-overlay

# 4. 单独运行某个阶段模块
python -m pipeline.evaluate configs/bam_tio2_sem.json

# 5. 运行消融对比、完整颗粒筛选实验、多子集套组批量评估
python ablation.py configs/bam_tio2_sem.json
python filter_study.py configs/bam_tio2_sem.json
python batch_eval.py configs/decost_2017_suite.json --limit 50
```

### 接入新数据集

复制 [`configs/dataset_template.json`](configs/dataset_template.json) 为 `configs/<your_dataset>.json`，参考模板内 `_guide` 字段填写 `images_dir`、`roi`、`pixel_size_um`、`mask_dir` / `mask_connectivity` 与各阶段参数后，直接运行 `python run.py configs/<your_dataset>.json` 即可。

### 示例数据集

- **真实电镜（`Ruhle2021_BAM_TiO2_Agglomerates`）**：https://doi.org/10.5281/zenodo.4563942 — Rühle 等, *Scientific Reports*, 11, 4942, 2021（https://doi.org/10.1038/s41598-021-84287-6）。解压至 `data/Ruhle2021_BAM_TiO2_Agglomerates/` 即可直接运行 [`configs/bam_tio2_sem.json`](configs/bam_tio2_sem.json)。
- **合成粉末（`DeCost2017_Synthetic_Powder_SEM`）**：https://doi.org/10.17632/tj4syyj9mr.1 — DeCost & Holm, *Comput. Mater. Sci.*, 126, 438–445, 2017。解压至 `data/DeCost2017_Synthetic_Powder_SEM/` 即可直接运行 [`configs/decost_2017_suite.json`](configs/decost_2017_suite.json)。

## 4. 基线结果概览

| 基准测试 | 主配置组合 | 核心指标结论 |
| :--- | :--- | :--- |
| **BAM TiO₂**（40 张真实 SEM，4-连通真值） | `hysteresis__watershed_edt` | `Pixel IoU = 0.9021`，`Inst F1 = 0.504`（较不切分 `connected` 提升 5 倍）；完整颗粒筛选（`moderate`/`strict`）将同口径 `D50 Rel%` 由 `+49.4%` 降至 `+25.4%` / `+17.6%`（`Norm KS = 0.0495`） |
| **DeCost2017**（8 子集 × 50 图 = 400 图，3D `size_gt`） | `otsu__watershed_edt` | `complete` 门控（保留 `83.6%`）下 `Mean \|D50 Rel%\| = 9.60%`（原始 `13.17%`），`Norm KS = 0.0265`，跨子集 `D50 R² = 0.974`、`Span R² = 0.989`、`Rep CV = 3.79%` |
