# 基于 `Ruhle2021_BAM_TiO2_Agglomerates` 数据集的颗粒检测与粒径分析传统方法工作流程

> **文档定位**：本文档依据项目任务书（[Doc.txt](file:///e:/ParticleRecog/Doc.txt) / [Doc_中文翻译.md](file:///e:/ParticleRecog/Doc_中文翻译.md)）与项目说明（[.AGENTS/README.md](file:///e:/ParticleRecog/.AGENTS/README.md)）编写，面向当前阶段“建立可解释的经典图像处理基线并完成定量验证”的核心要求，结合 `dataset/01_Particle_SEM/Ruhle2021_BAM_TiO2_Agglomerates` 数据集的实测规格与工程细节，形成可直接指导代码实现与实验验证的端到端工作流程文档。

---

## 1. 项目背景与研究定位

### 1.1 课题核心要求回顾

- **课题名称**：基于图像的微米级颗粒自动粒径测量与统计分析（*Image-Based Automatic Particle Size Measurement and Statistical Analysis for Micron-Scale Particles*）
- **指导教师**：Dr. Hu He
- **阶段推进原则**：任务书明确要求**首先建立一套可解释的经典图像处理基线并完成核心测量精度验证，再考虑深度学习分割对比与简易 GUI**。
- **核心技术栈**：
  - 主实现环境：Python（`OpenCV`、`scikit-image`、`NumPy`、`SciPy`、`Pandas`、`Matplotlib`）
  - 独立交叉验证工具：ImageJ / Fiji（项目根目录已配置 `Fiji/fiji-windows-x64.exe`）
- **必算几何指标（单颗粒级）**：面积（Area）、周长（Perimeter）、等效圆直径（Equivalent Circular Diameter, ECD）、Feret 直径（卡尺直径）、圆度（Circularity）。
- **核心验证维度**：计数准确性（Count Accuracy）、粒径测量误差（Particle-Size Error）、重复性（Repeatability）。

### 1.2 选用 `Ruhle2021_BAM_TiO2_Agglomerates` 的意义与尺度说明

该数据集源自德国联邦材料研究与测试研究所（BAM）发表的论文 *Workflow towards Automated Segmentation of Agglomerated, Non-Spherical Particles from Electron Microscopy Images using Artificial Neural Networks*（Rühle, Krumrey & Hodoroaba, *Scientific Reports*, 11, 4942, 2021），相比其他开源数据集具有三项突出优势：

1. **真实电镜与双模态对照**：提供同视野配对的常规扫描电镜（SEM，表面形貌敏感）与透射扫描电镜（TSEM，质量厚度/投影对比度敏感）图像，便于拆解“前景分割误差”与“粘连分离误差”。
2. **精细的分层实例真值**：同时提供全量手工 4-连通实例掩膜与 4 类可见度/遮挡分级掩膜，能够定量解剖传统算法在“完全可见颗粒”与“部分/重度遮挡颗粒”上的表现差异。
3. **高难度团聚压力测试**：颗粒呈非球形且重度团聚，可充分暴露传统分水岭与形态学方法的性能边界，为后续引入参考论文 [1]（Zhong et al., 2025）改进分水岭以及后期对比深度学习方法提供坚实依据。

> **关于物理尺度的客观说明**：经实测 TIFF 元数据，本数据集的放大倍率为 `50.00 K X`，像素物理尺度为 `7.344 nm/px`（即 `0.007344 µm/px`），主颗粒等效圆直径中位数约 `28.2 px`（约 `207 nm`），属于亚微米/纳米尺度颗粒，而整个团聚体的跨度可达 `1–3 µm`。尽管单颗粒尺寸小于典型微米级粉末，但**像素-物理标定、背景校正、分割对比、分水岭分离、几何计量与统计验证的整套数学与工程流程完全同构**，不影响作为传统方法基线验证平台的有效性；后续只需替换标定系数即可无缝迁移至微米级颗粒图像。

---

## 2. 数据集深度解析与工程避坑清单

以下所有规格均基于对本地目录 `e:\ParticleRecog\dataset\01_Particle_SEM\Ruhle2021_BAM_TiO2_Agglomerates` 全部文件与 TIFF 标签的实测核查。

### 2.1 原始图像与双模态配对规则

| 项目 | SEM 模态 | TSEM 模态 |
| :--- | :--- | :--- |
| **存放路径** | `Electron Microscopy Images/SEM/` | `Electron Microscopy Images/TSEM/` |
| **样本数量与命名** | 40 张偶数编号：`1908248.tif` – `1908326.tif` | 40 张奇数编号：`1908249.tif` – `1908327.tif` |
| **配对关系** | `SEM_id`（如 `1908248`） | `TSEM_id = SEM_id + 1`（如 `1908249`） |
| **探测器模式** | `Signal A = InLens`（表面二次电子） | `Signal A = SE2`（明场透射扫描模式） |
| **图像尺寸与模式** | `1024 × 768`（宽 × 高），TIFF `mode='P'`（8-bit 调色板） | `1024 × 768`（宽 × 高），TIFF `mode='P'`（8-bit 调色板） |
| **物理标定（Tag 34118）** | `50.00 K X`，`Width = 7.520 µm`，`Pixel Size = 7.344 nm` | `50.00 K X`，`Pixel Size = 7.344 nm` |
| **有效成像区 / 信息栏** | 有效图像 `[0:712, :]`；底部信息栏 `[712:768, :]`（56 px） | 有效图像 `[0:712, :]`；底部信息栏 `[712:768, :]`（56 px） |
| **灰度特征（ROI 实测）** | 暗底亮颗粒（示例图前景均值 `119.5` vs 背景均值 `47.7`），含边缘增亮效应、表面明暗不均及基底微弱污渍纹理 | 亮底暗颗粒（示例图前景均值 `17.3` vs 背景均值 `186.1`），对比度极高但重叠区内部边界对比度弱 |

### 2.2 四套标注掩膜子集对照

根目录 `Electron Microscopy Image Masks/` 下共包含 4 套掩膜与 1 套配准目录：

| 掩膜目录 | 文件名格式 | 尺寸（W×H） | 通道/模式 | 4-连通实例总数 | 8-连通实例总数 | 物理含义与用途定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `TiO2_Masks_Manual_4connected` | `<sem_id>_m.tif` | `1024 × 768` | `L` (`0/255`) | **6,387**（单图 16–606，中位 113） | 4,882（少 1,505 颗） | 全量手工实例真值；`[712:768, :]` 全黑；注意 `[704:712, :]` 仍含少量边缘颗粒像素 |
| `TiO2_Masks_Manual_4connected_2Classes` | `<sem_id>_cm.tif` | `1024 × 704` | `L` (`0/255`) | **3,273**（单图 14–258，中位 67） | 3,273（无粘连差异） | 裁去底部 64 行，仅保留**完全可见主颗粒**（中位面积 `625 px`，中位 ECD `28.2 px ≈ 207 nm`），与 `4Classes` 绿色类像素级完全一致 |
| `TiO2_Masks_Manual_4connected_4Classes` | `<sem_id>_cm.tif` | `1024 × 704` | `RGB` | **6,178**（单图 16–586，中位 110） | 6,175（差 3） | 4 类可见度/遮挡分级：黑 `(0,0,0)` 背景、绿 `(0,255,0)` 完全可见（3,273 颗，中位 `625 px`）、蓝 `(0,0,255)` 部分遮挡（829 颗，中位 `456 px`）、红 `(255,0,0)` 重度遮挡碎片（2,079 颗，中位 `88 px`） |
| `TiO2_Masks_TSEM` | `<tsem_id>.tif` | `1024 × 712` | `L` (`0/255`) | **4,292**（单图 19–517，中位 81） | 3,999（少 293 颗） | 对应 TSEM 视场的二值掩膜（已裁去 56 px 信息栏）；另含 `Image_Registration/` 配准结果与变换参数 |

### 2.3 四大必避工程坑点

1. **非恒等调色板 TIFF（`mode='P'`）读取陷阱**  
   原始 SEM/TSEM `.tif` 均采用索引调色板模式且调色板非恒等映射，若直接执行 `np.array(Image.open(path))` 会读取到**调色板索引值**而非真实灰度强度。**统一规范**：必须使用 `Image.open(path).convert('L')` 或 `cv2.imread(path, cv2.IMREAD_GRAYSCALE)`（实测二者读出的灰度矩阵完全一致）。
2. **高度尺寸不一致与信息栏裁剪对齐**  
   原始图像与 `Manual_4connected` 为 `768` 行（其中第 `712–767` 行为黑色信息栏），`TiO2_Masks_TSEM` 为 `712` 行，而 `2Classes` 与 `4Classes` 为 `704` 行（额外裁去了紧邻信息栏上方的 `8` 行，实测 `Manual_4connected` 在第 `704–711` 行存在有效颗粒像素）。**统一规范**：
   - 前处理统一裁取有效成像区 `img[0:712, :]`；
   - 与 `Manual_2Classes` / `Manual_4Classes` 进行定量评测时，预测结果与 `Manual_4connected` 必须同步裁取顶部 `pred[0:704, :]`，严禁整图缩放（Resize）对齐。
3. **真值实例提取必须严格采用 4-连通**  
   手工标注员在相邻颗粒之间仅留有 1 像素宽的 4-连通分隔缝隙（斜对角仍可能接触）。实测显示，对 `Manual_4connected` 使用默认 8-连通提取连通域会使 6,387 颗颗粒错误合并为 4,882 颗（凭空损失 1,505 颗实例）。**统一规范**：解析手工二值掩膜提取真值实例 ID 图时，必须显式设置 `cv2.connectedComponentsWithStats(..., connectivity=4)` 或 `skimage.measure.label(..., connectivity=1)`。
4. **SEM 与 TSEM 同视野存在帧间平移漂移**  
   配对采集过程中电子束/载物台存在微小偏移（`TiO2_Masks_TSEM/Image_Registration/Transform/<id>.xml` 记录了 `TranslationModel2D` 平移参数，例如 `1908248`/`1908249` 存在约 `dx = +6.14 px, dy = -10.27 px` 的位移）。实测未配准直接叠加时，`Manual_4connected[:712]` 与 `TiO2_Masks_TSEM` 的 IoU 仅为 `0.5028`。**统一规范**：凡涉及 SEM 与 TSEM 的跨模态像素对照或特征融合，必须使用 `Image_Registration/Output/<sem_id>/` 中已配准的图像，或解析 `Transform/*.xml` 进行亚像素重采样对齐。

---

## 3. 总体技术路线与实验架构

### 3.1 端到端处理流程

```mermaid
flowchart TD
    A["原始电镜图像 (1024x768 .tif, mode=P)"] --> B["安全灰度读取 convert('L') + 解析 Tag 34118 物理标定 (7.344 nm/px)"]
    B --> C["ROI 裁剪 [0:712, :] 去除底部信息栏 + 极性统一 (TSEM 取反 255-I)"]
    C --> D["图像预处理: 背景平坦化 + 保边去噪 + 局部对比度增强"]
    D --> E["经典分割对比: 全局阈值 (Otsu/Triangle) vs 自适应阈值 (Gaussian/Sauvola) vs 边缘分割 (Canny/Sobel)"]
    E --> F["形态学清理: 孔洞填充 + 伪影与极小噪声域剔除"]
    F --> G["粘连分离对比: 标准 EDT+峰值分水岭 vs H-maxima/多尺度改进分水岭"]
    G --> H["单颗粒几何测量: Area, Perimeter, ECD, Feret_max/min, Circularity"]
    H --> I["统计导出与可视化: CSV 明细, D10/D50/D90, Span, CV, 叠加质检图"]
    G --> J["真值定量评测 (4-连通分层): IoU, F1, 计数误差, 过/欠分割率, KS 检验"]
    H --> J
    C --> K["Fiji/ImageJ 独立参考流水线 (.ijm 宏批量运行)"]
    K --> L["跨工具交叉验证与重复性评估"]
```

### 3.2 三条递进式传统实验路线

为兼顾任务书要求与双模态数据特点，设计三条结构清晰、层层递进的实验路线：

1. **路线 A — SEM 单模态标准基线（核心主线）**
   - **目标**：完全还原真实 SEM 工业检测条件，严格落实任务书要求的“背景校正 → 去噪增强 → 分割对比 → 分水岭分离 → 测量统计”。
   - **输入与真值**：以 `SEM/`（40 张）为输入，直接对齐 `Manual_4connected`（全量真值）与 `Manual_4connected_4Classes`（按可见度分层）。
   - **重点难点**：解决 SEM 边缘增亮（Edge Effect）造成的“颗粒亮边暗心”空洞问题，以及基底微弱纹理引发的假阳性碎片问题。
2. **路线 B — TSEM 单模态高对比度对照线（解耦分析线）**
   - **目标**：利用 TSEM 极性反转后极高的前景/背景信噪比，剥离阈值分割误差，专门隔离评测“距离变换 + 标记分水岭”在重度非球形团聚颗粒上的几何分离极限。
   - **输入与真值**：以 `TSEM/`（40 张）为输入（执行 `255 - I` 反转），对齐 `TiO2_Masks_TSEM` 及配准后的手工实例真值。
3. **路线 C — 配准后 TSEM + SEM 双模态互补融合（可选进阶拓展）**
   - **目标**：探索纯经典框架下的双模态信息融合潜力——以配准后的 TSEM 提取无内部空洞、抗充电干扰的干净外轮廓掩膜（`mask_fg`），再结合配准后 SEM 的表面梯度/沟壑信息构造分水岭地形或局部极大值约束，抑制团聚体内部粘连的欠分割。

---

## 4. 分阶段详细工作流程

### 阶段 0：开发环境准备与数据集划分

1. **依赖包核查与补全**  
   当前系统已安装 `numpy (2.2.6)`、`Pillow (12.2.0)`、`opencv-python (4.12.0)`、`pandas (2.3.3)`、`matplotlib (3.10.9)`；为完整支持分水岭、H-maxima、形态特征提取、匈牙利匹配与统计检验，需补装：
   - `scikit-image`（`skimage.filters`、`skimage.morphology`、`skimage.segmentation.watershed`、`skimage.feature.peak_local_max`、`skimage.measure.regionprops_table`）
   - `scipy`（`scipy.ndimage.distance_transform_edt`、`binary_fill_holes`、`scipy.optimize.linear_sum_assignment`、`scipy.stats.ks_2samp`）
   - `pyyaml`（外部化参数配置管理）
2. **数据分层划分（防止调参过拟合）**  
   尽管传统方法无需训练模型，但滤波核尺寸、阈值偏移、H-maxima 高度等超参数若在全部 40 张图上反复微调会导致评估偏乐观。建议依据 `Manual_4connected` 单图颗粒数（16–606 颗）按低/中/高团聚密度分层抽样：
   - **参数整定集（Dev Split，10 张）**：用于滤波、分割器与分水岭超参数网格搜索/消融实验。
   - **锁定测试集（Test Split，30 张）**：冻结全部参数后一次性批量跑完，报告最终无偏基准指标；同时保留全量 40 张汇总统计以便与文献对比。

---

### 阶段 1：物理尺度标定与 ROI 规范化

1. **自动元数据标定（主方法）**  
   编写解析器读取每张 `.tif` 的 Zeiss SmartSEM 私有标签（TIFF Tag `34118`），自动提取：
   - `AP_IMAGE_PIXEL_SIZE` → 经全量核查，40 张 SEM 与 40 张 TSEM 均为 `7.344 nm/px`（换算系数 $s = 0.007344\;\mu\text{m/px}$）；
   - `AP_WIDTH`（`7.520 µm`，校验 $7.520 / 1024 = 0.00734375\;\mu\text{m/px}$）；
   - `AP_MAG`（`50.00 K X`）、`DP_DETECTOR_TYPE` / `Signal A`（`InLens` / `SE2`）。
2. **比例尺像素量测交叉校验**  
   在每张图的底部信息栏右下角（例如 `200 nm` 标尺横杠）检测白线像素跨度（预期约 $200 / 7.344 \approx 27.2\;\text{px}$），验证标签标定值与图像显示标尺一致，并将所有图像的标定记录导出至 `calibration_manifest.csv` 保证全程可追溯。
3. **ROI 裁切与极性标准化**  
   - 使用 `Image.open(path).convert('L')` 读取原图；
   - 统一裁取有效成像区 `roi = img[:712, :]`（当需要与 `Manual_2Classes` / `Manual_4Classes` 对齐时，评估阶段再裁取 `[:704, :]`）；
   - 对 TSEM 图像执行灰度反转 `roi = 255 - roi`，使两条路线统一为“**亮前景颗粒、暗背景**”的数据规范。

---

### 阶段 2：图像预处理（背景校正、去噪与对比度增强）

1. **背景不均匀校正（Background Flattening）**  
   - **SEM 路线**：电镜图像常存在微弱充电效应引起的低频亮度漂移与基底纹理。采用大半径滚动球（Rolling Ball，半径大于最大单颗粒半径，建议 `r = 45–60 px`，对应 `330–440 nm`）或大结构元灰度形态学白顶帽（White Top-Hat，如椭圆结构元半径 `45 px`）或大尺度高斯背景估计减除（`I_corr = clip(I - G_sigma(I), 0, 255)`，`sigma = 40–60`）。
   - **TSEM 路线**：反转后背景整体平坦，可仅做轻度大尺度背景扣除消除边缘暗角。
2. **保边去噪（Edge-Preserving Denoising）**  
   - 优先对比**中值滤波**（`k = 3` 或 `5`，有效抑制电镜散粒/椒盐脉冲噪声）、**双边滤波**（`d = 5–7, sigmaColor = 25–40, sigmaSpace = 5`，参考 Zhong et al., 2025 论文方案，在平滑颗粒表面微纹理的同时保留颗粒间凹槽与外部轮廓锐度）以及**非局部均值去噪（NLM）**。
   - 避免直接使用大核高斯模糊，防止相邻纳米/亚微米颗粒间的细窄缝隙被涂抹弥合。
3. **局部对比度增强（Contrast Enhancement）**  
   - 对背景校正并去噪后的 SEM 图像，测试**有限对比度自适应直方图均衡（CLAHE）**（如 `clipLimit = 1.5–2.5`, `tileGridSize = (8, 8)`）或分位数线性拉伸（`1%–99.5%`）。需严格限制 `clipLimit`，防止过度放大背景炭膜/基底上的微弱污渍点。
4. **中间态质检输出**：在 Dev 集上保存每步灰度直方图、前景/背景对比度比值（CNR）与剖面线灰度曲线，确认预处理提升了颗粒-背景分离度且未引入明显边缘振铃伪影。

---

### 阶段 3：分割方法系统对比（任务书核心必做）

在统一的预处理图像上，并行实现并定量对比三类经典分割方法（对应任务书“Otsu、自适应阈值和/或基于边缘的分割方法对比”）：

1. **全局阈值分割**
   - **Otsu 阈值法**：最大化类间方差，作为标准无参基线。
   - **补充对照（Triangle / Yen 阈值）**：针对颗粒稀疏图像（实测单图颗粒最少仅 14–16 颗，前景占空比 < 5%），标准 Otsu 易受双峰极不均衡影响而偏高或漏检暗颗粒，增设 Triangle 与 Yen 作为单峰偏态直方图基线对照。
2. **自适应局部阈值分割**
   - **OpenCV Gaussian 自适应阈值**（`blockSize ∈ {31, 51, 71}`, `C ∈ {-5, -8, -12}`）与 **Sauvola / Niblack 局部阈值**（`skimage.filters.threshold_sauvola`，参数 `window_size`, `k`）。
   - **重点关注**：SEM 亮边暗心颗粒在过大或过小窗口下容易产生颗粒中心空洞或背景斑点误检，需在 Dev 集上对比不同 `blockSize` 对像素级 Recall 与背景假阳性的平衡。
3. **基于边缘的分割方法**
   - **Canny / Sobel 梯度幅值分割**：先计算 Sobel 梯度幅值或双阈值 Canny 边缘，再经形态学闭运算（`closing`）连接微弱断边，随后调用孔洞填充（`binary_fill_holes`）获得实心前景区域，最后辅以小连通域剔除。
   - **重点分析**：SEM 的二次电子边缘效应使颗粒外周呈高梯度亮环，基于边缘的方法对轮廓定位可能更准确，但团聚体内部断边或基底纹理易导致孔洞填充失败，需定量对比其与阈值法的 IoU 差距。

**阶段输出**：在 Dev 集上汇总各方法的像素级 `IoU`、`Dice`、`Precision`、`Recall`，选定路线 A（SEM）与路线 B（TSEM）各自最优的前景二值掩膜生成方案。

---

### 阶段 4：形态学清理与粘连颗粒分离

#### 4.1 形态学清理（Artifact Removal & Hole Filling）

1. **孔洞填充**：对前景二值掩膜执行 `scipy.ndimage.binary_fill_holes`（或面积受限的孔洞填充，仅填充面积小于典型颗粒的内部孔洞，避免把环形团聚体中间的真实背景孔隙填死！*注：此点在重度团聚 TiO₂ 中极为关键，建议对比“全填充”与“面积阈值闭孔，如 `hole_area <= 150 px`”两种策略*）。
2. **噪声与毛刺清理**：执行小结构元开运算（如 `disk(1)` 或 `3×3` 十字核，慎用大核以免断开小颗粒或合并窄缝）及最小面积过滤（如剔除 `area < 10 px` 的孤立单/双像素噪点；需参考 `Manual_4connected` 与 `2Classes` 尺度下限合理设置）。

#### 4.2 粘连分离算法对比（经典基线 vs 文献改进）

1. **经典基线：欧氏距离变换（EDT）+ 局部极大值标记分水岭**
   - 计算二值前景的欧氏距离图 $D = \text{EDT}(\text{fg})$；
   - 对 $D$ 施加轻微高斯平滑（$\sigma \in [1.0, 2.0]$）抑制边界锯齿带来的虚假局部极大值；
   - 使用 `peak_local_max(D_smooth, min_distance=d_min, labels=fg)` 提取前景标记点（结合中位 ECD 约 `28 px`，`d_min` 建议在 `8–16 px` 扫描）；
   - 将标记膨胀或直接作为种子，在 `-D_smooth` 地形上运行 `skimage.segmentation.watershed(-D_smooth, markers, mask=fg, watershed_line=True)`（启用分水岭脊线 `watershed_line=True` 以确保生成 4-连通或清晰的 1 像素分割线）。
2. **改进分水岭方案（借鉴指定参考文献 [1] Zhong et al., 2025）**
   - **H-maxima 标记控制分水岭**：采用 `skimage.morphology.h_maxima(D_smooth, h)` 替代简单的 `min_distance` 抑制，消除距离图上的浅层噪声峰值，缓解非球形拉长 $\text{TiO}_2$ 颗粒被过度切分（Over-segmentation）成两半的问题。
   - **梯度/强度融合势场分水岭（SEM 专用探索）**：针对 SEM 中表面存在明暗沟壑的堆叠颗粒，构造融合地形 $T = -\alpha \tilde{D} + (1-\alpha)\tilde{G}$ 或利用内部暗沟增强局部极小值约束，检验是否能改善“等宽棒状或重叠颗粒仅靠纯几何距离无法切开”的难题。
3. **边界截断颗粒处理策略**
   - 标记触碰图像上、左、右及有效底边（`row == 711` 或 `703`）的颗粒属性 `is_border_touching = True`。
   - **双口径输出**：颗粒计数与实例分割评测保留全部颗粒（与手工掩膜统计口径一致）；粒径分布与圆度统计同时导出“全颗粒”与“剔除边界截断颗粒（Exclude Border）”两份结果，避免截断误差污染形态分布。

---

### 阶段 5：单颗粒几何特征测量

对分水岭输出的实例标签图（`label_map`，背景为 `0`，颗粒编号为 `1, 2, ..., K`），在 `connectivity=4`（或分水岭已含 `watershed_line` 隔离）规范下逐颗粒计算任务书指定的 5 项核心指标。设像素边长为 $s = 0.007344\;\mu\text{m/px}$（即 `7.344 nm/px`）：

| 指标 | 数学定义与物理换算 | Python 实现方式与交叉验证注意事项 |
| :--- | :--- | :--- |
| **面积（Area）** | $A_{\text{px}} = \sum_{(r,c)\in\Omega_i} 1$，$A = A_{\text{px}} \cdot s^2\;(\mu\text{m}^2)$ | `regionprops` 的 `area` 属性 |
| **周长（Perimeter）** | $P = P_{\text{px}} \cdot s\;(\mu\text{m})$ | `regionprops` 的 `perimeter`（Crofton 估算）或 `perimeter_crofton`；与 Fiji 交叉验证时需注意 Fiji 默认使用“边界像素链码近似（垂直/水平=1，对角=$\sqrt{2}$）”，跨工具比较应统一采用标准链码/多边形轮廓周长或明确记录公式差异 |
| **等效圆直径（ECD）** | $D_{\text{eq}} = 2\sqrt{\frac{A}{\pi}} = 2\sqrt{\frac{A_{\text{px}}}{\pi}} \cdot s\;(\mu\text{m})$ | 直接由物理面积导出，或先算像素直径再乘 $s$ |
| **Feret 直径（卡尺直径）** | $D_{\text{Feret,max}} = \max_{\theta \in [0,\pi)} \left(\max_{p\in\Omega_i} p\cdot u_\theta - \min_{p\in\Omega_i} p\cdot u_\theta\right)$ | 通过单颗粒外部轮廓或凸包（`ConvexHull`）顶点计算全角度投影极差，同时输出最大卡尺直径 `feret_max`、最小卡尺直径 `feret_min` 及纵横比 $AR = D_{\text{Feret,max}} / D_{\text{Feret,min}}$ |
| **圆度（Circularity）** | $C = \frac{4\pi A}{P^2} \in (0, 1]$ | 对极小离散颗粒（如面积 `< 15 px`）由于离散网格周长低估，可能出现 $C > 1.0$；工程上需对圆度统计设定最小有效像素过滤或记录 `clip(C, 0, 1)` 处理策略 |

**数据追溯要求**：每张图导出 `particles_<image_id>.csv`，全数据集汇总为 `all_particles.csv`，至少包含字段：`image_id, modality, particle_id, area_px, area_um2, area_nm2, perimeter_um, ecd_um, ecd_nm, feret_max_nm, feret_min_nm, aspect_ratio, circularity, centroid_x, centroid_y, bbox_y1, bbox_x1, bbox_y2, bbox_x2, is_border`。确保任意一行数据均可通过 `particle_id` 与质心坐标回溯至原图叠加可视化结果。

---

### 阶段 6：统计分析与科学可视化

1. **群体统计指标汇总（参考 `02-颗粒检测参考资料.pdf`）**  
   分别按单张图像及全数据集汇总统计（以纳米 `nm` 与微米 `µm` 双单位呈现，主表推荐用 `nm` 保持数字直观性并附 `µm` 换算）：
   - 颗粒总计数 $N$ 与单图平均颗粒密度（颗/$\mu\text{m}^2$）；
   - 算术均值 $\mu$、标准差 $\sigma$、变异系数 $\text{CV} = \sigma / \mu$；
   - 累计粒径分布特征值：$D_{10}$（第 10 百分位）、$D_{50}$（中位径）、$D_{90}$（第 90 百分位）；
   - 分布跨度（Span）：$\text{Span} = (D_{90} - D_{10}) / D_{50}$；
   - 分布拟合：尝试对数正态分布（Log-normal）拟合以表征团聚粉末常见偏态粒径分布。
2. **标准可视化图表清单**
   - **流水线分步对比图**（6 联图）：原始 ROI → 背景校正+去噪 → 最佳前景掩膜 → 距离变换热力图 + 种子点 → 分水岭实例伪彩图 → 真实轮廓叠加对比图（Pred 轮廓 vs GT 轮廓）。
   - **实例编号可追溯质检图**：在原图上绘制细轮廓线并在质心处标注 `particle_id`，供人工抽查逐颗核对。
   - **粒径分布对比图**：频率直方图 + 累计百分比曲线（CDF），同图叠加 **自动算法曲线 vs 人工真值曲线 vs Fiji 参考曲线**，标出 $D_{10}/D_{50}/D_{90}$ 竖线。
   - **形态相关性散点图 / 箱线图**：`ECD vs Circularity` 与 `ECD vs Aspect Ratio` 分布图，分析不同尺寸区间颗粒的球形度差异。

---

### 阶段 7：多维度定量验证体系

严格按照任务书要求的三个性能衡量指标（计数准确性、粒径测量误差、重复性）设计闭环评测。

#### 7.1 与人工真值的定量对比（Pixel + Instance + Distribution 三层评测）

1. **像素级语义评测**（评估前景分割质量）：
   - `Pixel IoU`、`Dice (F1)`、`Pixel Precision`、`Pixel Recall`。
2. **实例级匹配评测**（评估计数与粘连分离质量）：
   - 构造预测实例集 $\{\hat{M}_j\}$ 与真值实例集 $\{M_i\}$ 的交并比矩阵 $\text{IoU}_{i,j}$；
   - 使用 **Hungarian 算法**（`linear_sum_assignment`）在 $\text{IoU} \ge 0.5$ 阈值下做一对一最优匹配，计算：
     - 实例级 `Precision`、`Recall`、`F1`、全景质量 `PQ`（可选）；
     - **计数误差**：每图绝对计数误差 $|\hat{N}_k - N_k|$、平均绝对百分比误差 $\text{MAPE}_{\text{count}}$、整体计数偏差率 $(\sum \hat{N}_k - \sum N_k)/\sum N_k$；
     - **过分割率（Over-segmentation Rate）** 与 **欠分割率（Under-segmentation Rate）**：统计“单个真值颗粒被多个面积重叠 $>20\%$ 的预测颗粒切碎”的比例，以及“单个预测颗粒同时覆盖多个真值颗粒（每个重叠比例 $>20\%$）”的比例，准确定位分水岭调参方向。
3. **粒径测量误差评测**（评估几何测量保真度）：
   - **配对实例误差**（针对一对一匹配成功的颗粒）：计算 $D_{\text{eq}}$、$D_{\text{Feret,max}}$、Area 与 Circularity 的 MAE、MAPE、RMSE 与决定系数 $R^2$（Bland-Altman 散点图检验系统偏倚）；
   - **群体分布误差**（针对全样本集合，即使存在漏检/过分割也能评价最终统计结果）：计算 $D_{10}/D_{50}/D_{90}$ 的相对误差，以及**两样本 Kolmogorov-Smirnov（KS）检验**统计量 $D_{\text{KS}}$ 与 $p$ 值（判断自动测得的粒径分布与真值分布是否无显著统计学差异）。
4. **遮挡分层剖析（利用 `Manual_4connected_4Classes` 特色真值）**  
   在 `[0:704, :]` 裁剪口径下，分别统计绿色（完全可见，3,273 颗）、蓝色（部分遮挡，829 颗）、红色（重度遮挡碎片，2,079 颗）三类真值颗粒的实例召回率（Recall）与面积/粒径误差，**用定量数据回答“传统方法在无遮挡主颗粒上表现如何、在重度堆叠处失效到什么程度”**。

#### 7.2 与 ImageJ / Fiji 独立参考工具交叉验证

利用项目自带的 `Fiji/fiji-windows-x64.exe`（参考 [2] Schindelin et al., 2012），选取代表性测试子集（建议从 30 张 Test 集中按低/中/高颗粒密度分层抽取 **6–10 张**图像），编写标准化无头运行宏脚本（Headless Macro `.ijm`）：

1. **Fiji 标准处理宏流程**：
   - 打开图像 → `Make Substack / Rectangle [0, 0, 1024, 704]`（或 `712`）裁除信息栏 → （若为 TSEM 执行 `Invert`）；
   - `run("Set Scale...", "distance=1024 known=7.520 pixel=1 unit=um");`；
   - `run("Subtract Background...", "rolling=50");`；
   - `setAutoThreshold("Otsu dark");` → `setOption("BlackBackground", true);` → `run("Convert to Mask");`；
   - `run("Fill Holes");` → `run("Watershed");`；
   - `run("Set Measurements...", "area perimeter feret's shape centroid redirect=None decimal=4");`；
   - `run("Analyze Particles...", "size=0.0005-Infinity display clear include summarize");` → 导出 `fiji_particles.csv` 与 `fiji_summary.csv`。
2. **交叉验证比对项**：
   - **同质对比**：对比 Python 标准基线（Otsu + 经典 EDT 分水岭）与 Fiji `Otsu + Watershed` 在同一子集上的颗粒计数相关性、总面积偏差、单颗粒 `ECD` 与 `Feret` 一致性（验证 Python 标定与几何计算无代码 Bug）；
   - **对比提升**：对比 Python 改进分水岭方案（如 H-maxima）相对 Fiji 默认 `Watershed` 是否能有效降低非球形颗粒的过分割率。

#### 7.3 重复性（Repeatability）评估

1. **确定性复现测试**：同一份代码与配置在相同测试集上连续独立运行 3 次，验证输出颗粒数与每颗几何参数完全一致（方差为 `0`）。
2. **参数敏感性与稳定性测试**：对关键超参数（如双边滤波空间核、背景扣除半径、H-maxima 阈值 $h$）施加 $\pm 10\%$ 微小扰动，计算全测试集颗粒数与 $D_{50}$ 的相对变化率及变异系数（CV），确认算法不存在“参数稍动结果剧烈跳变”的脆弱性。
3. **跨批次 / 跨模态一致性**：对比 40 张图随机分折（Split-half）之间的粒径分布稳定性，以及同视野 SEM 与 TSEM 在路线 A 与路线 B 下测得的主颗粒 $D_{50}$ 一致性。

---

## 5. 推荐工程目录结构与模块化设计

为保证实验可复现性及向后续深度学习对比的平滑扩展，建议在项目根目录下建立如下清晰结构（不改动 `dataset/` 原始数据目录）：

```text
e:\ParticleRecog\
├── configs/
│   ├── bam_sem_baseline.yaml         # 路线 A 参数配置（裁剪、滤波、分割器、分水岭参数）
│   └── bam_tsem_baseline.yaml        # 路线 B 参数配置
├── src/
│   ├── __init__.py
│   ├── io_calibration.py             # 安全灰度读取 (mode='P'->'L')、Tag 34118 解析、比例尺验证、ROI 裁剪
│   ├── registration.py               # 解析 Image_Registration/Transform/*.xml 执行 SEM-TSEM 对齐
│   ├── preprocess.py                 # 极性反转、Rolling-Ball/Top-Hat 背景校正、双边/中值去噪、CLAHE
│   ├── segmenters.py                 # 统一接口：Otsu / Triangle / Adaptive / Sauvola / Edge-Canny
│   ├── watershed_sep.py              # 形态学清理、标准 EDT 分水岭、H-maxima 分水岭、边界标记
│   ├── geometry.py                   # 单颗粒 5 项必算指标（Area, Perimeter, ECD, Feret, Circularity）
│   ├── evaluation.py                 # 4-连通 GT 解析、Hungarian 匹配、过/欠分割率、4Classes 分层评估、KS 检验
│   └── visualization.py              # 6 联对比图、带 ID 叠加质检图、CDF/直方图与散点图绘制
├── scripts/
│   ├── build_manifest.py             # 生成 40 对图像标定清单与 Dev/Test 分层划分表
│   ├── run_ablation.py               # 在 Dev 集运行分割器与分水岭消融对比
│   ├── run_pipeline.py               # 在冻结配置下批量跑通全量/Test 集并导出 CSV 与图表
│   └── compare_with_fiji.py          # 解析 Fiji 导出 CSV 并生成交叉验证报告
├── fiji_macros/
│   └── bam_tio2_reference.ijm        # 可无头命令行执行的 Fiji 参考批处理宏
└── outputs/
    ├── manifest/                     # calibration_manifest.csv, split_40.csv
    ├── tables/                       # all_particles.csv, per_image_metrics.csv, ablation_summary.csv
    ├── figures/                      # 分步质检图、叠加轮廓图、分布对比图
    └── fiji_validation/              # Fiji 导出结果及交叉核验表
```

---

## 6. 实施里程碑与预期难点应对

### 6.1 推进 Checklist

- [ ] **Step 1 — 环境与数据基建**：安装 `scikit-image`、`scipy`、`pyyaml`；运行 `build_manifest.py` 校验 40 对图像、Tag `34118` 标定及 `4-连通` 真值实例统计，输出 `calibration_manifest.csv` 与 `10/30` 分层划分。
- [ ] **Step 2 — 单图端到端原型**：选取低/中/高密度各 1 张代表图（如 `1908248`），跑通路线 A（SEM）与路线 B（TSEM）全流程，核对每一步可视化效果及 5 项几何指标物理量纲无误。
- [ ] **Step 3 — Dev 集消融对比**：在 10 张 Dev 集上系统对比 Otsu / Triangle / 自适应阈值 / 边缘分割，以及标准 EDT 分水岭 vs H-maxima 改进分水岭，锁定最优经典基线参数。
- [ ] **Step 4 — Test 集锁定评测与 4 类分层诊断**：在 30 张 Test 集运行冻结基线，输出全量指标表、4Classes 分层召回率及粒径分布 KS 检验结果。
- [ ] **Step 5 — Fiji 独立验证与重复性测试**：通过 `Fiji` 宏处理 6–10 张代表图并运行 `compare_with_fiji.py` 完成交叉验证，补充参数 ±10% 扰动重复性实验。
- [ ] **Step 6 — 阶段汇总与后续衔接**：整理基线定量数据写入双周汇报 / 论文基线章节，以“传统方法在重度遮挡与非球形拉长颗粒上的定量瓶颈”自然引出后续深度学习（如 UNet++ / YOLOv8-seg / Cellpose / SAM3）对比方案。

### 6.2 预期技术难点与应对预案

| 预期难点 | 机理分析 | 工程应对与论文分析策略 |
| :--- | :--- | :--- |
| **SEM 颗粒“亮边暗心”导致空洞与假碎片** | InLens 探测器的边缘二次电子产额高，大颗粒中心偏暗易低于全局阈值 | 预处理加入适度白顶帽背景扣除；分割阶段对比 Sauvola 与边缘法；后处理采用**面积受限孔洞填充**（仅填充闭合颗粒内部小空洞，保留团聚体间真实间隙） |
| **非球形/拉长 TiO₂ 颗粒过分割** | 棒状或哑铃状单颗粒的距离图存在多个局部极大值，标准 EDT 分水岭易将其拦腰切断 | 引入 **H-maxima 标记抑制**与适当 `min_distance`；必要时结合方向性或凹点检测（参考 `Zhong2025/Harris_watershed` 思路）过滤非凹颈切分 |
| **重度堆叠区域（Red/Blue 类）欠分割** | 上下堆叠或紧密融合的颗粒在 TSEM 中亮度一致、无明显几何凹颈，纯强度与距离图无法感知内部边界 | 路线 C 尝试融合配准 SEM 梯度势场辅助切分；同时利用 `4Classes` 分层指标在论文中**客观定量揭示传统基线的能力上限**（Green 高召回 vs Red 低召回），直接支撑后续深度学习研究的必要性 |
