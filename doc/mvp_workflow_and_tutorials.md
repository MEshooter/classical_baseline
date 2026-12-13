# 传统图像处理基线（SEM-Only 最小可运行版本 MVP）

> **目录定位**：本目录（`classical_baseline/`）为毕业设计项目 **ParticleRecog** 的传统方法独立工作区，仅读取总目录下的原始数据集（`../dataset/01_Particle_SEM/Ruhle2021_BAM_TiO2_Agglomerates/`），不改动原始数据与其他模块。  
> **完整版归档**：若后续需要扩展 TSEM 双模态对比、SEM-TSEM 图像配准、10/30 分层消融及 `4Classes` 遮挡剖析，请查阅 [full_workflow_reference.md](full_workflow_reference.md)。

---

## 1. 范围裁剪：MVP 先做什么，暂不做什么

为了让你在一周内亲手跑通第一版可运行的传统方法基线，本阶段对流程做如下裁剪：

| 类别 | ✅ MVP 阶段必做（最小可运行闭环） | ⏸️ 暂不做（留作后续迭代扩展） |
| :--- | :--- | :--- |
| **数据范围** | 仅使用 **40 张 SEM 原图**（`SEM/1908248.tif`–`1908326.tif`） | 暂不处理 TSEM 模态，不做 SEM-TSEM 图像配准与双模态融合 |
| **标定与裁剪** | 统一标定 `7.344 nm/px`（`0.007344 µm/px`），裁取 `[0:704, :]` | 暂不单独区分 `712` 与 `704` 两套裁剪评估 |
| **预处理** | 1 套稳定组合：大核顶帽/高斯背景减除 + 中值或双边滤波 | 暂不做多种滤波核的网格搜索与对比 |
| **分割方法** | **先用 Otsu 跑通全链路**；跑通后补 1 个自适应阈值 + 1 个 Canny 边缘对照 | 暂不做 Sauvola/Triangle/Yen 全套消融 |
| **粘连分离** | 孔洞填充 + 小噪点剔除 + **EDT 距离变换 + 局部极大值分水岭** | 暂不做梯度融合势场分水岭与凹点检测切分 |
| **计量与验证** | 计算 5 项必算指标，对比 `Manual_4connected` 计数与粒径分布，并用 Fiji 抽查 3–5 张图 | 暂不做 10/30 数据集切分、参数 ±10% 敏感性测试、4Classes 分层剖析 |

---

## 2. 建议文件结构（轻量动手骨架）

建议亲自在本目录下按功能拆分成 5 个简洁脚本 + 1 个 Fiji 验证宏，先单图调试，再批量运行：

```text
e:\ParticleRecog\classical_baseline\
├── README.md                        # 简洁英文 README
├── README_zh.md                     # 简洁中文 README
├── requirements.txt                 # Python 依赖清单
├── .gitignore                       # Git 忽略规则（data/、outputs/ 等）
├── data/                            # 工作数据副本（不纳入 Git 追踪）
├── doc/
│   ├── mvp_workflow_and_tutorials.md # 本文档（MVP 流程与教程文献指南）
│   └── full_workflow_reference.md    # 完整版双模态技术方案（备用参考）
├── fiji_macros/
│   ├── bam_tio2_sem.ijm             # TiO2 SEM 参考批处理宏
│   └── decost_synthetic_powder.ijm  # DeCost 合成粉末参考宏
├── step1_preprocess.py              # 读图、裁切 [0:704, :]、物理标定、背景校正与去噪
├── step2_segment_watershed.py       # 阈值/边缘分割、孔洞填充、去噪点、距离变换分水岭
├── step3_measure_stats.py           # 计算几何指标、导出 CSV、绘制叠加图与直方图
├── step4_evaluate.py                # 对比 4-连通手工真值（计数误差、IoU/F1、D50 误差）
├── run_mvp.py                       # 一键串联（支持 --single 单图调试 与 --all 跑完 40 张）
└── outputs/                         # 运行产物（中间图、overlay、CSV 表格）
```

> **环境准备提示**：依赖已统一整理在 `requirements.txt` 中，动手写代码前请先执行：
> ```powershell
> pip install -r requirements.txt
> ```

---

## 3. 上手前必看的 3 个 SEM 数据坑点

动手写第一行读图代码前，先避开这 3 个实测已验证的坑：

1. **原图是调色板 TIFF（`mode='P'`），不要直接 `np.array(Image.open(p))`**  
   直接转数组会得到调色板索引而不是真实灰度。**正确写法**：使用 `Image.open(p).convert('L')` 或 `cv2.imread(p, cv2.IMREAD_GRAYSCALE)`（二者读出的矩阵完全一致）。
2. **统一裁切顶部 `[0:704, :]`**  
   原图尺寸为 `1024 × 768`，底部 `712–767` 行是黑色电镜信息栏；同时裁到 `704` 行不仅彻底去掉了信息栏，还能直接与 `Manual_2Classes` / `Manual_4Classes` 的高度对齐。评估时真值掩膜 `Manual_4connected/*_m.tif` 也同步裁取 `[:704, :]`。
3. **解析真值掩膜必须用 4-连通**  
   手工标注只在相邻颗粒之间留了 1 像素宽的 4-连通缝隙（对角线可能仍相连）。提取 `TiO2_Masks_Manual_4connected` 中的单颗粒真值时，必须指定 `connectivity=4`（OpenCV `cv2.connectedComponents(..., connectivity=4)` 或 skimage `label(..., connectivity=1)`），否则默认 8-连通会把本应分开的颗粒合并（40 张图会从 6,387 颗错并成 4,882 颗）。

---

## 4. SEM-Only 最小可运行版本（MVP）6 步流程

```mermaid
flowchart TD
    S1["Step 1: 安全读图 convert('L') + 裁切 [0:704, :] + 设定 7.344 nm/px"] --> S2["Step 2: 背景平坦化 (Top-Hat/大核高斯) + 保边去噪 (中值/双边滤波)"]
    S2 --> S3["Step 3: 二值分割 (先跑通 Otsu, 再补自适应阈值与 Canny 对照)"]
    S3 --> S4["Step 4: 形态学清理 (小孔洞填充 + 去噪点) + EDT 距离变换分水岭"]
    S4 --> S5["Step 5: 5 项单颗粒测量 (Area, Perimeter, ECD, Feret, Circularity) + CSV/画图"]
    S5 --> S6["Step 6: 对照 Manual_4connected 真值评测 + Fiji 抽查 3-5 张图交叉验证"]
```

### Step 1：安全读图、ROI 裁切与标定（`step1_preprocess.py`）
- **输入**：`../dataset/01_Particle_SEM/Ruhle2021_BAM_TiO2_Agglomerates/Electron Microscopy Images/SEM/1908248.tif` 等 40 张原图。
- **操作**：用 `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` 读入后取 `roi = img[:704, :]`；设定像素尺度常量 `PIXEL_SIZE_NM = 7.344`（即 `PIXEL_SIZE_UM = 0.007344`，已从全量 TIFF 标签核验全部 40 张均为 `50.00 K X`、`Width = 7.520 µm`）。
- **输出**：`704 × 1024` 的 `uint8` 灰度图与物理换算系数。

### Step 2：背景校正与保边去噪（`step1_preprocess.py`）
- **核心思路**：SEM 背景存在轻微亮暗漂移与基底纹理，颗粒边缘较锐利，不能用大核高斯直接糊掉颗粒缝隙。
- **推荐组合（先跑通这一套）**：
  1. **背景减除**：用大核白顶帽 `cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, kernel_r45)` 或大半径高斯估计减除 `cv2.subtract(roi, cv2.GaussianBlur(roi, (0, 0), 45))`；
  2. **保边去噪**：`cv2.medianBlur(corr, 3)` 或 `cv2.bilateralFilter(corr, d=5, sigmaColor=30, sigmaSpace=5)`。
- **质检**：保存对比图，肉眼确认颗粒依然清晰且背景亮度更均匀。

### Step 3：二值分割（`step2_segment_watershed.py`）
- **MVP 第一步（先跑通）**：直接上全局 Otsu：`_, fg = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`。
- **MVP 第二步（补齐任务书对比要求）**：在函数里加一个方法切换参数，对照实现：
  - **自适应局部阈值**：`cv2.adaptiveThreshold(..., cv2.ADAPTIVE_THRESH_GAUSSIAN_C, ...)`；
  - **基于边缘的分割**：`cv2.Canny` + 闭运算 `MORPH_CLOSE` + 孔洞填充。

### Step 4：形态学清理与距离变换分水岭（`step2_segment_watershed.py`）
- **形态学清理**：
  1. SEM 颗粒常有“亮边暗心”，阈值分割后颗粒中间容易出现黑洞，先用 `scipy.ndimage.binary_fill_holes`（或 `skimage.morphology.remove_small_holes(fg, area_threshold=150)`，只填小孔不填环形团聚大空隙）；
  2. 用 `skimage.morphology.remove_small_objects(fg, min_size=15)` 剔除背景极小噪点。
- **粘连分离（经典距离变换 + 分水岭）**：
  1. 计算前景到背景的欧氏距离图：`dist = scipy.ndimage.distance_transform_edt(fg)`；
  2. 轻微平滑距离图防止锯齿产生伪峰：`dist_s = cv2.GaussianBlur(dist.astype('float32'), (0, 0), 1.5)`；
  3. 找局部极大值作为每颗颗粒的种子点：`coords = skimage.feature.peak_local_max(dist_s, min_distance=10, labels=fg)`（本数据集主颗粒中位直径约 `28 px`，`min_distance` 可从 `8–14` 试起）；
  4. 生成标记图并分水岭：`markers = label(marker_mask)` → `labels = skimage.segmentation.watershed(-dist_s, markers, mask=fg, watershed_line=True)`。
- **输出**：整数实例标签图 `labels`（`0` 为背景，`1, 2, ..., N` 为独立颗粒 ID）。

### Step 5：单颗粒几何测量与可视化（`step3_measure_stats.py`）
- **逐颗粒计算（调用 `skimage.measure.regionprops`）**：
  - 面积：$A_{\mu\text{m}^2} = \text{area} \times s^2$
  - 周长：$P_{\mu\text{m}} = \text{perimeter} \times s$
  - 等效圆直径：$D_{\text{eq}} = \text{equivalent\_diameter\_area} \times s$（或 $2\sqrt{A/\pi}$）
  - 最大 Feret 直径：$D_{\text{Feret,max}} = \text{feret\_diameter\_max} \times s$
  - 圆度：$C = 4\pi A / P^2$（可用像素值直接算）
- **导出与画图**：
  - 导出每张图颗粒表及全量汇总表 `outputs/all_particles.csv`（保留 `image_id, particle_id, centroid_x, centroid_y` 便于追溯）；
  - 计算全局计数、均值、标准差、$D_{10}/D_{50}/D_{90}$；
  - 画出两张核心图：① 原图上叠加预测轮廓与颗粒编号的质检图；② 粒径（ECD，单位 `nm`）直方图 + 累计分布曲线。

### Step 6：最小定量验证（`step4_evaluate.py` + Fiji 抽查）
- **对照人工真值（`TiO2_Masks_Manual_4connected/*_m.tif` 裁 `[:704, :]` 后用 `connectivity=4` 提取实例）**：
  1. **像素分割精度**：整张图前景的 `Pixel IoU` 与 `Dice`；
  2. **计数准确性**：每张图预测颗粒数 $\hat{N}$ vs 真值颗粒数 $N$，计算平均计数绝对误差与百分比误差；
  3. **实例级检出率（简化版）**：对每对 `(GT_i, Pred_j)` 算 IoU，统计 `IoU >= 0.5` 成功匹配的颗粒数，算出 `Precision`、`Recall`、`F1`；
  4. **粒径分布一致性**：对比预测与真值全体颗粒的 $D_{10}$、$D_{50}$、$D_{90}$ 相对误差。
- **Fiji 独立交叉验证（3–5 张代表图）**：
  用根目录 `Fiji/fiji-windows-x64.exe` 跑同一套基础流程（Crop `704` → Set Scale `1024 px = 7.520 µm` → Subtract Background → Otsu → Fill Holes → Watershed → Analyze Particles），把 Fiji 导出的 CSV 与 Python 的 `all_particles.csv` 对照，确认面积与 Feret 直径数值量纲一致、没有代码级计算错误。

---

## 5. 新手学习指南：推荐教程、必读文献与 7 天实操路线

### 5.1 第 1 天先用 Fiji 建立直观感受（强烈推荐，零代码）

在写 Python 之前，先用项目自带的 [fiji-windows-x64.exe](file:///e:/ParticleRecog/Fiji/fiji-windows-x64.exe) 手动点一遍流程，10 分钟就能彻底理解任务书里每个名词的含义：

1. 打开软件后拖入一张 SEM 图（如 `1908248.tif`）；
2. 框选上方 `[0, 0, 1024, 704]` → `Image > Crop`（裁去信息栏）；
3. `Analyze > Set Scale...`：填 `Distance in pixels = 1024`，`Known distance = 7.520`，`Unit = um`；
4. `Process > Subtract Background...`（Rolling ball radius = 50）；
5. `Image > Adjust > Threshold...` 选 `Otsu` → `Apply`；
6. `Process > Binary > Fill Holes`，再点 `Process > Binary > Watershed`（亲眼看到白色粘连颗粒被切开的过程）；
7. `Analyze > Analyze Particles...`（在 `Analyze > Set Measurements...` 勾选 Area, Perimeter, Feret's diameter, Shape descriptors），即可看到自动标号图与统计表。

- **配套官方教程**：ImageJ Official *Particle Analysis* Guide（https://imagej.net/imaging/particle-analysis）

### 5.2 代码实操必查的 2 个官方文档

写脚本时无需死记 API，按步骤对照下面两个官方教程即可：

1. **OpenCV-Python 官方图像处理教程**  
   网址：https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html  
   *重点看这 5 节*：
   - *Smoothing Images*（中值滤波、双边滤波）
   - *Morphological Transformations*（顶帽运算、开闭运算）
   - *Image Thresholding*（Otsu 与自适应阈值）
   - *Canny Edge Detection*（边缘检测）
   - *Image Segmentation with Watershed Algorithm*（分水岭概念演示）
2. **scikit-image 官方示例库**  
   网址：https://scikit-image.org/docs/stable/auto_examples/  
   *重点看这 3 类示例*：
   - *Watershed segmentation*（`distance_transform_edt` + `peak_local_max` + `watershed` 标准写法，**直接对应 Step 4**）
   - *Measure region properties*（`regionprops` / `regionprops_table` 提取面积、周长、等效直径、Feret 直径，**直接对应 Step 5**）
   - *Thresholding*（尤其是 `try_all_threshold`，一眼对比 Otsu / Triangle / Yen 在你图上的效果）

### 5.3 概念速查教材（只需按章节翻阅）

- **Rafael C. Gonzalez & Richard E. Woods, *Digital Image Processing*（《数字图像处理》，中译本第 4 版）**  
  不需要从头啃书，遇到原理写进论文时重点翻看这三章：
  - 第 3 章（直方图与空间滤波基础）
  - 第 9 章（形态学图像处理：腐蚀、膨胀、开闭运算、顶帽变换、孔洞填充）
  - 第 10 章（图像分割：Canny 边缘、Otsu 全局阈值、局部阈值、分水岭变换）

### 5.4 本项目必读文献与本地资料

| 类型 | 文献 / 资料 | 重点看什么 | 获取位置 |
| :--- | :--- | :--- | :--- |
| **数据集原论文** | Rühle et al., *Scientific Reports*, 11, 4942, 2021 | 看第 2–3 节：了解 TiO₂ 样品、SEM/TSEM 拍摄参数、4-连通标注规则与 4 类遮挡分级定义（神经网络部分 MVP 阶段可先略过） | https://doi.org/10.1038/s41598-021-84287-6 |
| **任务书文献 [1]** | Zhong et al., *Comput. Mater. Sci.*, 246, 113401, 2025 | 经典方法改进范例：双边滤波 + Otsu + 改进分水岭（H-maxima），MVP 跑通后可直接借鉴来优化 Step 4 | 本地已有 PDF：[papers/](file:///e:/ParticleRecog/papers/) 与参考源码：[Zhong2025_WC_SEM](file:///e:/ParticleRecog/dataset/01_Particle_SEM/Zhong2025_WC_SEM) |
| **任务书文献 [2]** | Schindelin et al., *Nature Methods*, 9, 676–682, 2012 | Fiji 平台原始引用文献（写验证章节引用） | https://doi.org/10.1038/nmeth.2019 |
| **任务书文献 [3]** | van der Walt et al., *PeerJ*, 2, e453, 2014 | `scikit-image` 原始引用文献 | https://doi.org/10.7717/peerj.453 |
| **本地参考论文** | 《微米颗粒粒径与形态高精度在线监测系统研究》 | 对照学习中文规范术语及 $D_{10}/D_{50}/D_{90}$、Span、CV、KS 检验的统计指标定义 | 根目录：[02-颗粒检测参考资料.pdf](file:///e:/ParticleRecog/02-颗粒检测参考资料.pdf) |
| **国际测量标准** | **ISO 13322-1:2014** & **ISO 9276-6:2008** | 静态图像法粒径分析流程规范（ISO 13322-1）与 Feret 直径、圆度等形貌描述子官方定义（ISO 9276-6），写毕设公式时权威可查 | 校内图书馆标准库或官网检索 |

### 5.5 7 天 MVP 动手推进计划表

| 天数 | 今日小目标 | 当天验收产出 |
| :--- | :--- | :--- |
| **Day 1** | 用 Fiji 手动点通 `1908248.tif` 全流程；安装 `scikit-image`、`scipy` | 看懂各步视觉效果；确认新库 `import` 正常 |
| **Day 2** | 写通 `step1_preprocess.py`（解决 `mode='P'`、裁 `[0:704, :]`、背景校正与去噪） | 保存出 `1908248` 原图 vs 预处理对比图 |
| **Day 3** | 写通 `step2_segment_watershed.py`（先只用 Otsu + 孔洞填充 + EDT 分水岭） | 输出 `1908248` 伪彩色实例分割图（不同颗粒不同颜色） |
| **Day 4** | 写通 `step3_measure_stats.py`（`regionprops` 算 5 个指标 + 物理换算 + 画图） | 导出 `1908248` 颗粒明细 CSV 与编号叠加图、粒径直方图 |
| **Day 5** | 写通 `step4_evaluate.py`（严格 4-连通读取 `1908248_m.tif` 真值并算误差） | 打印出单图的 Pixel IoU、颗粒计数对比、IoU≥0.5 F1 与 $D_{50}$ 误差 |
| **Day 6** | 在 `step2` 补齐自适应阈值和 Canny 边缘对照，调顺分水岭参数 `min_distance` | 对比 3 种分割方法在几张典型图上的视觉和 IoU 差异 |
| **Day 7** | 写 `run_mvp.py` 批量跑完 40 张 SEM 图，并用 Fiji 抽查 3–5 张核对结果 | 拿到 40 张 SEM 的完整基准评测表，完成 MVP 闭环 |
