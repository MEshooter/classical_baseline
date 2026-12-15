English | [简体中文](README_zh.md)

# Classical Baseline (`ParticleRecog`)

Classical image-processing baseline for automated micron/submicron particle sizing and quantitative evaluation.

## 1. Workflow Overview

The pipeline is driven by a flat dataset JSON config and runs six decoupled stages whose artifacts are organized under `outputs/<dataset>/<stage>/`:

```text
Raw Images ─▶ [1] crop_roi ─▶ [2] preprocess ─▶ [3] segment_mask ─▶ [4] separate_instances ─▶ [5] measure ─▶ [6] evaluate
                 (ROI)         (uint8 gray)        (0/255 mask)        (uint16 labels)       (CSV / PSD)   (vs GT)
```

1. **ROI Cropping** (`pipeline/crop_roi.py`): Optional border/info-bar cropping while preserving original image mode and bit depth.
2. **Preprocessing** (`pipeline/preprocess.py`): Safe `uint8` grayscale conversion, polarity normalization, background flattening, and denoising.
3. **Foreground Segmentation** (`pipeline/segment_mask.py`): Thresholding + morphological hole filling and speckle removal into `0/255` masks.
4. **Instance Separation** (`pipeline/separate_instances.py`): Splitting touching particles into lossless `uint16` label maps and native-resolution overlays.
5. **Measurement & Statistics** (`pipeline/measure.py`): Per-particle geometry, per-image CSVs & numbered overlays, and dataset-level PSD (`D10/D50/D90`, `Span`, `CV`).
6. **Quantitative Evaluation** (`pipeline/evaluate.py`): Composable metric toggles in config (`evaluate.pixel_metrics`, `evaluate.instance_metrics`, `evaluate.psd_metrics`, `evaluate.iou_thresh`) evaluated against `mask_dir` and/or `size_gt`, skipped automatically when none are active.

## 2. Key Methods

- **Safe Grayscale Loading & Preprocessing**: Reads palette TIFFs (`mode='P'`) via `convert('L')` instead of raw palette indices and min-max scales 16-bit inputs. Normalizes polarity (`bright` foreground on dark background), removes uneven illumination using large-kernel morphological White Top-Hat (or Gaussian background subtraction), and suppresses noise with edge-preserving median (or bilateral/Gaussian) filtering.
- **Foreground Segmentation & Cleanup**: Provides global `Otsu` and local `Adaptive` baselines alongside `Li` (minimum cross-entropy), 3-class `Multi-Otsu`, and automatic `Hysteresis` dual thresholding (`low=Li`, `high=Otsu`) to recover dim SEM particles often missed when bright edges skew Otsu upward. Applies area-limited hole filling (fills interior dark centers without closing inter-particle gaps) and small-object removal.
- **Touching-Particle Separation**: Computes a Gaussian-smoothed Euclidean Distance Transform (`EDT`), extracts markers via `peak_local_max` (`watershed_edt`) or `H-maxima` suppression (`watershed_hmax`), ensures every connected component receives at least one seed, and applies marker-controlled watershed (with 8-connected `connected` as an unsplit ablation baseline).
- **Geometry & Quantitative Evaluation**: Extracts `Area`, `Perimeter`, `ECD`, `Feret Max`, `Circularity`, and `Solidity` via `regionprops` (with optional complete-particle quality gating: `exclude_border`, `min_area_px`, `min_solidity`, `min_circularity`) and converts to `nm`/`µm` using `pixel_size_um`. Every evaluation component (`pixel_metrics`, `instance_metrics`, `psd_metrics`) and output artifact (`output.save_intermediate`, `save_overlay`, `save_numbered`, `save_per_image_csv`, `save_eval_visual`, `save_eval_matches`, `preview`) is independently toggled via JSON config.

## 3. Usage Guide

### Environment Setup

```powershell
conda activate particle-classical
pip install -r requirements.txt
```

### Repository & Output Layout

```text
classical_baseline/
├── run.py                  # Unified 6-stage CLI entry point
├── ablation.py             # Multi-method ablation runner and report generator
├── filter_study.py         # Dataset-agnostic complete-particle quality-gating study
├── batch_eval.py           # Dataset-agnostic multi-subset suite runner & batch evaluation
├── configs/                # Dataset/suite JSON configs + dataset_template.json
├── pipeline/               # Stage modules (crop_roi, preprocess, segment_mask, separate_instances, measure, evaluate)
├── utils/                  # Shared config loader, safe image I/O, and visualization helpers
└── outputs/<dataset>/      # roi/ -> preprocessed/ -> masks/<seg>/ -> instances/<seg>__<sep>/ -> measurements/ -> eval/
```

### Common Commands

```powershell
# 1. Run the full 6-stage pipeline
python run.py configs/bam_tio2_sem.json

# 2. Run selected stages and override segmentation/separation methods
python run.py configs/bam_tio2_sem.json --steps segment,separate,measure,evaluate --seg-method otsu --sep-method watershed_hmax

# 3. Quick test on first N images (`output.*` / `save_intermediate` configured in JSON, or override via CLI)
python run.py configs/decost_synthetic_powder_a.json --limit 10 --no-overlay

# 4. Run a single stage module directly
python -m pipeline.evaluate configs/bam_tio2_sem.json

# 5. Run controlled ablation, complete-particle filter study, or multi-subset suite batch evaluation
python ablation.py configs/bam_tio2_sem.json
python filter_study.py configs/bam_tio2_sem.json
python batch_eval.py configs/decost_2017_suite.json --limit 50
```

### Adding a New Dataset

Copy [`configs/dataset_template.json`](configs/dataset_template.json) to `configs/<your_dataset>.json`, follow its built-in `_guide` descriptions to fill in `images_dir`, `roi`, `pixel_size_um`, `mask_dir` / `mask_connectivity`, and stage parameters, then run `python run.py configs/<your_dataset>.json`.

### Example Datasets

- **Real SEM (`Ruhle2021_BAM_TiO2_Agglomerates`)**: https://doi.org/10.5281/zenodo.4563942 — Rühle et al., *Scientific Reports*, 11, 4942, 2021 (https://doi.org/10.1038/s41598-021-84287-6). Extract to `data/Ruhle2021_BAM_TiO2_Agglomerates/` for [`configs/bam_tio2_sem.json`](configs/bam_tio2_sem.json).
- **Synthetic Powder (`DeCost2017_Synthetic_Powder_SEM`)**: https://doi.org/10.17632/tj4syyj9mr.1 — DeCost & Holm, *Comput. Mater. Sci.*, 126, 438–445, 2017. Extract to `data/DeCost2017_Synthetic_Powder_SEM/` for [`configs/decost_2017_suite.json`](configs/decost_2017_suite.json).

## 4. Baseline Benchmark Summary

| Benchmark | Setup | Key Results |
| :--- | :--- | :--- |
| **BAM TiO₂** (40 real SEM, 4-conn GT) | `hysteresis__watershed_edt` | `Pixel IoU = 0.9021`, `Inst F1 = 0.504` (5× over unsplit `connected`); quality gating (`moderate`/`strict`) reduces same-gate `D50 Rel%` from `+49.4%` to `+25.4%` / `+17.6%` (`Norm KS = 0.0495`) |
| **DeCost2017** (8 subsets × 50 = 400 imgs, 3D JSON `size_gt`) | `otsu__watershed_edt` | `complete` gate (`Ret 83.6%`) achieves `Mean \|D50 Rel%\| = 9.60%` (vs `13.17%` raw), `Norm KS = 0.0265`, cross-subset `D50 R² = 0.974`, `Span R² = 0.989`, `Rep CV = 3.79%` |
