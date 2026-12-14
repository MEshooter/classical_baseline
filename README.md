English | [简体中文](README_zh.md)

# Classical Baseline (`ParticleRecog`)

Classical image-processing baseline for the undergraduate thesis *Image-Based Automatic Particle Size Measurement and Statistical Analysis for Micron-Scale Particles*.

## Project Structure

```text
classical_baseline/
├── run.py                  # Unified 6-stage CLI entry point
├── configs/                # Flat dataset JSON configs + dataset_template.json
├── pipeline/               # Modular stage scripts (roi, preprocess, segment, separate, measure, evaluate)
├── utils/                  # Shared config, safe image I/O, and visualization helpers
├── fiji_macros/            # Independent Fiji validation macros
├── doc/                    # Reference workflow notes
└── outputs/<dataset>/      # Generated artifacts organized by dataset then stage
```

## Methods

- **ROI Cropping & Safe Grayscale Loading** (`crop_roi.py`, `utils/image_io.py`): Crops instrument info bars while preserving original image modes (avoiding `mode='P'` palette-index corruption), then converts to `uint8` grayscale and normalizes foreground polarity (`bright` particles on dark background).
- **Background Flattening & Edge-Preserving Denoising** (`preprocess.py`): Suppresses uneven illumination with large-kernel morphological White Top-Hat (or Gaussian background subtraction), followed by median filtering (or bilateral/Gaussian smoothing) to reduce noise without blurring particle boundaries.
- **Foreground Segmentation & Cleanup** (`segment_mask.py`): Supports global `Otsu` and local `Adaptive` thresholding alongside `Li` (minimum cross-entropy), 3-class `Multi-Otsu`, and automatic `Hysteresis` dual thresholding (Otsu core + Li dim-particle region growing) to recover dim SEM particles missed by Otsu; cleans masks via area-limited hole filling and speckle removal.
- **Touching-Particle Separation** (`separate_instances.py`): Computes a Gaussian-smoothed Euclidean Distance Transform (`EDT`), extracts markers via local maxima (`watershed_edt`) or `H-maxima` suppression (`watershed_hmax`), and runs marker-controlled watershed (with 8-connected `connected` baseline), saving lossless `uint16` label maps and native-resolution overlays.
- **Geometric Measurement & Quantitative Evaluation** (`measure.py`, `evaluate.py`): Extracts per-particle area, perimeter, equivalent circular diameter (ECD), max Feret diameter, circularity, and solidity via `regionprops`; converts to physical units (`µm`/`nm`) to compute `D10/D50/D90`, `Span`, and `CV`; evaluates against 4/8-connected or `uint16` ground truth using Pixel IoU/Dice, count MAE/MAPE, instance P/R/F1 (`IoU ≥ 0.5`), and two-sample KS tests.

## Quick Start

```powershell
conda activate particle-classical
pip install -r requirements.txt

# Run the full 6-stage pipeline
python run.py configs/bam_tio2_sem.json

# Run selected stages or swap segmentation/separation methods
python run.py configs/bam_tio2_sem.json --steps segment,separate,measure,evaluate --seg-method otsu

# Run a single stage module directly
python -m pipeline.evaluate configs/bam_tio2_sem.json
```

To add a new dataset, copy [`configs/dataset_template.json`](configs/dataset_template.json) and adjust paths, ROI, calibration, and stage options.

## Documentation & Macros

- [MVP Workflow & Beginner Tutorials (中文)](doc/mvp_workflow_and_tutorials.md)
- [Full Bimodal Workflow Reference (中文)](doc/full_workflow_reference.md)
- Fiji macros: [`bam_tio2_sem.ijm`](fiji_macros/bam_tio2_sem.ijm) (TiO₂ SEM), [`decost_synthetic_powder.ijm`](fiji_macros/decost_synthetic_powder.ijm) (DeCost synthetic)
