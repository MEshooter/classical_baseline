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

## Pipeline Stages

1. **`crop_roi.py`**: Optional ROI cropping (preserves original color mode/palette, e.g. `mode='P'`).
2. **`preprocess.py`**: Safe `uint8` grayscale conversion, polarity normalization, background flattening (`tophat` / `gaussian`), and denoising (`median` / `bilateral` / `gaussian`).
3. **`segment_mask.py`**: Binary segmentation (`otsu` / `li` / `multiotsu` / `hysteresis` / `adaptive`) + area-limited hole filling and speckle removal.
4. **`separate_instances.py`**: Touching-particle separation (`connected` / `watershed_edt` / `watershed_hmax`), `uint16` label maps (`labels/`), and native-resolution overlays (`overlays/`).
5. **`measure.py`**: Per-particle & global geometry (`Area`, `Perimeter`, `ECD`, `Feret`, `Circularity`, `Solidity`), per-image CSVs (`particles/`), `D10/D50/D90/Span`, PSD plot, and numbered overlays (`numbered/`).
6. **`evaluate.py`**: Evaluation against GT masks (`4`/`8`-connected or `uint16` IDs) reporting Pixel IoU/Dice, count MAE/MAPE, instance P/R/F1, PSD errors, and KS test.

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
