English | [简体中文](README_zh.md)

# Classical Baseline (`ParticleRecog`)

Classical image-processing baseline for the undergraduate thesis *Image-Based Automatic Particle Size Measurement and Statistical Analysis for Micron-Scale Particles*.

The current stage implements an interpretable **SEM-only Minimum Viable Product (MVP)** on `Ruhle2021_BAM_TiO2_Agglomerates` (`../dataset/01_Particle_SEM/Ruhle2021_BAM_TiO2_Agglomerates/`).

## Pipeline

1. **Load & Calibrate**: Read 40 SEM `.tif` images in grayscale (`convert('L')`), crop `[0:704, :]`, and apply `7.344 nm/px` (`0.007344 µm/px`).
2. **Preprocess**: Background flattening (Top-Hat / Gaussian subtraction) + edge-preserving denoising (Median / Bilateral).
3. **Segment**: Otsu thresholding baseline, compared with adaptive thresholding and Canny edge segmentation.
4. **Separate**: Hole filling, small-artifact removal, and EDT + marker-controlled watershed.
5. **Measure & Validate**: Compute area, perimeter, ECD, Feret diameter, and circularity; evaluate against 4-connected ground-truth masks and cross-check with Fiji.

## Dependencies

- Python (`opencv-python`, `numpy`, `pillow`, `pandas`, `matplotlib`, `scikit-image`, `scipy`)
- Reference tool: Fiji (`../Fiji/fiji-windows-x64.exe`)

```powershell
pip install scikit-image scipy
```

## Documentation & Macros

- [MVP Workflow & Beginner Tutorials (中文)](doc/mvp_workflow_and_tutorials.md)
- [Full Bimodal Workflow Reference (中文)](doc/full_workflow_reference.md)
- Fiji macros: [`bam_tio2_sem.ijm`](fiji_macros/bam_tio2_sem.ijm) (TiO₂ SEM), [`decost_synthetic_powder.ijm`](fiji_macros/decost_synthetic_powder.ijm) (DeCost synthetic)
