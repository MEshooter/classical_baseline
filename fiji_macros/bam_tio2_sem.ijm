// =============================================================================
// Fiji Macro: bam_tio2_sem.ijm
// Target Dataset: Ruhle2021_BAM_TiO2_Agglomerates (SEM modality)
//
// Workflow:
//   1. Safe palette bake: RGB Color -> 8-bit grayscale (avoids non-identity LUT)
//   2. Crop [0, 0, 1024, 704] to remove SEM info bar & align with 2/4Classes masks
//   3. Set Scale: 1024 px = 7.520 um (7.344 nm/px, Zeiss Tag 34118)
//   4. Rolling-Ball background subtraction + Median filter
//   5. Auto Threshold (Otsu/Triangle/Huang/Default, dark background) -> Mask
//   6. Area-limited hole filling (prevents filling large inter-particle gaps)
//   7. Optional Watershed separation
//   8. Analyze Particles (Area, Perimeter, Feret's, Circularity, Centroid)
//      + append ECD_um & ECD_nm columns, export CSVs, Mask, and Outlines
// =============================================================================

#@ File (label="Input SEM Directory", style="directory") inputDir
#@ File (label="Output Directory", style="directory") outputDir
#@ String (label="Threshold Method", choices={"Otsu", "Triangle", "Huang", "Default"}, value="Otsu") thresholdMethod
#@ Double (label="Rolling Ball Radius (px, 0=skip)", value=50.0, min=0.0) rollingRadius
#@ Double (label="Median Filter Radius (px, 0=skip)", value=1.0, min=0.0) medianRadius
#@ Integer (label="Max Hole Area to Fill (px, 0=none, -1=all)", value=150) maxHoleAreaPx
#@ Boolean (label="Apply Watershed Separation", value=true) useWatershed
#@ Integer (label="Min Particle Area (px)", value=15, min=1) minAreaPx
#@ Boolean (label="Exclude Edge-Touching Particles", value=false) excludeEdges
#@ Integer (label="Max Images to Process (0=all)", value=5, min=0) maxImages

function normalizeDir(p) {
    s = replace(p, "\\", "/");
    if (!endsWith(s, "/")) {
        s = s + "/";
    }
    return s;
}

function getStem(filename) {
    dot = lastIndexOf(filename, ".");
    if (dot > 0) {
        return substring(filename, 0, dot);
    }
    return filename;
}

function endsWithIgnoreCase(str, suffix) {
    return endsWith(toLowerCase(str), toLowerCase(suffix));
}

function ensureBinaryForeground255(imgId) {
    selectImage(imgId);
    if (is("Inverting LUT")) {
        run("Invert LUT");
    }
}

inDir = normalizeDir(inputDir);
outDir = normalizeDir(outputDir);
File.makeDirectory(outDir);

summaryPath = outDir + "summary_all.csv";
File.saveString("image,threshold_method,n_particles,total_area_um2,mean_ecd_nm,mean_feret_nm,mean_circ\n", summaryPath);

list = getFileList(inDir);
Array.sort(list);

setBatchMode(true);
processed = 0;

for (i = 0; i < list.length; i++) {
    fname = list[i];
    if (File.isDirectory(inDir + fname)) continue;
    if (!endsWithIgnoreCase(fname, ".tif") && !endsWithIgnoreCase(fname, ".tiff")) continue;
    if (maxImages > 0 && processed >= maxImages) break;

    stem = getStem(fname);
    open(inDir + fname);
    origId = getImageID();

    // 1. Bake non-identity palette LUT safely into standard 8-bit grayscale
    run("RGB Color");
    run("8-bit");

    // 2. Crop [0, 0, 1024, 704] to remove info bar and match 2/4Classes masks
    makeRectangle(0, 0, 1024, 704);
    run("Crop");

    // 3. Physical scale calibration (1024 px = 7.520 um -> 7.344 nm/px)
    run("Set Scale...", "distance=1024 known=7.520 pixel=1 unit=um");

    // 4. Background subtraction & edge-preserving median denoising
    if (rollingRadius > 0) {
        run("Subtract Background...", "rolling=" + rollingRadius);
    }
    if (medianRadius > 0) {
        run("Median...", "radius=" + medianRadius);
    }

    // 5. Force BlackBackground=true and run Auto Threshold
    run("Options...", "iterations=1 count=1 black do=Nothing");
    setOption("BlackBackground", true);
    setAutoThreshold(thresholdMethod + " dark");
    run("Convert to Mask");
    fgId = getImageID();
    ensureBinaryForeground255(fgId);

    // 6. Hole filling (area-limited to avoid filling true inter-particle gaps)
    if (maxHoleAreaPx < 0) {
        run("Fill Holes");
    } else if (maxHoleAreaPx > 0) {
        selectImage(fgId);
        run("Duplicate...", "title=tmp_inv_for_holes");
        invId = getImageID();
        run("Invert");
        run("Clear Results");
        nBefore = nImages;
        run("Analyze Particles...", "size=0-" + maxHoleAreaPx + " pixel show=Masks exclude clear");
        if (nImages > nBefore) {
            holesId = getImageID();
            ensureBinaryForeground255(holesId);
            // Because exclude was used, corner (0,0) is guaranteed background
            if (getPixel(0, 0) > 127) {
                run("Invert");
            }
            imageCalculator("OR", fgId, holesId);
            selectImage(holesId);
            close();
        }
        if (isOpen(invId)) {
            selectImage(invId);
            close();
        }
        selectImage(fgId);
        ensureBinaryForeground255(fgId);
    }

    // 7. Optional Watershed separation
    if (useWatershed) {
        selectImage(fgId);
        run("Watershed");
        ensureBinaryForeground255(fgId);
    }

    // Save processed binary mask
    selectImage(fgId);
    saveAs("PNG", outDir + stem + "_mask.png");

    // 8. Particle measurements & export
    run("Set Measurements...", "area perimeter feret's shape centroid redirect=None decimal=4");
    run("Clear Results");

    apOpts = "size=" + minAreaPx + "-Infinity pixel show=Outlines display clear";
    if (excludeEdges) {
        apOpts = apOpts + " exclude";
    }
    nBeforeAP = nImages;
    run("Analyze Particles...", apOpts);

    outlinesCreated = (nImages > nBeforeAP);
    if (outlinesCreated) {
        outlinesId = getImageID();
        saveAs("PNG", outDir + stem + "_outlines.png");
        close();
    }

    // Append ECD_um & ECD_nm columns, compute image summary
    nPart = nResults;
    sumArea = 0.0;
    sumEcdNm = 0.0;
    sumFeretNm = 0.0;
    sumCirc = 0.0;

    for (r = 0; r < nPart; r++) {
        areaUm2 = getResult("Area", r);
        feretUm = getResult("Feret", r);
        circ = getResult("Circ.", r);
        ecdUm = 2.0 * sqrt(areaUm2 / PI);
        ecdNm = ecdUm * 1000.0;
        setResult("ECD_um", r, ecdUm);
        setResult("ECD_nm", r, ecdNm);

        sumArea += areaUm2;
        sumEcdNm += ecdNm;
        sumFeretNm += feretUm * 1000.0;
        sumCirc += circ;
    }
    updateResults();
    saveAs("Results", outDir + stem + "_particles.csv");

    if (nPart > 0) {
        meanEcdNm = sumEcdNm / nPart;
        meanFeretNm = sumFeretNm / nPart;
        meanCirc = sumCirc / nPart;
    } else {
        meanEcdNm = 0.0;
        meanFeretNm = 0.0;
        meanCirc = 0.0;
    }

    summaryLine = fname + "," + thresholdMethod + "," + nPart + "," + d2s(sumArea, 6) + "," + d2s(meanEcdNm, 2) + "," + d2s(meanFeretNm, 2) + "," + d2s(meanCirc, 4);
    File.append(summaryLine, summaryPath);

    // Clean up remaining open images for this iteration
    if (isOpen(fgId)) {
        selectImage(fgId);
        close();
    }
    if (isOpen(origId)) {
        selectImage(origId);
        close();
    }

    processed++;
}

run("Clear Results");
setBatchMode(false);
print("bam_tio2_sem.ijm finished. Processed images: " + processed + " -> " + outDir);
