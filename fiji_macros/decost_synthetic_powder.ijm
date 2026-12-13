// =============================================================================
// Fiji Macro: decost_synthetic_powder.ijm
// Target Dataset: DeCost2017_Synthetic_Powder_SEM (512x512 RGBA PNG renders)
//
// Notes:
//   - Images are dimensionless Blender renders on a flat dark background (~18).
//   - Rolling-ball subtraction is intentionally omitted by default because large
//     spheres (~90 px diameter) can be hollowed out by rolling-ball filtering.
//   - Edge-touching particles are excluded by default (ISO 13322-1) to avoid
//     truncation bias in particle size distribution statistics.
//
// Workflow:
//   1. Convert 512x512 RGBA PNG to 8-bit grayscale
//   2. Reset scale to pixel units (distance=0, unit=pixel)
//   3. Light Median denoising (default radius=1.0)
//   4. Auto Threshold (Otsu/Triangle/Huang/Default, dark background) -> Mask
//   5. Optional Fill Holes + Watershed separation
//   6. Analyze Particles (Area, Perimeter, Feret's, Circularity, Centroid)
//      + append ECD_px & Radius_px columns, export CSVs, Mask, and Outlines
// =============================================================================

#@ File (label="Input Renders Directory", style="directory") inputDir
#@ File (label="Output Directory", style="directory") outputDir
#@ String (label="Threshold Method", choices={"Otsu", "Triangle", "Huang", "Default"}, value="Otsu") thresholdMethod
#@ Double (label="Median Filter Radius (px, 0=skip)", value=1.0, min=0.0) medianRadius
#@ Boolean (label="Fill Internal Holes", value=true) useFillHoles
#@ Boolean (label="Apply Watershed Separation", value=true) useWatershed
#@ Integer (label="Min Particle Area (px)", value=10, min=1) minAreaPx
#@ Boolean (label="Exclude Edge-Touching Particles", value=true) excludeEdges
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
File.saveString("image,threshold_method,n_particles,total_area_px2,mean_ecd_px,mean_feret_px,mean_circ\n", summaryPath);

list = getFileList(inDir);
Array.sort(list);

setBatchMode(true);
processed = 0;

for (i = 0; i < list.length; i++) {
    fname = list[i];
    if (File.isDirectory(inDir + fname)) continue;
    if (!endsWithIgnoreCase(fname, ".png")) continue;
    if (maxImages > 0 && processed >= maxImages) break;

    stem = getStem(fname);
    open(inDir + fname);
    origId = getImageID();

    // 1. Convert RGBA PNG to 8-bit grayscale
    run("8-bit");

    // 2. Ensure pure pixel units (dimensionless synthetic renders)
    run("Set Scale...", "distance=0 known=0 unit=pixel");

    // 3. Light median denoising (skip rolling ball to protect large spheres)
    if (medianRadius > 0) {
        run("Median...", "radius=" + medianRadius);
    }

    // 4. Force BlackBackground=true and run Auto Threshold
    run("Options...", "iterations=1 count=1 black do=Nothing");
    setOption("BlackBackground", true);
    setAutoThreshold(thresholdMethod + " dark");
    run("Convert to Mask");
    fgId = getImageID();
    ensureBinaryForeground255(fgId);

    // 5. Optional Fill Holes & Watershed separation
    if (useFillHoles) {
        run("Fill Holes");
    }
    if (useWatershed) {
        run("Watershed");
    }
    ensureBinaryForeground255(fgId);

    // Save binary mask
    selectImage(fgId);
    saveAs("PNG", outDir + stem + "_mask.png");

    // 6. Particle measurements & export
    run("Set Measurements...", "area perimeter feret's shape centroid redirect=None decimal=4");
    run("Clear Results");

    apOpts = "size=" + minAreaPx + "-Infinity pixel show=Outlines display clear";
    if (excludeEdges) {
        apOpts = apOpts + " exclude";
    }
    nBeforeAP = nImages;
    run("Analyze Particles...", apOpts);

    if (nImages > nBeforeAP) {
        outlinesId = getImageID();
        saveAs("PNG", outDir + stem + "_outlines.png");
        close();
    }

    // Append ECD_px & Radius_px columns, compute image summary
    nPart = nResults;
    sumArea = 0.0;
    sumEcdPx = 0.0;
    sumFeretPx = 0.0;
    sumCirc = 0.0;

    for (r = 0; r < nPart; r++) {
        areaPx = getResult("Area", r);
        feretPx = getResult("Feret", r);
        circ = getResult("Circ.", r);
        ecdPx = 2.0 * sqrt(areaPx / PI);
        radPx = ecdPx / 2.0;
        setResult("ECD_px", r, ecdPx);
        setResult("Radius_px", r, radPx);

        sumArea += areaPx;
        sumEcdPx += ecdPx;
        sumFeretPx += feretPx;
        sumCirc += circ;
    }
    updateResults();
    saveAs("Results", outDir + stem + "_particles.csv");

    if (nPart > 0) {
        meanEcdPx = sumEcdPx / nPart;
        meanFeretPx = sumFeretPx / nPart;
        meanCirc = sumCirc / nPart;
    } else {
        meanEcdPx = 0.0;
        meanFeretPx = 0.0;
        meanCirc = 0.0;
    }

    summaryLine = fname + "," + thresholdMethod + "," + nPart + "," + d2s(sumArea, 2) + "," + d2s(meanEcdPx, 2) + "," + d2s(meanFeretPx, 2) + "," + d2s(meanCirc, 4);
    File.append(summaryLine, summaryPath);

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
print("decost_synthetic_powder.ijm finished. Processed images: " + processed + " -> " + outDir);
