#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BMEN 600 / CQ500 - exploratory brain-region masks and skull-symmetry QC.

PURPOSE
-------
Read selected CT DICOM slices directly from the original archive.zip, build a
conservative INTRACRANIAL REGION CANDIDATE mask, estimate a skull-derived
geometric symmetry reference, and create visual review panels and QC tables.

THIS DOES NOT MEASURE MIDLINE SHIFT, DETECT ANATOMIC LANDMARKS OR TRAIN ML.
New in QC v2: image-top air cavity risk, mask shape, slice-position review,
series tilt consistency, and a manual_review_template.csv; no slice is
considered approved merely because automatic QC returned no flags.
A skull-symmetry axis is a reference line, NOT the displaced brain midline.
The masks are heuristic and must be visually reviewed before feature extraction.

Default run (place this script alongside archive.zip):
    py -m pip install numpy pandas scipy matplotlib pillow pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg
    py BMEN600_CQ500_Brain_Alignment.py

Useful options:
    py BMEN600_CQ500_Brain_Alignment.py --case CQ500-CT-95 --case CQ500-CT-115 --case CQ500-CT-426 --slices 4
    py BMEN600_CQ500_Brain_Alignment.py --self-test
    py BMEN600_CQ500_Brain_Alignment.py --help

Reports required from BMEN600_CQ500_Inspector.py:
  BMEN600_CQ500_Deep_Report/case_labels_and_linkage.csv
  BMEN600_CQ500_Deep_Report/series_summary.csv
  BMEN600_CQ500_Deep_Report/dicom_metadata.csv
Optional previous preview plan to select the same diagnostic series:
  BMEN600_CT_Visual_QC_Results/preview_plan.csv

Privacy: do not publish DICOM files, QC images, or filenames until their
sharing permissions and potentially identifying metadata are reviewed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = PROJECT / "archive.zip"
DEFAULT_REPORTS = PROJECT / "BMEN600_CQ500_Deep_Report"
DEFAULT_PRIOR_QC = PROJECT / "BMEN600_CT_Visual_QC_Results" / "preview_plan.csv"
DEFAULT_OUTPUT = PROJECT / "BMEN600_Brain_Alignment_v2_Results"
DEFAULT_CASES = ("CQ500-CT-95", "CQ500-CT-115", "CQ500-CT-426")


def fail(message: str):
    raise RuntimeError(message)


def as_float(value, fallback=float("nan")):
    try:
        f = float(value)
        return f if math.isfinite(f) else fallback
    except (ValueError, TypeError):
        return fallback


def normalize_case(name: str) -> str:
    s = str(name).strip()
    m = re.fullmatch(r"(?:CQ500[-_ ]?CT[-_ ]?)?(\d+)", s, re.I)
    if not m:
        fail(f"Invalid case ID '{s}'. Example: CQ500-CT-95")
    return f"CQ500-CT-{int(m.group(1))}"


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def require_reports(folder: Path):
    required = ["case_labels_and_linkage.csv", "series_summary.csv", "dicom_metadata.csv"]
    for name in required:
        if not (folder / name).is_file():
            fail(f"Missing {folder / name}; run the deep archive inspector first.")


def series_rank(rec: dict) -> float:
    """Ranking uses acquisition metadata only; no MLS label and no probabilities."""
    path = str(rec.get("series_folder", "")).lower()
    n = as_float(rec.get("dicom_file_count"), 0)
    t = as_float(rec.get("header_slice_thickness_mm"))
    score = 0.0
    if any(x in path for x in ("post contrast", "with contrast", "angiog", "cta", "perfusion", "scout", "localizer")):
        score -= 120
    if any(x in path for x in ("bone", "bony")):
        score -= 90
    if any(x in path for x in ("plain", "noncontrast", "non contrast", "pre contrast")):
        score += 35
    if 2 <= t <= 5.5:
        score += 25
    elif 0.3 <= t < 2:
        score += 5
    if 25 <= n <= 120:
        score += 15
    elif n >= 16:
        score += 3
    return score


def choose_series(series_rows: list[dict], case_ids: list[str], preview_plan: Path):
    pool = defaultdict(list)
    for rec in series_rows:
        if rec.get("case_id") in case_ids and as_float(rec.get("dicom_file_count"), 0) >= 16:
            pool[rec["case_id"]].append(rec)
    preferred = {}
    if preview_plan.is_file():
        for rec in read_csv_dicts(preview_plan):
            preferred[str(rec.get("case_id", ""))] = str(rec.get("selected_series", ""))
    chosen = {}
    for c in case_ids:
        options = pool.get(c, [])
        if not options:
            fail(f"No diagnostic-length series in series_summary.csv for {c}")
        selected = next((r for r in options if r["series_folder"] == preferred.get(c)), None)
        if selected is None:
            selected = max(options, key=lambda r: (series_rank(r), as_float(r.get("dicom_file_count"), 0)))
        chosen[c] = selected
    return chosen


def get_paths_from_large_metadata(csv_path: Path, chosen: dict[str, dict]):
    """Stream 165k+ records; do NOT load all metadata into RAM."""
    result = {c: [] for c in chosen}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"file", "case_id", "series_folder", "image_position_z", "instance_number"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            fail(f"dicom_metadata.csv is missing columns: {sorted(missing)}")
        for row in reader:
            c = row["case_id"]
            if c in chosen and row["series_folder"] == chosen[c]["series_folder"]:
                result[c].append(row)
    for c, entries in result.items():
        entries = list({e["file"]: e for e in entries}.values())
        zs = [as_float(e["image_position_z"]) for e in entries]
        if len(entries) and sum(math.isfinite(z) for z in zs) >= 0.80 * len(entries):
            entries.sort(key=lambda e: (as_float(e["image_position_z"], 1e15), e["file"]))
        else:
            entries.sort(key=lambda e: (as_float(e["instance_number"], 1e15), e["file"]))
        result[c] = entries
    return result


def pick_positions(n: int, count: int):
    """Focus on mid-to-upper cerebral CT to avoid skull base and extreme vertex."""
    if n < 1:
        return []
    if n <= count:
        return list(range(n))
    return sorted({int(round(x)) for x in np.linspace(0.43 * (n - 1), 0.77 * (n - 1), count)})


def largest_component(binary: np.ndarray, center_preference=True) -> np.ndarray:
    labels, n = ndi.label(binary)
    if n == 0:
        return np.zeros(binary.shape, bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    # Usually the largest connected component is the head. If a coil or label
    # dominates, prefer components occupying the central frame and sufficient area.
    order = np.argsort(counts)[::-1]
    h, w = binary.shape
    for idx in order[: min(8, len(order))]:
        if counts[idx] <= 0:
            continue
        mask = labels == idx
        if not center_preference:
            return mask
        y0, y1 = int(h * .25), int(h * .75)
        x0, x1 = int(w * .25), int(w * .75)
        if np.any(mask[y0:y1, x0:x1]) and counts[idx] >= 0.012 * h * w:
            return mask
    return labels == order[0]


def convex_mask(points_yx: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Create a filled hull from skull-rim pixels without OpenCV dependency."""
    if len(points_yx) < 4:
        return np.zeros(shape, bool)
    # A hull from a deterministic subsample retains sharp extrema from the
    # regular grid while bounding large datasets.
    step = max(1, len(points_yx) // 14000)
    points = points_yx[::step]
    xy = points[:, [1, 0]].astype(float)
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return np.zeros(shape, bool)
    polygon = [tuple(map(float, xy[i])) for i in hull.vertices]
    im = Image.new("1", (shape[1], shape[0]), 0)
    drawer = ImageDraw.Draw(im)
    drawer.polygon(polygon, fill=1)
    return np.asarray(im, dtype=bool)


def fit_skull_axis(skull_hull: np.ndarray):
    """PCA-based external skull long-axis reference, with symmetry QC.

    PCA of the outer skull envelope is preferable to fitting horizontal
    scanline midpoints (which underestimates tilt on elongated skulls).
    This is NOT an anatomical midline landmark detector or MLS measure.
    """
    coords = np.argwhere(skull_hull)
    if len(coords) < 100:
        return None
    yy, xx = coords[:, 0].astype(float), coords[:, 1].astype(float)
    center_x, center_y = float(xx.mean()), float(yy.mean())
    cov = np.cov(np.vstack((xx - center_x, yy - center_y)))
    values, vectors = np.linalg.eigh(cov)
    if values[0] <= 0:
        return None
    eigen_ratio = float(values[-1] / values[0])
    vx, vy = vectors[:, -1]
    if vy < 0:
        vx, vy = -vx, -vy
    if abs(vy) < .1:
        return None
    slope = float(vx / vy)
    angle = float(np.degrees(np.arctan(slope)))
    # Rotate skull envelope only for assessing its horizontal reflection
    # symmetry; never warp HU or diagnostic CT for these outputs.
    rotated = ndi.rotate(skull_hull.astype(np.uint8), -angle,
                         reshape=False, order=0, cval=0) > 0
    rcoords = np.argwhere(rotated)
    ymin, ymax = rcoords[:, 0].min(), rcoords[:, 0].max()
    height = ymax - ymin + 1
    centers = []
    for y in range(int(ymin + .2 * height), int(ymin + .8 * height)):
        xpos = np.flatnonzero(rotated[y])
        if len(xpos) > 60:
            centers.append((xpos[0] + xpos[-1]) / 2.0)
    rmse = (float(np.std(centers)) if len(centers) >= 12
            else float("nan"))
    return {
        "x_at_center_px": center_x,
        "center_y_px": center_y,
        "slope_dx_per_y": slope,
        "axis_tilt_deg": angle,
        "row_center_rmse_px": rmse,
        "skull_pca_elongation": eigen_ratio,
        "fit_rows": len(centers),
    }


def segment_intracranial_candidate(hu: np.ndarray, skull_threshold=170.0):
    """Conservative, interpretable rule-based mask. Not a validated segmentation.

    1. Locate continuous head foreground (exclude air and gantry).
    2. Identify high-HU skull rim near external head boundary.
    3. Compute an external skull convex envelope.
    4. Select non-bone tissue inside the eroded envelope.
    5. Estimate a symmetry *reference* from outer skull envelope only.

    Very basal/superior slices, metal, trauma, craniectomy, massive lesions or
    reconstruction artifacts may fail. These MUST be reviewed and excluded if bad.
    """
    if hu.ndim != 2:
        fail(f"Expected 2D HU array; got shape {hu.shape}")
    h, w = hu.shape
    if h < 128 or w < 128:
        fail(f"Unexpectedly small DICOM matrix {hu.shape}")
    finite = np.isfinite(hu)
    foreground = finite & (hu > -450)
    foreground = ndi.binary_closing(foreground, iterations=3)
    foreground = ndi.binary_opening(foreground, iterations=1)
    head = largest_component(foreground)
    head = ndi.binary_fill_holes(head)
    dist_inside_head = ndi.distance_transform_edt(head)
    rim_dist = min(h, w) * (35.0 / 512.0)
    rim = head & (dist_inside_head <= rim_dist) & (hu >= skull_threshold) & finite
    # Remove tiny isolated high-density objects; do not require a continuous skull.
    rim = ndi.binary_opening(rim, iterations=1)
    points = np.argwhere(rim)
    hull = convex_mask(points, hu.shape)
    if not hull.any():
        return {"ok": False, "reason": "no skull-rim convex hull", "head": head,
                "skull_rim": rim, "skull_envelope": hull, "brain": np.zeros(hu.shape, bool),
                "axis": None, "flags": ["NO_SKULL_HULL"]}

    # Avoid rim bone and any tissue with clearly osseous attenuation.
    envelope_inner = ndi.binary_erosion(hull, iterations=4)
    rim_dilated = ndi.binary_dilation(rim, iterations=3)
    plausible_tissue = finite & (hu > -45) & (hu < 180)
    brain = envelope_inner & ~rim_dilated & plausible_tissue
    brain = ndi.binary_closing(brain, iterations=2)
    brain = largest_component(brain)
    # Fill surrounded CSF / higher-density lesions. This is the *intracranial
    # region* candidate, not a pure parenchymal segmentation.
    brain = ndi.binary_fill_holes(brain)
    brain &= envelope_inner
    # Most cerebral slices should have one substantial central component.
    head_pixels = int(head.sum())
    area = int(brain.sum())
    hull_pixels = int(hull.sum())
    area_frac = area / float(h * w)
    ratio = area / max(1, hull_pixels)
    axis = fit_skull_axis(hull)
    flags = []
    if len(points) < max(180, h * w * .001):
        flags.append("WEAK_SKULL_RIM")
    if area_frac < .035:
        flags.append("BRAIN_REGION_TOO_SMALL")
    if area_frac > .50:
        flags.append("BRAIN_REGION_TOO_LARGE")
    if ratio < .38 or ratio > .94:
        flags.append("IMPLAUSIBLE_BRAIN_TO_SKULL_ENVELOPE")
    # QC v2: check skull-envelope geometry for likely basal/sinus/orbital slices.
    # This is deliberately a REVIEW trigger, not a diagnosis or automatic rejection.
    # It does not assume that the selected series is ordered inferior-to-superior.
    air_in_envelope = finite & (hu < -300) & ndi.binary_erosion(hull, iterations=5)
    hull_ys, hull_xs = np.where(hull)
    hull_ymin = int(hull_ys.min())
    hull_ymax = int(hull_ys.max())
    hull_yrange = max(1, hull_ymax - hull_ymin)
    upper_limit = int(hull_ymin + .40 * hull_yrange)
    upper_roi = np.zeros_like(hull, bool)
    upper_roi[hull_ymin:upper_limit + 1] = True
    air_lab, air_count = ndi.label(air_in_envelope & upper_roi)
    air_sizes = np.bincount(air_lab.ravel())[1:]
    substantial_air = int(air_sizes[air_sizes >= 36].sum()) if len(air_sizes) else 0
    upper_area = int((hull & upper_roi).sum())
    upper_internal_air_fraction = substantial_air / max(1, upper_area)
    if upper_internal_air_fraction > .035:
        flags.append("UPPER_IMAGE_INTERNAL_AIR_REVIEW")

    # Non-convex contours can arise from segmentation leakage into extracranial
    # structures. A low solidity is a prompt for visual review, not ground truth.
    tissue_pts = np.argwhere(brain)
    tissue_hull = convex_mask(tissue_pts, brain.shape) if len(tissue_pts) >= 4 else np.zeros_like(brain)
    mask_solidity = area / max(1, int(tissue_hull.sum()))
    if mask_solidity < .84:
        flags.append("IRREGULAR_MASK_CONTOUR_REVIEW")

    if axis is None:
        flags.append("NO_SKULL_AXIS")
    else:
        if abs(axis["axis_tilt_deg"]) > 15:
            flags.append("LARGE_AXIS_TILT")
        if axis["skull_pca_elongation"] < 1.10:
            flags.append("ROUND_SKULL_AXIS_AMBIGUOUS")
        if math.isfinite(axis["row_center_rmse_px"]) and axis["row_center_rmse_px"] > 9:
            flags.append("IRREGULAR_SKULL_SYMMETRY")
    # Flags mean requires human review, not that the patient is abnormal.
    return {
        "ok": not flags, "reason": ";".join(flags) if flags else "REVIEW_REQUIRED",
        "head": head, "skull_rim": rim, "skull_envelope": hull,
        "brain": brain, "axis": axis, "flags": flags,
        "metrics": {"head_pixels": head_pixels, "skull_rim_pixels": int(rim.sum()),
                    "skull_envelope_pixels": hull_pixels, "brain_region_pixels": area,
                    "brain_frame_fraction": area_frac, "brain_to_envelope_ratio": ratio,
                    "upper_internal_air_fraction": upper_internal_air_fraction,
                    "mask_solidity": mask_solidity}
    }


def dicom_to_hu(zf: zipfile.ZipFile, filename: str):
    try:
        import pydicom
    except ImportError as exc:
        fail("Missing pydicom. Install with: py -m pip install pydicom")
    with zf.open(filename) as fh:
        payload = fh.read()  # single selected DICOM only
    ds = pydicom.dcmread(io.BytesIO(payload))
    img = np.asarray(ds.pixel_array)
    if img.ndim == 3 and img.shape[0] == 1:
        img = img[0]
    if img.ndim != 2:
        fail(f"Expected a single 2D CT slice; pixel shape is {img.shape}")
    if str(getattr(ds, "Modality", "")) != "CT":
        fail(f"Expected CT modality, found '{getattr(ds, 'Modality', '')}'")
    slope = as_float(getattr(ds, "RescaleSlope", 1), 1)
    intercept = as_float(getattr(ds, "RescaleIntercept", 0), 0)
    hu = img.astype(np.float32) * slope + intercept
    spacing = getattr(ds, "PixelSpacing", None)
    dx = as_float(spacing[1]) if spacing is not None and len(spacing) >= 2 else float("nan")
    dy = as_float(spacing[0]) if spacing is not None and len(spacing) >= 2 else float("nan")
    return hu, {"pixel_spacing_x_mm": dx, "pixel_spacing_y_mm": dy,
                "rescale_slope": slope, "rescale_intercept": intercept,
                "transfer_syntax": str(ds.file_meta.TransferSyntaxUID),
                "photometric": str(getattr(ds, "PhotometricInterpretation", "")),
                "matrix_rows": int(hu.shape[0]), "matrix_cols": int(hu.shape[1])}


def ct_window(hu, center=40, width=80):
    return np.clip((hu.astype(np.float32) - (center - width / 2)) / width, 0, 1)


def save_panel(hu, segmentation, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = segmentation["brain"]
    skull = segmentation["skull_rim"]
    axis = segmentation["axis"]
    img = ct_window(hu)
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.8), constrained_layout=True)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    axs[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axs[0].set_title("Original CT (brain window)")
    axs[1].imshow(img, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*m.shape, 4), np.float32)
    overlay[m] = (0.15, 0.86, .38, .32)
    axs[1].imshow(overlay, interpolation="nearest")
    axs[1].set_title("Intracranial candidate (green)")
    axs[2].imshow(img, cmap="gray", vmin=0, vmax=1)
    if skull.any():
        from scipy.ndimage import binary_erosion
        boundary = skull & ~binary_erosion(skull)
        color = np.zeros((*boundary.shape, 4), np.float32)
        color[boundary] = (0.0, .82, 1.0, .85)
        axs[2].imshow(color)
    if axis:
        y = np.array([0, hu.shape[0]-1], dtype=float)
        x = axis["x_at_center_px"] + axis["slope_dx_per_y"] * (y - axis["center_y_px"])
        axs[2].plot(x, y, color="#ffb12a", linewidth=1.6, label="Skull-based reference")
        axs[2].legend(loc="lower left", fontsize=7, framealpha=.75)
    axs[2].set_title("Skull geometry / reference axis")
    masked = np.full_like(img, .04)
    masked[m] = img[m]
    axs[3].imshow(masked, cmap="gray", vmin=0, vmax=1)
    axs[3].set_title("Masked region (for QC only)")
    status = "QC FLAGS: " + ", ".join(segmentation["flags"]) if segmentation["flags"] else "No automated flags (NOT human approved)"
    fig.suptitle(title + "\n" + status + " | skull axis is NOT measured MLS", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def save_case_contact_sheet(panel_paths, save_to, title):
    if not panel_paths:
        return
    from PIL import ImageOps
    images = []
    for path in panel_paths:
        with Image.open(path) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((1800, 540))
            images.append(thumb.copy())
    width = max(im.width for im in images)
    height = sum(im.height for im in images) + 12 * (len(images)+1)
    canvas = Image.new("RGB", (width+24, height+5), "white")
    y = 12
    for im in images:
        canvas.paste(im, (12, y))
        y += im.height + 12
    canvas.save(save_to, optimize=True)


def run_self_test(output: Path):
    """Synthetic geometry checks only; they do not validate clinical performance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    h = w = 512
    yy, xx = np.mgrid[:h, :w]
    # Skull/soft tissue/artificial intraparenchymal hyperdensity, rotated 6°.
    cx, cy = 256.0, 256.0
    theta = math.radians(6.0)
    xr = (xx-cx) * math.cos(theta) + (yy-cy)*math.sin(theta)
    yr = -(xx-cx) * math.sin(theta) + (yy-cy)*math.cos(theta)
    outer = ((xr/112)**2 + (yr/140)**2) < 1
    inner = ((xr/103)**2 + (yr/130)**2) < 1
    hu = np.full((h, w), -1000., np.float32)
    hu[outer] = 35
    hu[outer & ~inner] = 1000
    hu[inner] = 35
    lesion = (((xr+25)/24)**2 + ((yr-18)/22)**2) < 1
    hu[lesion & inner] = 95
    seg = segment_intracranial_candidate(hu)
    save_panel(hu, seg, output / "synthetic_phantom_QC.png", "SYNTHETIC PHANTOM - not a patient")
    result = {"brain_pixels": int(seg["brain"].sum()), "flags": seg["flags"],
              "axis": seg["axis"], "segmentation_detected": bool(seg["brain"].sum() > 10000)}
    (output / "synthetic_test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["segmentation_detected"] or seg["axis"] is None:
        fail("Synthetic smoke test failed: no brain region or skull axis.")
    if abs(abs(seg["axis"]["axis_tilt_deg"]) - 6.0) > 3.0:
        fail("Synthetic smoke test failed: 6-degree skull tilt estimate is implausible.")
    print("Synthetic geometric test passed. Not a clinical validation.")
    print("Synthetic preview:", output / "synthetic_phantom_QC.png")


def main():
    p = argparse.ArgumentParser(description="CQ500 DICOM -> exploratory intracranial-mask and skull-symmetry QC")
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    p.add_argument("--prior-plan", type=Path, default=DEFAULT_PRIOR_QC)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--case", action="append", default=[], help="Repeatable, e.g. --case CQ500-CT-95")
    p.add_argument("--slices", type=int, default=4, help="Slices per case within middle cerebral levels")
    p.add_argument("--skull-hu", type=float, default=170., help="Exploratory bone-rim threshold in HU")
    p.add_argument("--self-test", action="store_true", help="Run synthetic geometry test without the ZIP")
    p.add_argument("--tilt-tolerance", type=float, default=4.0,
                   help="Review if a slice skull-axis tilt differs by more than this many degrees from series median")
    args = p.parse_args()
    if args.self_test:
        run_self_test(args.output / "synthetic_test")
        return
    if args.slices < 1:
        p.error("--slices must be >= 1")
    if not (100 <= args.skull_hu <= 400):
        p.error("--skull-hu must be in [100,400]")
    if not args.archive.is_file():
        fail(f"Can't find archive.zip at {args.archive}")
    if not zipfile.is_zipfile(args.archive):
        fail(f"Not a readable ZIP: {args.archive}")
    require_reports(args.reports)
    case_ids = list(dict.fromkeys(normalize_case(x) for x in (args.case or DEFAULT_CASES)))
    labels = {r["case_id"]: r for r in read_csv_dicts(args.reports / "case_labels_and_linkage.csv")}
    for c in case_ids:
        if c not in labels or as_float(labels[c].get("has_image"), 0) != 1 or as_float(labels[c].get("has_reads"), 0) != 1:
            fail(f"No matching CT + radiologist annotation case for {c}")
    series = choose_series(read_csv_dicts(args.reports / "series_summary.csv"), case_ids, args.prior_plan)
    print("Reading matching DICOM paths from metadata report...", flush=True)
    rows_by_case = get_paths_from_large_metadata(args.reports / "dicom_metadata.csv", series)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = []
    for c in case_ids:
        plan.append({"case_id": c, "MLS_majority": labels[c].get("MidlineShift_majority", ""),
                     "reader_disagreement": labels[c].get("MidlineShift_reader_disagreement", ""),
                     "selected_series": series[c]["series_folder"], "available_slices": len(rows_by_case[c]),
                     "slice_thickness_mm": series[c].get("header_slice_thickness_mm", "")})
    write_csv(args.output / "case_series_plan.csv", plan, list(plan[0]))
    qc_rows, errors, case_rows = [], [], []
    with zipfile.ZipFile(args.archive, "r") as zf:
        for c in case_ids:
            entries = rows_by_case[c]
            positions = pick_positions(len(entries), args.slices)
            print(f"[{c}] series slices={len(entries)}, sampling={len(positions)}", flush=True)
            previews = []
            case_frames = []
            for pos in positions:
                entry = entries[pos]
                member = entry["file"]
                try:
                    hu, metadata = dicom_to_hu(zf, member)
                    seg = segment_intracranial_candidate(hu, args.skull_hu)
                    # Case selection uses scan index only to prompt review;
                    # ordering direction may vary across hospitals/scanners.
                    # The first/last ~20% of a study can contain skull-base,
                    # face or extreme vertex slices (NOT guaranteed).
                    relative_index = pos / max(1, len(entries)-1)
                    if relative_index < .48 or relative_index > .82:
                        seg["flags"].append("SCAN_POSITION_ANATOMY_REVIEW")
                    seg["ok"] = not seg["flags"]
                    axis = seg["axis"] or {}
                    metrics = seg.get("metrics", {})
                    preview = args.output / "previews" / c / f"slice_{pos+1:04d}.png"
                    row = {"case_id": c, "slice_index_1based": pos + 1, "series_slices": len(entries),
                           "MLS_majority_scan_level": labels[c]["MidlineShift_majority"],
                           "reader_disagreement": labels[c]["MidlineShift_reader_disagreement"],
                           "source_dicom_member": member, "image_position_z": entry.get("image_position_z", ""),
                           "segmentation_status": "REVIEW" if seg["flags"] else "AUTO_QC_PASS_VISUAL_REVIEW_STILL_REQUIRED",
                           "QC_flags": "|".join(seg["flags"]),
                           "axis_x_at_center_px": axis.get("x_at_center_px", ""),
                           "axis_center_y_px": axis.get("center_y_px", ""),
                           "axis_slope_dx_per_y": axis.get("slope_dx_per_y", ""),
                           "skull_axis_tilt_deg": axis.get("axis_tilt_deg", ""),
                           "axis_fit_rmse_px": axis.get("row_center_rmse_px", ""),
                           "skull_pca_elongation": axis.get("skull_pca_elongation", ""),
                           "pixel_spacing_x_mm": metadata["pixel_spacing_x_mm"],
                           "pixel_spacing_y_mm": metadata["pixel_spacing_y_mm"],
                           "upper_internal_air_fraction": metrics.get("upper_internal_air_fraction", ""),
                           "mask_solidity": metrics.get("mask_solidity", ""),
                           "relative_slice_position": round(relative_index, 4),
                           "brain_region_pixels": metrics.get("brain_region_pixels", 0),
                           "brain_frame_fraction": metrics.get("brain_frame_fraction", 0),
                           "brain_to_envelope_ratio": metrics.get("brain_to_envelope_ratio", 0),
                           "skull_rim_pixels": metrics.get("skull_rim_pixels", 0),
                           "brain_region_mean_hu_exploratory": round(float(hu[seg["brain"]].mean()),2) if seg["brain"].any() else "",
                           "preview_png": str(preview)}
                    case_frames.append({"hu": hu, "seg": seg, "preview": preview,
                                        "row": row, "position": pos})
                except Exception as ex:
                    print(f"  ERROR slice {pos+1}: {type(ex).__name__}: {str(ex)[:160]}", flush=True)
                    errors.append({"case_id": c, "slice_index_1based": pos+1,
                                   "source_dicom_member": member,
                                   "error_type": type(ex).__name__, "message": str(ex)[:1000]})
            # A case should have an approximately stable external-skull axis
            # across nearby slices. Deviations are QC *warnings*, not MLS.
            tilts = [float(frame["row"]["skull_axis_tilt_deg"])
                     for frame in case_frames if frame["row"]["skull_axis_tilt_deg"] != ""]
            median_tilt = float(np.median(tilts)) if tilts else float("nan")
            for frame in case_frames:
                r = frame["row"]
                tilt = as_float(r["skull_axis_tilt_deg"])
                deviation = abs(tilt - median_tilt) if np.isfinite(tilt) and np.isfinite(median_tilt) else float("nan")
                r["case_median_skull_tilt_deg"] = round(median_tilt, 3) if np.isfinite(median_tilt) else ""
                r["tilt_deviation_from_case_median_deg"] = round(deviation, 3) if np.isfinite(deviation) else ""
                if np.isfinite(deviation) and deviation > args.tilt_tolerance:
                    frame["seg"]["flags"].append("SKULL_AXIS_TILT_INCONSISTENT")
                r["QC_flags"] = "|".join(frame["seg"]["flags"])
                r["segmentation_status"] = ("AUTO_FLAGS_REVIEW_NEEDED" if r["QC_flags"]
                                            else "NO_AUTO_FLAGS_MANUAL_REVIEW_REQUIRED")
                save_panel(frame["hu"], frame["seg"], frame["preview"],
                    f"{c} | slice {frame['position']+1}/{len(entries)} | MLS majority={labels[c]['MidlineShift_majority']} (scan-level label)")
                previews.append(frame["preview"])
                qc_rows.append(r)
                print(f"  slice {frame['position']+1:3d}: region={r['brain_region_pixels']:>6}, "
                      f"axis={str(r['skull_axis_tilt_deg'])[:7]:<7}, flags={r['QC_flags'] or 'none'}", flush=True)
            contact = args.output / "contact_sheets" / f"{c}_all_QC.png"
            contact.parent.mkdir(parents=True, exist_ok=True)
            if previews:
                save_case_contact_sheet(previews, contact, c)
            no_flag = sum(r["case_id"] == c and not r["QC_flags"] for r in qc_rows)
            with_flags = sum(r["case_id"] == c and bool(r["QC_flags"]) for r in qc_rows)
            case_rows.append({"case_id": c, "MLS_majority": labels[c]["MidlineShift_majority"],
                              "samples_attempted": len(positions), "samples_success": len(previews),
                              "auto_qc_pass": no_flag,  # backwards compatible, NOT approved
                              "need_review": len(previews),  # every mask needs manual review
                              "auto_flagged_slices": with_flags,
                              "manual_review_pending": len(previews),
                              "contact_sheet": str(contact) if previews else ""})
    qc_cols = ["case_id", "slice_index_1based", "series_slices", "MLS_majority_scan_level", "reader_disagreement",
               "source_dicom_member", "image_position_z", "segmentation_status", "QC_flags",
               "axis_x_at_center_px", "axis_center_y_px", "axis_slope_dx_per_y", "skull_axis_tilt_deg", "axis_fit_rmse_px", "skull_pca_elongation",
               "pixel_spacing_x_mm", "pixel_spacing_y_mm", "brain_region_pixels", "brain_frame_fraction",
               "brain_to_envelope_ratio", "skull_rim_pixels", "brain_region_mean_hu_exploratory", "preview_png"]
    write_csv(args.output / "slice_brain_alignment_QC.csv", qc_rows, qc_cols)
    write_csv(args.output / "case_brain_alignment_summary.csv", case_rows,
              ["case_id", "MLS_majority", "samples_attempted", "samples_success", "auto_qc_pass", "need_review",
               "auto_flagged_slices", "manual_review_pending", "contact_sheet"])
    write_csv(args.output / "processing_errors.csv", errors,
              ["case_id", "slice_index_1based", "source_dicom_member", "error_type", "message"])
    # Manual review is an explicit gate. Auto flags NEVER count as human
    # approval. Existing annotations are retained by exact DICOM member path.
    manifest_path = args.output / "manual_review_template.csv"
    previous = {}
    if manifest_path.exists():
        for prior in read_csv_dicts(manifest_path):
            previous[str(prior.get("source_dicom_member", ""))] = prior
    manual_rows = []
    for r in qc_rows:
        key = r["source_dicom_member"]
        existing = previous.get(key, {})
        manual_rows.append({
            "case_id": r["case_id"],
            "slice_index_1based": r["slice_index_1based"],
            "source_dicom_member": key,
            "auto_flags": r["QC_flags"],
            "human_mask_acceptable_1yes_0no": existing.get("human_mask_acceptable_1yes_0no", ""),
            "human_axis_acceptable_1yes_0no": existing.get("human_axis_acceptable_1yes_0no", ""),
            "human_anatomy_valid_1yes_0no": existing.get("human_anatomy_valid_1yes_0no", ""),
            "reviewer_notes": existing.get("reviewer_notes", ""),
            "preview_png": r["preview_png"],
        })
    write_csv(manifest_path, manual_rows,
              ["case_id", "slice_index_1based", "source_dicom_member", "auto_flags",
               "human_mask_acceptable_1yes_0no", "human_axis_acceptable_1yes_0no",
               "human_anatomy_valid_1yes_0no", "reviewer_notes", "preview_png"])
    manually_approved = sum(all(str(r.get(x, "")).strip() == "1" for x in (
        "human_mask_acceptable_1yes_0no", "human_axis_acceptable_1yes_0no",
        "human_anatomy_valid_1yes_0no")) for r in manual_rows)
    manual_pending = sum(any(str(r.get(x, "")).strip() not in ("0", "1") for x in (
        "human_mask_acceptable_1yes_0no", "human_axis_acceptable_1yes_0no",
        "human_anatomy_valid_1yes_0no")) for r in manual_rows)
    # Refresh the case summary using actual review decisions, not merely the
    # existence of auto-generated previews. Preserve previous report columns.
    review_by_case = defaultdict(list)
    for record in manual_rows:
        review_by_case[record["case_id"]].append(record)
    fields = ("human_mask_acceptable_1yes_0no", "human_axis_acceptable_1yes_0no",
              "human_anatomy_valid_1yes_0no")
    for rec in case_rows:
        annotations = review_by_case.get(rec["case_id"], [])
        rec["manual_review_pending"] = sum(
            any(str(a.get(key, "")).strip() not in ("0", "1") for key in fields)
            for a in annotations)
        rec["manual_approved_slices"] = sum(
            all(str(a.get(key, "")).strip() == "1" for key in fields)
            for a in annotations)
        rec["need_review"] = len(annotations) - rec["manual_approved_slices"]
    write_csv(args.output / "case_brain_alignment_summary.csv", case_rows,
              ["case_id", "MLS_majority", "samples_attempted", "samples_success", "auto_qc_pass",
               "need_review", "auto_flagged_slices", "manual_review_pending",
               "manual_approved_slices", "contact_sheet"])
    summary = {
        "cases_requested": len(case_ids),
        "selected_slices_total": sum(r["samples_attempted"] for r in case_rows),
        "slices_decoded_and_previews_saved": len(qc_rows),
        "slices_with_auto_qc_flags": sum(bool(r["QC_flags"]) for r in qc_rows),
        "slices_without_auto_flags_not_human_approved": sum(not r["QC_flags"] for r in qc_rows),
        "slices_pending_human_review": manual_pending,
        "slices_with_explicit_3part_human_approval": manually_approved,
        "processing_errors": len(errors),
        "critical_note": "Auto-QC is heuristic and can MISS orbital/basal leakage. No automated pass is a validation. Manual review is mandatory. External skull axis != MLS.",
        "source": str(args.archive),
        "skull_rim_threshold_hu": args.skull_hu,
    }
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output / "README_RESULTS.txt").write_text(
        "BMEN 600 | Phase 2 - CT Brain/Skull Alignment Quality Control\n\n"
        "Do not use these results as MLS measurements or directly as model inputs yet.\n"
        "The orange line is an estimated EXTERNAL SKULL symmetry axis, not the\n"
        "position of the falx, septum pellucidum or shifted brain structures.\n"
        "The green mask is an exploratory INTRACRANIAL REGION candidate, not\n"
        "a validated parenchyma mask; ventricular CSF may be included.\n"
        "Automatic QC pass is not manual approval. Inspect every panel carefully.\n"
        "The manual_review_template.csv is required for traceable human QC.\n"
        "Reviewers: mark 1=acceptable or 0=reject for mask, skull axis and anatomy.\n"
        "Any unreviewed slice MUST NOT be treated as approved.\n"
        "Image-top internal air or edge series position can suggest basal/eye slices,\n"
        "but these are review triggers rather than validated medical criteria.\n"
        "Scan-level MLS labels do not indicate which particular slice displays MLS.\n"
        "Do not publish DICOM pixels, images or source filenames without data-use review.\n\n"
        "Files:\n  contact_sheets/CASE_all_QC.png - side by side QC previews\n"
        "  slice_brain_alignment_QC.csv - provisional geometry/quality flags\n"
        "  case_brain_alignment_summary.csv - case overview\n"
        "  processing_errors.csv - decoding failures and reasons\n"
        "  case_series_plan.csv - selected series audit trail\n"
        "  manual_review_template.csv - explicit human review (preserved on reruns)\n",
        encoding="utf-8")
    print("\n=== FINISHED ===")
    print(json.dumps(summary, indent=2))
    print("Results folder:", args.output)
    print("For next review, share contact sheets, slice_brain_alignment_QC.csv and manual_review_template.csv (without identifiers).")
    print("IMPORTANT: Automatic QC must NOT be treated as medical segmentation validation.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
