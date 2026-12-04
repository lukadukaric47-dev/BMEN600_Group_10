#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BMEN 600 | CQ500 interpretable CT features and case-level ML.

Purpose
-------
Class-project-scale analysis of the question:
    Do simple CT bilateral-asymmetry features add value to conventional
    intracranial CT intensity features for detecting radiologist-labeled MLS?

One independent row per CQ500 CT *case*, not per slice. Labels are majority
votes of three readers. Labels are NOT slice-local and are NOT MLS in mm.

Requires outputs from BMEN600_CQ500_Inspector.py:
  BMEN600_CQ500_Deep_Report/
    case_labels_and_linkage.csv, series_summary.csv, dicom_metadata.csv
and the original archive.zip in the script's folder.

Examples (PowerShell, from project directory):
  py BMEN600_CQ500_Features_and_ML.py --mode extract --limit-per-class 5
  py BMEN600_CQ500_Features_and_ML.py --mode all
  py BMEN600_CQ500_Features_and_ML.py --mode train
  py BMEN600_CQ500_Features_and_ML.py --mode extract --case CQ500-CT-115

This code is an exploratory research pipeline, not a clinical diagnostic system.
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import io
import json
import math
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DEFAULT_REPORTS = ROOT / "BMEN600_CQ500_Deep_Report"
DEFAULT_OUTPUT = ROOT / "BMEN600_ML_Results_v2"
SEED = 600
FEATURE_VERSION = "CQ500_16features_v2_2026-11-06"
# These cases were selected for image inspection during the exploratory phase.
# Do not place previously inspected/developed-on cases in the final holdout.
ALREADY_INSPECTED_CASES = (
    "CQ500-CT-95", "CQ500-CT-115", "CQ500-CT-426",
    "CQ500-CT-310", "CQ500-CT-155", "CQ500-CT-234",
    "CQ500-CT-295", "CQ500-CT-374",
)

# Pre-specified: feature groups must not depend on observed outcomes.
INTENSITY_BASE = ("hu_mean", "hu_std", "hu_p90", "hu_fraction_gt50")
ASYMMETRY_BASE = ("asym_mean_abs_delta", "asym_pair_mae", "asym_pair_p90", "asym_pair_fraction_gt20")
AGGREGATIONS = ("mean", "max")
INTENSITY_FEATURES = [f"{name}_{agg}" for name in INTENSITY_BASE for agg in AGGREGATIONS]
ASYMMETRY_FEATURES = [f"{name}_{agg}" for name in ASYMMETRY_BASE for agg in AGGREGATIONS]
COMBINED_FEATURES = INTENSITY_FEATURES + ASYMMETRY_FEATURES
ACQUISITION_FEATURES = ["series_slice_count", "series_thickness_mm", "spacing_x_mm", "spacing_y_mm"]
FEATURE_GROUPS = {
    "intensity": INTENSITY_FEATURES,
    "asymmetry": ASYMMETRY_FEATURES,
    "combined": COMBINED_FEATURES,
    "acquisition_control": ACQUISITION_FEATURES,
}


def as_number(x, default=np.nan):
    try:
        value = float(x)
        return value if np.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def require_inputs(archive: Path, reports: Path):
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise FileNotFoundError(f"Missing/invalid DICOM archive: {archive}")
    for name in ("case_labels_and_linkage.csv", "series_summary.csv", "dicom_metadata.csv"):
        if not (reports / name).is_file():
            raise FileNotFoundError(f"Missing {reports / name}. Run CQ500 Inspector first.")


def series_score(row: dict) -> float:
    """Fixed label-blind preference for a standard, noncontrast brain series."""
    name = str(row.get("series_folder", "")).lower()
    n = as_number(row.get("dicom_file_count"), 0)
    t = as_number(row.get("header_slice_thickness_mm"))
    score = 0.0
    if any(s in name for s in ("angiog", "angio", "cta", "perfusion", "scout", "localizer", "post contrast", "with contrast")):
        score -= 120
    if any(s in name for s in ("bone", "bony")):
        score -= 90
    if any(s in name for s in ("plain", "non contrast", "noncontrast", "pre contrast")):
        score += 35
    if 2.0 <= t <= 5.5:
        score += 25
    elif 0.4 <= t < 2:
        score += 5
    if 25 <= n <= 120:
        score += 15
    elif n >= 16:
        score += 3
    return score


def selected_cases_and_series(reports: Path, limit_per_class: int, wanted_cases: list[str], min_series_slices: int):
    labels = pd.read_csv(reports / "case_labels_and_linkage.csv", low_memory=False)
    series = pd.read_csv(reports / "series_summary.csv", low_memory=False)
    label_cols = {"case_id", "has_image", "has_reads", "MidlineShift_majority", "MidlineShift_reader_disagreement"}
    series_cols = {"case_id", "series_folder", "dicom_file_count", "header_slice_thickness_mm"}
    if label_cols - set(labels.columns):
        raise ValueError(f"Missing label columns: {sorted(label_cols - set(labels.columns))}")
    if series_cols - set(series.columns):
        raise ValueError(f"Missing series columns: {sorted(series_cols - set(series.columns))}")
    candidates = {}
    for rec in series.to_dict("records"):
        case = str(rec.get("case_id", ""))
        n = as_number(rec.get("dicom_file_count"), 0)
        if n < min_series_slices:
            continue
        rec["_series_score"] = series_score(rec)
        current = candidates.get(case)
        if current is None or (rec["_series_score"], n, rec["series_folder"]) > (current["_series_score"], as_number(current["dicom_file_count"], 0), current["series_folder"]):
            candidates[case] = rec
    usable = labels.loc[(labels.has_image == 1) & (labels.has_reads == 1)].copy()
    usable["label"] = pd.to_numeric(usable["MidlineShift_majority"], errors="coerce")
    usable = usable.loc[usable.label.isin((0, 1)) & usable.case_id.isin(candidates)].copy()
    if wanted_cases:
        selected_ids = set(wanted_cases)
        not_present = selected_ids - set(usable.case_id)
        if not_present:
            raise ValueError(f"Requested cases lack linked image+label+series: {sorted(not_present)}")
        usable = usable.loc[usable.case_id.isin(selected_ids)]
    elif limit_per_class > 0:
        # Deterministic stratified selection for a local smoke test only.
        selected = []
        for y in (1, 0):
            group = usable.loc[usable.label == y].sample(frac=1.0, random_state=SEED + y)
            selected.append(group.head(limit_per_class))
        usable = pd.concat(selected, ignore_index=True)
    usable = usable.sort_values("case_id").reset_index(drop=True)
    rows = []
    for rec in usable.to_dict("records"):
        case = str(rec["case_id"])
        s = candidates[case]
        rows.append({
            "case_id": case,
            "label_MLS": int(rec["label"]),
            "reader_disagreement": int(as_number(rec.get("MidlineShift_reader_disagreement"), 1)),
            "selected_series": str(s["series_folder"]),
            "series_slice_count": int(as_number(s["dicom_file_count"], 0)),
            "series_thickness_mm": as_number(s["header_slice_thickness_mm"]),
            "series_score": s["_series_score"],
        })
    return rows


def paths_for_selected_series(meta_path: Path, selected_rows: list[dict]):
    selected = {row["case_id"]: row["selected_series"] for row in selected_rows}
    paths = {case: [] for case in selected}
    with meta_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        must = {"file", "case_id", "series_folder", "image_position_z", "instance_number"}
        if must - set(reader.fieldnames or []):
            raise ValueError("dicom_metadata.csv missing columns: " + ", ".join(sorted(must - set(reader.fieldnames or []))))
        for rec in reader:
            case = rec["case_id"]
            if case in selected and rec["series_folder"] == selected[case]:
                paths[case].append(rec)
    for case, recs in paths.items():
        recs = list({rec["file"]: rec for rec in recs}.values())
        have_z = sum(np.isfinite(as_number(rec["image_position_z"])) for rec in recs)
        order_key = "image_position_z" if recs and have_z >= 0.8 * len(recs) else "instance_number"
        recs.sort(key=lambda rec: (as_number(rec[order_key], 1e15), rec["file"]))
        paths[case] = recs
    return paths


def choose_positions(n: int, count: int, lo: float, hi: float) -> list[int]:
    """Central-to-upper slices; percentiles are not anatomical landmarks."""
    if n <= 0:
        return []
    if n <= count:
        return list(range(n))
    return sorted(set(int(round(x)) for x in np.linspace(lo * (n - 1), hi * (n - 1), count)))


def largest_component(binary: np.ndarray):
    labels, count = ndi.label(binary)
    if count == 0:
        return np.zeros(binary.shape, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == np.argmax(sizes)


def convex_binary_mask(binary: np.ndarray):
    points = np.argwhere(binary)
    if len(points) < 4:
        return np.zeros_like(binary, dtype=bool)
    points = points[::max(1, len(points) // 14000)]
    xy = points[:, [1, 0]].astype(float)
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return np.zeros_like(binary, dtype=bool)
    im = Image.new("1", (binary.shape[1], binary.shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(xy[i]) for i in hull.vertices], fill=1)
    return np.asarray(im, dtype=bool)


def segmentation_and_skull_reference(hu: np.ndarray):
    """Rule-based INTRACRANIAL ROI candidate; NOT a validated parenchyma mask.

    Reference is the principal axis of the OUTER skull geometry only, never the
    pathology's displaced structures. This reference is NOT measured MLS.
    """
    if hu.ndim != 2 or min(hu.shape) < 128:
        raise ValueError("Unexpected CT matrix")
    h, w = hu.shape
    finite = np.isfinite(hu)
    head = finite & (hu > -450)
    head = ndi.binary_closing(head, iterations=3)
    head = ndi.binary_opening(head, iterations=1)
    head = largest_component(head)
    head = ndi.binary_fill_holes(head)
    dist = ndi.distance_transform_edt(head)
    rim = head & (dist <= min(h, w) * (35.0 / 512)) & (hu >= 170)
    rim = ndi.binary_opening(rim, iterations=1)
    hull = convex_binary_mask(rim)
    if not hull.any():
        raise ValueError("Skull hull not found")
    inner = ndi.binary_erosion(hull, iterations=max(2, round(min(h, w) * 4 / 512)))
    tissue = finite & (hu > -45) & (hu < 180)
    brain = inner & ~ndi.binary_dilation(rim, iterations=3) & tissue
    brain = ndi.binary_closing(brain, iterations=2)
    brain = largest_component(brain)
    brain = ndi.binary_fill_holes(brain) & inner
    frac = float(np.mean(brain))
    ratio = float(brain.sum() / max(int(hull.sum()), 1))
    if frac < 0.035 or frac > 0.50 or ratio < 0.38 or ratio > 0.94:
        raise ValueError(f"Implausible intracranial mask area fraction={frac:.3f}, ratio={ratio:.3f}")
    ys, xs = np.where(hull)
    if len(xs) < 200:
        raise ValueError("Skull geometry too small")
    cx, cy = float(xs.mean()), float(ys.mean())
    cov = np.cov(np.stack((xs - cx, ys - cy)))
    eigvalues, eigvectors = np.linalg.eigh(cov)
    vx, vy = eigvectors[:, -1]
    if abs(vy) < .2:
        raise ValueError("Unstable skull principal axis")
    # direction vector (dx, dy) with dx / dy = slope
    slope = float(vx / vy)
    if abs(math.degrees(math.atan(slope))) > 18:
        raise ValueError("Skull angle too steep for exploratory asymmetry feature")
    return brain, (cx, cy, slope), {"mask_frame_fraction": frac, "mask_envelope_ratio": ratio,
                                     "skull_axis_deg": math.degrees(math.atan(slope))}


def dicom_hu(zf: zipfile.ZipFile, member: str):
    import pydicom
    raw = zf.read(member)  # read ONE ZIP member at a time
    ds = pydicom.dcmread(io.BytesIO(raw))
    if str(getattr(ds, "Modality", "CT")) != "CT":
        raise ValueError("Not CT modality")
    arr = np.asarray(ds.pixel_array)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected one axial CT slice, got {arr.shape}")
    slope = as_number(getattr(ds, "RescaleSlope", 1), 1)
    intercept = as_number(getattr(ds, "RescaleIntercept", 0), 0)
    hu = arr.astype(np.float32) * slope + intercept
    spacing = getattr(ds, "PixelSpacing", None)
    sx = as_number(spacing[1]) if spacing is not None and len(spacing) >= 2 else np.nan
    sy = as_number(spacing[0]) if spacing is not None and len(spacing) >= 2 else np.nan
    return hu, sx, sy


def slice_features(hu: np.ndarray, mask: np.ndarray, axis: tuple[float, float, float]):
    """Pre-specified intensity and bilateral-image-asymmetry features.

    Bilateral MAE is a *pixel symmetry descriptor*, NOT displacement in mm.
    Mirror around external-skull PCA axis. Include only valid intracranial pairs.
    """
    valid = mask & np.isfinite(hu)
    brain_vals = np.clip(hu[valid], -20, 120)
    if brain_vals.size < 200:
        raise ValueError("Too few intracranial pixels")
    result = {
        "hu_mean": float(np.mean(brain_vals)),
        "hu_std": float(np.std(brain_vals)),
        "hu_p90": float(np.percentile(brain_vals, 90)),
        "hu_fraction_gt50": float(np.mean(brain_vals > 50)),
    }
    cx, cy, slope = axis
    yy, xx = np.where(valid)
    # Only left-side points, paired with their reflection across the skull axis.
    left = xx < (cx + slope * (yy - cy) - 1)
    xx = xx[left].astype(np.float32)
    yy = yy[left].astype(np.float32)
    if len(xx) < 150:
        raise ValueError("Not enough bilateral candidate pairs")
    # Reflection of coordinates about line with direction (slope,1).
    vx = xx - cx
    vy = yy - cy
    s = slope
    denom = 1 + s * s
    dot = (s * vx + vy) / denom
    reflected_x = (cx + 2 * s * dot - vx).astype(np.float32)
    reflected_y = (cy + 2 * dot - vy).astype(np.float32)
    in_frame = ((reflected_x >= 0) & (reflected_x < hu.shape[1] - 1) &
                (reflected_y >= 0) & (reflected_y < hu.shape[0] - 1))
    xx, yy = xx[in_frame], yy[in_frame]
    reflected_x, reflected_y = reflected_x[in_frame], reflected_y[in_frame]
    # nearest neighbor for valid mask and bilinear for HU.
    reflect_mask = ndi.map_coordinates(valid.astype(np.uint8),
                                      [reflected_y, reflected_x], order=0, mode="constant", cval=0) > 0
    xx, yy = xx[reflect_mask], yy[reflect_mask]
    reflected_x, reflected_y = reflected_x[reflect_mask], reflected_y[reflect_mask]
    if len(xx) < 150:
        raise ValueError("Not enough valid paired intracranial pixels")
    # Small Gaussian smoothing attenuates grid effects from fractional reflections.
    smooth_hu = ndi.gaussian_filter(np.clip(hu, -20, 120).astype(np.float32), 0.75)
    left_vals = ndi.map_coordinates(smooth_hu, [yy, xx], order=1)
    right_vals = ndi.map_coordinates(smooth_hu, [reflected_y, reflected_x], order=1)
    diff = np.abs(left_vals - right_vals)
    result.update({
        "asym_mean_abs_delta": float(abs(left_vals.mean() - right_vals.mean())),
        "asym_pair_mae": float(np.mean(diff)),
        "asym_pair_p90": float(np.percentile(diff, 90)),
        "asym_pair_fraction_gt20": float(np.mean(diff > 20)),
    })
    return result


def aggregate_case_features(slice_rows: list[dict], case: dict, sx: float, sy: float):
    data = {k: v for k, v in case.items() if not k.startswith("_")}
    for group in (INTENSITY_BASE, ASYMMETRY_BASE):
        for feat in group:
            vals = [float(row[feat]) for row in slice_rows if np.isfinite(row.get(feat, np.nan))]
            data[f"{feat}_mean"] = float(np.mean(vals)) if vals else np.nan
            data[f"{feat}_max"] = float(np.max(vals)) if vals else np.nan
    data["spacing_x_mm"] = sx
    data["spacing_y_mm"] = sy
    data["usable_slices"] = len(slice_rows)
    data["mean_mask_fraction"] = float(np.mean([r["mask_frame_fraction"] for r in slice_rows])) if slice_rows else np.nan
    data["mean_axis_tilt_deg"] = float(np.mean([r["skull_axis_deg"] for r in slice_rows])) if slice_rows else np.nan
    return data


def save_table(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)



def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _manifest_fingerprint(rows):
    # Include image/annotation linkage and series choice so changes are detectable.
    fields = ("case_id", "label_MLS", "selected_series", "series_slice_count", "series_thickness_mm")
    payload = [
        {k: (str(r[k]) if k in ("case_id", "selected_series") else
             (None if not np.isfinite(as_number(r.get(k))) else float(r[k])))
         for k in fields}
        for r in sorted(rows, key=lambda a: a["case_id"])
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def ensure_frozen_split(reports: Path, output: Path, test_fraction: float, seed: int,
                        min_series_slices: int, rebuild: bool = False):
    """Create a stratified CASE-LEVEL split BEFORE image feature extraction.

    Every CQ500 case appears only in train or test; previously inspected cases
    are deliberately reserved for development/training. Test labels are present
    only in the protected manifest, and never used to select a classifier.
    """
    source_cases = selected_cases_and_series(reports, 0, [], min_series_slices)
    if not source_cases:
        raise ValueError("No source cases for split.")
    case_by_id = {r["case_id"]: r for r in source_cases}
    expected_hash = _manifest_fingerprint(source_cases)
    csv_path = output / "case_split_manifest.csv"
    policy_path = output / "split_policy.json"
    test_outputs = [output / "holdout_metrics.csv", output / "holdout_predictions.csv"]

    if rebuild and (any(p.exists() for p in test_outputs) or
                    (output / "patient_feature_table.csv").exists() or
                    (output / "extraction_status.csv").exists()):
        raise ValueError("Cannot rebuild split once extraction or testing has begun. "
                         "Use a NEW --output folder for a genuinely new analysis.")
    if csv_path.exists() and not rebuild:
        if not policy_path.exists():
            raise ValueError("Split manifest exists without split_policy.json. Do NOT guess; use a fresh --output folder.")
        saved_policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if (saved_policy.get("source_fingerprint") != expected_hash or
                saved_policy.get("seed") != seed or
                abs(saved_policy.get("test_fraction", -1) - test_fraction) > 1e-9 or
                saved_policy.get("min_series_slices") != min_series_slices):
            raise ValueError("Saved split configuration/source has changed. Use the original settings or a NEW output directory.")
        manifest = pd.read_csv(csv_path)
        if manifest.case_id.duplicated().any():
            raise ValueError("Split manifest contains duplicate case IDs.")
        if set(manifest.case_id) != set(case_by_id) or not set(manifest.split.unique()) <= {"train", "test"}:
            raise ValueError("Split manifest case roster or split values are inconsistent.")
        for r in manifest.to_dict("records"):
            reference = case_by_id[r["case_id"]]
            if (int(r["label_MLS"]) != reference["label_MLS"] or
                    str(r["selected_series"]) != reference["selected_series"]):
                raise ValueError("Split manifest label/series mismatch for " + r["case_id"])
        print(f"Reusing FROZEN split from {csv_path}", flush=True)
    else:
        if csv_path.exists() and rebuild:
            print("WARNING: rebuilding an unevaluated split at explicit user request.", flush=True)
        protected = set(ALREADY_INSPECTED_CASES).intersection(case_by_id)
        assignments = {key: "train" for key in case_by_id}
        rng = np.random.default_rng(seed)
        for label in (0, 1):
            all_label = [r["case_id"] for r in source_cases if r["label_MLS"] == label]
            options = sorted(set(all_label) - protected)
            target_test_n = round(test_fraction * len(all_label))
            if not 1 <= target_test_n < len(options):
                raise ValueError(f"Cannot allocate test subset for class={label}.")
            sampled = rng.choice(options, size=target_test_n, replace=False)
            for case_id in sampled:
                assignments[str(case_id)] = "test"
        manifest = pd.DataFrame([{
            **r, "split": assignments[r["case_id"]],
            "protected_development_case": int(r["case_id"] in protected)
        } for r in source_cases]).sort_values("case_id").reset_index(drop=True)
        manifest.to_csv(csv_path, index=False)
        _write_json(policy_path, {
            "source_fingerprint": expected_hash,
            "source_case_count": len(source_cases),
            "seed": seed,
            "test_fraction": test_fraction,
            "min_series_slices": min_series_slices,
            "already_inspected_cases_forced_train": sorted(protected),
            "split_method": "Fixed-seed stratified case-level random selection from previously uninspected cases",
            "target": "MidlineShift_majority (3 readers), not millimeters",
            "test_protection": "Never inspect test labels during model selection or adapt feature extraction to test performance.",
        })
        print(f"Created FROZEN split: {csv_path}", flush=True)

    summary = manifest.groupby(["split", "label_MLS"]).size().unstack(fill_value=0)
    for which in ("train", "test"):
        part = manifest[manifest.split == which]
        npos = int((part.label_MLS == 1).sum())
        nneg = int((part.label_MLS == 0).sum())
        print(f"  {which}: {len(part)} cases; MLS+ {npos}; MLS- {nneg}", flush=True)
        if npos == 0 or nneg == 0:
            raise ValueError(f"Split {which} has only one class.")
    return manifest


def extraction_params(args):
    return {
        "feature_version": FEATURE_VERSION,
        "slices": args.slices,
        "slice_start": args.slice_start,
        "slice_end": args.slice_end,
        "min_series_slices": args.min_series_slices,
        "min_usable_slices": args.min_usable_slices,
    }


def verify_feature_cache(output: Path, args):
    """Never silently mix features computed with different settings/scripts."""
    current = extraction_params(args)
    config_path = output / "feature_extraction_config.json"
    feature_path = output / "patient_feature_table.csv"
    if config_path.is_file():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved != current and not args.redo:
            raise ValueError("Feature settings changed since previous extraction. Use a NEW --output folder "
                             "or explicitly re-extract with --redo. Do not mix incompatible feature tables.")
    elif feature_path.is_file() and not args.redo:
        raise ValueError("Old cached features have no version/config. Use --redo (re-extract) or NEW --output folder.")
    if not config_path.exists() or args.redo:
        _write_json(config_path, current)


def process_cases(archive: Path, reports: Path, output: Path, args, manifest: pd.DataFrame):
    require_inputs(archive, reports)
    try:
        import pydicom  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("pydicom is missing. Install it with: py -m pip install pydicom") from exc
    verify_feature_cache(output, args)
    raw = selected_cases_and_series(reports, 0, [], args.min_series_slices)
    by_case = {r["case_id"]: r for r in raw}
    selected = manifest.copy()
    if args.case or args.limit_per_class:
        # Pilot images may be inspected, so they MUST come from TRAIN only.
        selected = selected.loc[selected.split == "train"].copy()
        if args.case:
            explicit = set(args.case)
            if explicit - set(selected.case_id):
                raise ValueError("--case only allows TRAIN cases; requested IDs are missing or in held-out TEST: " +
                                 str(sorted(explicit - set(selected.case_id))))
            selected = selected.loc[selected.case_id.isin(explicit)]
        elif args.limit_per_class:
            parts = []
            for label in (0, 1):
                group = selected.loc[selected.label_MLS == label]
                parts.append(group.sample(n=min(len(group), args.limit_per_class),
                                          random_state=args.seed + label))
            selected = pd.concat(parts, ignore_index=True)
    cases = [by_case[case_id] for case_id in selected.sort_values("case_id").case_id]
    if not cases:
        raise ValueError("No eligible cases to extract.")
    print(f"Selected {len(cases)} cases for feature extraction; "
          f"MLS+={sum(r['label_MLS'] for r in cases)}. "
          f"Pilot={'yes' if (args.case or args.limit_per_class) else 'no'}.", flush=True)
    paths = paths_for_selected_series(reports / "dicom_metadata.csv", cases)
    feature_path = output / "patient_feature_table.csv"
    status_path = output / "extraction_status.csv"
    error_path = output / "extraction_errors.csv"
    records = {}
    statuses = {}
    errors = []
    if not args.redo:
        if feature_path.exists():
            cache = pd.read_csv(feature_path, low_memory=False)
            if cache.case_id.duplicated().any():
                raise ValueError("Duplicate cases in cached features; refusing to resume")
            records = {r["case_id"]: r for r in cache.to_dict("records")}
            for case_id, row in records.items():
                if case_id not in by_case or row.get("selected_series") != by_case[case_id]["selected_series"]:
                    raise ValueError("Stale or conflicting cached selected series for " + case_id)
                if int(row.get("label_MLS", -1)) != by_case[case_id]["label_MLS"]:
                    raise ValueError("Label mismatch in cached features for " + case_id)
        if status_path.exists():
            statuses = {r["case_id"]: r for r in pd.read_csv(status_path).to_dict("records")}
        if error_path.exists():
            errors = pd.read_csv(error_path).to_dict("records")
    else:
        print("--redo: discarding previous cached feature/extraction-status rows.", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        for index, case in enumerate(cases, 1):
            case_id = case["case_id"]
            if (case_id in statuses and
                    statuses[case_id].get("status") == "success" and not args.redo):
                print(f"[{index}/{len(cases)}] {case_id}: already successful (cached)")
                continue
            # Retry previously failed cases after a missing JPEG decoder is installed.
            errors = [row for row in errors if row.get("case_id") != case_id]
            listing = paths[case_id]
            ix_list = choose_positions(len(listing), args.slices, args.slice_start, args.slice_end)
            features = []
            failed = 0
            sx_values = []
            sy_values = []
            for sample_idx in ix_list:
                member = listing[sample_idx]["file"]
                try:
                    hu, sx, sy = dicom_hu(zf, member)
                    mask, axis, qc = segmentation_and_skull_reference(hu)
                    f = slice_features(hu, mask, axis)
                    features.append({**f, **qc})
                    if np.isfinite(sx): sx_values.append(sx)
                    if np.isfinite(sy): sy_values.append(sy)
                except Exception as exc:
                    failed += 1
                    errors.append({"case_id": case_id, "sample_index": sample_idx,
                                   "error_type": type(exc).__name__, "reason": str(exc)[:260]})
            ok = len(features) >= args.min_usable_slices
            if ok:
                row = aggregate_case_features(features, case,
                    float(np.median(sx_values)) if sx_values else np.nan,
                    float(np.median(sy_values)) if sy_values else np.nan)
                row["slices_attempted"] = len(ix_list)
                row["slices_failed"] = failed
                records[case_id] = row
            statuses[case_id] = {
                "case_id": case_id,
                "status": "success" if ok else "failed_qc_or_decode",
                "label_MLS": case["label_MLS"],
                "slices_attempted": len(ix_list),
                "slices_usable": len(features),
                "slices_failed": failed,
                "reason": "" if ok else "Fewer than minimum usable CT slices",
            }
            print(f"[{index}/{len(cases)}] {case_id}: "
                  f"{'OK' if ok else 'EXCLUDED'} {len(features)}/{len(ix_list)} slices", flush=True)
            # Checkpoint after each case, so interruptions are resumable.
            if records:
                save_table(feature_path, [records[k] for k in sorted(records)])
            else:
                pd.DataFrame(columns=["case_id", "label_MLS", "selected_series"] +
                             COMBINED_FEATURES).to_csv(feature_path, index=False)
            save_table(status_path, [statuses[k] for k in sorted(statuses)])
            pd.DataFrame(errors, columns=["case_id", "sample_index", "error_type", "reason"]).to_csv(
                error_path, index=False)

    complete = [r for r in cases if r["case_id"] in records]
    _write_json(output / "extraction_summary.json", {
        "selected_in_current_run": len(cases),
        "selected_positive": sum(r["label_MLS"] for r in cases),
        "successful_selected_cases": len(complete),
        "failed_selected_cases": len(cases) - len(complete),
        "total_attempted_across_runs": len(statuses),
        "total_feature_rows_across_runs": len(records),
        "pilot_mode": bool(args.case or args.limit_per_class),
        "notes": ["One row per CT case", "All slices belong to the same case",
                  "Masks/axes are unvalidated exploratory ROI estimators",
                  "See extraction_status.csv for inclusion/exclusion audit"]
    })
    print(f"Feature table: {feature_path}")
    print(f"Extraction status: {status_path}")
    if args.limit_per_class or args.case:
        print("PILOT ONLY: no final ML evaluation should run until full extraction is complete.")


def metrics_dict(y, probabilities, threshold=0.5):
    from sklearn.metrics import (confusion_matrix, roc_auc_score, average_precision_score,
                                 precision_score, recall_score, f1_score, balanced_accuracy_score)
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "threshold": threshold,
    }


def stratified_bootstrap_intervals(y, prob, repeats=1000, seed=SEED):
    """Approximate case-level 95% CIs with stratified resampling.

    Unlike refitting the training model, this estimates prediction uncertainty
    conditional on the held-out sample and the fitted model. It is NOT a clinical
    validation interval or a guarantee of generalization.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    zero = np.where(y == 0)[0]
    one = np.where(y == 1)[0]
    metrics = ("roc_auc", "average_precision", "balanced_accuracy", "sensitivity", "specificity")
    if min(len(zero), len(one)) < 2:
        return {f"{m}_{suffix}": np.nan for m in metrics for suffix in ("ci_low", "ci_high")}
    scores = {metric: [] for metric in metrics}
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(zero, size=len(zero), replace=True),
                              rng.choice(one, size=len(one), replace=True)])
        yy = y[idx]
        pp = prob[idx]
        predicted = pp >= 0.5
        # Fixed class denominators in each stratified bootstrap sample.
        sensitivity = float(np.mean(predicted[yy == 1]))
        specificity = float(np.mean(~predicted[yy == 0]))
        scores["sensitivity"].append(sensitivity)
        scores["specificity"].append(specificity)
        scores["balanced_accuracy"].append((sensitivity + specificity) / 2)
        scores["roc_auc"].append(float(roc_auc_score(yy, pp)))
        scores["average_precision"].append(float(average_precision_score(yy, pp)))
    bounds = {}
    for metric, values in scores.items():
        bounds[f"{metric}_ci_low"], bounds[f"{metric}_ci_high"] = [
            float(v) for v in np.percentile(values, [2.5, 97.5])
        ]
    return bounds


def _construct_model(model_name, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if model_name == "LogisticRegression":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), LogisticRegression(max_iter=3000,
                                                                  class_weight="balanced",
                                                                  random_state=seed))
    if model_name == "RandomForest":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RandomForestClassifier(n_estimators=250, min_samples_leaf=3,
                                                    class_weight="balanced_subsample",
                                                    random_state=seed, n_jobs=-1))
    raise ValueError(f"Unknown model: {model_name}")


def _prepare_training_data(output: Path, manifest: pd.DataFrame):
    path = output / "patient_feature_table.csv"
    status_path = output / "extraction_status.csv"
    if not path.is_file() or not status_path.is_file():
        raise FileNotFoundError("Missing extracted data/status. Run --mode all without --limit-per-class.")
    df = pd.read_csv(path, low_memory=False)
    statuses = pd.read_csv(status_path, low_memory=False)
    if df.empty:
        raise ValueError("Feature table is empty; run full extraction first.")
    if df.case_id.duplicated().any() or statuses.case_id.duplicated().any():
        raise ValueError("Duplicate case IDs detected in feature or extraction status tables.")
    if set(statuses.case_id) != set(manifest.case_id):
        remaining = sorted(set(manifest.case_id) - set(statuses.case_id))
        extra = sorted(set(statuses.case_id) - set(manifest.case_id))
        raise ValueError(f"Full feature extraction has not completed. "
                         f"Unattempted cases: {len(remaining)} (e.g. {remaining[:4]}); unexpected cases: {extra[:4]}. "
                         "Run --mode extract without --limit-per-class, then train.")
    if set(df.case_id) - set(manifest.case_id):
        raise ValueError("Feature table contains cases absent from the frozen manifest.")
    good = statuses.loc[statuses.status == "success"].case_id
    if set(good) != set(df.case_id):
        raise ValueError("Extraction successes and feature rows do not agree; please audit tables.")
    df = df.merge(manifest[["case_id", "split", "label_MLS", "selected_series"]],
                  on="case_id", how="left", validate="one_to_one", suffixes=("", "_manifest"))
    if (df.label_MLS.astype(int) != df.label_MLS_manifest.astype(int)).any():
        raise ValueError("Feature table contains mismatched MLS labels.")
    if (df.selected_series.fillna("") != df.selected_series_manifest.fillna("")).any():
        raise ValueError("Selected series changed since frozen manifest.")
    df = df.drop(columns=["label_MLS_manifest", "selected_series_manifest"])
    required = COMBINED_FEATURES + ACQUISITION_FEATURES
    absent = [k for k in required if k not in df.columns]
    if absent:
        raise ValueError("Missing feature columns: " + ", ".join(absent))
    train = df[df.split == "train"].copy().sort_values("case_id")
    test = df[df.split == "test"].copy().sort_values("case_id")
    if train.empty or test.empty:
        raise ValueError("Train/Test split is empty after extraction.")
    if sum(train.label_MLS == 1) < 20 or sum(test.label_MLS == 1) < 5:
        raise ValueError("Too few successfully extracted MLS-positive cases for reliable split evaluation; "
                         "inspect extraction_errors.csv and data quality.")
    for name, part in (("train", train), ("test", test)):
        if part[required].apply(pd.to_numeric, errors="coerce").isna().all().any():
            bad = part[required].columns[part[required].apply(pd.to_numeric, errors="coerce").isna().all()]
            raise ValueError(f"Completely missing features in {name}: {list(bad)}")
    exclusions = manifest.loc[~manifest.case_id.isin(df.case_id)].copy()
    status_map = statuses.set_index("case_id")["status"].to_dict()
    exclusions["exclusion_reason"] = exclusions.case_id.map(status_map)
    exclusions.to_csv(output / "dataset_exclusions.csv", index=False)
    rows = []
    for which, part in (("train", train), ("test", test)):
        source = manifest[manifest.split == which]
        rows.append({"split": which, "planned_cases": len(source),
                     "planned_MLS_positive": int(sum(source.label_MLS == 1)),
                     "planned_MLS_negative": int(sum(source.label_MLS == 0)),
                     "analyzed_cases": len(part),
                     "analyzed_MLS_positive": int(sum(part.label_MLS == 1)),
                     "analyzed_MLS_negative": int(sum(part.label_MLS == 0)),
                     "excluded_cases": len(source) - len(part)})
    pd.DataFrame(rows).to_csv(output / "dataset_split_summary.csv", index=False)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_and_evaluate(output: Path, manifest: pd.DataFrame, args):
    """Train-only CV model selection; exactly one final test evaluation.

    Heldout cases never influence feature-group choice, hyperparameters, or
    the threshold (pre-specified at 0.50). All preprocessing is within each fold.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay
    from joblib import dump

    if (output / "holdout_metrics.csv").exists() and not args.recompute_final:
        print("FINAL TEST ALREADY EVALUATED. Previous results preserved. "
              "Use --recompute-final ONLY with a documented reason in your research log.")
        return
    train, test = _prepare_training_data(output, manifest)
    print(f"Training/validation: {len(train)} cases; MLS+ {int(sum(train.label_MLS == 1))}")
    print(f"Protected final test: {len(test)} cases; MLS+ {int(sum(test.label_MLS == 1))}")
    y_train = train.label_MLS.to_numpy(dtype=int)
    y_test = test.label_MLS.to_numpy(dtype=int)
    if np.bincount(y_train).min() < 5:
        raise ValueError("Too few positives for five stratified training folds.")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    candidates = [(g, m) for g in ("intensity", "asymmetry", "combined")
                  for m in ("LogisticRegression", "RandomForest")]
    candidates.append(("acquisition_control", "LogisticRegression"))
    comparison = []
    oof = pd.DataFrame({"case_id": train.case_id, "ground_truth_MLS": y_train,
                        "reader_disagreement": train.get("reader_disagreement", np.nan)})
    curves = {}
    for group, model_name in candidates:
        cols = FEATURE_GROUPS[group]
        X_train = train[cols].apply(pd.to_numeric, errors="coerce")
        estimator = _construct_model(model_name, args.seed)
        # Each case's probability comes from a fit that did not train on that case.
        probabilities = cross_val_predict(estimator, X_train, y_train,
                                          cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        scores = metrics_dict(y_train, probabilities)
        scores.update({"feature_group": group, "model": model_name,
                       "train_cases": len(train), "train_MLS_positive": int(y_train.sum()),
                       "cv_folds": 5})
        comparison.append(scores)
        name = f"{group}__{model_name}"
        oof[f"prob_{name}"] = probabilities
        oof[f"pred_{name}"] = (probabilities >= 0.5).astype(int)
        curves[name] = (roc_curve(y_train, probabilities),
                        precision_recall_curve(y_train, probabilities))
        print(f"TRAIN CV: {name}: AP={scores['average_precision']:.3f}; "
              f"ROC-AUC={scores['roc_auc']:.3f}; "
              f"BA={scores['balanced_accuracy']:.3f}", flush=True)

    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(output / "model_comparison.csv", index=False)
    oof.to_csv(output / "out_of_fold_predictions.csv", index=False)
    # Select ONLY using training out-of-fold average precision.
    eligible = comparison_df.loc[comparison_df.feature_group != "acquisition_control"].copy()
    eligible = eligible.sort_values(["average_precision", "roc_auc", "feature_group", "model"],
                                    ascending=[False, False, True, True])
    winner = eligible.iloc[0]
    best_group, best_model = str(winner.feature_group), str(winner.model)
    print(f"SELECTED BY TRAIN CV ONLY: {best_group} + {best_model}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for name, (roc, pr) in curves.items():
        if name.startswith("acquisition_control"):
            continue
        fpr, tpr, _ = roc
        precision, recall, _ = pr
        axes[0].plot(fpr, tpr, label=name.replace("__", " / "), alpha=.85)
        axes[1].plot(recall, precision, label=name.replace("__", " / "), alpha=.85)
    axes[0].plot([0, 1], [0, 1], ls="--", color="gray", label="Chance")
    axes[1].axhline(y_train.mean(), ls="--", color="gray", label="Train prevalence")
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Training-only 5-fold OOF ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Training-only 5-fold OOF PR")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(output / "roc_pr_curves.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    display = comparison_df.sort_values("average_precision")
    labels = [f"{a} / {b}" for a, b in zip(display.feature_group, display.model)]
    ax.barh(np.arange(len(display)), display.average_precision.to_numpy())
    ax.axvline(y_train.mean(), ls="--", color="gray", label="Train positive prevalence")
    ax.set(yticks=np.arange(len(display)), yticklabels=labels, xlim=(0, 1),
           xlabel="Average precision (training OOF)", title="Training-only model comparison")
    ax.legend()
    fig.savefig(output / "model_ap_comparison.png", dpi=160, facecolor="white")
    plt.close(fig)

    # No test-case feature or label is used before this point.
    best_features = FEATURE_GROUPS[best_group]
    final_estimator = _construct_model(best_model, args.seed)
    final_estimator.fit(train[best_features].apply(pd.to_numeric, errors="coerce"), y_train)
    probs_test = final_estimator.predict_proba(
        test[best_features].apply(pd.to_numeric, errors="coerce"))[:, 1]
    values = metrics_dict(y_test, probs_test)
    values.update(stratified_bootstrap_intervals(y_test, probs_test, repeats=1000,
                                                  seed=args.seed))
    final_row = {
        "feature_group": best_group, "model": best_model,
        "selection_metric": "training_5fold_OOF_average_precision",
        "holdout_cases": len(test), "holdout_positive": int(y_test.sum()),
        "holdout_negative": int(len(test) - y_test.sum()),
        **values
    }
    pd.DataFrame([final_row]).to_csv(output / "holdout_metrics.csv", index=False)
    pd.DataFrame({
        "case_id": test.case_id, "ground_truth_MLS": y_test,
        "predicted_probability_MLS": probs_test,
        "predicted_label_MLS": (probs_test >= 0.5).astype(int),
        "reader_disagreement": test.get("reader_disagreement", np.nan)
    }).to_csv(output / "holdout_predictions.csv", index=False)
    dump({"model": final_estimator, "features": best_features, "threshold": 0.5,
          "selected_by": "training-only CV average precision"}, output / "final_model.joblib")

    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(y_test, (probs_test >= .5).astype(int),
                                            labels=[0, 1], display_labels=["MLS-", "MLS+"],
                                            ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Final untouched holdout (case level)")
    fig.savefig(output / "holdout_confusion_matrix.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    fpr, tpr, _ = roc_curve(y_test, probs_test)
    pre, rec, _ = precision_recall_curve(y_test, probs_test)
    axes[0].plot(fpr, tpr, label=f"ROC-AUC {values['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], ls="--", color="gray")
    axes[1].plot(rec, pre, label=f"AP {values['average_precision']:.3f}")
    axes[1].axhline(y_test.mean(), ls="--", color="gray", label="Test prevalence")
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Holdout ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Holdout PR")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(output / "holdout_roc_pr.png", dpi=160, facecolor="white")
    plt.close(fig)

    _write_json(output / "ml_run_summary.json", {
        "seed": args.seed,
        "target": "Radiologist majority-vote presence/absence of MLS at CASE level, not mm",
        "independent_unit": "One CQ500 CT case; actual unique-patient status not independently verified",
        "train_cases": len(train), "test_cases": len(test),
        "train_positive": int(y_train.sum()), "test_positive": int(y_test.sum()),
        "feature_sets": FEATURE_GROUPS,
        "selection": "Highest average precision from five-fold out-of-fold TRAIN predictions",
        "winning_features": best_group, "winning_model": best_model,
        "threshold": 0.5, "test_used_in_selection": False,
        "bootstrap": "1000 stratified case-level resamples of fixed test predictions; approximate CIs, no refitting",
        "test_validity_limits": [
            "One institutional dataset; no external clinical validation",
            "Some cases have three-reader disagreement; majority vote is imperfect",
            "Skull-based approximate intracranial ROI has not been validated with manual brain masks",
            "Only sampled slices from one selected diagnostic CT series per case",
            "Case ID treated as independent; verify that cases do not repeat the same patient",
            "Clinical Midline Shift displacement (mm) is not provided by these labels",
            "Do not use the protected test to tune the model or choose image thresholds",
        ]
    })
    print("FINAL HOLDOUT (one evaluation):", flush=True)
    print(f"  ROC-AUC={values['roc_auc']:.3f}, AP={values['average_precision']:.3f}, "
          f"BA={values['balanced_accuracy']:.3f}", flush=True)
    print(f"  Sens={values['sensitivity']:.3f}, Spec={values['specificity']:.3f}", flush=True)
    print(f"  TN={values['TN']} FP={values['FP']} FN={values['FN']} TP={values['TP']}", flush=True)
    print(f"Results: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="BMEN600 CQ500: case-level frozen 80/20 train/test + train-only 5-fold CV")
    parser.add_argument("--archive", type=Path, default=ROOT / "archive.zip")
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=("split", "extract", "train", "all"), default="all")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rebuild-split", action="store_true",
                        help="Only before final holdout evaluation; must be explicitly requested")
    parser.add_argument("--recompute-final", action="store_true",
                        help="Explicitly overwrite a previously evaluated final test (discouraged)")
    parser.add_argument("--limit-per-class", type=int, default=0,
                        help="PILOT only: N MLS+ and N MLS- from TRAIN cases; zero = full dataset")
    parser.add_argument("--case", action="append", default=[],
                        help="PILOT only: specific TRAIN case IDs; cannot inspect TEST cases")
    parser.add_argument("--slices", type=int, default=7)
    parser.add_argument("--slice-start", type=float, default=.54)
    parser.add_argument("--slice-end", type=float, default=.78)
    parser.add_argument("--min-series-slices", type=int, default=16)
    parser.add_argument("--min-usable-slices", type=int, default=3)
    parser.add_argument("--redo", action="store_true",
                        help="Clear cached feature rows and recompute requested cases")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 0.5:
        parser.error("--test-fraction must be between 0 and 0.5")
    if args.min_usable_slices < 1 or args.slices < args.min_usable_slices:
        parser.error("--slices must be >= --min-usable-slices >= 1")
    if not (0 <= args.slice_start < args.slice_end <= 1):
        parser.error("Need 0 <= --slice-start < --slice-end <= 1")
    if args.limit_per_class < 0:
        parser.error("--limit-per-class cannot be negative")
    if args.mode in ("train", "all") and (args.limit_per_class or args.case):
        parser.error("Pilot selection is only supported with --mode extract, not final model evaluation")
    if args.rebuild_split and args.mode not in ("split", "extract"):
        parser.error("--rebuild-split only allowed before training/evaluation")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        manifest = ensure_frozen_split(args.reports, args.output,
                                       args.test_fraction, args.seed,
                                       args.min_series_slices,
                                       args.rebuild_split)
        if args.mode == "split":
            print("Split created/validated; no DICOM images were processed.")
            return
        if args.mode in ("extract", "all"):
            process_cases(args.archive, args.reports, args.output, args, manifest)
        if args.mode in ("train", "all"):
            train_and_evaluate(args.output, manifest, args)
    except (FileNotFoundError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        sys.exit(f"\nERROR: {exc}")


if __name__ == "__main__":
    main()
