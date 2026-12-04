#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BMEN 600 | CQ500 CT visual quality-control, phase 1.

Reads selected CT slices directly from archive.zip (no full extraction).
Uses case-level radiologist labels from the previous inspector's reports.
Does NOT train a model, calculate midline shift in mm, or use prediction scores.

Example:
    py BMEN600_CT_Visual_QC.py --plan-only
    py BMEN600_CT_Visual_QC.py --per-class 4 --slices 7
    py BMEN600_CT_Visual_QC.py --case CQ500-CT-1
    py BMEN600_CT_Visual_QC.py --case CQ500-CT-4
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = BASE / "archive.zip"
DEFAULT_REPORTS = BASE / "BMEN600_CQ500_Deep_Report"
DEFAULT_OUTPUT = BASE / "BMEN600_CT_Visual_QC_Results"

# Scoring is based on CT acquisition and reconstruction, NOT on the target label.
UNCOMPRESSED_UIDS = {"1.2.840.10008.1.2", "1.2.840.10008.1.2.1"}


def number(value, default=float("nan")):
    try:
        x = float(value)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def case_name(raw):
    raw = str(raw).strip()
    match = re.search(r"CQ500[-_ ]?CT[-_ ]?(\d+)$", raw, flags=re.I)
    if match:
        return f"CQ500-CT-{int(match.group(1))}"
    if raw.isdigit():
        return f"CQ500-CT-{int(raw)}"
    raise ValueError(f"Unrecognized case ID: {raw}")


def is_yes(value):
    return number(value, 0) == 1


def load_reports(folder):
    labels_path = folder / "case_labels_and_linkage.csv"
    series_path = folder / "series_summary.csv"
    meta_path = folder / "dicom_metadata.csv"
    for path in (labels_path, series_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run BMEN600_CQ500_Inspector.py first."
            )
    labels = pd.read_csv(labels_path, low_memory=False)
    series = pd.read_csv(series_path, low_memory=False)
    required_label_cols = {
        "case_id", "has_image", "has_reads", "MidlineShift_majority",
        "MidlineShift_reader_disagreement", "R1_MidlineShift",
        "R2_MidlineShift", "R3_MidlineShift",
    }
    required_series_cols = {
        "case_id", "series_folder", "dicom_file_count",
        "header_slice_thickness_mm", "transfer_syntax",
    }
    for name, df, cols in (("labels", labels, required_label_cols),
                           ("series", series, required_series_cols)):
        missing = cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing {name} columns: {sorted(missing)}")
    return labels, series, meta_path


def rank_series(rec):
    """Deterministic, label-blind preference for a diagnostic brain CT series."""
    path = str(rec["series_folder"]).lower()
    count = number(rec["dicom_file_count"], 0)
    thickness = number(rec["header_slice_thickness_mm"])
    syntax = str(rec["transfer_syntax"]).strip()
    score = 0.0

    if any(t in path for t in ("post contrast", "with contrast", "oral iv",
                                   "angio", "cta", "perfusion", "4cc sec")):
        score -= 100
    if any(t in path for t in ("bone", "scout", "localizer")):
        score -= 90
    if "plain" in path or "non contrast" in path or "noncontrast" in path:
        score += 40
    if any(t in path for t in ("3mm", "5mm", "2.55mm")):
        score += 8
    if 2.5 <= thickness <= 5.5:
        score += 30
    elif 0.4 <= thickness < 2.5:
        score += 7
    if 24 <= count <= 100:
        score += 18
    elif count >= 16:
        score += 5
    if syntax in UNCOMPRESSED_UIDS:
        score += 4  # preview convenience, not a diagnostic claim
    return score


def choose_series(series):
    options = {}
    for rec in series.to_dict("records"):
        case_id = str(rec["case_id"])
        if number(rec["dicom_file_count"], 0) < 16:
            continue
        score = rank_series(rec)
        prior = options.get(case_id)
        if prior is None or score > prior["_rank"]:
            options[case_id] = {**rec, "_rank": score}
    return options


def choose_cases(labels, choices, requested, per_class, disagreement, seed):
    eligible = labels.loc[
        labels["has_image"].map(is_yes) & labels["has_reads"].map(is_yes)
    ].copy()
    eligible["target"] = eligible["MidlineShift_majority"].map(lambda x: number(x))
    eligible = eligible.loc[eligible["target"].isin([0, 1])]
    eligible = eligible.loc[eligible["case_id"].isin(choices)]
    if requested:
        ids = [case_name(x) for x in requested]
        missing = [i for i in ids if i not in set(eligible.case_id)]
        if missing:
            raise ValueError(f"No linked images + reference labels for: {missing}")
        order = {v: i for i, v in enumerate(ids)}
        selected = eligible.loc[eligible.case_id.isin(ids)].copy()
        selected["_order"] = selected.case_id.map(order)
        return selected.sort_values("_order").to_dict("records")

    if not disagreement:
        eligible = eligible.loc[
            eligible["MidlineShift_reader_disagreement"].map(lambda x: number(x, 1) == 0)
        ]
    rng = random.Random(seed)
    selected = []
    for target in (1, 0):
        pool = eligible.loc[eligible.target == target].to_dict("records")
        # Sample from reasonably suitable series, but retain case diversity.
        pool.sort(key=lambda r: choices[r["case_id"]]["_rank"], reverse=True)
        shortlist = pool[:max(40, per_class * 8)]
        chosen = rng.sample(shortlist, min(per_class, len(shortlist)))
        selected.extend(chosen)
    return selected


def members_for_selected_cases(metadata_file, selected_series):
    """Stream large previous metadata CSV; retain paths only for chosen series."""
    required = ["file", "case_id", "series_folder", "image_position_z",
                "instance_number", "transfer_syntax"]
    lookup = {(r["case_id"], r["series_folder"]) for r in selected_series}
    result = {key: [] for key in lookup}
    try:
        chunks = pd.read_csv(metadata_file, usecols=required,
                             chunksize=25000, low_memory=False)
        for chunk in chunks:
            matches = chunk.loc[
                [tuple(t) in lookup for t in zip(chunk.case_id, chunk.series_folder)]
            ]
            for rec in matches.to_dict("records"):
                result[(rec["case_id"], rec["series_folder"])].append(rec)
    except ValueError as exc:
        raise ValueError(f"DICOM metadata missing required columns: {exc}") from exc
    for key, rows in result.items():
        # Prefer physical slice coordinate; fall back to InstanceNumber.
        z_count = sum(np.isfinite(number(r["image_position_z"])) for r in rows)
        if rows and z_count >= len(rows) * .8:
            rows.sort(key=lambda r: (number(r["image_position_z"], 1e15),
                                     str(r["file"])))
        else:
            rows.sort(key=lambda r: (number(r["instance_number"], 1e15),
                                     str(r["file"])))
        # Guard against repeated SOP files already represented in metadata.
        unique = []
        seen = set()
        for r in rows:
            if r["file"] not in seen:
                unique.append(r)
                seen.add(r["file"])
        result[key] = unique
    return result


def sample_positions(n, how_many):
    if n <= 0:
        return []
    if n <= how_many:
        return list(range(n))
    return sorted(set(int(round(x)) for x in np.linspace((n - 1) * .12,
                                                          (n - 1) * .88, how_many)))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def window_hu(hu, level, width, invert=False):
    low = level - width / 2
    img = np.clip((hu - low) / width, 0, 1)
    if invert:
        img = 1 - img
    return img


def read_dicom_slice(zf, member, pydicom):
    # ZipFile.read decompresses ONLY this one entry, not the full 27GB archive.
    payload = zf.read(member)
    dataset = pydicom.dcmread(io.BytesIO(payload))
    pixel = np.asarray(dataset.pixel_array)
    if pixel.ndim == 3 and pixel.shape[0] == 1:
        pixel = pixel[0]
    if pixel.ndim != 2:
        raise ValueError(f"Expected 2D CT slice, got {pixel.shape}")
    if hasattr(dataset, "ModalityLUTSequence"):
        from pydicom.pixels.processing import apply_modality_lut
        hu = np.asarray(apply_modality_lut(pixel, dataset), dtype=np.float32)
    else:
        slope = number(getattr(dataset, "RescaleSlope", 1), 1)
        intercept = number(getattr(dataset, "RescaleIntercept", 0), 0)
        hu = pixel.astype(np.float32) * slope + intercept
    spacing = getattr(dataset, "PixelSpacing", None)
    spacing_txt = "/".join(str(x) for x in spacing) if spacing is not None else "unknown"
    return hu, {
        "height": int(hu.shape[0]), "width": int(hu.shape[1]),
        "spacing_mm": spacing_txt,
        "slope": float(number(getattr(dataset, "RescaleSlope", 1), 1)),
        "intercept": float(number(getattr(dataset, "RescaleIntercept", 0), 0)),
        "syntax": str(getattr(dataset.file_meta, "TransferSyntaxUID", "unknown")),
        "monochrome1": str(getattr(dataset, "PhotometricInterpretation", "")) == "MONOCHROME1",
    }


def make_montage(case, series, frames, output_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not frames:
        return
    n = len(frames)
    fig, axes = plt.subplots(2, n, figsize=(max(10, 2.75 * n), 6.2),
                             squeeze=False, constrained_layout=True)
    for col, frame in enumerate(frames):
        hu = frame["hu"]
        invert = frame["details"]["monochrome1"]
        for row, (name, level, width) in enumerate([
            ("Brain", 40, 80), ("Wide / subdural", 80, 200)
        ]):
            ax = axes[row, col]
            ax.imshow(window_hu(hu, level, width, invert), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            ax.set_title(f"{name} | slice {frame['position'] + 1}/{frame['total']}", fontsize=8)
    reader_votes = ", ".join(str(int(number(case[f"R{i}_MidlineShift"])))
                             for i in (1, 2, 3))
    label = "MLS+" if number(case["MidlineShift_majority"]) == 1 else "MLS-"
    agreement = "disagreement" if is_yes(case["MidlineShift_reader_disagreement"]) else "unanimous"
    description = str(series["series_folder"]).split("/")[-1]
    fig.suptitle(
        f"{case['case_id']}  |  {label} (readers: {reader_votes}; {agreement})\n"
        f"Selected series: {description}   |   QC preview, NOT a model prediction",
        fontsize=11
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="BMEN600 CQ500 visual CT QA (no full ZIP extraction)")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-class", type=int, default=4,
                        help="Number of MLS-positive and MLS-negative cases (default 4 each)")
    parser.add_argument("--slices", type=int, default=7,
                        help="Evenly distributed slices per case (default 7)")
    parser.add_argument("--case", action="append", default=[],
                        help="Explicit case ID; may specify multiple times")
    parser.add_argument("--include-disagreement", action="store_true",
                        help="Include cases where the 3 radiologists disagree")
    parser.add_argument("--seed", type=int, default=604)
    parser.add_argument("--plan-only", action="store_true",
                        help="Produce candidate plan without decoding images")
    args = parser.parse_args()
    if args.slices < 1 or args.per_class < 1:
        parser.error("--slices and --per-class must be positive")
    if not args.archive.is_file():
        parser.error(f"Missing archive: {args.archive}")
    if not zipfile.is_zipfile(args.archive):
        parser.error(f"Not a valid ZIP: {args.archive}")

    try:
        labels, series, meta_file = load_reports(args.reports)
        options = choose_series(series)
        cases = choose_cases(labels, options, args.case, args.per_class,
                             args.include_disagreement, args.seed)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"INPUT ERROR: {exc}")
    if not cases:
        sys.exit("No eligible linked cases found")
    picked_series = [options[c["case_id"]] for c in cases]
    print(f"Selected {len(cases)} cases, reading slice paths from {meta_file.name}...")
    members = members_for_selected_cases(meta_file, picked_series)
    args.output.mkdir(parents=True, exist_ok=True)

    plan = []
    for c, s in zip(cases, picked_series):
        key = (c["case_id"], s["series_folder"])
        plan.append({
            "case_id": c["case_id"],
            "label_majority": int(number(c["MidlineShift_majority"])),
            "R1": int(number(c["R1_MidlineShift"])),
            "R2": int(number(c["R2_MidlineShift"])),
            "R3": int(number(c["R3_MidlineShift"])),
            "reader_disagreement": int(is_yes(c["MidlineShift_reader_disagreement"])),
            "selected_series": s["series_folder"],
            "series_score": s["_rank"],
            "reported_series_files": int(number(s["dicom_file_count"], 0)),
            "paths_found": len(members[key]),
            "slice_thickness_mm": s["header_slice_thickness_mm"],
            "transfer_syntax": s["transfer_syntax"],
        })
    plan_cols = list(plan[0])
    write_csv(args.output / "preview_plan.csv", plan, plan_cols)
    print(f"Plan: {args.output / 'preview_plan.csv'}")
    if args.plan_only:
        print("Plan-only mode: no DICOM pixels were decoded.")
        return

    try:
        import pydicom
        import matplotlib  # noqa: F401
    except ImportError as exc:
        sys.exit("Missing dependency: " + str(exc) + "\nRun: "
                 "py -m pip install pydicom numpy pandas matplotlib pillow "
                 "pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg")

    results, slice_rows, errors = [], [], []
    with zipfile.ZipFile(args.archive, "r") as zf:
        for i, (case, series_rec) in enumerate(zip(cases, picked_series), 1):
            case_id = case["case_id"]
            image_rows = members[(case_id, series_rec["series_folder"])]
            positions = sample_positions(len(image_rows), args.slices)
            frames = []
            print(f"[{i}/{len(cases)}] {case_id} "
                  f"label={int(number(case['MidlineShift_majority']))} "
                  f"series slices={len(image_rows)}, sampling={len(positions)}", flush=True)
            for pos in positions:
                member = str(image_rows[pos]["file"])
                try:
                    hu, details = read_dicom_slice(zf, member, pydicom)
                    frames.append({"hu": hu, "details": details,
                                   "position": pos, "total": len(image_rows)})
                    slice_rows.append({
                        "case_id": case_id, "slice_index": pos,
                        "source_file_in_zip": member,
                        "z_position": image_rows[pos]["image_position_z"],
                        "min_hu": round(float(np.min(hu)), 1),
                        "max_hu": round(float(np.max(hu)), 1),
                        "mean_hu_whole_image": round(float(np.mean(hu)), 2),
                        # Whole-image mean includes air/bone: NOT a brain feature.
                        "pixel_spacing_mm": details["spacing_mm"],
                        "shape": f"{details['height']}x{details['width']}",
                        "transfer_syntax": details["syntax"],
                    })
                except Exception as exc:
                    errors.append({"case_id": case_id, "source_file_in_zip": member,
                                   "error_type": type(exc).__name__, "message": str(exc)[:600]})
                    print(f"  ERROR slice {pos}: {type(exc).__name__}: {str(exc)[:160]}")
            picture = args.output / "previews" / f"{case_id}.png"
            if frames:
                make_montage(case, series_rec, frames, picture)
            results.append({"case_id": case_id,
                            "label_majority": int(number(case["MidlineShift_majority"])),
                            "selected_images": len(positions), "decoded_images": len(frames),
                            "failed_images": len(positions)-len(frames),
                            "preview_file": str(picture) if frames else ""})
    write_csv(args.output / "case_qc_results.csv", results,
              ["case_id", "label_majority", "selected_images", "decoded_images",
               "failed_images", "preview_file"])
    write_csv(args.output / "slice_qc_results.csv", slice_rows,
              ["case_id", "slice_index", "source_file_in_zip", "z_position",
               "min_hu", "max_hu", "mean_hu_whole_image", "pixel_spacing_mm",
               "shape", "transfer_syntax"])
    write_csv(args.output / "decoding_errors.csv", errors,
              ["case_id", "source_file_in_zip", "error_type", "message"])
    succeeded = sum(r["decoded_images"] > 0 for r in results)
    total_read = len(slice_rows)
    notes = [
        "BMEN 600 | CQ500 visual CT quality control",
        f"Selected cases: {len(cases)}",
        f"Cases with at least 1 decoded image: {succeeded}",
        f"Slices successfully decoded: {total_read}",
        f"Slice decoding failures: {len(errors)}",
        "Labels: radiologist majority vote; NOT measured midline shift (mm).",
        "Preview windows: brain (L40 W80 HU), wide/subdural (L80 W200 HU).",
        "Series are selected by image-series metadata, not prediction labels.",
        "Mean HU in slice_qc_results includes background and skull; do NOT use as brain HU.",
        "No model has been trained; this is only inspection and quality control.",
        "Avoid publishing source DICOM, original patient identifiers, or previews without dataset permission.",
        "For JPEG Lossless/JPEG2000 decoding: pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg",
    ]
    (args.output / "readme_results.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("\n" + "\n".join(notes[:5]))
    print(f"Output: {args.output}")
    if errors:
        print("If failures mention JPEG plugins, install the codecs shown in readme_results.txt.")


if __name__ == "__main__":
    main()
