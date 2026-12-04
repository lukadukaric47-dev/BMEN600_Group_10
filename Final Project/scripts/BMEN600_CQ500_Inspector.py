#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BMEN 600 - CQ500 deep archive inspector (v2.0)

Scans the complete contents of archive.zip without extracting the archive.
- Inventories ALL files.
- Profiles ALL columns of reads.csv and prediction_probabilities.csv.
- Reads DICOM HEADERS for ALL .dcm files by default (pixel arrays are NOT decoded).
- Links CQ500 image case IDs to radiologist reads and model probabilities.
- Builds transparent per-reader / majority-vote MidlineShift labels, notes disagreements.
- Summarizes cases, studies, series, header tags, and missing image-label matches.
- Optionally tests pixel decoding on a few images (no images are exported).

Requirements: Python 3.9+; py -m pip install pydicom
Optional for --pixel-samples: numpy and a JPEG-Lossless decoder, such as pylibjpeg-libjpeg.

Example commands (PowerShell):
  py -m pip install pydicom
  py BMEN600_CQ500_Deep_Inspector.py --quick
  py BMEN600_CQ500_Deep_Inspector.py
  py BMEN600_CQ500_Deep_Inspector.py --pixel-samples 4

--quick inventories all files, but reads DICOM headers only for the first file
in each series. The normal command reads every DICOM header. Both modes fully
read the two small CSV files. No ZIP contents are extracted to disk.

NOTE: CQ500 radiologist labels describe the presence of MidlineShift (binary),
not the measured displacement in millimeters. Never treat probability columns
as ground truth. Majority vote is a derived label, not automatically an
official adjudicated consensus; examine reader disagreements.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import hmac
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path

# archive.zip is expected next to this script (same convention as the other scripts).
DEFAULT_ZIP = Path(__file__).resolve().parent / "archive.zip"
CASE_PATTERN = re.compile(r"CQ500[\s_-]*CT[\s_-]*(\d+)\b", re.IGNORECASE)
READER_PATTERN = re.compile(r"^R([123]):(.+)$")
CSV_CANDIDATES = {"reads.csv", "prediction_probabilities.csv"}
HEADER_COLUMNS = [
    "file", "case_id", "series_folder", "header_status", "study_hash", "series_hash",
    "modality", "sop_class", "rows", "columns", "instance_number", "image_position_z",
    "image_orientation", "pixel_spacing", "slice_thickness", "spacing_between_slices",
    "rescale_slope", "rescale_intercept", "window_center", "window_width",
    "bits_allocated", "bits_stored", "photometric_interpretation", "image_type",
    "convolution_kernel", "reconstruction_diameter", "kVp", "exposure", "transfer_syntax",
    "pixel_data_present", "patient_id_present", "number_of_frames", "header_tag_count"
]
REPORT_COLUMNS = ["file", "file_type", "uncompressed_bytes", "compressed_bytes", "case_id", "series_folder"]
READER_FEATURES = [
    "ICH", "IPH", "IVH", "SDH", "EDH", "SAH", "BleedLocation-Left",
    "BleedLocation-Right", "ChronicBleed", "Fracture", "CalvarialFracture",
    "OtherFracture", "MassEffect", "MidlineShift"
]


def make_case_id(text: str) -> str:
    match = CASE_PATTERN.search(str(text))
    return f"CQ500-CT-{int(match.group(1))}" if match else ""


def normalize_str(value) -> str:
    if value is None:
        return ""
    try:
        return str(value)
    except Exception:
        return ""


def safe_float(value):
    try:
        num = float(normalize_str(value).strip())
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def binary_value(value):
    s = normalize_str(value).strip().lower()
    if s in ("1", "1.0", "true", "yes", "positive", "present"):
        return 1
    if s in ("0", "0.0", "false", "no", "negative", "absent"):
        return 0
    return None


def consensus(votes):
    """At least two agreeing reader votes; ties or 0/1 vote => unknown."""
    vals = [v for v in votes if v is not None]
    if vals.count(1) >= 2:
        return 1
    if vals.count(0) >= 2:
        return 0
    return None


def redact_hash(value, key: bytes) -> str:
    s = normalize_str(value)
    return hmac.new(key, s.encode("utf-8", errors="replace"), hashlib.sha256).hexdigest()[:16] if s else ""


def get(ds, keyword):
    try:
        return ds.get(keyword, "")
    except Exception:
        return ""


def field(ds, keyword):
    value = get(ds, keyword)
    if value == "":
        return ""
    if isinstance(value, (list, tuple)):
        return "\\".join(map(normalize_str, value))
    return normalize_str(value)


def z_pos(ds):
    pos = get(ds, "ImagePositionPatient")
    try:
        return normalize_str(pos[2]) if len(pos) >= 3 else ""
    except (TypeError, IndexError):
        return ""


def read_dicom_header(stream, filename, case_id, folder, secret, pydicom):
    # stop_before_pixels=True is crucial for 165,269 large images.
    ds = pydicom.dcmread(stream, stop_before_pixels=True, force=False)
    meta = getattr(ds, "file_meta", None)
    syntax = normalize_str(get(meta, "TransferSyntaxUID")) if meta is not None else ""
    output = {
        "file": filename, "case_id": case_id, "series_folder": folder,
        "header_status": "ok", "study_hash": redact_hash(field(ds, "StudyInstanceUID"), secret),
        "series_hash": redact_hash(field(ds, "SeriesInstanceUID"), secret),
        "modality": field(ds, "Modality"), "sop_class": field(ds, "SOPClassUID"),
        "rows": field(ds, "Rows"), "columns": field(ds, "Columns"),
        "instance_number": field(ds, "InstanceNumber"), "image_position_z": z_pos(ds),
        "image_orientation": field(ds, "ImageOrientationPatient"),
        "pixel_spacing": field(ds, "PixelSpacing"),
        "slice_thickness": field(ds, "SliceThickness"),
        "spacing_between_slices": field(ds, "SpacingBetweenSlices"),
        "rescale_slope": field(ds, "RescaleSlope"),
        "rescale_intercept": field(ds, "RescaleIntercept"),
        "window_center": field(ds, "WindowCenter"),
        "window_width": field(ds, "WindowWidth"),
        "bits_allocated": field(ds, "BitsAllocated"),
        "bits_stored": field(ds, "BitsStored"),
        "photometric_interpretation": field(ds, "PhotometricInterpretation"),
        "image_type": field(ds, "ImageType"),
        "convolution_kernel": field(ds, "ConvolutionKernel"),
        "reconstruction_diameter": field(ds, "ReconstructionDiameter"),
        "kVp": field(ds, "KVP"), "exposure": field(ds, "Exposure"),
        "transfer_syntax": syntax,
        # PixelData deliberately not loaded; this checks only if DICOM header
        # contains a standard pixel element reference. Usually blank under stop_before_pixels.
        "pixel_data_present": "not_checked_header_only",
        "patient_id_present": int(bool(field(ds, "PatientID"))),
        "number_of_frames": field(ds, "NumberOfFrames"),
        "header_tag_count": len(ds),
    }
    return output, ds


def reader_summary(rows):
    output = []
    for feature in READER_FEATURES:
        examined, complete, unanimous, split, majority_pos, majority_neg, unresolved = 0, 0, 0, 0, 0, 0, 0
        for row in rows.values():
            vs = [binary_value(row.get(f"R{i}:{feature}")) for i in (1, 2, 3)]
            present = [v for v in vs if v is not None]
            if present:
                examined += 1
            if len(present) == 3:
                complete += 1
                if len(set(present)) == 1:
                    unanimous += 1
                else:
                    split += 1
            maj = consensus(vs)
            if maj == 1:
                majority_pos += 1
            elif maj == 0:
                majority_neg += 1
            else:
                unresolved += 1
        output.append({"feature": feature, "cases_with_any_read": examined,
                       "cases_with_three_reads": complete, "unanimous_among_three": unanimous,
                       "split_among_three": split, "majority_positive": majority_pos,
                       "majority_negative": majority_neg, "no_majority_or_missing": unresolved})
    return output


def read_csv_member(zf, info):
    # All rows are included in the two small annotation CSVs (~491 rows each).
    with zf.open(info) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="") as txt:
            reader = csv.DictReader(txt)
            return list(reader), (reader.fieldnames or [])


def value_profile(rows, column):
    values = [normalize_str(r.get(column)).strip() for r in rows]
    valid = [v for v in values if v != ""]
    freq = collections.Counter(valid)
    nums = [safe_float(v) for v in valid]
    numeric = len(valid) > 0 and all(v is not None for v in nums)
    return {
        "column": column, "total_rows": len(rows), "nonempty": len(valid),
        "missing": len(rows) - len(valid), "distinct_values": len(freq),
        "numeric": int(numeric),
        "min": min(nums) if numeric else "", "max": max(nums) if numeric else "",
        "mean": round(sum(nums) / len(nums), 6) if numeric else "",
        # Avoid leaking raw text examples: only binary/categorical counts.
        "counts_0": freq.get("0", 0) + freq.get("0.0", 0),
        "counts_1": freq.get("1", 0) + freq.get("1.0", 0),
        "n_other_values": len(valid) - freq.get("0", 0) - freq.get("0.0", 0) - freq.get("1", 0) - freq.get("1.0", 0)
    }


def writer_for(path, names):
    handle = path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
    writer.writeheader()
    return handle, writer


def save_csv(path, rows, columns):
    f, writer = writer_for(path, columns)
    try:
        writer.writerows(rows)
    finally:
        f.close()


def png_free_pixel_check(zf, info, case_id, pydicom):
    # Only a small, explicit sample; this is NOT brain segmentation or MLS measurement.
    try:
        import numpy as np
    except ImportError:
        return {"file": info.filename, "case_id": case_id, "status": "numpy_not_installed",
                "note": "Install: py -m pip install numpy"}
    try:
        with zf.open(info) as raw:
            ds = pydicom.dcmread(io.BytesIO(raw.read()))
        arr = ds.pixel_array.astype("float32")
        slope = safe_float(get(ds, "RescaleSlope"))
        intercept = safe_float(get(ds, "RescaleIntercept"))
        hu = arr * (slope if slope is not None else 1.0) + (intercept if intercept is not None else 0.0)
        return {"file": info.filename, "case_id": case_id, "status": "pixel_decoded",
                "shape": " x ".join(map(str, arr.shape)),
                "min_pixel": round(float(np.nanmin(arr)), 2),
                "max_pixel": round(float(np.nanmax(arr)), 2),
                "mean_hu_full_image": round(float(np.nanmean(hu)), 2),
                "note": "Full image includes bone/air; not a brain-only metric or MLS measurement."}
    except Exception as error:
        return {"file": info.filename, "case_id": case_id, "status": "pixel_decode_failed",
                "note": f"{type(error).__name__}: {str(error)[:280]} (JPEG Lossless may need pylibjpeg-libjpeg)"}


def main():
    parser = argparse.ArgumentParser(description="Comprehensive CQ500 ZIP / Midline Shift dataset inspector")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ZIP, help="Path to archive.zip")
    parser.add_argument("--output", type=Path, default=None, help="Report directory")
    parser.add_argument("--quick", action="store_true", help="Read one DICOM header per series; inventory all files")
    parser.add_argument("--inventory-only", action="store_true", help="Skip all DICOM headers, but inspect labels and filenames")
    parser.add_argument("--max-dicom", type=int, default=0, help="Limit DICOM header reads (0=all); inventory still complete")
    parser.add_argument("--pixel-samples", type=int, default=0, help="Optionally decode pixel arrays of N different cases")
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    archive = args.archive.expanduser()
    output = args.output or archive.parent / "BMEN600_CQ500_Deep_Report"
    if not archive.is_file():
        sys.exit(f"ERROR: Archive not found: {archive}\nDownload it from OneDrive first.")
    if not zipfile.is_zipfile(archive):
        sys.exit(f"ERROR: Not a valid ZIP archive: {archive}")

    pydicom = None
    if not args.inventory_only:
        try:
            import pydicom as dicom_package
            pydicom = dicom_package
        except ImportError:
            sys.exit(
                "ERROR: pydicom is NOT installed in this Python interpreter.\n"
                f"Python executable: {sys.executable}\n"
                f"Run: \"{sys.executable}\" -m pip install pydicom\n"
                "Then RUN THIS SCRIPT AGAIN. It intentionally refuses to generate an empty DICOM report.\n"
                "For filename and label analysis only: add --inventory-only"
            )

    output.mkdir(parents=True, exist_ok=True)
    print(f"Archive: {archive}")
    print(f"Output:  {output}")
    print(f"Mode: {'inventory only' if args.inventory_only else 'quick (1 DICOM header/series)' if args.quick else 'all DICOM headers'}")
    start = time.monotonic()
    file_types = collections.Counter()
    file_counts = collections.Counter()
    case_bytes = collections.Counter()
    series_counts = collections.Counter()
    series_case = {}
    case_series = collections.defaultdict(set)
    case_modality = collections.defaultdict(collections.Counter)
    series_sizes = collections.defaultdict(set)
    series_thickness = collections.defaultdict(set)
    series_syntax = collections.defaultdict(set)
    series_z = collections.defaultdict(list)
    tag_presence = collections.Counter()
    tag_details = {}
    case_studies = collections.defaultdict(set)
    errors = []
    pixel_results = []
    pixel_cases_sampled = set()
    read_records, prediction_records, csv_specs = {}, {}, []
    annotations_in_zip = {}
    csv_details = []
    secret = os.urandom(32)  # Private in-memory key: hash DICOM UIDs in report, do not export raw UIDs.
    image_count = 0
    header_count = 0
    total_compressed = 0
    total_uncompressed = 0

    with zipfile.ZipFile(archive, "r") as zf:
        infos = [x for x in zf.infolist() if not x.is_dir()]
        print(f"Found {len(infos):,} files in ZIP")

        # Read both label CSVs first, irrespective of their position within ZIP.
        for info in infos:
            basename = Path(info.filename).name.lower()
            if basename not in CSV_CANDIDATES:
                continue
            try:
                rows, cols = read_csv_member(zf, info)
                annotations_in_zip[basename] = info.filename
                csv_specs.append({"filename": info.filename, "row_count": len(rows),
                                  "column_count": len(cols), "column_names": " | ".join(cols)})
                for col in cols:
                    csv_details.append({"source_file": info.filename, **value_profile(rows, col)})
                target = read_records if basename == "reads.csv" else prediction_records
                for row in rows:
                    case = make_case_id(row.get("name", ""))
                    if not case:
                        errors.append({"file": info.filename, "stage": "csv_linkage", "error": "Unrecognized CQ500 case name"})
                        continue
                    if case in target:
                        errors.append({"file": info.filename, "stage": "csv_linkage", "error": f"Duplicate case {case}"})
                    target[case] = row
                print(f"Loaded {basename}: {len(rows):,} rows; {len(cols)} columns; {len(target):,} unique cases")
            except Exception as ex:
                errors.append({"file": info.filename, "stage": "csv_read", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})

        # Record every archive member, while scanning only the requested DICOM metadata.
        fhandle, fwriter = writer_for(output / "file_inventory.csv", REPORT_COLUMNS)
        dhandle, dwriter = writer_for(output / "dicom_metadata.csv", HEADER_COLUMNS)
        selected_series = set()
        stopped_max = False
        try:
            for j, info in enumerate(infos, 1):
                name = info.filename.replace("\\", "/")
                extension = ".nii.gz" if name.lower().endswith(".nii.gz") else Path(name).suffix.lower() or "[no_extension]"
                case = make_case_id(name)
                series = name.rsplit("/", 1)[0] if "/" in name else ""
                is_dicom = extension in (".dcm", ".dicom")
                if is_dicom:
                    image_count += 1
                    file_counts[case] += 1
                    case_bytes[case] += info.file_size
                    series_counts[series] += 1
                    series_case[series] = case
                    case_series[case].add(series)
                file_types[extension] += 1
                total_compressed += info.compress_size
                total_uncompressed += info.file_size
                fwriter.writerow({"file": name, "file_type": extension,
                                  "uncompressed_bytes": info.file_size,
                                  "compressed_bytes": info.compress_size,
                                  "case_id": case, "series_folder": series if is_dicom else ""})

                if not is_dicom or args.inventory_only or stopped_max:
                    continue
                if args.quick and series in selected_series:
                    continue
                if args.max_dicom > 0 and header_count >= args.max_dicom:
                    stopped_max = True
                    continue
                selected_series.add(series)
                try:
                    with zf.open(info) as stream:
                        row, ds = read_dicom_header(stream, name, case, series, secret, pydicom)
                    dwriter.writerow(row)
                    header_count += 1
                    case_modality[case][row["modality"] or "unknown"] += 1
                    if row["study_hash"]:
                        case_studies[case].add(row["study_hash"])
                    if row["rows"] and row["columns"]:
                        series_sizes[series].add(f"{row['rows']}x{row['columns']}")
                    if row["slice_thickness"]:
                        series_thickness[series].add(row["slice_thickness"])
                    if row["transfer_syntax"]:
                        series_syntax[series].add(row["transfer_syntax"])
                    zval = safe_float(row["image_position_z"])
                    if zval is not None:
                        series_z[series].append(zval)
                    # Tag names are inventoried once per series, without revealing values.
                    if series not in tag_details:
                        tag_details[series] = True
                        for element in ds:
                            tag = str(element.tag)
                            kw = normalize_str(getattr(element, "keyword", ""))
                            key = (tag, kw or normalize_str(getattr(element, "name", "")), element.VR)
                            tag_presence[key] += 1
                    if args.pixel_samples > 0 and len(pixel_results) < args.pixel_samples and case not in pixel_cases_sampled:
                        pixel_cases_sampled.add(case)
                        pixel_results.append(png_free_pixel_check(zf, info, case, pydicom))
                except Exception as ex:
                    errors.append({"file": name, "stage": "dicom_header", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
                if args.progress_every > 0 and j % args.progress_every == 0:
                    print(f"{j:,}/{len(infos):,} files inventoried; {header_count:,} DICOM headers parsed; errors={len(errors)}", flush=True)
        finally:
            fhandle.close()
            dhandle.close()

    series_rows = []
    for series, count in sorted(series_counts.items()):
        positions = series_z[series]
        series_rows.append({"case_id": series_case.get(series, ""), "series_folder": series,
                            "dicom_file_count": count,
                            "header_pixel_matrices": " | ".join(sorted(series_sizes[series])),
                            "header_slice_thickness_mm": " | ".join(sorted(series_thickness[series])),
                            "transfer_syntax": " | ".join(sorted(series_syntax[series])),
                            "headers_with_z": len(positions),
                            "z_min": min(positions) if positions else "",
                            "z_max": max(positions) if positions else ""})
    save_csv(output / "series_summary.csv", series_rows,
             ["case_id", "series_folder", "dicom_file_count", "header_pixel_matrices",
              "header_slice_thickness_mm", "transfer_syntax", "headers_with_z", "z_min", "z_max"])

    all_cases = set(file_counts) | set(read_records) | set(prediction_records)
    cases_rows = []
    for case in sorted(all_cases, key=lambda s: (int(re.search(r"\d+$", s).group()) if re.search(r"\d+$", s) else 1e9, s)):
        rr = read_records.get(case, {})
        pr = prediction_records.get(case, {})
        row = {"case_id": case, "dicom_files": file_counts[case],
               "dicom_series": len(case_series[case]),
               "dicom_size_gb_uncompressed": round(case_bytes[case] / 1e9, 4),
               "studies_seen_in_headers": len(case_studies[case]),
               "dicom_modality_summary": "; ".join(f"{k}:{v}" for k, v in case_modality[case].items()),
               "has_image": int(file_counts[case] > 0), "has_reads": int(case in read_records),
               "has_predictions": int(case in prediction_records),
               "annotation_category": rr.get("Category", ""),
               "prediction_category": pr.get("Category_New", "")}
        for feature in READER_FEATURES:
            vals = [binary_value(rr.get(f"R{i}:{feature}")) for i in (1, 2, 3)]
            for i, val in enumerate(vals, 1):
                row[f"R{i}_{feature}"] = val if val is not None else ""
            maj = consensus(vals)
            row[f"{feature}_majority"] = maj if maj is not None else ""
            row[f"{feature}_reader_disagreement"] = int(len({v for v in vals if v is not None}) > 1) if any(v is not None for v in vals) else ""
        for feature in ("ICH", "IPH", "IVH", "SDH", "EDH", "SAH", "CalvarialFracture", "MassEffect", "MidlineShift"):
            row[f"prediction_{feature}"] = pr.get(feature, "")
        cases_rows.append(row)

    case_cols = list(cases_rows[0]) if cases_rows else ["case_id", "dicom_files", "has_reads", "has_predictions"]
    save_csv(output / "case_labels_and_linkage.csv", cases_rows, case_cols)
    save_csv(output / "reader_agreement.csv", reader_summary(read_records),
             ["feature", "cases_with_any_read", "cases_with_three_reads", "unanimous_among_three",
              "split_among_three", "majority_positive", "majority_negative", "no_majority_or_missing"])
    save_csv(output / "csv_file_summary.csv", csv_specs, ["filename", "row_count", "column_count", "column_names"])
    save_csv(output / "csv_column_profiles.csv", csv_details,
             ["source_file", "column", "total_rows", "nonempty", "missing", "distinct_values",
              "numeric", "min", "max", "mean", "counts_0", "counts_1", "n_other_values"])
    tag_rows = [{"dicom_tag": k[0], "keyword_or_name": k[1], "VR": k[2],
                 "representative_series_containing_tag": v} for k, v in sorted(tag_presence.items())]
    save_csv(output / "dicom_tag_catalog.csv", tag_rows,
             ["dicom_tag", "keyword_or_name", "VR", "representative_series_containing_tag"])
    save_csv(output / "dicom_errors.csv", errors, ["file", "stage", "error"])
    save_csv(output / "pixel_sample_diagnostics.csv", pixel_results,
             ["file", "case_id", "status", "shape", "min_pixel", "max_pixel", "mean_hu_full_image", "note"])

    n_img_only = sum(1 for r in cases_rows if r["has_image"] and not r["has_reads"])
    n_label_only = sum(1 for r in cases_rows if r["has_reads"] and not r["has_image"])
    matched = sum(1 for r in cases_rows if r["has_reads"] and r["has_image"])
    mls_majority = collections.Counter(normalize_str(r.get("MidlineShift_majority")) for r in cases_rows if r["has_reads"])
    mls_agreement = next((r for r in reader_summary(read_records) if r["feature"] == "MidlineShift"), {})
    summary = {
        "archive_filename": archive.name,
        "mode": "inventory-only" if args.inventory_only else "quick" if args.quick else "all-headers",
        "archive_members": len(infos), "image_dicom_files": image_count,
        "headers_successfully_read": header_count,
        "headers_not_read": image_count - header_count,
        "distinct_image_case_ids": len([case for case, n in file_counts.items() if n]),
        "distinct_dicom_series_folders": len(series_counts),
        "distinct_study_uids_observed": len(set().union(*case_studies.values())) if case_studies else 0,
        "reads_cases": len(read_records), "prediction_cases": len(prediction_records),
        "image_and_reads_matched_cases": matched,
        "reads_case_without_images": n_label_only,
        "image_case_without_reads": n_img_only,
        "majority_midline_shift_positive_among_read_cases": mls_majority["1"],
        "majority_midline_shift_negative_among_read_cases": mls_majority["0"],
        "majority_midline_shift_missing_or_unresolved": mls_majority[""],
        "midline_shift_reader_agreement": mls_agreement,
        "csv_files": csv_specs,
        "file_types": dict(file_types),
        "bytes_uncompressed": total_uncompressed,
        "bytes_compressed": total_compressed,
        "dicom_errors": sum(1 for e in errors if e["stage"] == "dicom_header"),
        "total_errors": len(errors),
        "pixels_tested": len(pixel_results),
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "important_notes": [
            "CQ500 MidlineShift in reads.csv is a radiologist binary label, NOT millimeters.",
            "R1/R2/R3 are separate readers; majority votes are derived, not official adjudicated consensus.",
            "prediction_probabilities.csv values are model scores, NOT radiologist ground truth.",
            "DICOM file headers are analyzed; image pixels are not analyzed unless --pixel-samples is set.",
            "Multiple DICOM series/slices from the same CQ500 case MUST remain grouped in cross-validation.",
            "Archive membership/CSV identifiers do not by themselves prove that different case IDs are independent patients.",
            "Do not publish protected DICOM data or potentially identifying metadata."
        ]
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report = ["BMEN 600 | CQ500 DATASET DEEP INSPECTION", "=" * 60]
    for key, value in summary.items():
        if isinstance(value, (dict, list)):
            report.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
        else:
            report.append(f"{key}: {value}")
    report.extend(["", "FILES GENERATED:",
                   "  file_inventory.csv - all filenames, sizes, cases, series",
                   "  csv_file_summary.csv - CSV row and column schemas",
                   "  csv_column_profiles.csv - each variable, missingness, prevalence, ranges",
                   "  case_labels_and_linkage.csv - one row per CQ500 case, reader labels + predictions + image coverage",
                   "  reader_agreement.csv - per-finding 3-reader agreement/disagreement and majority counts",
                   "  dicom_metadata.csv - ALL successfully read DICOM headers (or 1 per series with --quick)",
                   "  dicom_tag_catalog.csv - metadata field names and types (no raw patient fields)",
                   "  series_summary.csv - slice counts and spatial attributes by series",
                   "  dicom_errors.csv - image or CSV parsing failures",
                   "  pixel_sample_diagnostics.csv - optional pixel decoder check",
                   "  summary.json - machine-readable report"])
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report[:19]))
    print(f"\nReport directory: {output}")
    print("Suggested files to send to ChatGPT: summary.txt, reader_agreement.csv, case_labels_and_linkage.csv, series_summary.csv")
    if errors:
        print("Inspect dicom_errors.csv for file-reading issues.")


if __name__ == "__main__":
    main()
