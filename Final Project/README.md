# Detecting Midline Shift in Head CT: Bilateral Asymmetry vs. Global Intensity Features

**BMEN 600: Biomedical Engineering Foundations, University of Calgary (Fall 2026)**
Dominic Daigle, Javeria Rafique, Luka Dukaric, Mohammadreza Roohitargh

An interpretable, case-level machine-learning pipeline that asks one question:

> Do simple left-right (bilateral) asymmetry features from a non-contrast head CT add value over conventional intensity features for detecting radiologist-labelled **midline shift (MLS)**?

> This is the **Final Project**. The earlier [`Midterm Project`](../Midterm%20Project) folder explored a different dataset (PhysioNet CT-ICH) and is kept for reference.

The pipeline reads CT slices directly from the public [CQ500 dataset](https://www.kaggle.com/datasets/crawford/qureai-headct), builds a rule-based intracranial mask and a skull-derived reflection axis, extracts 16 case-level features, and compares logistic regression and random forest models using a frozen train/holdout split.

> **This is a class-project research pipeline, not a clinical diagnostic tool.** It predicts a radiologist majority-vote *label* (MLS present/absent), not the displacement in millimetres.

---

## Key findings (from the manuscript)

Single fixed seed (600). Training-only five-fold cross-validation (n = 361, 47 MLS-positive):

| Feature set | Logistic regression ROC-AUC | Logistic regression AP | Random forest AP |
|---|---|---|---|
| Intensity only (8 features) | 0.704 | 0.385 | 0.363 |
| Asymmetry only (8 features) | 0.891 | 0.702 | 0.548 |
| Combined (16 features) | 0.891 | **0.719** | 0.618 |
| Acquisition-only control (scan parameters) | 0.648 | 0.208 | n/a |

The combined logistic regression had the highest cross-validated average precision (AP), so it was selected and evaluated **once** on the held-out cases (n = 84, 11 MLS-positive):

| Metric (threshold fixed at 0.50) | Value (95% bootstrap CI) |
|---|---|
| ROC-AUC | 0.882 (0.712–0.983) |
| Average precision | 0.608 (0.402–0.911) |
| Sensitivity | 90.9% (10/11; 72.7–100.0%) |
| Specificity | 89.0% (65/73; 80.8–95.9%) |
| Confusion matrix | TN 65, FP 8, FN 1, TP 10 |

Asymmetry carried almost all of the signal: adding intensity features to asymmetry features changed AP by only 0.018, and no significance test was run on that difference. With only 11 positive holdout cases the confidence intervals are wide. See the manuscript for the full discussion and limitations.

---

## Repository layout

```
BMEN600_Group_10/
├── README.md
├── requirements.txt
├── .gitignore
└── scripts/
    ├── BMEN600_CQ500_Inspector.py            # 1. Inventory the archive, link labels, read DICOM headers
    ├── BMEN600_CT_Visual_QC.py               # 2. (optional) Visual preview montages of sampled slices
    ├── BMEN600_CQ500_Brain_Alignment_v2.py   # 3. (optional) Mask / skull-axis QC with manual-review gate
    └── BMEN600_ML_v2.py                      # 4. Frozen split, feature extraction, model training, holdout
```

Only the v2 version of the brain-alignment QC script is included; it supersedes v1 (it adds internal-air, mask-shape, slice-position and tilt-consistency checks plus a manual review template).

## Pipeline overview

```
archive.zip (CQ500)
      │
      ▼
[1] Inspector ──► BMEN600_CQ500_Deep_Report/
      │             case_labels_and_linkage.csv, series_summary.csv, dicom_metadata.csv, ...
      │
      ├──► [2] Visual QC  (optional) ──► preview_plan.csv + montages
      ├──► [3] Alignment QC v2 (optional) ──► mask/axis review panels + manual_review_template.csv
      ▼
[4] ML v2:  split ► extract ► train
              │        │         └─► model_comparison.csv, holdout_metrics.csv, figures
              │        └─► patient_feature_table.csv, extraction_status.csv
              └─► case_split_manifest.csv (frozen BEFORE any image is processed)
```

Scripts 2 and 3 were used during exploratory development to inspect images and tune the masking rules. Script 4 does **not** depend on their outputs (it contains its own segmentation code), but the eight cases inspected in scripts 2 and 3 are hard-coded in `BMEN600_ML_v2.py` (`ALREADY_INSPECTED_CASES`) and forced into the training set so exploratory checks cannot leak into the holdout.

## Getting started

### 1. Requirements

- Python 3.9+
- `pip install -r requirements.txt`

`pydicom >= 3.0` is needed because the visual QC script imports `pydicom.pixels.processing`. Many CQ500 slices use compressed transfer syntaxes (e.g. JPEG Lossless), so the optional `pylibjpeg` packages in `requirements.txt` are effectively required to decode them.

### 2. Get the data (not included in this repo)

Download CQ500 from Kaggle: <https://www.kaggle.com/datasets/crawford/qureai-headct>
Place `archive.zip` **inside the `scripts/` folder**. All scripts resolve paths relative to their own location, and they read slices directly from the zip (it is never extracted).

> CQ500 is licensed **CC BY-NC-SA 4.0** for non-commercial research. Do **not** commit the archive, DICOM files, previews, or label tables to a public repository. The `.gitignore` already excludes them.

### 3. Run

From inside `scripts/`:

```bash
# 1. Inventory the archive and link labels. Run WITHOUT --quick: the ML script needs
#    the z-position/instance number of every slice in the selected series.
python BMEN600_CQ500_Inspector.py

# 2. (optional) preview sampled slices
python BMEN600_CT_Visual_QC.py --plan-only
python BMEN600_CT_Visual_QC.py --per-class 4 --slices 7

# 3. (optional) mask and skull-axis QC. --self-test needs no data and is a quick install check
python BMEN600_CQ500_Brain_Alignment_v2.py --self-test
python BMEN600_CQ500_Brain_Alignment_v2.py --case CQ500-CT-95 --slices 4

# 4. Main analysis, one stage at a time
python BMEN600_ML_v2.py --mode split      # create + freeze the case-level split (no images read)
python BMEN600_ML_v2.py --mode extract    # extract features for all cases (resumable)
python BMEN600_ML_v2.py --mode train      # CV model selection + ONE holdout evaluation

# ...or extract and train in one go
python BMEN600_ML_v2.py --mode all
```

The Inspector reads every DICOM header in the archive (roughly 165,000 files), so the first run takes a while. Feature extraction checkpoints after every case and can be interrupted and resumed.

Output folders are created next to the scripts:

| Script | Output folder |
|---|---|
| Inspector | `BMEN600_CQ500_Deep_Report/` |
| Visual QC | `BMEN600_CT_Visual_QC_Results/` |
| Alignment QC v2 | `BMEN600_Brain_Alignment_v2_Results/` |
| ML v2 | `BMEN600_ML_Results_v2/` |

## Methods summary

**Unit of analysis.** One row per CT *case*, never per slice, so slices from one scan can never appear on both sides of a split. The label is the majority vote (at least 2 of 3) of three radiologists for `MidlineShift`. Cases where the readers split 2:1 are retained and flagged as `reader_disagreement`.

**Series selection (label-blind).** For each case, one series is chosen from DICOM header and folder-name information only. Series are scored: penalties for names containing angiography/CTA/perfusion/scout/localizer/contrast terms and for bone-kernel series; bonuses for "plain"/"non contrast" names, 2.0–5.5 mm slice thickness, and 25–120 slices. Series with fewer than 16 slices are excluded.

**Slice sampling.** Slices are ordered by DICOM z-position (or instance number if fewer than 80% of slices have a z-position), and 7 slices are sampled uniformly between 54% and 78% of the series. These are relative positions, not anatomical landmarks.

**Intracranial mask and reflection axis.** Pixel values are converted to Hounsfield units (HU). The head is isolated by thresholding and morphology, a skull rim is found (HU ≥ 170 near the head boundary), and a convex skull envelope defines the intracranial candidate region (tissue between −45 and 180 HU inside the eroded envelope). The left-right reflection axis is the principal axis (PCA) of the **outer skull envelope**, deliberately *not* a brain landmark, because landmarks can be displaced by MLS itself.

**Slice exclusion.** A sampled slice is dropped if any of the following fails: pixel data cannot be decoded; modality is not CT; the matrix is not a single 2D slice of at least 128 px; no skull hull is found; the mask area fraction or mask-to-skull ratio is implausible; the skull geometry is too small or the principal axis is unstable; the axis tilt exceeds 18°; or too few intracranial pixels or valid bilateral pairs remain. A case needs at least 3 usable slices, otherwise it is excluded.

**Features (16 per case).** Eight slice-level descriptors, each summarised across usable slices by mean and max:

| Group | Descriptors (HU clipped to −20…120) |
|---|---|
| Intensity | mean, standard deviation, 90th percentile, fraction of pixels > 50 HU |
| Bilateral asymmetry | \|left mean − mirrored-right mean\|, mean absolute paired-pixel difference, 90th percentile of paired differences, fraction of paired differences > 20 HU |

Asymmetry is measured after reflecting one hemisphere across the skull axis (Gaussian smoothing, σ = 0.75 px). It is an image-symmetry descriptor, **not** a displacement in mm. An acquisition-only control model (slice count, slice thickness, pixel spacing x/y) tests whether scan parameters alone predict MLS.

**Models.** Logistic regression (median imputation, standard scaling, balanced class weights, max 3000 iterations) and random forest (250 trees, minimum leaf size 3, balanced-subsample weights). No hyperparameter search. Imputers and scalers are fit inside each fold.

**Evaluation protocol.**
1. A stratified 80/20 case-level split (seed 600) is created and frozen to `case_split_manifest.csv` / `split_policy.json` *before* any image is processed. The script refuses to reuse a manifest if the source data or settings changed.
2. Models are compared with pooled out-of-fold predictions from five-fold stratified cross-validation on the **training set only**.
3. The best configuration by cross-validated average precision (acquisition control excluded) is refit on all training cases and evaluated **once** on the holdout at a pre-specified threshold of 0.50. A second run is blocked unless `--recompute-final` is passed.
4. 95% confidence intervals come from 1,000 stratified bootstrap resamples of the fixed holdout predictions. They reflect test-sample variability only, not refitting variability.

AP is the primary metric because MLS prevalence is low (about 13%); ROC-AUC, sensitivity, specificity, precision, balanced accuracy, F1 and the confusion matrix are also reported.

## Key outputs (`BMEN600_ML_Results_v2/`)

| File | Contents |
|---|---|
| `case_split_manifest.csv`, `split_policy.json` | Frozen split and its provenance |
| `patient_feature_table.csv` | One row of 16 features (+ acquisition fields) per analysed case |
| `extraction_status.csv`, `extraction_errors.csv` | Per-case inclusion/exclusion audit and per-slice failure reasons |
| `dataset_split_summary.csv`, `dataset_exclusions.csv` | Planned vs analysed cases per split |
| `model_comparison.csv`, `out_of_fold_predictions.csv` | Training-only CV results for all 7 configurations |
| `holdout_metrics.csv`, `holdout_predictions.csv` | The single holdout evaluation |
| `roc_pr_curves.png`, `model_ap_comparison.png`, `holdout_confusion_matrix.png`, `holdout_roc_pr.png` | Figures |
| `final_model.joblib`, `ml_run_summary.json` | Fitted model and machine-readable run summary |

## Limitations

- Only 11 MLS-positive cases in the holdout; confidence intervals are wide (sensitivity CI 72.7–100%).
- Single institution-derived dataset, single seed, no external validation.
- Labels are binary majority votes with no measured displacement; cases with reader disagreement were misclassified far more often (5 of 9) than unanimous cases (4 of 75).
- Only 7 sampled slices per scan, selected by relative position rather than anatomical landmarks.
- The intracranial mask and skull-derived axis are heuristic and were not validated against manual segmentations. Asymmetry can also arise from hemorrhage, edema, or head positioning without true midline shift.
- Case IDs are treated as independent, but the dataset identifiers cannot prove that each case is a distinct patient.

## Responsible use

- The dataset's patient labels and demographics are not redistributed here.
- DICOM UIDs are hashed in the Inspector report, but file paths and previews may still carry identifying information. Review data-use terms before sharing any outputs.
- Per the manuscript, AI tools were used for grammar/proofreading and for debugging parts of the code; all outputs were tested and verified by the authors.

## Data and citation

- **Dataset:** Chilamkurthy S, et al. *Deep learning algorithms for detection of critical findings in head CT scans: a retrospective study.* Lancet. 2018;392(10162):2388–2396. https://doi.org/10.1016/S0140-6736(18)31645-3
- **Dataset license:** CC BY-NC-SA 4.0 (CQ500, via Qure.ai / Kaggle).
- **Code license:** MIT (see `LICENSE`). The MIT license covers this code only, not the CQ500 data.

If you use this work, please cite the course report: *Comparing Bilateral Asymmetry and Global Intensity Features for Detecting Midline Shift in Brain Computed Tomography Scans*, BMEN 600, University of Calgary, December 2026.
