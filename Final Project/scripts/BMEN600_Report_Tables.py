#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BMEN 600 | Build the report's tables and figures from the pipeline outputs.

Run AFTER BMEN600_ML_v2.py has completed (--mode train). Reads the ML results
folder and the Inspector report folder, and writes aggregate (non-identifying)
tables to ../results/ and figures to ../figures/.

Generates
---------
Figure 1  figures/fig1_case_flow.png            cohort flow (counts only)
Figure 2  figures/fig2_cv_comparison.png        training CV ROC-AUC and AP, 6 configs
Figure 3  figures/fig3_holdout_roc_pr.png       copied from the ML run
Figure 4  figures/fig4_holdout_confusion_matrix.png   copied from the ML run
Table     results/table_case_flow.csv           numbers behind Figure 1 / Section 4.1
Table     results/table_cv_model_comparison.csv training CV metrics, all configs
Table     results/table_holdout_metrics.csv     holdout metrics with bootstrap CIs
Table     results/table_reader_agreement_errors.csv   Section 4.4 error analysis

Per-case files (split manifest, predictions, feature table) are NOT copied:
they contain case-level labels and stay in the local ML results folder.

Example (from the scripts/ folder):
    python BMEN600_Report_Tables.py
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT_ML = ROOT / "BMEN600_ML_Results_v2"
DEFAULT_REPORTS = ROOT / "BMEN600_CQ500_Deep_Report"
DEFAULT_RESULTS = REPO / "results"
DEFAULT_FIGURES = REPO / "figures"

# Files copied unchanged from the ML run: (source name, destination folder key, new name)
COPIES = (
    ("holdout_metrics.csv", "results", "table_holdout_metrics.csv"),
    ("ml_run_summary.json", "results", "ml_run_summary.json"),
    ("holdout_roc_pr.png", "figures", "fig3_holdout_roc_pr.png"),
    ("holdout_confusion_matrix.png", "figures", "fig4_holdout_confusion_matrix.png"),
    ("model_ap_comparison.png", "figures", "figS1_model_ap_comparison.png"),
    ("roc_pr_curves.png", "figures", "figS2_train_oof_roc_pr.png"),
)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the earlier pipeline steps first.")
    return pd.read_csv(path, low_memory=False)


def reader_agreement_table(ml_out: Path) -> pd.DataFrame:
    """Holdout errors split by radiologist agreement (unanimous vs 2:1 split)."""
    df = load_csv(ml_out / "holdout_predictions.csv")
    df["split_flag"] = pd.to_numeric(df["reader_disagreement"], errors="coerce")
    missing = int(df["split_flag"].isna().sum())
    if missing:
        print(f"WARNING: {missing} holdout cases have no reader-agreement flag; excluded from this table.")
    df = df.dropna(subset=["split_flag"]).copy()
    df["error"] = (pd.to_numeric(df["ground_truth_MLS"]).astype(int)
                   != pd.to_numeric(df["predicted_label_MLS"]).astype(int)).astype(int)
    rows = []
    for flag, name in ((0, "Unanimous (3/3 radiologists agree)"),
                       (1, "Split (2:1 majority vote)")):
        g = df[df.split_flag.astype(int) == flag]
        rows.append({"reader_agreement": name, "holdout_cases": len(g),
                     "misclassified": int(g.error.sum()),
                     "error_rate_percent": round(100 * g.error.mean(), 1) if len(g) else np.nan})
    rows.append({"reader_agreement": "All holdout cases", "holdout_cases": len(df),
                 "misclassified": int(df.error.sum()),
                 "error_rate_percent": round(100 * df.error.mean(), 1) if len(df) else np.nan})
    return pd.DataFrame(rows)


def case_flow(reports: Path, ml_out: Path) -> pd.DataFrame:
    """Cohort counts from annotation linkage, series eligibility and extraction status."""
    labels = load_csv(reports / "case_labels_and_linkage.csv")
    manifest = load_csv(ml_out / "case_split_manifest.csv")
    split = load_csv(ml_out / "dataset_split_summary.csv").set_index("split")
    annotated = int((labels.has_reads == 1).sum())
    linked = int(((labels.has_reads == 1) & (labels.has_image == 1)).sum())
    eligible = len(manifest)
    elig_pos = int((manifest.label_MLS == 1).sum())
    analysed = int(split.analyzed_cases.sum())
    analysed_pos = int(split.analyzed_MLS_positive.sum())
    rows = [
        {"step": "Annotated records (reads.csv)", "cases": annotated, "MLS_positive": np.nan, "MLS_negative": np.nan},
        {"step": "Linked to image data", "cases": linked, "MLS_positive": np.nan, "MLS_negative": np.nan},
        {"step": "Eligible (series with >=16 slices, valid MLS label)", "cases": eligible,
         "MLS_positive": elig_pos, "MLS_negative": eligible - elig_pos},
        {"step": "Excluded: fewer than 3 usable slices", "cases": eligible - analysed,
         "MLS_positive": elig_pos - analysed_pos,
         "MLS_negative": (eligible - elig_pos) - (analysed - analysed_pos)},
        {"step": "Analysed", "cases": analysed, "MLS_positive": analysed_pos,
         "MLS_negative": analysed - analysed_pos},
    ]
    for which, label in (("train", "Training / cross-validation"), ("test", "Holdout")):
        r = split.loc[which]
        rows.append({"step": label, "cases": int(r.analyzed_cases),
                     "MLS_positive": int(r.analyzed_MLS_positive),
                     "MLS_negative": int(r.analyzed_MLS_negative)})
        rows.append({"step": f"  excluded from planned {label.lower()} set",
                     "cases": int(r.excluded_cases), "MLS_positive": np.nan, "MLS_negative": np.nan})
    return pd.DataFrame(rows)


def draw_case_flow(flow: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = flow.set_index("step")
    def n(step):
        return int(f.loc[step, "cases"])
    def pm(step):
        r = f.loc[step]
        return f"{int(r.MLS_positive)} MLS+ / {int(r.MLS_negative)} MLS-"
    elig = "Eligible (series with >=16 slices, valid MLS label)"
    boxes = [
        (0.5, 0.90, f"Annotated CQ500 records\nn = {n('Annotated records (reads.csv)')}"),
        (0.5, 0.74, f"Linked to image data\nn = {n('Linked to image data')}"),
        (0.5, 0.58, f"Eligible: series with >=16 slices\nn = {n(elig)} ({pm(elig)})"),
        (0.5, 0.42, f"Analysed (>=3 usable slices)\nn = {n('Analysed')} ({pm('Analysed')})"),
        (0.27, 0.20, f"Training / cross-validation\nn = {n('Training / cross-validation')}\n{pm('Training / cross-validation')}"),
        (0.73, 0.20, f"Holdout\nn = {n('Holdout')}\n{pm('Holdout')}"),
    ]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for x, y, text in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.5", fc="#eef3f8", ec="#33506b"))
    arrow = dict(arrowstyle="-|>", color="#33506b")
    for (x0, y0, _), (x1, y1, _) in zip(boxes[:3], boxes[1:4]):
        ax.annotate("", xy=(x1, y1 + 0.045), xytext=(x0, y0 - 0.045), arrowprops=arrow)
    ax.annotate("", xy=(0.27, 0.27), xytext=(0.45, 0.375), arrowprops=arrow)
    ax.annotate("", xy=(0.73, 0.27), xytext=(0.55, 0.375), arrowprops=arrow)
    excl = f.loc["Excluded: fewer than 3 usable slices"]
    ax.text(0.98, 0.50, f"Excluded: {int(excl.cases)} cases\n(<3 usable slices)", ha="right", va="center",
            fontsize=9, color="#7a2e2e")
    ax.set_title("Case flow (case-level split frozen before image processing)", fontsize=11)
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def cv_comparison(ml_out: Path):
    df = load_csv(ml_out / "model_comparison.csv")
    cols = ["feature_group", "model", "roc_auc", "average_precision", "balanced_accuracy",
            "sensitivity", "specificity", "precision", "f1", "TN", "FP", "FN", "TP",
            "train_cases", "train_MLS_positive", "cv_folds"]
    return df[[c for c in cols if c in df.columns]].copy()


def draw_cv_comparison(table: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = table[table.feature_group != "acquisition_control"]
    groups = ["intensity", "asymmetry", "combined"]
    models = ["LogisticRegression", "RandomForest"]
    x = np.arange(len(groups))
    width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in ((axes[0], "roc_auc", "ROC-AUC"),
                              (axes[1], "average_precision", "Average precision")):
        for i, model in enumerate(models):
            vals = [float(main[(main.feature_group == g) & (main.model == model)][metric].iloc[0])
                    for g in groups]
            bars = ax.bar(x + (i - 0.5) * width, vals, width, label=model)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{title} (training-only 5-fold CV)")
        ax.grid(axis="y", alpha=0.2)
    ctrl = table[table.feature_group == "acquisition_control"]
    if len(ctrl):
        axes[1].axhline(float(ctrl.average_precision.iloc[0]), ls="--", color="gray",
                        label="Acquisition-only control")
        axes[0].axhline(float(ctrl.roc_auc.iloc[0]), ls="--", color="gray",
                        label="Acquisition-only control")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Build report tables and figures from BMEN600_ML_v2.py outputs")
    p.add_argument("--ml-output", type=Path, default=DEFAULT_ML)
    p.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    args = p.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    try:
        flow = case_flow(args.reports, args.ml_output)
        flow.to_csv(args.results_dir / "table_case_flow.csv", index=False)
        draw_case_flow(flow, args.figures_dir / "fig1_case_flow.png")

        cv = cv_comparison(args.ml_output)
        cv.to_csv(args.results_dir / "table_cv_model_comparison.csv", index=False)
        draw_cv_comparison(cv, args.figures_dir / "fig2_cv_comparison.png")

        agree = reader_agreement_table(args.ml_output)
        agree.to_csv(args.results_dir / "table_reader_agreement_errors.csv", index=False)
        print(agree.to_string(index=False))
    except FileNotFoundError as exc:
        sys.exit(f"ERROR: {exc}")
    dest = {"results": args.results_dir, "figures": args.figures_dir}
    for src_name, where, new_name in COPIES:
        src = args.ml_output / src_name
        if src.is_file():
            shutil.copy2(src, dest[where] / new_name)
        else:
            print(f"WARNING: {src} not found; skipped.")
    print(f"Tables:  {args.results_dir}")
    print(f"Figures: {args.figures_dir}")


if __name__ == "__main__":
    main()
