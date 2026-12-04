# results/

Aggregate tables written by `scripts/BMEN600_Report_Tables.py` (run it after `BMEN600_ML_v2.py --mode train`).
These files contain counts and summary metrics only, no per-case labels or identifiers.

| File | Contents |
|---|---|
| `table_case_flow.csv` | Cohort counts (annotated, linked, eligible, excluded, analysed, train, holdout) |
| `table_cv_model_comparison.csv` | Training-only 5-fold CV metrics for all 7 configurations |
| `table_holdout_metrics.csv` | Holdout metrics with 95% bootstrap CIs |
| `table_reader_agreement_errors.csv` | Holdout errors for unanimous vs 2:1 split radiologist labels |
| `ml_run_summary.json` | Machine-readable summary of the ML run |

Empty until the pipeline has been run on the CQ500 data.
