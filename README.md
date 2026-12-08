# CENG 463 Take-Home Midterm — reproducible experiments

Student ID 300201052. This repository contains the code, saved splits, tables and figures for all five exam questions
(the exam PDF and the task specification are in `docs/`). Every number in `results/` is produced by the scripts; interpretation is written by the student
in the LaTeX report (`report/`).

## Datasets
| Use | Dataset | Source | Licence |
|---|---|---|---|
| Q1, Q2, Q4, Q5 (classification) | In-Vehicle Coupon Recommendation, 12,684 rows, binary target `Y` | UCI id 603, DOI 10.24432/C5GS4P; Wang et al., JMLR 18(70), 2017 | CC BY 4.0 |
| Q3 (regression) | Superconductivity Data, 21,263 rows, target `critical_temp` (K) | UCI id 464, DOI 10.24432/C53P47; Hamidieh, Comput. Mater. Sci. 154, 2018 | CC BY 4.0 |

The submission ZIP includes the raw CSV files in `data/raw/` (both datasets are CC BY 4.0), so the download step can be skipped;
the Git repository does not include them. `src/download_data.py` downloads them and `data/raw/CHECKSUMS.txt` holds the SHA-256 of each CSV.

## Setup
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt        # Windows (Linux/macOS: .venv/bin/python)
```
`requirements.txt` gives minimum versions; `requirements-lock.txt` pins the exact versions used (Python 3.10.9, scikit-learn 1.7.2).

## Running
Run from the repository root, in this order (or `bash scripts/run_all.sh` / `powershell -File scripts/run_all.ps1`):

| Step | Command | Cold runtime |
|---|---|---|
| Download data | `python src/download_data.py` | < 1 min |
| Environment record | `python src/env_info.py` | seconds |
| Unit tests | `python -m pytest tests -q` | seconds |
| Q1 | `python src/q1_data_leakage.py` | ~6 min (349 s) |
| Q2 | `python src/q2_classifiers.py` | ~5 min (321 s) |
| Q3 | `python src/q3_regression.py` | ~15 min (899 s) |
| Q4 | `python src/q4_trees_ensembles.py` | ~15 min (908 s) |
| Q5 | `python src/q5_selection.py` | ~3 min (151–176 s) |

Runtimes were measured on the hardware in `results/environment.txt` (AMD Ryzen 7 5800H, 8 cores/16 threads, 16 GB RAM; no GPU is used).
Options common to the question scripts:
- `--fresh` ignores saved checkpoints (`results/qX/artifacts/checkpoints/`) and recomputes every stage; without it, an interrupted run resumes.
- `--skip-final` (Q3, Q5) stops before freezing and the test evaluation.
- `--force` (Q3, Q5) repeats the final test evaluation; the repeat is written to `results/TEST_ACCESS_LOG.txt`.
- The environment variable `CENG463_RESULTS` redirects all outputs to another folder (used for the reproducibility check).

## Seeds and protocol
- One global seed `SEED = 42` (`src/config.py`). Independent random streams use `numpy.random.default_rng(SEED + offset)`; every offset is named in `config.py`.
- Coupon data: exact duplicates removed before splitting; pseudo-respondent groups (hash of the personal columns) keep each person in one partition.
  Train 60% / Validation 20% / Test 20% with `StratifiedGroupKFold`; tuning uses 5 group-aware folds on Train only (saved in `data/splits/`).
- Superconductivity data: partitions grouped by `material` formula (`GroupShuffleSplit`), tuning with `GroupKFold(5)` on Train.
- All preprocessing (imputation, encoding, scaling, selection, resampling) sits inside pipelines and is fit on training data or training folds only.
- **Test-set guard:** `splits.load_split(..., "test")` refuses unless `allow_test=True` and the frozen configuration file exists. Every access is appended to
  `results/TEST_ACCESS_LOG.txt` with the SHA-256 of the frozen configuration; the final evaluation refuses a second run unless `--force` is given.
  The log shows exactly one access per task (Q3 and Q5).
- Deviations from the original plan are listed in `results/CHANGES.md`.

## Map from exam sub-questions to outputs
Tables are in `results/qX/tables/` (`.csv` full precision + `.tex`), figures in `results/qX/figures/` (`.pdf` + `.png`).
Key numbers per question are collected in `results/summary_for_report.md`.

| Sub-question | Script | Tables | Figures |
|---|---|---|---|
| 1a dataset audit | `q1_data_leakage.py` | `audit_table`, `class_distribution`, `acceptance_rates_train`, `cramers_v_train` | `acceptance_rates`, `cramers_v`, `group_size_histogram` |
| 1b partitions, stratified vs random | `q1_data_leakage.py` | `partition_sizes`, `sampling_deviation_splits`, `sampling_deviation_cv_folds`, `small_sample_stress` | `sampling_deviation`, `small_sample_stress` |
| 1c leakage-safe preprocessing | `preprocessing.py`, `tests/` | `preprocessing_by_family` | — |
| 1d leakage demonstration | `q1_data_leakage.py` | `leakage_demo` | `leakage_demo` |
| 1e protocol and failure modes | `q1_data_leakage.py` | `failure_mode_evidence` | `protocol_diagram` (+ TikZ `protocol_diagram.tex`) |
| 2a,b classifiers and tuning | `q2_classifiers.py` | `cv_summary`, `cv_results_*` | `lr_macro_f1_vs_C`, `nb_macro_f1_vs_alpha`, `knn_macro_f1_vs_k` |
| 2c metrics | `q2_classifiers.py` | `val_metrics`, `val_per_class`, `threshold_analysis` | `confusion_matrices_val`, `roc_curves_val`, `pr_curves_val`, `threshold_oof`, `calibration_val` |
| 2d class imbalance | `q2_classifiers.py` | `val_class_errors`, `imbalance_intervention_resampling`, `imbalance_induced` | `induced_imbalance` |
| 2e error analysis | `q2_classifiers.py` | `misclassified_val`, `error_sample_15`, `error_rate_by_category` | `error_rate_by_category`, `confidence_histogram` |
| 3a audit and partitions | `q3_regression.py` | `rows_per_material`, `missing_per_column`, `target_quantiles_train`, `top_correlated_pairs`, `vif_top10`, `robust_z_outliers_train`, `q3_group_leakage` | `target_distribution`, `correlation_heatmap_clustered` |
| 3b models | `q3_regression.py` | `reg_val_metrics`, `cv_results_*` | — |
| 3c under/overfitting | `q3_regression.py` | `curve_tree_depth`, `curve_polynomial_degree`, `curve_feature_count`, `learning_curve_ridge`, `learning_curve_random_forest` | `complexity_curves`, `learning_curves` |
| 3d Ridge vs Lasso | `q3_regression.py` | `coef_compare`, `coef_compare_families`, `coef_stability`, `lasso_nonzero_vs_alpha` | `ridge_lasso_cv_vs_alpha`, `coefficient_paths`, `coef_stability_family` |
| 3e metrics and residuals | `q3_regression.py` | `reg_val_metrics`, `rmse_by_tc_bin`, `largest_residuals_val`, `test_results` | `residuals_lasso`, `residuals_random_forest` |
| 4a,e comparison, timing, importance | `q4_trees_ensembles.py` | `q4_comparison`, `importance_mdi_vs_permutation`, `misleading_importance_addon` | `importance_mdi_vs_permutation` |
| 4b decision tree | `q4_trees_ensembles.py` | `cv_results_decision_tree`, `tree_paths`, `small_tree_depth3.txt` | `dt_macro_f1_vs_depth`, `dt_heatmap_gini`, `small_tree_depth3` |
| 4c random forest | `q4_trees_ensembles.py` | `cv_results_random_forest`, `rf_curve_*`, `rf_tree_correlation` | `rf_curves`, `rf_tree_correlation` |
| 4d boosting | `q4_trees_ensembles.py` | `cv_results_adaboost`, `cv_results_gradient_boosting`, `boosting_staged_curves`, `boosting_best_iterations` | `boosting_staged_macro_f1` |
| 5a CV comparison | `q5_selection.py` | `cv_comparison`, `cv_per_fold` | `cv_per_fold_boxplot` |
| 5b robustness | `q5_selection.py` | `robustness_summary`, `robustness_raw` | `robustness_missing_features`, `robustness_category_corruption` |
| 5c paired bootstrap | `q5_selection.py` | `paired_bootstrap` | `bootstrap_*` |
| 5d multi-criteria selection | `q5_selection.py` | `mcda_raw`, `mcda_scores`, `mcda_sensitivity_one_at_a_time`, `mcda_sensitivity_dirichlet` | `mcda_one_at_a_time`, `mcda_dirichlet_frequency` |
| 5e frozen test evaluation | `q5_selection.py` | `test_results`, `test_per_class`, `test_confusion_selected`, `val_vs_test`; `artifacts/frozen_configs.json` | — |

## Reproducibility check
`scripts/reproduce_check.ps1` reruns the whole pipeline from scratch into `results_reproduction/` with `--fresh --skip-final`
(so the test sets are not accessed again) and compares every CSV table with `results/` using `src/compare_runs.py`; the output of the check is saved in `results/reproducibility_check.txt`
(tolerance 1e-9; timing columns and test tables excluded). Result of the check on 2026-12-07:

- 73 tables compared, 68 identical. The split files in `data/splits/` were rewritten byte-identically (SHA-256 unchanged).
- The only differences are measured fit times (up to 0.7 s), which enter the MCDA `training_cost` criterion and therefore the
  MCDA scores (max |diff| 0.009) and the Dirichlet first-place frequencies (max |diff| 0.007).
  The selected model, the full MCDA ranking order, all 30 one-at-a-time sensitivity winners and the rank-normalization winner are unchanged.
- All models are otherwise deterministic for the fixed seed; no other non-determinism was found.
- Runtimes above come from cold runs. In one reproduction run the Q4 decision-tree grid took 4,710 s instead of ~350 s with identical
  results, most likely because the machine was busy or asleep; timings are hardware- and load-dependent.

## Report
`report/main.tex` compiles on its own (`pdflatex main.tex` twice, inside `report/`). It reads the tables and figures from
`report/assets/`, a frozen copy of the files in `results/` taken when the report was written, so rerunning the experiments
does not change the report (measured fit times always differ slightly between runs, see above). To check a rerun against
the reported numbers, run it with the environment variable `CENG463_RESULTS` set to another folder and compare that folder
with `results/` using `src/compare_runs.py`. `python scripts/freeze_report_assets.py` refreshes the copy.

## Submission
Put the LaTeX source and compiled PDF in `report/`, then run `bash scripts/make_submission.sh` to build `CENG463_Midterm_300201052.zip`
(report, code, tests, results, raw data with checksums, splits, requirements and README).
