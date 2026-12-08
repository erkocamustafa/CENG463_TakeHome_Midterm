# Claude Code Prompt: CENG 463 Take-Home Midterm (all 5 questions)

> Paste everything below the line into Claude Code, run it from an empty folder named `ceng463_midterm/`, and put the exam PDF in that folder as `exam/CENG463_Fall_2026_27_TakeHome.pdf`.

---

## 0. Role, scope and hard rules

You are implementing the experiments for my individual CENG 463 (Machine Learning) take-home midterm. The exam PDF is in `exam/`. Read it fully before starting. All 5 questions are mandatory and every requested experiment must actually be run.

**Hard rules (do not break these):**

1. **Your role is code only.** Under the exam's rules, an LLM may help with coding, debugging and environment setup. It may not write the report's scientific interpretation. So do NOT write discussion or interpretation text. Scripts save numbers, tables and figures. Wherever interpretation is needed, write `TODO(student): interpret` in `results/summary_for_report.md`.
2. **Never fabricate or "expect" a number.** Every number in any output file must be computed by the code. If something fails, report the failure. Don't patch over it.
3. **Leakage control is graded.** Every imputer, scaler, encoder, selector and resampler sits inside an sklearn/imblearn `Pipeline` and is fit only on training data, or on the training fold during CV.
4. **The test set stays untouched** until the final step of Q5 (classification) and the final step of Q3 (regression). No script before those steps may load test rows. Enforce this in code (see §2.4).
5. **Seeds:** a global `SEED = 42`, used everywhere: splits, CV folds, models, bootstrap, corruption masks. Use `numpy.random.default_rng(SEED + offset)` where you need several independent streams, and document each offset.
6. **Work in phases.** After finishing each phase (§3–§8), run it end to end, print a short summary of what was produced (file list and key numbers), then **stop and wait for me to say "continue"**. I will review and possibly correct things.
7. Keep compute modest. The whole pipeline should finish in under ~30–40 minutes on a laptop CPU (Ryzen, 16 GB RAM). Use `n_jobs=-1`. If a grid is too slow, shrink it and log the change in `results/CHANGES.md`. Shrink grid sizes, never the number of required comparisons.
8. Scripts, not notebooks: plain `.py` files with a `main()` and `argparse`, runnable from the repo root.

---

## 1. Datasets (already chosen, download them yourself)

### 1.1 Classification (Q1, Q2, Q4, Q5): UCI "In-Vehicle Coupon Recommendation" (UCI id 603)
- URL: `https://archive.ics.uci.edu/static/public/603/in+vehicle+coupon+recommendation.zip`
- File inside: `in-vehicle-coupon-recommendation.csv`. Expected 12,684 rows, 25 features, binary target `Y` (1 = coupon accepted).
- Citation: Wang, T., Rudin, C., Doshi-Velez, F., Liu, Y., Klampfl, E., MacNeille, P.: A Bayesian framework for learning rule sets for interpretable classification. JMLR 18(70), 1–37 (2017). Dataset DOI: 10.24432/C5GS4P. License CC BY 4.0.
- Columns: destination, passenger, weather, temperature, time, coupon, expiration, gender, age, maritalStatus, has_children, education, occupation, income, car, Bar, CoffeeHouse, CarryAway, RestaurantLessThan20, Restaurant20To50, toCoupon_GEQ5min, toCoupon_GEQ15min, toCoupon_GEQ25min, direction_same, direction_opp, Y.
- **Things I expect but you must verify and report with actual counts:** class balance around 57/43. `car` is almost entirely missing. Bar/CoffeeHouse/CarryAway/RestaurantLessThan20/Restaurant20To50 have about 1% missing. There are some exact duplicate rows. `toCoupon_GEQ5min` is constant. `direction_opp == 1 - direction_same`. `age` and `income` are string ranges (e.g. "below21", "50plus", "$12500 - $24999"), not true integers.

### 1.2 Regression (Q3): UCI "Superconductivity Data" (UCI id 464)
- URL: `https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip` (note UCI's spelling "superconductivty").
- Files: `train.csv` (81 numeric features + `critical_temp` in Kelvin, 21,263 rows) and `unique_m.csv` (element composition + `critical_temp` + `material` formula, same row order).
- Citation: Hamidieh, K.: A data-driven statistical model for predicting the critical temperature of a superconductor. Computational Materials Science 154, 346–354 (2018). Dataset DOI: 10.24432/C53P47. License CC BY 4.0.
- Verify the row alignment: assert `train.critical_temp == unique_m.critical_temp` row by row. Attach `material` to the train frame as a **group id only, never a feature**.

### 1.3 Download script
`src/download_data.py` downloads both zips into `data/raw/<name>/` with `urllib`/`requests`, extracts them, and writes SHA-256 hashes of the extracted CSVs to `data/raw/CHECKSUMS.txt`. If the download fails, print clear manual-download instructions (URL plus target path) and exit non-zero. Do not commit raw data if a `.gitignore` excludes it. Do add the checksums.

---

## 2. Repository layout and shared infrastructure

```
ceng463_midterm/
  README.md                  # how to reproduce, runtime, hardware, one command per step
  requirements.txt           # minimum versions; also generate requirements-lock.txt via pip freeze
  run_all.sh                 # runs every step in order (and run_all.ps1 for Windows)
  exam/                      # exam PDF (not code)
  data/raw/ data/splits/
  src/
    config.py                # SEED, paths, ALL hyperparameter grids, MCDA weights/rubrics, corruption severities
    download_data.py
    env_info.py              # writes results/environment.txt
    coupon_data.py           # load + type-cleaning + pseudo-respondent id + audit helpers
    supercon_data.py         # load + alignment + group id + audit helpers
    preprocessing.py         # ColumnTransformer builders per model family
    splits.py                # creates and saves split indices; the test-access guard
    evaluation.py            # metrics, confusion matrices, curves, timing, bootstrap
    plotting.py              # one consistent style, saves PDF (for LaTeX) + PNG
    q1_data_leakage.py
    q2_classifiers.py
    q3_regression.py
    q4_trees_ensembles.py
    q5_selection.py
  results/
    q1/ q2/ q3/ q4/ q5/      # each with tables/ (CSV + .tex), figures/ (PDF + PNG), artifacts/ (json, joblib)
    environment.txt
    CHANGES.md
    summary_for_report.md
```

### 2.1 requirements
Python ≥ 3.10, numpy, pandas, scipy, scikit-learn ≥ 1.4 (needs `StratifiedGroupKFold` and `TargetEncoder`), imbalanced-learn, matplotlib, joblib, requests, tabulate. No seaborn needed. Use a venv. Record exact versions in `requirements-lock.txt`.

### 2.2 Output conventions
- Every table is saved twice: `.csv` (full precision) and `.tex` via `DataFrame.to_latex` with booktabs, a caption placeholder and a label (`tab:q2_val_metrics`, etc.), formatted to 3 decimals (times in ms or s with units in the column header).
- Every figure is saved as vector PDF plus 200-dpi PNG, with axis labels and units, a legend where needed, no title baked in (the caption goes in LaTeX), and a figure width suited to the LNCS-style text width (~12 cm). Use the same model colour per model across all figures (define the map in `plotting.py`).
- Every script appends its key numbers (factual, no interpretation) to `results/summary_for_report.md` under a `## Qx` heading. Re-running a script replaces its own section and does not duplicate it.
- Log runtime per script into `results/runtime.csv`.

### 2.3 `env_info.py`
Write the OS, CPU model, core count, RAM, GPU (if any; not used), Python version, versions of all packages above, and the git commit hash if the folder is a repo.

### 2.4 Test-set guard (`splits.py`)
- Splits are computed once and saved to `data/splits/*.json` as row indices, together with the split method, seed, sizes and class counts.
- Provide `load_split(name, part)`, where part ∈ {train, val, dev, test}, with dev = train ∪ val. Requesting `test` raises unless the caller passes `allow_test=True`, and that is permitted only when `results/q5/artifacts/frozen_configs.json` (classification) or `results/q3/artifacts/frozen_configs.json` (regression) exists. Every test access appends a line (timestamp, script, file hash of the frozen config) to `results/TEST_ACCESS_LOG.txt`. The final test-evaluation step refuses to run a second time unless `--force` is given, and a forced run is logged too.

---

## 3. PHASE 1: Q1 Data preparation, leakage, experimental design (`q1_data_leakage.py`)

### 3.1 Loading and type cleaning (`coupon_data.py`)
- Read the CSV with empty strings as NaN. Strip whitespace. Keep raw string categories.
- Define the column groups in `config.py`:
  - **nominal:** destination, passenger, weather, coupon, gender, maritalStatus, occupation, car
  - **ordinal (with an explicit order):** time (7AM < 10AM < 2PM < 6PM < 10PM), expiration (2h < 1d), age (below21 < 21 < 26 < 31 < 36 < 41 < 46 < 50plus), education (use the real ordering of the categories found in the data, from lowest to highest attainment, and print it so I can check it), income (order the 9 brackets by their lower bound), Bar/CoffeeHouse/CarryAway/RestaurantLessThan20/Restaurant20To50 (never < less1 < 1~3 < 4~8 < gt8)
  - **binary/numeric:** temperature (30/55/80), has_children, toCoupon_GEQ5min, toCoupon_GEQ15min, toCoupon_GEQ25min, direction_same, direction_opp
- If a category appears that is not in a defined ordinal order, raise an error listing it. Don't silently map it.

### 3.2 Pseudo-respondent group id (important design point)
Each survey respondent answered many driving scenarios, so rows from the same person share all personal columns. Build `respondent_id` = hash of the tuple (gender, age, maritalStatus, has_children, education, occupation, income, car, Bar, CoffeeHouse, CarryAway, RestaurantLessThan20, Restaurant20To50), with NaN treated as its own value. Report: the number of groups, the group-size distribution (min/median/max, histogram figure), and how many groups contain both classes.
- **Decision rule:** if there are ≥ 100 groups and no single group holds > 5% of rows, the main protocol is **group-aware** (no respondent appears in more than one partition). Otherwise fall back to row-level stratified splitting and log why in `CHANGES.md`. `respondent_id` is never a model feature, except in the deliberately invalid leakage demo in §3.6.

### 3.3 Q1(a) Dataset audit
Produce `results/q1/tables/audit_table` with one row per column: name, role (feature/target/group), semantic type (nominal/ordinal/binary/numeric), dtype, n_unique, missing count and %, most frequent value and its %, and a "flag" column with automatic flags (constant, near-constant > 99% one value, > 50% missing, exact complement of another column, high cardinality > 20). Also:
- class distribution of Y (counts and %), plus acceptance rate by coupon type, by destination, by expiration (tables + one bar figure)
- exact duplicate rows (with Y), and **conflicting duplicates** (identical features, different Y): counts, plus how many respondent groups they fall in
- Cramér's V matrix between all categorical features (figure) to show redundant predictors
- **Audit decisions** (computed and applied on the training partition only, then confirmed to hold on the other partitions): drop `car` (if > 99% missing), drop `toCoupon_GEQ5min` (if constant), drop `direction_opp` (if exact complement). Exact duplicate rows are removed **before** splitting, and the count is logged. Conflicting duplicates are kept (they represent label noise) and their count is reported. Save the decisions to `results/q1/artifacts/audit_decisions.json`.

### 3.4 Q1(b) Partitions plus stratified vs random comparison
- **Main protocol** (group-aware if §3.2 allows): Test 20%, Validation 20%, Train 60% of the rows, using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)`. Take one fold as test, then from the remaining rows `StratifiedGroupKFold(n_splits=4)` and take one fold as validation. Report exact sizes, class counts and %, number of groups per partition, and assert there is zero group overlap and zero index overlap.
- **Hyperparameter tuning protocol** for all later classification work: 5-fold `StratifiedGroupKFold(shuffle=True, random_state=SEED)` on **Train only**. Save the fold assignment so every model uses identical folds. Validation is reserved for model comparison, error analysis, robustness, permutation importance and bootstrap. This keeps validation independent of tuning.
- **Stratified vs ordinary random comparison:** for 200 seeds, create 60/20/20 splits with (i) plain random `train_test_split` without stratification, (ii) stratified on Y, (iii) group-aware random (`GroupShuffleSplit`) and (iv) group-aware stratified. For each split, record the absolute deviation of the positive-class proportion in each partition from the full-data proportion, in percentage points. Report the mean, std, 95th percentile and max per method and partition (table), plus a boxplot figure. Repeat the same comparison for 5-fold CV folds (the per-fold deviation).
- Add a small-sample stress test: repeat the random vs stratified comparison on random subsamples of size n ∈ {200, 500, 1000, 5000}. Plot the max deviation vs n for both methods. This gives evidence for "when random sampling fails".

### 3.5 Q1(c) Leakage-safe preprocessing (`preprocessing.py`)
Build these ColumnTransformer factories. Each returns an unfitted transformer, and all of them must accept NaN in **any** column, because the robustness study in Q5 injects missingness into every column:
- `make_onehot_preprocessor()`: categorical (nominal + ordinal) columns → `SimpleImputer(strategy="constant", fill_value="missing")` → `OneHotEncoder(handle_unknown="ignore")`. Numeric/binary columns → `SimpleImputer(strategy="median")` → `StandardScaler`. Used by LR and kNN.
- `make_ordinal_numeric_preprocessor()`: ordinal columns mapped to their integer ranks → median imputation → `StandardScaler`. Nominal columns → one-hot as above. Numeric columns as above. This is the alternative representation for LR and kNN.
- `make_tree_preprocessor()`: all categorical columns → constant "missing" imputation → `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`. Ordinal columns use their true order. Numeric columns → median imputation. No scaling (and say in a code comment why scaling is irrelevant for trees).
- `make_nb_categorical_preprocessor()`: every column (including temperature and binaries) treated as categorical → constant "missing" → `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=<reserved code>)` with explicit `categories` taken from the training data plus "missing". Configure `CategoricalNB(min_categories=...)` so unseen or reserved codes never crash at predict time. Add a unit test that predicts on a row containing an unseen category.
- `make_nb_bernoulli_preprocessor()`: one-hot of every column, for `BernoulliNB`.
- Write `results/q1/tables/preprocessing_by_family` (rows = model families: LR, NB-Categorical, NB-Bernoulli, kNN, trees/ensembles; columns = imputation, encoding, scaling, unknown-category handling, whether it is needed and the reason, with the reason column left as `TODO(student)`).
- Unit tests in `tests/test_preprocessing.py` (run with pytest): fitting on train and transforming val works when val has unseen categories and NaN in every column; output shapes are consistent; no transformer has been fit before `fit` is called.

### 3.6 Q1(d) Controlled leakage demonstration
Every invalid procedure is named with the prefix `INVALID_` in code, tables and figure legends. Use the Train partition and the saved 5 tuning folds. Report CV Macro-F1 and ROC-AUC (mean ± std), and also validation scores where meaningful, for valid vs invalid. Repeat over 5 seeds (fold reshuffles) for error bars.
- **Demo A (target-derived feature, realistic):** add a feature equal to the respondent's acceptance rate, `TargetEncoder`-style. INVALID version: computed on all Train rows, including the evaluation fold, before CV. VALID version: `respondent_id` target-encoded inside the pipeline, fit on the training fold only (with group-aware folds this gives no information about unseen respondents). Model: LogisticRegression with the one-hot preprocessor, C=1.
- **Demo B (feature selection on all rows):** append 1000 pure-noise columns (`rng.normal`) to the encoded data. INVALID: `SelectKBest(f_classif, k=20)` fit on all Train rows, then CV of LR on the 20 selected columns, using **only noise columns** in a second variant so the true score should be chance level. VALID: the same selector inside the pipeline. Show the inflated vs chance-level scores.
- **Demo C (scaling on all rows):** fit StandardScaler/one-hot on all rows before CV vs inside the pipeline, for LR and kNN. Report the difference even if it is tiny. (The point: not every leakage produces a visible gain, which does not make it valid.)
- **Demo D (group leakage):** the same LR and kNN (k=5), evaluated with row-level `StratifiedKFold` vs `StratifiedGroupKFold`. This quantifies the optimism from the same respondent appearing in train and evaluation folds. Also compute it for a RandomForest with default settings.
- Output: one table `leakage_demo` and one grouped bar chart (valid vs INVALID per demo, with error bars).

### 3.7 Q1(e) Protocol diagram plus failure-mode evidence
- `protocol_diagram`: draw the experimental protocol with matplotlib boxes and arrows (raw data → audit/dedup → group-aware split into Train/Val/Test → CV on Train for tuning → Val for comparison/diagnostics → freeze → refit on Train+Val → single Test evaluation). Also emit a TikZ version, `protocol_diagram.tex`, that I can `\input` in LaTeX.
- Save quantitative evidence for the failure modes I will discuss: (1) group leakage gap (from Demo D); (2) duplicate contamination, meaning how many val/test rows would have had an exact feature-duplicate in train if dedup were skipped; (3) selection on the test set: simulate choosing the best of the LR grid configs by test-like score on Val vs by CV, and show the optimism of the "max over many configs" score compared with its re-evaluation on a fresh split; (4) target-derived features (Demo A). Put the numbers in `results/q1/tables/failure_mode_evidence`.

**→ Stop. Print the summary and wait for "continue".**

---

## 4. PHASE 2: Q2 Classification algorithms and error analysis (`q2_classifiers.py`)

### 4.1 Models and grids (all grids live in `config.py`)
All tuning uses `GridSearchCV` with the saved 5 group-aware folds on Train, `scoring` = dict(macro_f1, accuracy, roc_auc, balanced_accuracy), `refit="macro_f1"`, `return_train_score=True`. Save each full `cv_results_` to CSV.
- **Dummy:** `DummyClassifier(strategy="most_frequent")`. Also report `strategy="stratified"` as an extra reference.
- **Logistic Regression:** representation ∈ {onehot, ordinal_numeric} × C ∈ {0.001, 0.01, 0.1, 1, 10, 100} × class_weight ∈ {None, "balanced"}; `penalty="l2"`, `solver="lbfgs"`, `max_iter=5000`.
- **Naive Bayes:** two variants swapped as a pipeline step: CategoricalNB (categorical preprocessor) and BernoulliNB (one-hot preprocessor), × alpha ∈ {0.01, 0.1, 0.5, 1, 2, 5, 10} × fit_prior ∈ {True, False}. Write a comment justifying why GaussianNB is not the default: the features are categorical/ordinal.
- **k-NN:** representation ∈ {onehot, ordinal_numeric} × n_neighbors ∈ {3, 5, 11, 21, 31, 51, 75, 101} × weights ∈ {uniform, distance} × metric ∈ {euclidean, manhattan}.
- The selection metric is **Macro-F1** for every model (I will justify this in the report).

### 4.2 Q2(b,c) Outputs
- `cv_summary`: best params per model, CV mean ± std of each metric, and the train-score mean (for the overfitting gap).
- For each model, a figure of the CV score across its main hyperparameter (LR: Macro-F1 vs C, one line per class_weight×representation; NB: vs alpha per variant; kNN: vs k per weights×metric), with std bands.
- Refit each best config on full Train and evaluate on **Val**: Accuracy, Macro-F1, balanced accuracy, per-class Precision/Recall/F1/support (from `classification_report`, output_dict), ROC-AUC, PR-AUC (average precision) with positive class = 1, **and** PR-AUC with class 0 treated as positive, plus the Brier score. Save as table `val_metrics` plus `val_per_class`.
- Figures: confusion matrices (counts plus row-normalized) for all 4 models in one 2×2 panel; ROC curves overlaid; PR curves overlaid, with the no-skill line at the positive prevalence.
- Threshold analysis for the best two probabilistic models: use the **out-of-fold** probabilities on Train (`cross_val_predict` with the same folds) to plot Macro-F1 vs threshold ∈ [0.05, 0.95]. Pick the threshold that maximizes OOF Macro-F1, then apply it once to Val and report the default vs tuned threshold. Never tune the threshold on Val.
- Calibration curve (reliability diagram, 10 bins) for LR, NB and kNN on Val.

### 4.3 Q2(d) Class imbalance
- Class-wise errors on Val for every model: false negative rate and false positive rate per class, in a table.
- **Controlled intervention 1:** for LR and kNN with their best other params fixed, compare {no weighting, class_weight="balanced" (LR only), `RandomOverSampler`, `RandomUnderSampler`} using an `imblearn.pipeline.Pipeline`, so resampling happens on training folds only. Report CV and Val Macro-F1, minority-class recall and accuracy.
- **Controlled intervention 2 (induced imbalance):** subsample class 0 in **Train only** so that class 0 makes up {original, 30%, 20%, 10%, 5%} of Train (fixed seed, nested subsets). Retrain LR (best params) with and without class_weight="balanced" and evaluate on the **unchanged Val**. Plot accuracy, Macro-F1 and class-0 recall vs the imbalance level. Include the Dummy accuracy on each level as a reference line.

### 4.4 Q2(e) Error analysis (on Val only; never look at test labels)
- The "finalized candidate" is the Q2 model with the best **CV** Macro-F1 (state this rule in the summary).
- Export `misclassified_val.csv` with all misclassified Val rows: all features, the true label, the predicted label, P(Y=1), confidence = |p − threshold|, respondent_id, and automatic tags: `near_threshold` (confidence < 0.1), `high_confidence_error` (confidence > 0.35), `conflicting_duplicate_in_train` (identical feature vector exists in Train with the opposite label), `rare_category` (contains a category value with < 1% frequency in Train). Add an empty `student_error_category` column for me.
- Sample 15 misclassified rows with a fixed seed, stratified by error type (FP/FN) and confidence tag, into `error_sample_15.csv`, for my manual categorization.
- Error-rate breakdowns on Val by coupon type, destination, passenger, time, expiration, weather and income: a table plus a bar figure showing the error rate and support per category.
- Confidence histogram of correct vs wrong predictions.

**→ Stop. Print the summary and wait for "continue".**

---

## 5. PHASE 3: Q3 Regression, regularization, generalization (`q3_regression.py`)

### 5.1 Q3(a) Audit and partitions
- Audit: shape, missing values per column, exact duplicate feature rows (and how many have different `critical_temp`), number of unique `material` values, and rows per material (distribution). Target distribution: histogram on linear and log1p scales, skewness, quantiles, min/max, the number of near-zero Tc (< 1 K) and the number of high-Tc rows (> 77 K, liquid-nitrogen threshold, which I'll use as a domain reference).
- Correlation: Pearson matrix on Train only. List pairs with |r| > 0.95 and > 0.9 (counts plus the top 25 pairs table). Show a hierarchically clustered correlation heatmap. Compute the condition number of the standardized Train design matrix. Report the VIF for the 10 features most correlated with the target.
- Outliers: per-feature robust z-scores (median/MAD), the count of rows with any |z| > 5, and target outliers by the IQR rule. **Report them; don't delete them.**
- Partitions: group-aware by `material` with `GroupShuffleSplit`/`GroupKFold` and SEED: Test 20%, Val 20%, Train 60%. Assert no material appears in two partitions. Tuning CV: `GroupKFold(n_splits=5)` on Train, with groups shuffled via a seeded permutation of group labels so the folds are reproducible. Save the indices.
- Also run Demo D for regression: RandomForest CV RMSE with row-level `KFold` vs `GroupKFold`, to show the optimism caused by repeated materials. Put this in the table `q3_group_leakage`.

### 5.2 Q3(b) Models (all inside a Pipeline with `StandardScaler` where relevant)
DummyRegressor(mean), LinearRegression (OLS), Ridge, Lasso (`max_iter=100000`, `tol=1e-4`; log any convergence warnings), DecisionTreeRegressor, RandomForestRegressor (`n_estimators=300`, `n_jobs=-1`). Optional extra, only if total runtime allows: `HistGradientBoostingRegressor`.
- Tree models: tune DecisionTree max_depth ∈ {2, 4, 6, 8, 10, 12, 15, 20, None} × min_samples_leaf ∈ {1, 5, 20}; RandomForest max_features ∈ {0.33, 0.5, 1.0} × min_samples_leaf ∈ {1, 3}. Scoring: `neg_root_mean_squared_error` (refit) plus MAE and R².

### 5.3 Q3(c) Under/overfitting curves (train vs validation)
Show both the training score and the CV score (mean ± std) on Train, and the score on Val:
1. DecisionTreeRegressor max_depth 1…25 → RMSE curve.
2. Polynomial degree 1…4 with Ridge (alpha fixed at a small value, 1e-3) on the **top-10 features by |corr| with the target, ranked on Train only** (the feature list is computed on Train and saved). PolynomialFeatures(degree, include_bias=False) → StandardScaler → Ridge. RMSE curve.
3. Number of features k ∈ {1, 2, 5, 10, 20, 40, 81} by train-correlation rank with OLS → RMSE curve.
4. `learning_curve` (train sizes 10%…100%, same GroupKFold) for Ridge (best alpha) and RandomForest (best params).

### 5.4 Q3(d) Ridge vs Lasso
- `GridSearchCV` with alpha: Ridge logspace(−4, 4, 33), Lasso logspace(−4, 1, 26). Plot CV RMSE vs alpha with a std band for both, and mark the best alpha plus the 1-SE alpha.
- Coefficient paths (standardized features, fit on Train) for Ridge and Lasso across alpha. Highlight a correlated feature family, e.g. the atomic-mass family: mean/wtd_mean/gmean/wtd_gmean/entropy/range/std of atomic_mass, and similarly for another property. Plot the number of non-zero Lasso coefficients vs alpha.
- Table `coef_compare`: for the 20 features with the largest |OLS coefficient|, show the OLS, Ridge(best) and Lasso(best) coefficients side by side, plus the within-family coefficients of the highlighted correlated family.
- **Coefficient stability:** refit OLS, Ridge(best) and Lasso(best) on 30 group-bootstrap resamples of Train (resample materials). Report the std of each coefficient and, for Lasso, the selection frequency of each feature. Show a figure of the coefficient std for OLS vs Ridge on the correlated family.

### 5.5 Q3(e) Metrics and residual analysis
- Table `reg_val_metrics`: MAE, RMSE, R² in Kelvin on Train (resubstitution), CV (mean ± std) and Val, for all 6 models (+ optional HGB).
- Figures for the best linear model and the best nonlinear model: predicted vs actual on Val (with the y=x line, equal axes); residuals vs predicted (with a LOWESS-type smooth or binned mean line); a residual histogram; RMSE per true-Tc bin (0–10, 10–30, 30–77, >77 K) to show heteroscedasticity.
- `largest_residuals_val.csv`: the top 20 absolute residuals of the best nonlinear model, with material formula, true Tc, predicted Tc, residual, number_of_elements, automatic tags `contains_Cu_and_O` (cuprate-like), `contains_Fe`, `contains_Mg_and_B`, `contains_H`, and whether the material's other measurements (in Train) have a very different Tc. Leave an empty `student_comment` column.
- Optional extra (only if time allows): a log1p-target variant via `TransformedTargetRegressor` for the best linear model, with metrics still reported in Kelvin.

### 5.6 Q3 final test evaluation (end of Q3 only)
- Write `results/q3/artifacts/frozen_configs.json` (best params per model, selection metric = CV RMSE, selection rule = lowest CV RMSE among non-dummy models).
- Refit each frozen model on Train+Val, evaluate **once** on Test (MAE, RMSE, R²), and mark the pre-declared selected model. Use the guard in §2.4.

**→ Stop. Print the summary and wait for "continue".**

---

## 6. PHASE 4: Q4 Trees, bagging, boosting (`q4_trees_ensembles.py`)

Same coupon Train/Val partitions and the same 5 tuning folds. Tree preprocessor from §3.5. Selection metric is Macro-F1.

### 6.1 Q4(b) Single decision tree
- Grid: criterion ∈ {gini, entropy, log_loss} × max_depth ∈ {2, 3, 4, 5, 7, 10, 15, 20, None} × min_samples_leaf ∈ {1, 5, 10, 20, 50, 100} × ccp_alpha ∈ {0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2}. Check numerically whether entropy and log_loss give identical results in this sklearn version and record the answer in the summary.
- Figures: CV and train Macro-F1 vs max_depth (best of other params), one line per criterion; a heatmap of CV Macro-F1 over max_depth × min_samples_leaf for gini.
- Small interpretable tree: fit `max_depth=3` with the best criterion on Train and draw it with `plot_tree` (feature names after encoding mapped back to readable names, class names {"reject","accept"}, filled, proportions). Also save `export_text`. Extract every root-to-leaf path into the table `tree_paths` (rule text, n_samples, class distribution, leaf prediction, leaf val accuracy). I will interpret 3 of them.

### 6.2 Q4(c) Random Forest
- Grid: n_estimators ∈ {100, 300, 600} × max_depth ∈ {None, 8, 15, 25} × max_features ∈ {"sqrt", "log2", 0.5, 1.0} (min_samples_leaf=1, `oob_score=True`, `bootstrap=True`).
- Curves: Macro-F1 (train, OOB, Val) vs n_estimators ∈ {1, 5, 10, 25, 50, 100, 200, 400, 600}, built with `warm_start=True`, at the best other params.
- Train vs Val Macro-F1 vs max_depth, and vs max_features.
- **Tree correlation and variance:** for max_features ∈ {1 feature, "sqrt", 0.5, 1.0 (= bagging)}, fit 200-tree forests and on Val compute: (i) the mean pairwise Pearson correlation of individual trees' predicted P(Y=1) (sample 100 trees → 4950 pairs), (ii) the mean individual-tree Macro-F1, (iii) the ensemble Macro-F1. Table plus figure.

### 6.3 Q4(d) Boosting
- AdaBoost (`algorithm="SAMME"` if the version needs it; estimator = DecisionTree with max_depth ∈ {1, 2}) × n_estimators ∈ {50, 100, 200, 400, 800} × learning_rate ∈ {0.01, 0.05, 0.1, 0.5, 1.0}.
- GradientBoostingClassifier: n_estimators ∈ {100, 200, 400, 800} × learning_rate ∈ {0.01, 0.05, 0.1, 0.2} × max_depth ∈ {2, 3, 4} × subsample ∈ {1.0, 0.8}. If it is too slow, switch the grid search to `HalvingGridSearchCV` or reduce it, and log the change.
- Figure (required): Val Macro-F1 and train Macro-F1 vs number of boosting iterations via `staged_predict`, for AdaBoost and GB, one line per learning rate (other params at best). Mark the best iteration.

### 6.4 Q4(e) Comparison, timing, importance
- Reference model: the best non-tree Q2 model, loaded from the Q2 artifacts (not re-tuned).
- Table `q4_comparison` with DT, RF, AdaBoost, GB and the Q2 reference: CV Macro-F1 (mean ± std), Val Macro-F1, Val accuracy, Val ROC-AUC, fit time on full Train (median of 3 runs, in seconds) and inference time per 1,000 rows (median of 5 runs, in ms, `predict_proba` on Val). Use `time.perf_counter` and fixed `n_jobs` (report which), and note that timings are hardware-dependent.
- Importance: built-in impurity importance (MDI) for DT, RF and GB, which maps 1:1 to original columns thanks to ordinal encoding, vs `permutation_importance` on **Val** (scoring macro-F1, n_repeats=20, the whole pipeline, raw columns). Show side-by-side bar charts of the top 15, and compute Spearman's ρ between the MDI and permutation rankings.
- **Misleading-importance demos (add-on experiment, labelled):** (1) add a random high-cardinality column (uniform integers 0–199) and a random binary column to the features, retrain RF, and compare their MDI vs permutation importance; (2) add an exact copy of the `coupon` column and show how importance is split or diluted between the copies under MDI and permutation.

**→ Stop. Print the summary and wait for "continue".**

---

## 7. PHASE 5: Q5 Robustness, statistical comparison, final selection (`q5_selection.py`)

### 7.1 Candidates
Load the frozen best configs from the Q2 and Q4 artifacts: LR, NB (best variant), kNN, DT, RF, AdaBoost, GB. That's at least 4 including linear/probabilistic models and ensembles, which the exam requires. Don't re-tune.

### 7.2 Q5(a) CV comparison
Repeated group-aware CV on Train: 3 repetitions × 5 folds (`StratifiedGroupKFold` with seeds SEED, SEED+1, SEED+2), with identical folds for all models. Save the per-fold Macro-F1, accuracy and ROC-AUC to `cv_per_fold.csv`. Table: mean, std, min, max per model. Figure: box/strip plot of per-fold Macro-F1 per model. Also save the **OOF predicted probabilities** of repetition 1 for the bootstrap.

### 7.3 Q5(b) Robustness study (validation data, same perturbations for all models)
- Scenario (main): **missing answers / missing features**. On Val, set each feature cell to NaN independently with probability p ∈ {0.0, 0.1, 0.2, 0.3, 0.5}. Use a fixed mask per (p, repetition) generated once and applied identically to all models. 5 repetitions per severity. Models are trained on clean Train (no re-training).
- Scenario (secondary, optional if time allows): **category corruption**. Replace each cell, with probability p, by a different valid category drawn from that column's Train marginal distribution. Same severities and masks logic.
- Figure (required): Macro-F1 vs severity, mean ± std over repetitions, one line per model. Table: Macro-F1 per severity, plus the normalized area under the degradation curve, plus the relative drop at p=0.3 vs clean.

### 7.4 Q5(c) Paired bootstrap
- Compare the top-2 models by mean CV Macro-F1 (state the rule). Also compare the best ensemble vs the best linear/probabilistic model if that is a different pair.
- Compute ΔMacro-F1 = model A − model B on (i) **Val predictions** and (ii) **OOF predictions** from §7.2. B = 10,000 resamples, seed fixed.
- Sampling unit, two versions: (a) row-level paired bootstrap; (b) **cluster (respondent-level) paired bootstrap**, resampling respondent groups with replacement and taking all their rows, because rows from one respondent are not independent. Report the point estimate, 95% percentile CI, the fraction of resamples with Δ > 0, B and the sampling unit. Figure: histogram of bootstrap Δ with the CI lines, for both versions.

### 7.5 Q5(d) Multi-criteria selection
- Criteria per model (raw values in table `mcda_raw`): predictive = mean CV Macro-F1; robustness = normalized area under the degradation curve from §7.3; interpretability = rubric score 1–5; training cost = fit time; inference cost = ms/1k rows; implementation complexity = rubric score 1–5 (higher = simpler).
- **Rubric scores and weights are read from `config.py`.** Put these as clearly marked PLACEHOLDER defaults that I will review: interpretability LR 5, DT 5, NB 4, kNN 2, RF 2, AdaBoost 2, GB 2; simplicity LR 5, NB 5, DT 5, kNN 4, RF 3, AdaBoost 3, GB 2; weights predictive 0.40, robustness 0.20, interpretability 0.15, training cost 0.05, inference cost 0.10, simplicity 0.10.
- Normalize each criterion to [0, 1] with min-max across models (invert cost criteria). Weighted sum → score → rank. Table `mcda_scores`.
- Sensitivity analysis: (i) one-at-a-time: scale each weight by {0.5, 0.75, 1.25, 1.5, 2.0}, renormalize, and record the top-1 model (table plus heatmap of the winner per weight×factor); (ii) random weights: 10,000 Dirichlet draws centred on the base weights (concentration = 20 × base weights) plus 10,000 uniform-Dirichlet (all α=1) draws; report the frequency with which each model ranks first (bar figure); (iii) swap min-max for rank-based normalization and report whether the winner changes.

### 7.6 Q5(e) Freeze and single final test evaluation
- Write `results/q5/artifacts/frozen_configs.json`: every candidate's final hyperparameters, preprocessing, the decision threshold (0.5, or the OOF-tuned threshold if I choose it; default 0.5 for all for fairness unless configured), the selection rule ("winner of MCDA with base weights"), the selected model's name, and a SHA-256 of the split files. This file must be written **before** the test is touched.
- Refit each frozen candidate on Train+Val with the frozen params and evaluate **once** on Test: accuracy, Macro-F1, balanced accuracy, per-class P/R/F1, ROC-AUC, PR-AUC, Brier score, and a confusion matrix for the selected model. Add a 95% cluster-bootstrap CI of Macro-F1 (B=10,000) for each model on Test. Table `test_results`, and also a table comparing each model's Val and Test Macro-F1 side by side.
- Do not change anything after seeing these numbers. If a bug is found afterwards, fix it and re-run with `--force`. The access log will show it, and I will disclose it in the report.

**→ Stop. Print the summary and wait for "continue".**

---

## 8. PHASE 6: Reproducibility package

- `README.md`: purpose; dataset links/citations/licenses; setup (`python -m venv`, `pip install -r requirements.txt`); the exact command order (download → env_info → q1 → q2 → q3 → q4 → q5) and `run_all.sh`; expected runtime per step from `runtime.csv`; hardware; seed policy; the test-access policy; a map from each exam sub-question (1a…5e) to the script, table and figure files that answer it (make this a table, I will use it in the report).
- Run `run_all.sh` from a clean `results/` once and confirm that all numbers in `summary_for_report.md` are reproduced (compare with the previous run; tolerance 1e-9 for deterministic models; report any non-determinism).
- Write `results/LLM_USAGE_NOTES.md` listing which parts of the code you generated, the tools used (Claude Code), and that no results or interpretations were generated by the LLM. I will turn this into the report's LLM Usage Disclosure section with my prompts.
- Create the ZIP layout helper `make_submission.sh`, which builds `CENG463_Midterm_<StudentID>.zip` containing `report/` (I will add the LaTeX + PDF), `src/`, `tests/`, `results/`, `requirements*.txt`, `README.md`, `run_all.sh` and `data/raw/CHECKSUMS.txt`, but not the raw data. Use the student ID 300201052.

## 9. General coding standards
- Type hints, docstrings, small functions, no global state except `config.py`, no hard-coded paths outside `config.py`.
- `warnings` are not silenced globally. Convergence warnings are caught, counted and logged in the summary.
- Every random operation takes an explicit seed.
- Use `assert` checks for split integrity, column alignment, no NaN in metrics, probability rows summing to 1, and identical folds across models.
- If anything in the exam PDF conflicts with this prompt, the exam PDF wins. Tell me about the conflict.
