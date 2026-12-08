"""Q1: dataset audit, partitions, stratified vs random sampling, leakage-safe preprocessing, leakage demos."""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

import config
import coupon_data
import plotting
import preprocessing
import splits
from reporting import question_directory, add_checkpoint_argument, checkpoint, format_mean_std, keep_student_column, log_change, set_fresh_run, runtime_logger, save_json, save_table, update_summary

QUESTION = "q1"


def semantic_type(column: str) -> str:
    """Return nominal/ordinal/binary/numeric/target/group for a column."""
    if column == config.TARGET:
        return "binary (target)"
    if column == "respondent_id":
        return "group id"
    if column in config.NOMINAL_COLUMNS:
        return "nominal"
    if column in config.ORDINAL_COLUMNS:
        return "ordinal"
    return "numeric" if column == "temperature" else "binary"


def complement_pairs(frame: pd.DataFrame) -> dict[str, str]:
    """Map each binary column to another binary column it exactly complements."""
    binary = [column for column in config.NUMERIC_COLUMNS if set(frame[column].dropna().unique()) <= {0, 1}]
    pairs = {}
    for first, second in itertools.combinations(binary, 2):
        if (frame[first] == 1 - frame[second]).all():
            pairs[second] = first
    return pairs


def audit_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per column with type, missingness, mode share and automatic flags."""
    complements = complement_pairs(frame)
    rows = []
    for column in frame.columns:
        values = frame[column]
        counts = values.value_counts(dropna=True)
        mode_share = counts.iloc[0] / values.notna().sum() * 100 if len(counts) else np.nan
        missing_percent = values.isna().mean() * 100
        flags = []
        if values.nunique(dropna=True) <= 1:
            flags.append("constant")
        elif mode_share > 99:
            flags.append("near-constant")
        if missing_percent > 50:
            flags.append(">50% missing")
        if column in complements:
            flags.append(f"complement of {complements[column]}")
        if values.nunique(dropna=True) > 20 and column != "respondent_id":
            flags.append("high cardinality")
        role = "target" if column == config.TARGET else "group" if column == "respondent_id" else "feature"
        rows.append({"column": column, "role": role, "semantic_type": semantic_type(column), "dtype": str(values.dtype),
                     "n_unique": int(values.nunique(dropna=True)), "missing_count": int(values.isna().sum()),
                     "missing_percent": missing_percent, "most_frequent": str(counts.index[0]) if len(counts) else "",
                     "most_frequent_percent": mode_share, "flags": "; ".join(flags)})
    return pd.DataFrame(rows)


def cramers_v(first: pd.Series, second: pd.Series) -> float:
    """Cramér's V between two categorical series (NaN treated as its own category)."""
    table = pd.crosstab(first.fillna("NaN").astype(str), second.fillna("NaN").astype(str))
    if min(table.shape) < 2:
        return np.nan
    chi_square = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi_square / (table.values.sum() * (min(table.shape) - 1))))


def group_summary(frame: pd.DataFrame) -> dict:
    """Group count, size distribution and number of groups holding both classes."""
    sizes = frame.groupby("respondent_id").size()
    both_classes = frame.groupby("respondent_id")[config.TARGET].nunique().eq(2).sum()
    return {"n_groups": int(sizes.size), "size_min": int(sizes.min()), "size_median": float(sizes.median()),
            "size_max": int(sizes.max()), "largest_group_share": float(sizes.max() / len(frame)),
            "groups_with_both_classes": int(both_classes), "sizes": sizes}


def main_partition(labels: np.ndarray, groups: np.ndarray, group_aware: bool, seed: int):
    """60/20/20 Train/Val/Test via (Stratified)GroupKFold: one of 5 folds as test, one of 4 remaining as val."""
    positions = np.arange(len(labels))
    if group_aware:
        rest, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(positions, labels, groups))
        inner_train, inner_val = next(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(rest, labels[rest], groups[rest]))
    else:
        rest, test = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(positions, labels))
        inner_train, inner_val = next(StratifiedKFold(4, shuffle=True, random_state=seed).split(rest, labels[rest]))
    return rest[inner_train], rest[inner_val], test


def partition_table(frame: pd.DataFrame, parts: dict) -> pd.DataFrame:
    """Sizes, class counts/percent and group counts per partition."""
    rows = []
    for name, indices in parts.items():
        subset = frame.iloc[indices]
        rows.append({"partition": name, "rows": len(subset), "percent_of_rows": len(subset) / len(frame) * 100,
                     "class0": int((subset[config.TARGET] == 0).sum()), "class1": int((subset[config.TARGET] == 1).sum()),
                     "class1_percent": subset[config.TARGET].mean() * 100, "n_groups": subset.respondent_id.nunique()})
    return pd.DataFrame(rows)


def split_by_method(method: str, labels: np.ndarray, groups: np.ndarray, seed: int):
    """Return (train, val, test) positions for one of four 60/20/20 sampling methods."""
    positions = np.arange(len(labels))
    if method == "random":
        rest, test = train_test_split(positions, test_size=0.2, random_state=seed)
        train, val = train_test_split(rest, test_size=0.25, random_state=seed)
    elif method == "stratified":
        rest, test = train_test_split(positions, test_size=0.2, random_state=seed, stratify=labels)
        train, val = train_test_split(rest, test_size=0.25, random_state=seed, stratify=labels[rest])
    elif method == "group_random":
        rest, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(positions, labels, groups))
        inner_train, inner_val = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(rest, labels[rest], groups[rest]))
        train, val = rest[inner_train], rest[inner_val]
    else:
        train, val, test = main_partition(labels, groups, True, seed)
    return train, val, test


def cv_splitter(method: str, seed: int):
    """Return a 5-fold splitter for one of the four sampling methods."""
    return {"random": KFold(5, shuffle=True, random_state=seed),
            "stratified": StratifiedKFold(5, shuffle=True, random_state=seed),
            "group_random": GroupKFold(5, shuffle=True, random_state=seed),
            "group_stratified": StratifiedGroupKFold(5, shuffle=True, random_state=seed)}[method]


def sampling_comparison(labels: np.ndarray, groups: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Absolute class-1 proportion deviation (percentage points) of partitions and CV folds, 200 seeds."""
    overall = labels.mean()
    split_rows, fold_rows = [], []
    methods = ["random", "stratified", "group_random", "group_stratified"]
    for offset in range(config.SPLIT_COMPARISON_SEEDS):
        seed = config.SEED + config.RNG_OFFSET_SPLIT_COMPARISON + offset
        for method in methods:
            for part, indices in zip(["train", "val", "test"], split_by_method(method, labels, groups, seed)):
                split_rows.append({"method": method, "partition": part, "seed": seed,
                                   "deviation_pp": abs(labels[indices].mean() - overall) * 100})
            group_argument = {"groups": groups} if method.startswith("group") else {}
            for fold, (_, held_out) in enumerate(cv_splitter(method, seed).split(labels, labels, **group_argument)):
                fold_rows.append({"method": method, "fold": fold, "seed": seed,
                                  "deviation_pp": abs(labels[held_out].mean() - overall) * 100})
    return pd.DataFrame(split_rows), pd.DataFrame(fold_rows)


def deviation_statistics(deviations: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean, std, 95th percentile and max of deviations per group of keys."""
    return deviations.groupby(keys)["deviation_pp"].agg(
        mean="mean", std="std", p95=lambda values: np.percentile(values, 95), max="max").reset_index()


def small_sample_stress(labels: np.ndarray) -> pd.DataFrame:
    """Random vs stratified 60/20/20 on random subsamples of size n."""
    rows = []
    for size in config.STRESS_SAMPLE_SIZES:
        for offset in range(config.SPLIT_COMPARISON_SEEDS):
            seed = config.SEED + config.RNG_OFFSET_SPLIT_COMPARISON + offset
            subsample = np.random.default_rng(seed).choice(len(labels), size, replace=False)
            sub_labels = labels[subsample]
            for method in ["random", "stratified"]:
                parts = split_by_method(method, sub_labels, np.arange(size), seed)
                worst = max(abs(sub_labels[indices].mean() - sub_labels.mean()) * 100 for indices in parts)
                rows.append({"n": size, "method": method, "seed": seed, "max_partition_deviation_pp": worst})
    return pd.DataFrame(rows)


def preprocessing_family_table() -> pd.DataFrame:
    """Which transformations each model family uses (reason column left for the student)."""
    rows = [
        ("Logistic Regression", "median (numeric); constant 'missing' (categorical)", "one-hot or ordinal ranks + one-hot",
         "StandardScaler", "OneHotEncoder ignore -> all-zero row; unknown ordinal -> NaN -> median"),
        ("Naive Bayes (Categorical)", "constant 'missing' for every column", "per-column category codes (train categories + 'missing')",
         "none", "reserved code + min_categories (Laplace-smoothed)"),
        ("Naive Bayes (Bernoulli)", "constant 'missing' for every column", "one-hot of every column", "none",
         "OneHotEncoder ignore -> all-zero row"),
        ("k-NN", "median (numeric); constant 'missing' (categorical)", "one-hot or ordinal ranks + one-hot", "StandardScaler",
         "OneHotEncoder ignore -> all-zero row"),
        ("Trees / ensembles", "median (numeric); constant 'missing' (categorical)", "ordinal codes (true order for ordinal)",
         "none", "unknown or missing -> code -1"),
    ]
    table = pd.DataFrame(rows, columns=["model_family", "imputation", "encoding", "scaling", "unknown_category_handling"])
    table["needed_and_reason"] = "TODO(student)"
    return table


def onehot_logistic(columns: list[str]) -> Pipeline:
    """Logistic regression (C=1) on the one-hot representation."""
    return Pipeline([("preprocess", preprocessing.make_onehot_preprocessor(columns)),
                     ("model", LogisticRegression(C=1, max_iter=5000))])


def evaluate_cv(model, features, labels, folds) -> tuple[np.ndarray, np.ndarray]:
    """Return per-fold Macro-F1 and ROC-AUC for given folds."""
    scores = cross_validate(model, features, labels, cv=folds, scoring={"macro_f1": "f1_macro", "roc_auc": "roc_auc"},
                            n_jobs=config.N_JOBS)
    return scores["test_macro_f1"], scores["test_roc_auc"]


def evaluate_validation(model, train_features, train_labels, validation_features, validation_labels) -> tuple[float, float]:
    """Fit on Train, return Val Macro-F1 and ROC-AUC."""
    model.fit(train_features, train_labels)
    probability = model.predict_proba(validation_features)[:, 1]
    return f1_score(validation_labels, (probability >= 0.5).astype(int), average="macro"), roc_auc_score(validation_labels, probability)


def group_folds(labels, groups, seed: int) -> list:
    """5 group-aware stratified folds on Train for a given seed."""
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(labels, labels, groups))


def leakage_row(demo: str, model: str, procedure: str, fold_f1: list, fold_auc: list, validation=(np.nan, np.nan)) -> dict:
    """One row of the leakage table: fold scores pooled over all seeds."""
    return {"demo": demo, "model": model, "procedure": procedure, "cv_macro_f1_mean": np.mean(fold_f1),
            "cv_macro_f1_std": np.std(fold_f1, ddof=1), "cv_roc_auc_mean": np.mean(fold_auc),
            "cv_roc_auc_std": np.std(fold_auc, ddof=1), "val_macro_f1": validation[0], "val_roc_auc": validation[1],
            "n_fold_scores": len(fold_f1)}


def demo_target_feature(train, train_labels, train_groups, validation, validation_labels, validation_groups, columns, seeds):
    """Demo A: respondent acceptance rate computed on all rows (INVALID) vs target encoding inside the pipeline."""
    rate_on_train = pd.Series(train_labels).groupby(train_groups).mean()
    invalid_train = train.assign(respondent_rate=pd.Series(train_groups).map(rate_on_train).to_numpy())
    invalid_pipeline = Pipeline([("preprocess", ColumnTransformer([
        ("base", preprocessing.make_onehot_preprocessor(columns), columns), ("rate", StandardScaler(), ["respondent_rate"])])),
        ("model", LogisticRegression(C=1, max_iter=5000))])
    valid_train = train.assign(respondent_id=train_groups)
    valid_pipeline = Pipeline([("preprocess", ColumnTransformer([
        ("base", preprocessing.make_onehot_preprocessor(columns), columns),
        ("rate", TargetEncoder(target_type="binary", random_state=config.SEED), ["respondent_id"])])),
        ("model", LogisticRegression(C=1, max_iter=5000))])
    results = {"valid": ([], []), "INVALID_rate_on_all_rows": ([], [])}
    for seed in seeds:
        folds = group_folds(train_labels, train_groups, seed)
        for name, model, features in [("valid", valid_pipeline, valid_train), ("INVALID_rate_on_all_rows", invalid_pipeline, invalid_train)]:
            fold_f1, fold_auc = evaluate_cv(model, features, train_labels, folds)
            results[name][0].extend(fold_f1)
            results[name][1].extend(fold_auc)
    all_labels = np.concatenate([train_labels, validation_labels])
    all_groups = np.concatenate([train_groups, validation_groups])
    rate_on_all = pd.Series(all_labels).groupby(all_groups).mean()
    invalid_validation = evaluate_validation(invalid_pipeline, train.assign(respondent_rate=pd.Series(train_groups).map(rate_on_all).to_numpy()),
                                             train_labels, validation.assign(respondent_rate=pd.Series(validation_groups).map(rate_on_all).to_numpy()),
                                             validation_labels)
    valid_validation = evaluate_validation(valid_pipeline, valid_train, train_labels, validation.assign(respondent_id=validation_groups), validation_labels)
    return [leakage_row("A: target-derived feature", "LR", "valid", *results["valid"], valid_validation),
            leakage_row("A: target-derived feature", "LR", "INVALID_rate_on_all_rows", *results["INVALID_rate_on_all_rows"], invalid_validation)]


def demo_feature_selection(train, train_labels, train_groups, columns, seeds):
    """Demo B: SelectKBest on all Train rows (INVALID) vs inside the pipeline, with real+noise and noise-only data."""
    noise = np.random.default_rng(config.SEED + config.RNG_OFFSET_NOISE_COLUMNS).normal(size=(len(train), config.NOISE_COLUMN_COUNT))
    noise_columns = [f"noise_{index}" for index in range(config.NOISE_COLUMN_COUNT)]
    noise_frame = pd.DataFrame(noise, columns=noise_columns)
    real_and_noise = pd.concat([train.reset_index(drop=True), noise_frame], axis=1)
    rows = []
    for variant, features, transformer in [
        ("real+noise", real_and_noise, ColumnTransformer([("base", preprocessing.make_onehot_preprocessor(columns), columns),
                                                          ("noise", StandardScaler(), noise_columns)])),
        ("noise only", noise_frame, StandardScaler())]:
        selector = SelectKBest(f_classif, k=config.SELECT_K_BEST)
        valid_model = Pipeline([("preprocess", transformer), ("select", selector), ("model", LogisticRegression(C=1, max_iter=5000))])
        selected_on_all_rows = Pipeline([("preprocess", transformer), ("select", selector)]).fit_transform(features, train_labels)
        invalid_model = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=1, max_iter=5000))])
        scores = {"valid": ([], []), "INVALID_select_on_all_rows": ([], [])}
        for seed in seeds:
            folds = group_folds(train_labels, train_groups, seed)
            for name, model, data in [("valid", valid_model, features), ("INVALID_select_on_all_rows", invalid_model, selected_on_all_rows)]:
                fold_f1, fold_auc = evaluate_cv(model, data, train_labels, folds)
                scores[name][0].extend(fold_f1)
                scores[name][1].extend(fold_auc)
        for name, (fold_f1, fold_auc) in scores.items():
            rows.append(leakage_row(f"B: feature selection ({variant})", "LR", name, fold_f1, fold_auc))
    return rows


def demo_scaling(train, train_labels, train_groups, validation, validation_labels, columns, seeds):
    """Demo C: scaler/one-hot fitted on all Train rows before CV (INVALID) vs inside the pipeline."""
    rows = []
    encoded_all = preprocessing.make_onehot_preprocessor(columns).fit_transform(train)
    for model_name, estimator in [("LR", LogisticRegression(C=1, max_iter=5000)), ("kNN (k=5)", KNeighborsClassifier(5))]:
        valid_model = Pipeline([("preprocess", preprocessing.make_onehot_preprocessor(columns)), ("model", estimator)])
        scores = {"valid": ([], []), "INVALID_scale_on_all_rows": ([], [])}
        for seed in seeds:
            folds = group_folds(train_labels, train_groups, seed)
            for name, model, data in [("valid", valid_model, train), ("INVALID_scale_on_all_rows", estimator, encoded_all)]:
                fold_f1, fold_auc = evaluate_cv(model, data, train_labels, folds)
                scores[name][0].extend(fold_f1)
                scores[name][1].extend(fold_auc)
        validation_score = evaluate_validation(valid_model, train, train_labels, validation, validation_labels)
        for name, (fold_f1, fold_auc) in scores.items():
            rows.append(leakage_row("C: preprocessing on all rows", model_name, name, fold_f1, fold_auc,
                                    validation_score if name == "valid" else (np.nan, np.nan)))
    return rows


def demo_group_leakage(train, train_labels, train_groups, columns, seeds):
    """Demo D: row-level StratifiedKFold (INVALID) vs StratifiedGroupKFold for LR, kNN and RF."""
    models = {"LR": onehot_logistic(columns),
              "kNN (k=5)": Pipeline([("preprocess", preprocessing.make_onehot_preprocessor(columns)), ("model", KNeighborsClassifier(5))]),
              "RF (default)": Pipeline([("preprocess", preprocessing.make_tree_preprocessor(columns)),
                                        ("model", RandomForestClassifier(random_state=config.SEED, n_jobs=1))])}
    rows = []
    for model_name, model in models.items():
        scores = {"valid": ([], []), "INVALID_row_level_folds": ([], [])}
        for seed in seeds:
            for name, folds in [("valid", group_folds(train_labels, train_groups, seed)),
                                ("INVALID_row_level_folds", list(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, train_labels)))]:
                fold_f1, fold_auc = evaluate_cv(model, train, train_labels, folds)
                scores[name][0].extend(fold_f1)
                scores[name][1].extend(fold_auc)
        for name, (fold_f1, fold_auc) in scores.items():
            rows.append(leakage_row("D: group leakage", model_name, name, fold_f1, fold_auc))
    return rows


def plot_leakage(table: pd.DataFrame) -> None:
    """Grouped bars of CV Macro-F1, valid vs INVALID, per demo and model."""
    table = table.assign(case=table.demo.str.split(":").str[0] + " " + table.model + "\n" + table.demo.str.extract(r"\((.*)\)")[0].fillna(""))
    cases = list(dict.fromkeys(table.case))
    figure, axis = plotting.new_figure(0.6, width_scale=1.3)
    positions = np.arange(len(cases))
    for offset, (label, color) in enumerate([("valid", "#1f77b4"), ("INVALID", "#d62728")]):
        subset = table[table.procedure.str.startswith(label)].set_index("case").reindex(cases)
        axis.bar(positions + (offset - 0.5) * 0.38, subset.cv_macro_f1_mean, 0.38, yerr=subset.cv_macro_f1_std,
                 color=color, capsize=2, label="valid pipeline" if label == "valid" else "INVALID procedure")
    axis.set_xticks(positions, [case.replace(" ", "\n", 1) for case in cases], fontsize=6)
    axis.set_ylabel("CV Macro-F1 (mean ± std)")
    axis.set_ylim(0, 1)
    axis.legend(loc="upper right")
    plotting.save_figure(figure, QUESTION, "leakage_demo")


def protocol_diagram() -> None:
    """Draw the experimental protocol with matplotlib and write a TikZ version."""
    steps = ["Raw data\n12,684 rows", "Audit +\nexact-duplicate removal", "Group-aware split\n(respondent id)",
             "Train 60%:\n5-fold group CV\n(tuning)", "Validation 20%:\ncomparison, errors,\nrobustness, bootstrap",
             "Freeze configs\n+ selection rule", "Refit on\nTrain+Val", "Test 20%:\nsingle evaluation"]
    figure, axis = plotting.new_figure(0.45, width_scale=1.3)
    axis.axis("off")
    coordinates = [(0.08, 0.75), (0.31, 0.75), (0.54, 0.75), (0.80, 0.75), (0.80, 0.25), (0.54, 0.25), (0.31, 0.25), (0.08, 0.25)]
    boxes = []
    for text, (x_position, y_position) in zip(steps, coordinates):
        color = "#fde0dd" if "Test" in text else "#deebf7"
        boxes.append(axis.text(x_position, y_position, text, ha="center", va="center", fontsize=6.5,
                               bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor="black"), transform=axis.transAxes))
    for (start, end), (start_xy, end_xy) in zip(zip(boxes[:-1], boxes[1:]), zip(coordinates[:-1], coordinates[1:])):
        if start_xy[1] == end_xy[1]:
            anchors = ((1, 0.5), (0, 0.5)) if end_xy[0] > start_xy[0] else ((0, 0.5), (1, 0.5))
        else:
            anchors = ((0.5, 0), (0.5, 1))
        axis.annotate("", xy=anchors[1], xycoords=end, xytext=anchors[0], textcoords=start,
                      arrowprops=dict(arrowstyle="->", shrinkA=5, shrinkB=5))
    plotting.save_figure(figure, QUESTION, "protocol_diagram")
    names = ["raw", "audit", "split", "train", "val", "freeze", "refit", "test"]
    tikz_positions = [(0, 2), (3.2, 2), (6.4, 2), (9.6, 2), (9.6, 0), (6.4, 0), (3.2, 0), (0, 0)]
    lines = ["\\begin{tikzpicture}[box/.style={draw,rounded corners,align=center,font=\\scriptsize,minimum width=2.6cm,minimum height=1cm,fill=blue!8},"
             "testbox/.style={box,fill=red!10},>=stealth]"]
    for name, text, (x_position, y_position) in zip(names, steps, tikz_positions):
        style = "testbox" if name == "test" else "box"
        label = text.replace("\n", r" \\ ").replace("%", r"\%")
        lines.append(f"\\node[{style}] ({name}) at ({x_position},{y_position}) {{{label}}};")
    lines += [f"\\draw[->] ({first}) -- ({second});" for first, second in zip(names[:-1], names[1:])]
    lines.append("\\end{tikzpicture}")
    (question_directory(QUESTION, "figures") / "protocol_diagram.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def duplicate_contamination(raw: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Rows in val/test with an exact feature duplicate in train if deduplication were skipped."""
    labels = raw[config.TARGET].to_numpy()
    groups = coupon_data.respondent_identifier(raw).to_numpy()
    keys = raw[columns].astype(str).agg("|".join, axis=1).to_numpy()
    rows = []
    for method in ["stratified", "group_stratified"]:
        train, val, test = split_by_method(method, labels, groups, config.SEED)
        train_keys = set(keys[train])
        for part, indices in [("val", val), ("test", test)]:
            rows.append({"failure_mode": "duplicate contamination (no dedup)", "setting": f"{method} split of raw data, {part}",
                         "value": int(sum(key in train_keys for key in keys[indices])), "unit": "rows with exact feature duplicate in train"})
    return rows


def selection_optimism(train, train_labels, train_groups, validation, validation_labels, validation_groups, columns) -> list[dict]:
    """Optimism of picking the max-over-configs score on one Val half, re-evaluated on the other half."""
    configurations = list(itertools.product(config.LOGISTIC_GRID["representation"], config.LOGISTIC_GRID["C"], config.LOGISTIC_GRID["class_weight"]))
    folds = coupon_data.load_tuning_folds()
    cv_scores, validation_predictions = [], []
    for representation, regularization, weighting in configurations:
        model = Pipeline([("preprocess", preprocessing.REPRESENTATIONS[representation](columns)),
                          ("model", LogisticRegression(C=regularization, class_weight=weighting, max_iter=5000))])
        cv_scores.append(cross_validate(model, train, train_labels, cv=folds, scoring="f1_macro", n_jobs=config.N_JOBS)["test_score"].mean())
        validation_predictions.append(model.fit(train, train_labels).predict(validation))
    optimism_max, optimism_cv = [], []
    unique_groups = np.unique(validation_groups)
    for repeat in range(50):
        chosen_groups = np.random.default_rng(config.SEED + repeat).permutation(unique_groups)[: len(unique_groups) // 2]
        half_a = np.isin(validation_groups, chosen_groups)
        half_b = ~half_a
        scores_a = [f1_score(validation_labels[half_a], prediction[half_a], average="macro") for prediction in validation_predictions]
        best_by_half_a = int(np.argmax(scores_a))
        best_by_cv = int(np.argmax(cv_scores))
        optimism_max.append(scores_a[best_by_half_a] - f1_score(validation_labels[half_b], validation_predictions[best_by_half_a][half_b], average="macro"))
        optimism_cv.append(scores_a[best_by_cv] - f1_score(validation_labels[half_b], validation_predictions[best_by_cv][half_b], average="macro"))
    return [{"failure_mode": "selection on evaluation data", "setting": f"best of {len(configurations)} LR configs chosen on Val half A, minus its score on half B (mean of 50 group halvings)",
             "value": float(np.mean(optimism_max)), "unit": "Macro-F1 optimism"},
            {"failure_mode": "selection on evaluation data", "setting": "config chosen by CV on Train: score on half A minus half B (mean of 50 halvings)",
             "value": float(np.mean(optimism_cv)), "unit": "Macro-F1 optimism"}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_checkpoint_argument(parser)
    set_fresh_run(parser.parse_args().fresh)
    summary = []
    raw = coupon_data.load_raw_coupon()
    log_change("Raw coupon CSV spells the column 'passanger'; it is renamed to 'passenger' on load.")
    raw_with_groups = raw.assign(respondent_id=coupon_data.respondent_identifier(raw))
    audit = audit_table(raw_with_groups)
    save_table(audit, QUESTION, "audit_table")
    feature_names = [column for column in raw.columns if column != config.TARGET]
    exact_duplicates = int(raw.duplicated().sum())
    feature_keys = raw[feature_names].astype(str).agg("|".join, axis=1)
    labels_per_key = raw.groupby(feature_keys)[config.TARGET].nunique()
    conflicting_keys = labels_per_key[labels_per_key > 1].index
    conflicting_rows = raw_with_groups[feature_keys.isin(conflicting_keys)]
    class_counts = raw[config.TARGET].value_counts().sort_index()
    summary += [f"- Raw rows: {len(raw)}, columns: {raw.shape[1]} (25 features + Y)",
                f"- Class distribution (raw): 0 = {class_counts[0]} ({class_counts[0] / len(raw) * 100:.2f}%), 1 = {class_counts[1]} ({class_counts[1] / len(raw) * 100:.2f}%)",
                f"- Exact duplicate rows (incl. Y): {exact_duplicates}",
                f"- Conflicting duplicate feature vectors (same features, different Y): {len(conflicting_keys)} vectors, "
                f"{len(conflicting_rows)} rows, in {conflicting_rows.respondent_id.nunique()} respondent groups",
                f"- Missing values: " + ", ".join(f"{row.column}={row.missing_count} ({row.missing_percent:.2f}%)" for row in audit.itertuples() if row.missing_count),
                f"- Audit flags: " + "; ".join(f"{row.column}: {row.flags}" for row in audit.itertuples() if row.flags)]
    clean, removed = coupon_data.load_clean_coupon()
    labels, groups = clean[config.TARGET].to_numpy(), clean.respondent_id.to_numpy()
    groups_info = group_summary(clean)
    group_aware = groups_info["n_groups"] >= config.GROUP_MIN_COUNT and groups_info["largest_group_share"] <= config.GROUP_MAX_SHARE
    if not group_aware:
        log_change("Group decision rule failed; falling back to row-level stratified splitting.")
    summary += [f"- Removed exact duplicates before splitting: {removed}; clean rows: {len(clean)}",
                f"- Pseudo-respondents: {groups_info['n_groups']} groups; size min/median/max = {groups_info['size_min']}/"
                f"{groups_info['size_median']:.0f}/{groups_info['size_max']}; largest group share = {groups_info['largest_group_share'] * 100:.2f}%; "
                f"groups containing both classes = {groups_info['groups_with_both_classes']}",
                f"- Main protocol group-aware: {group_aware} (rule: >= {config.GROUP_MIN_COUNT} groups and no group > {config.GROUP_MAX_SHARE * 100:.0f}% of rows)",
                f"- Education order used: {' < '.join(config.ORDINAL_ORDERS['education'])}"]
    figure, axis = plotting.new_figure(0.55)
    axis.hist(groups_info["sizes"], bins=30, color="#1f77b4", edgecolor="white")
    axis.set_xlabel("Rows per pseudo-respondent")
    axis.set_ylabel("Number of respondents")
    plotting.save_figure(figure, QUESTION, "group_size_histogram")

    train, val, test = main_partition(labels, groups, group_aware, config.SEED)
    parts = {"train": train, "val": val, "test": test}
    assert len(set(groups[train]) & set(groups[val])) == 0 or not group_aware
    assert len(set(groups[train]) & set(groups[test])) == 0 or not group_aware
    assert len(set(groups[val]) & set(groups[test])) == 0 or not group_aware
    partitions = partition_table(clean, parts)
    splits.save_split("coupon", parts, {"method": "StratifiedGroupKFold 5 (test) then 4 (val)" if group_aware else "StratifiedKFold",
                                        "seed": config.SEED, "group_column": "respondent_id" if group_aware else None,
                                        "sizes": {name: len(indices) for name, indices in parts.items()},
                                        "class_counts": partitions.set_index("partition")[["class0", "class1"]].to_dict("index")})
    tuning_folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=config.SEED).split(train, labels[train], groups[train]))
    for fold_train, fold_validation in tuning_folds:
        assert not set(groups[train][fold_train]) & set(groups[train][fold_validation])
    splits.save_folds("coupon_tuning_folds", tuning_folds, {"splitter": "StratifiedGroupKFold(5, shuffle=True)", "seed": config.SEED,
                                                            "indices": "positions inside the Train partition"})
    save_table(partitions, QUESTION, "partition_sizes")
    summary.append("- Partitions: " + "; ".join(f"{row.partition}: {row.rows} rows ({row.percent_of_rows:.1f}%), class1 {row.class1_percent:.2f}%, "
                                                 f"{row.n_groups} groups" for row in partitions.itertuples()))
    summary.append("- Group overlap between partitions: 0 (asserted); tuning folds: 5 group-aware folds on Train (saved)")

    train_frame, validation_frame = clean.iloc[train], clean.iloc[val]
    decisions = {"dropped_columns": [], "reasons": {}, "computed_on": "train", "confirmed_on": "val"}
    if train_frame["car"].isna().mean() > 0.99:
        decisions["dropped_columns"].append("car")
        decisions["reasons"]["car"] = f"{train_frame['car'].isna().mean() * 100:.2f}% missing in train"
    if train_frame["toCoupon_GEQ5min"].nunique(dropna=False) == 1:
        decisions["dropped_columns"].append("toCoupon_GEQ5min")
        decisions["reasons"]["toCoupon_GEQ5min"] = "constant in train"
    if (train_frame.direction_opp == 1 - train_frame.direction_same).all():
        decisions["dropped_columns"].append("direction_opp")
        decisions["reasons"]["direction_opp"] = "exact complement of direction_same in train"
    decisions["holds_on_val"] = {"car": bool(validation_frame["car"].isna().mean() > 0.99),
                                 "toCoupon_GEQ5min": bool(validation_frame["toCoupon_GEQ5min"].nunique(dropna=False) == 1),
                                 "direction_opp": bool((validation_frame.direction_opp == 1 - validation_frame.direction_same).all())}
    decisions["exact_duplicates_removed_before_split"] = removed
    decisions["conflicting_duplicate_rows_kept"] = int(len(conflicting_rows))
    save_json(decisions, QUESTION, "audit_decisions")
    log_change("Audit decisions are computed on Train and confirmed on Val only; the test partition is not read before freezing (the full-data audit table is a pre-split description).")
    summary.append(f"- Audit decisions (train): dropped {decisions['dropped_columns']}; hold on val: {decisions['holds_on_val']}")

    rates = []
    for column in ["coupon", "destination", "expiration"]:
        grouped = train_frame.groupby(column)[config.TARGET].agg(["mean", "size"]).reset_index()
        rates.append(grouped.rename(columns={column: "category", "mean": "acceptance_rate", "size": "rows"}).assign(variable=column))
    rate_table = pd.concat(rates)[["variable", "category", "rows", "acceptance_rate"]]
    save_table(rate_table, QUESTION, "acceptance_rates_train")
    save_table(pd.DataFrame({"class": [0, 1], "count": class_counts.values, "percent": class_counts.values / len(raw) * 100}), QUESTION, "class_distribution")
    figure, axes = plotting.new_figure(0.45, columns=3, width_scale=1.3, gridspec_kw={"width_ratios": [5, 4, 2]})
    for axis, column in zip(axes, ["coupon", "destination", "expiration"]):
        subset = rate_table[rate_table.variable == column]
        axis.bar(subset.category.astype(str), subset.acceptance_rate, color="#1f77b4")
        axis.axhline(train_frame[config.TARGET].mean(), color="black", linestyle="--", linewidth=0.8)
        axis.set_xlabel(column)
        axis.tick_params(axis="x", rotation=60, labelsize=5.5)
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("Acceptance rate (Train)")
    plotting.save_figure(figure, QUESTION, "acceptance_rates")

    categorical = [column for column in config.NOMINAL_COLUMNS + config.ORDINAL_COLUMNS + config.NUMERIC_COLUMNS]
    matrix = pd.DataFrame(np.eye(len(categorical)), index=categorical, columns=categorical)
    for first, second in itertools.combinations(categorical, 2):
        matrix.loc[first, second] = matrix.loc[second, first] = cramers_v(train_frame[first], train_frame[second])
    save_table(matrix.reset_index(names="feature"), QUESTION, "cramers_v_train")
    figure, axis = plotting.new_figure(0.95, width_scale=1.3)
    image = axis.imshow(matrix.values.astype(float), cmap="viridis", vmin=0, vmax=1)
    axis.set_xticks(range(len(categorical)), categorical, rotation=90, fontsize=5.5)
    axis.set_yticks(range(len(categorical)), categorical, fontsize=5.5)
    axis.grid(False)
    figure.colorbar(image, ax=axis, label="Cramér's V (Train)")
    plotting.save_figure(figure, QUESTION, "cramers_v")
    upper = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), 1)).stack().sort_values(ascending=False)
    summary.append("- Highest Cramér's V pairs (Train): " + ", ".join(f"{first}-{second}={value:.3f}" for (first, second), value in upper.head(6).items()))

    split_deviation, fold_deviation = checkpoint(QUESTION, "sampling_comparison", lambda: sampling_comparison(labels, groups))
    split_statistics = deviation_statistics(split_deviation, ["method", "partition"])
    fold_statistics = deviation_statistics(fold_deviation, ["method"])
    save_table(split_statistics, QUESTION, "sampling_deviation_splits")
    save_table(fold_statistics, QUESTION, "sampling_deviation_cv_folds")
    methods = ["random", "stratified", "group_random", "group_stratified"]
    figure, axes = plotting.new_figure(0.5, columns=2, width_scale=1.3, gridspec_kw={"width_ratios": [3, 1.3]})
    for offset, part in enumerate(["train", "val", "test"]):
        data = [split_deviation[(split_deviation.method == method) & (split_deviation.partition == part)].deviation_pp for method in methods]
        box = axes[0].boxplot(data, positions=np.arange(4) * 4 + offset, widths=0.8, patch_artist=True, showfliers=False)
        for patch in box["boxes"]:
            patch.set_facecolor(["#9ecae1", "#fdae6b", "#a1d99b"][offset])
    axes[0].set_xticks(np.arange(4) * 4 + 1, [method.replace("_", "\n") for method in methods])
    axes[0].set_ylabel("|class-1 share - overall| (pp)")
    axes[0].legend([plotting.plt.Rectangle((0, 0), 1, 1, color=color) for color in ["#9ecae1", "#fdae6b", "#a1d99b"]], ["train", "val", "test"])
    axes[1].boxplot([fold_deviation[fold_deviation.method == method].deviation_pp for method in methods], showfliers=False)
    axes[1].set_xticks(range(1, 5), ["rand", "strat", "g-rand", "g-strat"], fontsize=6)
    axes[1].set_ylabel("CV fold deviation (pp)")
    plotting.save_figure(figure, QUESTION, "sampling_deviation")
    summary.append("- Class-proportion deviation (pp, 200 seeds) mean/max per method on test partition: " + "; ".join(
        f"{row.method}: {row.mean:.3f}/{row.max:.3f}" for row in split_statistics[split_statistics.partition == "test"].itertuples()))
    summary.append("- CV fold deviation (pp) mean/max: " + "; ".join(f"{row.method}: {row.mean:.3f}/{row.max:.3f}" for row in fold_statistics.itertuples()))
    stress = checkpoint(QUESTION, "small_sample_stress", lambda: small_sample_stress(labels))
    stress_statistics = stress.groupby(["n", "method"]).max_partition_deviation_pp.agg(["mean", "max"]).reset_index()
    save_table(stress_statistics, QUESTION, "small_sample_stress")
    figure, axis = plotting.new_figure(0.6)
    for method, color in [("random", "#d62728"), ("stratified", "#1f77b4")]:
        subset = stress_statistics[stress_statistics.method == method]
        axis.plot(subset.n, subset["max"], marker="o", color=color, label=f"{method} (max over 200 seeds)")
        axis.plot(subset.n, subset["mean"], marker="s", linestyle="--", color=color, label=f"{method} (mean)")
    axis.set_xscale("log")
    axis.set_xlabel("Sample size n (log scale)")
    axis.set_ylabel("Worst partition deviation (pp)")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "small_sample_stress")
    summary.append("- Small-sample stress (max deviation pp): " + "; ".join(f"n={row.n} {row.method}: {row.max:.2f}" for row in stress_statistics.itertuples()))

    family_path = question_directory(QUESTION, "tables") / "preprocessing_by_family.csv"
    save_table(keep_student_column(preprocessing_family_table(), family_path, "needed_and_reason", ["model_family"]), QUESTION, "preprocessing_by_family")

    columns = coupon_data.feature_columns(decisions["dropped_columns"])
    train_features, train_labels, train_groups = coupon_data.load_coupon_partition("train")
    validation_features, validation_labels, validation_groups = coupon_data.load_coupon_partition("val")
    seeds = [config.SEED + offset for offset in range(config.LEAKAGE_REPEAT_SEEDS)]
    leakage_rows = checkpoint(QUESTION, "leakage_demo_a", lambda: demo_target_feature(train_features, train_labels, train_groups, validation_features,
                                                                                     validation_labels, validation_groups, columns, seeds))
    leakage_rows += checkpoint(QUESTION, "leakage_demo_b", lambda: demo_feature_selection(train_features, train_labels, train_groups, columns, seeds))
    leakage_rows += checkpoint(QUESTION, "leakage_demo_c", lambda: demo_scaling(train_features, train_labels, train_groups, validation_features,
                                                                               validation_labels, columns, seeds))
    leakage_rows += checkpoint(QUESTION, "leakage_demo_d", lambda: demo_group_leakage(train_features, train_labels, train_groups, columns, seeds))
    leakage = pd.DataFrame(leakage_rows)
    save_table(leakage, QUESTION, "leakage_demo")
    plot_leakage(leakage)
    for row in leakage.itertuples():
        summary.append(f"- Leakage {row.demo} | {row.model} | {row.procedure}: CV Macro-F1 {format_mean_std(row.cv_macro_f1_mean, row.cv_macro_f1_std)}, "
                       f"CV ROC-AUC {format_mean_std(row.cv_roc_auc_mean, row.cv_roc_auc_std)}"
                       + (f", Val Macro-F1 {row.val_macro_f1:.3f}, Val ROC-AUC {row.val_roc_auc:.3f}" if not np.isnan(row.val_macro_f1) else ""))

    protocol_diagram()
    evidence = []
    for model_name in ["LR", "kNN (k=5)", "RF (default)"]:
        subset = leakage[(leakage.demo == "D: group leakage") & (leakage.model == model_name)].set_index("procedure")
        evidence.append({"failure_mode": "group leakage", "setting": f"{model_name}: row-level minus group-aware CV Macro-F1",
                         "value": subset.loc["INVALID_row_level_folds", "cv_macro_f1_mean"] - subset.loc["valid", "cv_macro_f1_mean"], "unit": "Macro-F1 gap"})
    evidence += duplicate_contamination(raw, columns)
    evidence += checkpoint(QUESTION, "selection_optimism", lambda: selection_optimism(train_features, train_labels, train_groups, validation_features,
                                                                                     validation_labels, validation_groups, columns))
    demo_a = leakage[leakage.demo.str.startswith("A")].set_index("procedure")
    evidence.append({"failure_mode": "target-derived feature", "setting": "INVALID respondent rate minus valid target encoding, CV Macro-F1",
                     "value": demo_a.loc["INVALID_rate_on_all_rows", "cv_macro_f1_mean"] - demo_a.loc["valid", "cv_macro_f1_mean"], "unit": "Macro-F1 gap"})
    evidence_table = pd.DataFrame(evidence)
    save_table(evidence_table, QUESTION, "failure_mode_evidence")
    summary += [f"- Failure-mode evidence: {row.setting} = {row.value:.4f} ({row.unit})" for row in evidence_table.itertuples()]
    summary.append("- TODO(student): interpret")
    update_summary(QUESTION, summary)
    print("\n".join(summary))


if __name__ == "__main__":
    with runtime_logger("q1_data_leakage.py"):
        main()
