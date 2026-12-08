"""Q2: Dummy, Logistic Regression, Naive Bayes and k-NN; tuning, metrics, imbalance and error analysis."""
import argparse
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate

import config
import coupon_data
import evaluation
import models
import plotting
from reporting import question_directory, add_checkpoint_argument, checkpoint, format_mean_std, keep_student_column, runtime_logger, write_latex, set_fresh_run, save_json, save_table, update_summary

QUESTION = "q2"
TUNED_MODELS = ["logistic_regression", "naive_bayes", "knn"]


def run_grid_search(name: str, features, labels, folds, variant: str | None = None) -> GridSearchCV:
    """Grid search with the saved group-aware folds, all scorers, refit on Macro-F1."""
    search = GridSearchCV(models.build_model({"name": name, "variant": variant}, features), models.pipeline_grid(name),
                          scoring=config.CLASSIFICATION_SCORING, refit="macro_f1", cv=folds, n_jobs=config.N_JOBS,
                          return_train_score=True)
    return search.fit(features, labels)


def tune_models(features, labels, folds) -> tuple[dict, dict]:
    """Tune LR, both NB variants and kNN; return best specs and cv_results frames."""
    specs, results = {}, {}
    for name in TUNED_MODELS:
        variants = config.NAIVE_BAYES_GRID["variant"] if name == "naive_bayes" else [None]
        frames, best = [], None
        for variant in variants:
            search = run_grid_search(name, features, labels, folds, variant)
            frames.append(pd.DataFrame(search.cv_results_).assign(variant=variant))
            if best is None or search.best_score_ > best[0]:
                best = (search.best_score_, variant, search.best_params_)
        results[name] = pd.concat(frames, ignore_index=True)
        specs[name] = {"name": name, "variant": best[1], "params": best[2]}
    return specs, results


def count_logistic_convergence_warnings(features, labels) -> int:
    """Refit every LR grid configuration on Train in this process and count ConvergenceWarnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for representation in config.LOGISTIC_GRID["representation"]:
            for regularization in config.LOGISTIC_GRID["C"]:
                for weighting in config.LOGISTIC_GRID["class_weight"]:
                    params = {"preprocess__name": representation, "model__C": regularization, "model__class_weight": weighting}
                    models.build_model({"name": "logistic_regression", "params": params}, features).fit(features, labels)
    return sum(issubclass(item.category, ConvergenceWarning) for item in caught)


def cv_summary_row(name: str, spec: dict, frame: pd.DataFrame) -> dict:
    """Best configuration's CV mean/std per metric and train Macro-F1."""
    if spec.get("variant") is not None and "variant" in frame:
        frame = frame[frame.variant == spec["variant"]]
    best = frame.loc[frame.mean_test_macro_f1.idxmax()]
    row = {"model": name, "best_params": str({**({"variant": spec["variant"]} if spec.get("variant") else {}), **spec["params"]})}
    for metric in config.CLASSIFICATION_SCORING:
        row[f"cv_{metric}_mean"] = best[f"mean_test_{metric}"]
        row[f"cv_{metric}_std"] = best[f"std_test_{metric}"]
    row["train_macro_f1_mean"] = best["mean_train_macro_f1"]
    row["overfit_gap_macro_f1"] = best["mean_train_macro_f1"] - best["mean_test_macro_f1"]
    return row


def dummy_cv(features, labels, folds, strategy: str) -> pd.DataFrame:
    """Cross-validate a dummy classifier with the same folds; return a cv_results-like frame."""
    scores = cross_validate(models.build_model({"name": "dummy", "variant": strategy}, features), features, labels, cv=folds,
                            scoring=config.CLASSIFICATION_SCORING, return_train_score=True)
    row = {}
    for metric in config.CLASSIFICATION_SCORING:
        row[f"mean_test_{metric}"] = scores[f"test_{metric}"].mean()
        row[f"std_test_{metric}"] = scores[f"test_{metric}"].std()
    row["mean_train_macro_f1"] = scores["train_macro_f1"].mean()
    return pd.DataFrame([row])


def plot_hyperparameter_curves(results: dict) -> None:
    """CV Macro-F1 across the main hyperparameter, with std bands."""
    figure, axis = plotting.new_figure(0.65)
    frame = results["logistic_regression"]
    for (representation, weighting), subset in frame.groupby(["param_preprocess__name", frame.param_model__class_weight.astype(str)]):
        subset = subset.sort_values("param_model__C")
        line = axis.plot(subset.param_model__C.astype(float), subset.mean_test_macro_f1, marker="o", label=f"{representation}, class_weight={weighting}")
        axis.fill_between(subset.param_model__C.astype(float), subset.mean_test_macro_f1 - subset.std_test_macro_f1,
                          subset.mean_test_macro_f1 + subset.std_test_macro_f1, alpha=0.15, color=line[0].get_color())
    axis.set_xscale("log")
    axis.set_xlabel("Inverse regularisation strength C (log scale)")
    axis.set_ylabel("CV Macro-F1")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "lr_macro_f1_vs_C")
    figure, axis = plotting.new_figure(0.65)
    frame = results["naive_bayes"]
    for (variant, prior), subset in frame.groupby(["variant", "param_model__fit_prior"]):
        subset = subset.sort_values("param_model__alpha")
        line = axis.plot(subset.param_model__alpha.astype(float), subset.mean_test_macro_f1, marker="o", label=f"{variant}, fit_prior={prior}")
        axis.fill_between(subset.param_model__alpha.astype(float), subset.mean_test_macro_f1 - subset.std_test_macro_f1,
                          subset.mean_test_macro_f1 + subset.std_test_macro_f1, alpha=0.15, color=line[0].get_color())
    axis.set_xscale("log")
    axis.set_xlabel("Smoothing alpha (log scale)")
    axis.set_ylabel("CV Macro-F1")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "nb_macro_f1_vs_alpha")
    figure, axes = plotting.new_figure(0.5, columns=2, sharey=True, width_scale=1.3)
    frame = results["knn"]
    for axis, representation in zip(axes, config.KNN_GRID["representation"]):
        for (weights, metric), subset in frame[frame.param_preprocess__name == representation].groupby(["param_model__weights", "param_model__metric"]):
            subset = subset.sort_values("param_model__n_neighbors")
            neighbours = subset.param_model__n_neighbors.astype(int)
            line = axis.plot(neighbours, subset.mean_test_macro_f1, marker="o", markersize=3, label=f"{weights}, {metric}")
            axis.fill_between(neighbours, subset.mean_test_macro_f1 - subset.std_test_macro_f1,
                              subset.mean_test_macro_f1 + subset.std_test_macro_f1, alpha=0.15, color=line[0].get_color())
        axis.set_xlabel(f"k ({representation})")
    axes[0].set_ylabel("CV Macro-F1")
    axes[0].legend()
    plotting.save_figure(figure, QUESTION, "knn_macro_f1_vs_k")


def plot_confusion_matrices(true_labels, predictions: dict) -> None:
    """2x2 panel of confusion matrices with counts and row-normalised shares."""
    figure, axes = plotting.new_figure(0.9, columns=2, rows=2)
    for axis, (name, predicted) in zip(axes.ravel(), predictions.items()):
        matrix = confusion_matrix(true_labels, predicted, labels=[0, 1])
        normalised = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, f"{matrix[row, column]}\n({normalised[row, column]:.2f})", ha="center", va="center",
                          color="white" if normalised[row, column] > 0.6 else "black", fontsize=7)
        axis.set_xticks([0, 1], config.CLASS_NAMES)
        axis.set_yticks([0, 1], config.CLASS_NAMES)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(plotting.MODEL_LABELS[name], fontsize=8)
        axis.grid(False)
    plotting.save_figure(figure, QUESTION, "confusion_matrices_val")


def plot_curves(true_labels, probabilities: dict) -> None:
    """Overlaid ROC and PR curves on Val."""
    figure, axis = plotting.new_figure(0.8)
    for name, probability in probabilities.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(true_labels, probability)
        axis.plot(false_positive_rate, true_positive_rate, color=plotting.model_color(name), label=plotting.MODEL_LABELS[name])
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "roc_curves_val")
    figure, axis = plotting.new_figure(0.8)
    for name, probability in probabilities.items():
        precision, recall, _ = precision_recall_curve(true_labels, probability)
        axis.plot(recall, precision, color=plotting.model_color(name), label=plotting.MODEL_LABELS[name])
    axis.axhline(np.mean(true_labels), color="black", linestyle="--", linewidth=0.8, label="no skill (prevalence)")
    axis.set_xlabel("Recall (class 1 = accept)")
    axis.set_ylabel("Precision")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "pr_curves_val")


def threshold_analysis(specs: dict, ranking: list[str], train, train_labels, folds, validation, validation_labels, fitted: dict):
    """OOF Macro-F1 vs threshold for the top-2 probabilistic models; apply the OOF-best threshold to Val once."""
    thresholds = np.round(np.arange(config.THRESHOLD_GRID_START, config.THRESHOLD_GRID_STOP + 1e-9, config.THRESHOLD_GRID_STEP), 2)
    rows, curves = [], {}
    for name in ranking[:2]:
        out_of_fold = cross_val_predict(models.build_model(specs[name], train), train, train_labels, cv=folds,
                                        method="predict_proba", n_jobs=config.N_JOBS)[:, 1]
        scores = [f1_score(train_labels, (out_of_fold >= threshold).astype(int), average="macro") for threshold in thresholds]
        curves[name] = scores
        best_threshold = float(thresholds[int(np.argmax(scores))])
        validation_probability = evaluation.positive_probability(fitted[name], validation)
        for label, threshold in [("default", 0.5), ("oof_tuned", best_threshold)]:
            metrics = evaluation.classification_metrics(validation_labels, validation_probability, threshold)
            rows.append({"model": name, "threshold_type": label, "threshold": threshold,
                         "oof_macro_f1_at_threshold": scores[int(np.argmin(np.abs(thresholds - threshold)))],
                         "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
                         "val_recall_class0": metrics["recall_class0"], "val_recall_class1": metrics["recall_class1"]})
    figure, axis = plotting.new_figure(0.6)
    for name, scores in curves.items():
        axis.plot(thresholds, scores, color=plotting.model_color(name), label=plotting.MODEL_LABELS[name])
        axis.axvline(thresholds[int(np.argmax(scores))], color=plotting.model_color(name), linestyle=":", linewidth=0.8)
    axis.set_xlabel("Decision threshold on P(accept)")
    axis.set_ylabel("Out-of-fold Macro-F1 (Train)")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "threshold_oof")
    return pd.DataFrame(rows)


def plot_calibration(true_labels, probabilities: dict) -> pd.DataFrame:
    """Reliability diagram (10 bins) for LR, NB and kNN on Val; hollow markers mark bins with fewer than 30 rows."""
    figure, axis = plotting.new_figure(0.8)
    rows = []
    for name in TUNED_MODELS:
        observed, predicted = calibration_curve(true_labels, probabilities[name], n_bins=10)
        counts = np.histogram(probabilities[name], bins=np.linspace(0, 1, 11))[0]
        counts = counts[counts > 0]
        color = plotting.model_color(name)
        axis.plot(predicted, observed, color=color, label=plotting.MODEL_LABELS[name])
        small = counts < 30
        axis.scatter(predicted[~small], observed[~small], color=color, zorder=3)
        axis.scatter(predicted[small], observed[small], facecolors="white", edgecolors=color, zorder=3)
        rows += [{"model": name, "mean_predicted": mean, "observed_rate": rate, "rows": int(count)}
                 for mean, rate, count in zip(predicted, observed, counts)]
    axis.scatter([], [], facecolors="white", edgecolors="black", label="bin with < 30 rows")
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect calibration")
    axis.set_xlabel("Mean predicted P(accept)")
    axis.set_ylabel("Observed acceptance rate")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "calibration_val")
    return pd.DataFrame(rows)


def resampling_intervention(specs: dict, train, train_labels, folds, validation, validation_labels) -> pd.DataFrame:
    """No weighting vs class_weight (LR only) vs random over/under-sampling inside the pipeline."""
    rows = []
    for name in ["logistic_regression", "knn"]:
        base = models.build_model(specs[name], train)
        if name == "logistic_regression":
            base.set_params(model__class_weight=None)
        variants = {"none": base}
        if name == "logistic_regression":
            variants["class_weight_balanced"] = clone(base).set_params(model__class_weight="balanced")
        for label, sampler in [("random_oversampling", RandomOverSampler(random_state=config.SEED)),
                               ("random_undersampling", RandomUnderSampler(random_state=config.SEED))]:
            variants[label] = ImbalancedPipeline([("preprocess", clone(base.named_steps["preprocess"])), ("resample", sampler),
                                                  ("model", clone(base.named_steps["model"]))])
        for label, model in variants.items():
            scores = cross_validate(model, train, train_labels, cv=folds, scoring=config.CLASSIFICATION_SCORING, n_jobs=config.N_JOBS)
            probability = evaluation.positive_probability(model.fit(train, train_labels), validation)
            metrics = evaluation.classification_metrics(validation_labels, probability)
            rows.append({"model": name, "intervention": label, "cv_macro_f1_mean": scores["test_macro_f1"].mean(),
                         "cv_macro_f1_std": scores["test_macro_f1"].std(), "cv_accuracy_mean": scores["test_accuracy"].mean(),
                         "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
                         "val_recall_class0_minority": metrics["recall_class0"], "val_recall_class1": metrics["recall_class1"]})
    return pd.DataFrame(rows)


def induced_imbalance(specs: dict, train, train_labels, validation, validation_labels) -> pd.DataFrame:
    """Subsample class 0 in Train (nested subsets) and evaluate LR with/without balancing on unchanged Val."""
    class0 = np.flatnonzero(train_labels == 0)
    class1 = np.flatnonzero(train_labels == 1)
    order = np.random.default_rng(config.SEED + config.RNG_OFFSET_IMBALANCE_SUBSAMPLE).permutation(class0)
    rows = []
    for share in config.IMBALANCE_CLASS0_SHARES:
        keep = len(class0) if share == "original" else int(round(share / (1 - share) * len(class1)))
        rows_kept = np.sort(np.concatenate([order[:keep], class1]))
        subset, subset_labels = train.iloc[rows_kept], train_labels[rows_kept]
        actual_share = (subset_labels == 0).mean()
        for weighting in [None, "balanced"]:
            model = models.build_model(specs["logistic_regression"], subset).set_params(model__class_weight=weighting)
            probability = evaluation.positive_probability(model.fit(subset, subset_labels), validation)
            metrics = evaluation.classification_metrics(validation_labels, probability)
            rows.append({"class0_share_requested": share, "class0_share_actual": actual_share, "train_rows": len(rows_kept),
                         "class_weight": str(weighting), "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
                         "val_recall_class0": metrics["recall_class0"],
                         "dummy_val_accuracy": np.mean(validation_labels == (1 if subset_labels.mean() >= 0.5 else 0))})
    return pd.DataFrame(rows)


def plot_induced_imbalance(table: pd.DataFrame) -> None:
    """Accuracy, Macro-F1 and class-0 recall vs Train class-0 share."""
    figure, axes = plotting.new_figure(0.45, columns=3, width_scale=1.3, sharex=True)
    for axis, metric, label in zip(axes, ["val_accuracy", "val_macro_f1", "val_recall_class0"], ["Val accuracy", "Val Macro-F1", "Val recall (class 0)"]):
        for weighting, style in [("None", "-"), ("balanced", "--")]:
            subset = table[table.class_weight == weighting]
            axis.plot(subset.class0_share_actual * 100, subset[metric], style, marker="o", color=plotting.model_color("logistic_regression"),
                      label=f"LR, class_weight={weighting}")
        if metric == "val_accuracy":
            subset = table[table.class_weight == "None"]
            axis.plot(subset.class0_share_actual * 100, subset.dummy_val_accuracy, ":", color=plotting.model_color("dummy"), label="Dummy")
        axis.set_xlabel("Class-0 share in Train (%)")
        axis.set_ylabel(label)
        axis.invert_xaxis()
    axes[0].legend(fontsize=5.5)
    plotting.save_figure(figure, QUESTION, "induced_imbalance")


def error_analysis(name: str, model, train, train_labels, validation, validation_labels, validation_groups) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Tag misclassified Val rows and draw a stratified sample of 15 for manual categorisation."""
    threshold = config.DECISION_THRESHOLD
    probability = evaluation.positive_probability(model, validation)
    predicted = (probability >= threshold).astype(int)
    confidence = np.abs(probability - threshold)
    train_keys = train.astype(str).agg("|".join, axis=1)
    label_sets = pd.Series(train_labels).groupby(train_keys.to_numpy()).agg(set)
    validation_keys = validation.astype(str).agg("|".join, axis=1)
    rare_values = {column: set(frequency[frequency < 0.01].index.astype(str))
                   for column in train.columns for frequency in [train[column].astype(str).value_counts(normalize=True)]}
    table = validation.copy()
    table["true_label"], table["predicted_label"], table["probability_accept"] = validation_labels, predicted, probability
    table["confidence"], table["respondent_id"] = confidence, validation_groups
    table["error_type"] = np.where(predicted == validation_labels, "correct", np.where(predicted == 1, "FP", "FN"))
    table["near_threshold"] = confidence < 0.1
    table["high_confidence_error"] = confidence > 0.35
    table["conflicting_duplicate_in_train"] = [key in label_sets.index and (1 - label) in label_sets[key]
                                               for key, label in zip(validation_keys, validation_labels)]
    table["rare_category"] = [any(str(row[column]) in rare_values[column] for column in train.columns) for _, row in validation.iterrows()]
    table["student_error_category"] = ""
    misclassified = table[table.error_type != "correct"].copy()
    misclassified["confidence_tag"] = np.select([misclassified.near_threshold, misclassified.high_confidence_error], ["near_threshold", "high_confidence"], "medium")
    shuffled = misclassified.sample(frac=1, random_state=config.SEED + config.RNG_OFFSET_ERROR_SAMPLE)
    strata = [group for _, group in shuffled.groupby(["error_type", "confidence_tag"])]
    sample_positions, round_index = [], 0
    while len(sample_positions) < config.ERROR_SAMPLE_SIZE:
        for group in strata:
            if round_index < len(group) and len(sample_positions) < config.ERROR_SAMPLE_SIZE:
                sample_positions.append(group.index[round_index])
        round_index += 1
    return misclassified, misclassified.loc[sample_positions], probability


def error_breakdown(validation, validation_labels, predicted) -> pd.DataFrame:
    """Error rate and support per category for selected columns."""
    rows = []
    for column in config.ERROR_BREAKDOWN_COLUMNS:
        errors = pd.Series(predicted != validation_labels)
        for category, positions in validation.groupby(validation[column].astype(str)).groups.items():
            rows.append({"variable": column, "category": category, "support": len(positions), "error_rate": errors.loc[positions].mean()})
    return pd.DataFrame(rows)


def plot_error_breakdown(table: pd.DataFrame) -> None:
    """Bar charts of Val error rate per category (support printed above bars)."""
    figure, axes = plotting.new_figure(1.1, columns=2, rows=4, width_scale=1.3)
    for axis, column in zip(axes.ravel(), config.ERROR_BREAKDOWN_COLUMNS):
        subset = table[table.variable == column]
        if column in config.ORDINAL_ORDERS:
            subset = subset.set_index("category").reindex([value for value in config.ORDINAL_ORDERS[column] if value in set(subset.category)]).reset_index()
        bars = axis.bar(range(len(subset)), subset.error_rate, color="#d62728")
        for bar, support in zip(bars, subset.support):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(support), ha="center", va="bottom", fontsize=5)
        axis.set_xticks(range(len(subset)), [text[:16].replace("$", r"\$") for text in subset.category], rotation=45, ha="right", fontsize=5)
        axis.set_ylabel("Error rate", fontsize=6)
        axis.set_title(column, fontsize=7)
        axis.set_ylim(0, max(0.6, subset.error_rate.max() * 1.2))
    axes.ravel()[-1].axis("off")
    plotting.save_figure(figure, QUESTION, "error_rate_by_category")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_checkpoint_argument(parser)
    set_fresh_run(parser.parse_args().fresh)
    train, train_labels, train_groups = coupon_data.load_coupon_partition("train")
    validation, validation_labels, validation_groups = coupon_data.load_coupon_partition("val")
    folds = coupon_data.load_tuning_folds()
    specs, results = checkpoint(QUESTION, "tuning", lambda: tune_models(train, train_labels, folds))
    convergence = checkpoint(QUESTION, "convergence_count", lambda: count_logistic_convergence_warnings(train, train_labels))
    specs["dummy"] = {"name": "dummy", "variant": "most_frequent", "params": {}}
    for name, frame in results.items():
        save_table(frame.drop(columns=["params"]), QUESTION, f"cv_results_{name}")
    plot_hyperparameter_curves(results)
    summary_rows = [cv_summary_row(name, specs[name], results[name]) for name in TUNED_MODELS]
    for strategy in ["most_frequent", "stratified"]:
        summary_rows.append(cv_summary_row(f"dummy_{strategy}", {"params": {}}, dummy_cv(train, train_labels, folds, strategy)))
    cv_table = pd.DataFrame(summary_rows)
    save_table(cv_table, QUESTION, "cv_summary")
    ranking = cv_table[cv_table.model.isin(TUNED_MODELS)].sort_values("cv_macro_f1_mean", ascending=False).model.tolist()

    fitted, probabilities, predictions, metric_rows, per_class, class_errors = {}, {}, {}, [], [], []
    for name in ["dummy"] + TUNED_MODELS:
        fitted[name] = models.build_model(specs[name], train).fit(train, train_labels)
        probabilities[name] = evaluation.positive_probability(fitted[name], validation)
        predictions[name] = (probabilities[name] >= config.DECISION_THRESHOLD).astype(int)
        metric_rows.append({"model": name, **evaluation.classification_metrics(validation_labels, probabilities[name])})
        per_class.append(evaluation.per_class_table(validation_labels, predictions[name], name))
        class_errors.append({"model": name, **evaluation.class_error_rates(validation_labels, predictions[name])})
    validation_metrics = pd.DataFrame(metric_rows)
    save_table(validation_metrics, QUESTION, "val_metrics")
    save_table(pd.concat(per_class), QUESTION, "val_per_class")
    save_table(pd.DataFrame(class_errors), QUESTION, "val_class_errors")
    plot_confusion_matrices(validation_labels, predictions)
    plot_curves(validation_labels, {name: probabilities[name] for name in TUNED_MODELS})
    save_table(plot_calibration(validation_labels, probabilities), QUESTION, "calibration_bins_val")
    thresholds = checkpoint(QUESTION, "threshold_analysis", lambda: threshold_analysis(specs, ranking, train, train_labels, folds, validation,
                                                                                     validation_labels, fitted))
    save_table(thresholds, QUESTION, "threshold_analysis")

    resampling = checkpoint(QUESTION, "resampling", lambda: resampling_intervention(specs, train, train_labels, folds, validation, validation_labels))
    save_table(resampling, QUESTION, "imbalance_intervention_resampling")
    imbalance = checkpoint(QUESTION, "induced_imbalance", lambda: induced_imbalance(specs, train, train_labels, validation, validation_labels))
    save_table(imbalance, QUESTION, "imbalance_induced")
    plot_induced_imbalance(imbalance)

    finalized = ranking[0]
    misclassified, sample, finalized_probability = error_analysis(finalized, fitted[finalized], train, train_labels, validation,
                                                                   validation_labels, validation_groups)
    misclassified_path = question_directory(QUESTION, "tables") / "misclassified_val.csv"
    misclassified = keep_student_column(misclassified, misclassified_path, "student_error_category", list(validation.columns) + ["respondent_id"])
    misclassified.to_csv(misclassified_path, index=False)
    sample_path = question_directory(QUESTION, "tables") / "error_sample_15.csv"
    sample = keep_student_column(sample, sample_path, "student_error_category", list(validation.columns) + ["respondent_id"])
    sample.to_csv(sample_path, index=False)
    write_latex(sample[["coupon", "destination", "time", "passenger", "weather", "error_type", "probability_accept", "student_error_category"]], QUESTION, "error_categories")
    breakdown = error_breakdown(validation, validation_labels, predictions[finalized])
    save_table(breakdown, QUESTION, "error_rate_by_category")
    plot_error_breakdown(breakdown)
    confidence = np.abs(finalized_probability - config.DECISION_THRESHOLD)
    correct = predictions[finalized] == validation_labels
    figure, axis = plotting.new_figure(0.6)
    axis.hist([confidence[correct], confidence[~correct]], bins=20, label=["correct", "wrong"], color=["#1f77b4", "#d62728"])
    axis.set_xlabel("Confidence |P(accept) - 0.5|")
    axis.set_ylabel("Val rows")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "confidence_histogram")

    save_json({"specs": specs, "cv_ranking": ranking, "finalized_candidate": finalized,
               "rule": "finalized candidate = highest CV Macro-F1 among LR, NB, kNN"}, QUESTION, "best_configs")
    summary = [f"- Tuning: GridSearchCV, 5 saved group-aware folds on Train, refit=Macro-F1; LR convergence warnings over the 24-config grid refit on Train: {convergence}"]
    summary += [f"- {row.model}: best {row.best_params}; CV Macro-F1 {format_mean_std(row.cv_macro_f1_mean, row.cv_macro_f1_std)}, "
                f"CV accuracy {format_mean_std(row.cv_accuracy_mean, row.cv_accuracy_std)}, CV ROC-AUC {format_mean_std(row.cv_roc_auc_mean, row.cv_roc_auc_std)}, "
                f"train Macro-F1 {row.train_macro_f1_mean:.3f}" for row in cv_table.itertuples()]
    summary += [f"- Val {row.model}: accuracy {row.accuracy:.3f}, Macro-F1 {row.macro_f1:.3f}, balanced acc {row.balanced_accuracy:.3f}, "
                f"ROC-AUC {row.roc_auc:.3f}, PR-AUC(1) {row.pr_auc_class1:.3f}, PR-AUC(0) {row.pr_auc_class0:.3f}, Brier {row.brier:.3f}, "
                f"recall0 {row.recall_class0:.3f}, recall1 {row.recall_class1:.3f}" for row in validation_metrics.itertuples()]
    summary += [f"- Threshold {row.model} {row.threshold_type} (t={row.threshold:.2f}): Val Macro-F1 {row.val_macro_f1:.3f}, accuracy {row.val_accuracy:.3f}"
                for row in thresholds.itertuples()]
    summary += [f"- Resampling {row.model} {row.intervention}: CV Macro-F1 {row.cv_macro_f1_mean:.3f}, Val Macro-F1 {row.val_macro_f1:.3f}, "
                f"Val acc {row.val_accuracy:.3f}, Val recall0 {row.val_recall_class0_minority:.3f}" for row in resampling.itertuples()]
    summary += [f"- Induced imbalance class0={row.class0_share_actual * 100:.1f}% LR weight={row.class_weight}: Val acc {row.val_accuracy:.3f}, "
                f"Macro-F1 {row.val_macro_f1:.3f}, recall0 {row.val_recall_class0:.3f} (dummy acc {row.dummy_val_accuracy:.3f})" for row in imbalance.itertuples()]
    summary += [f"- Finalized candidate (rule: best CV Macro-F1): {finalized}; misclassified Val rows: {len(misclassified)} "
                f"(FP {int((misclassified.error_type == 'FP').sum())}, FN {int((misclassified.error_type == 'FN').sum())}); "
                f"near_threshold {int(misclassified.near_threshold.sum())}, high_confidence {int(misclassified.high_confidence_error.sum())}, "
                f"conflicting_duplicate_in_train {int(misclassified.conflicting_duplicate_in_train.sum())}, rare_category {int(misclassified.rare_category.sum())}",
                "- TODO(student): interpret (incl. manual categories in error_sample_15.csv)"]
    update_summary(QUESTION, summary)
    print("\n".join(summary))


if __name__ == "__main__":
    with runtime_logger("q2_classifiers.py"):
        main()
