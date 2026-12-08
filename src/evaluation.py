"""Metrics, timing and bootstrap helpers shared by all questions."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, recall_score, roc_auc_score)

import config


def positive_probability(model, features) -> np.ndarray:
    """Return P(Y=1) and check that probability rows sum to 1."""
    probabilities = model.predict_proba(features)
    assert np.allclose(probabilities.sum(axis=1), 1.0), "Probability rows do not sum to 1"
    return probabilities[:, 1]


def classification_metrics(true_labels, probability_positive, threshold: float = 0.5) -> dict:
    """Accuracy, Macro-F1, balanced accuracy, ROC-AUC, PR-AUC (both classes) and Brier score."""
    predicted = (probability_positive >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(true_labels, predicted),
        "macro_f1": f1_score(true_labels, predicted, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predicted),
        "roc_auc": roc_auc_score(true_labels, probability_positive),
        "pr_auc_class1": average_precision_score(true_labels, probability_positive),
        "pr_auc_class0": average_precision_score(1 - np.asarray(true_labels), 1 - probability_positive),
        "brier": brier_score_loss(true_labels, probability_positive),
        "recall_class0": recall_score(true_labels, predicted, pos_label=0),
        "recall_class1": recall_score(true_labels, predicted, pos_label=1),
    }
    assert not any(np.isnan(value) for value in metrics.values()), "NaN in metrics"
    return metrics


def per_class_table(true_labels, predicted_labels, model_name: str) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support from classification_report."""
    report = classification_report(true_labels, predicted_labels, output_dict=True, zero_division=0)
    rows = []
    for class_value, class_name in enumerate(config.CLASS_NAMES):
        entry = report[str(class_value)]
        rows.append({"model": model_name, "class": f"{class_value} ({class_name})", "precision": entry["precision"],
                     "recall": entry["recall"], "f1": entry["f1-score"], "support": int(entry["support"])})
    return pd.DataFrame(rows)


def class_error_rates(true_labels, predicted_labels) -> dict:
    """False negative / false positive rates when each class is treated as positive."""
    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    return {"class1_FNR": false_negative / (false_negative + true_positive),
            "class1_FPR": false_positive / (false_positive + true_negative),
            "class0_FNR": false_positive / (false_positive + true_negative),
            "class0_FPR": false_negative / (false_negative + true_positive)}


def regression_metrics(true_values, predicted_values) -> dict:
    """MAE, RMSE (Kelvin) and R^2."""
    return {"mae": mean_absolute_error(true_values, predicted_values),
            "rmse": float(np.sqrt(mean_squared_error(true_values, predicted_values))),
            "r2": r2_score(true_values, predicted_values)}


def median_fit_seconds(model, features, labels, runs: int = config.FIT_TIME_RUNS):
    """Fit a fresh clone several times; return median seconds and the last fitted model."""
    durations, fitted = [], None
    for _ in range(runs):
        fitted = clone(model)
        start = time.perf_counter()
        fitted.fit(features, labels)
        durations.append(time.perf_counter() - start)
    return float(np.median(durations)), fitted


def median_inference_milliseconds_per_thousand(model, features, runs: int = config.INFERENCE_TIME_RUNS) -> float:
    """Median predict_proba time scaled to milliseconds per 1,000 rows."""
    durations = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict_proba(features)
        durations.append(time.perf_counter() - start)
    return float(np.median(durations) / len(features) * 1000 * 1000)


def bootstrap_difference(true_labels, predicted_a, predicted_b, groups, resamples: int, seed: int,
                         cluster: bool) -> np.ndarray:
    """Paired bootstrap of Macro-F1(A) - Macro-F1(B); resamples rows or whole groups."""
    random_generator = np.random.default_rng(seed)
    true_labels, predicted_a, predicted_b = map(np.asarray, (true_labels, predicted_a, predicted_b))
    if cluster:
        unique_groups, group_codes = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(group_codes == code) for code in range(len(unique_groups))]
    differences = np.empty(resamples)
    for resample in range(resamples):
        if cluster:
            chosen = random_generator.integers(0, len(members), len(members))
            rows = np.concatenate([members[code] for code in chosen])
        else:
            rows = random_generator.integers(0, len(true_labels), len(true_labels))
        differences[resample] = (fast_macro_f1(true_labels[rows], predicted_a[rows])
                                 - fast_macro_f1(true_labels[rows], predicted_b[rows]))
    return differences


def fast_macro_f1(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    """Binary Macro-F1 from counts (identical to sklearn for labels {0,1})."""
    true_positive = np.sum((true_labels == 1) & (predicted_labels == 1))
    false_positive = np.sum((true_labels == 0) & (predicted_labels == 1))
    false_negative = np.sum((true_labels == 1) & (predicted_labels == 0))
    true_negative = len(true_labels) - true_positive - false_positive - false_negative
    f1_positive = 2 * true_positive / max(2 * true_positive + false_positive + false_negative, 1)
    f1_negative = 2 * true_negative / max(2 * true_negative + false_positive + false_negative, 1)
    return (f1_positive + f1_negative) / 2


def bootstrap_metric(true_labels, predicted_labels, groups, resamples: int, seed: int) -> np.ndarray:
    """Cluster bootstrap distribution of Macro-F1 for one model."""
    random_generator = np.random.default_rng(seed)
    true_labels, predicted_labels = np.asarray(true_labels), np.asarray(predicted_labels)
    unique_groups, group_codes = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_codes == code) for code in range(len(unique_groups))]
    scores = np.empty(resamples)
    for resample in range(resamples):
        rows = np.concatenate([members[code] for code in random_generator.integers(0, len(members), len(members))])
        scores[resample] = fast_macro_f1(true_labels[rows], predicted_labels[rows])
    return scores
