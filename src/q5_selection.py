"""Q5: repeated CV, robustness to corruption, paired bootstrap, multi-criteria selection, single final test evaluation."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

import config
import coupon_data
import evaluation
import models
import plotting
import splits
from reporting import question_directory, add_checkpoint_argument, checkpoint, format_mean_std, runtime_logger, save_table, set_fresh_run, update_summary

QUESTION = "q5"
CRITERIA = ["predictive", "robustness", "interpretability", "training_cost", "inference_cost", "simplicity"]
COST_CRITERIA = ["training_cost", "inference_cost"]


def load_candidate_specs() -> dict:
    """Frozen best specs from the Q2 and Q4 artifacts (no re-tuning)."""
    q2 = json.loads((config.RESULTS / "q2" / "artifacts" / "best_configs.json").read_text(encoding="utf-8"))["specs"]
    q4 = json.loads((config.RESULTS / "q4" / "artifacts" / "best_configs.json").read_text(encoding="utf-8"))["specs"]
    specs = {**{name: q2[name] for name in ["logistic_regression", "naive_bayes", "knn"]}, **q4}
    return {name: specs[name] for name in config.CANDIDATE_MODELS}


def candidate_model(spec: dict, features):
    """Unfitted candidate; RF/kNN use one core so outer parallelism and timings are comparable."""
    model = models.build_model(spec, features)
    if spec["name"] in ("random_forest", "knn"):
        model.set_params(model__n_jobs=config.TIMING_N_JOBS)
    return model


def repeated_cv(specs: dict, train, labels, groups) -> tuple[pd.DataFrame, dict]:
    """3 x 5-fold StratifiedGroupKFold with identical folds for all models; returns per-fold scores and repetition-1 OOF probabilities."""
    fold_sets = [list(StratifiedGroupKFold(5, shuffle=True, random_state=config.SEED + repeat).split(train, labels, groups))
                 for repeat in range(config.REPEATED_CV_REPEATS)]
    saved = coupon_data.load_tuning_folds()
    assert all(np.array_equal(first[1], second[1]) for first, second in zip(fold_sets[0], saved)), "Repetition 1 must equal the tuning folds"
    rows, out_of_fold = [], {}
    for name, spec in specs.items():
        for repeat, folds in enumerate(fold_sets, start=1):
            scores = cross_validate(candidate_model(spec, train), train, labels, cv=folds, n_jobs=config.N_JOBS,
                                    scoring={"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc"},
                                    return_estimator=repeat == 1, return_indices=repeat == 1)
            for fold in range(5):
                rows.append({"model": name, "repeat": repeat, "fold": fold + 1, "macro_f1": scores["test_macro_f1"][fold],
                             "accuracy": scores["test_accuracy"][fold], "roc_auc": scores["test_roc_auc"][fold]})
            if repeat == 1:
                probability = np.full(len(labels), np.nan)
                for estimator, held_out in zip(scores["estimator"], scores["indices"]["test"]):
                    probability[held_out] = evaluation.positive_probability(estimator, train.iloc[held_out])
                assert not np.isnan(probability).any()
                out_of_fold[name] = probability
    return pd.DataFrame(rows), out_of_fold


def corrupt_missing(frame: pd.DataFrame, probability: float, seed: int) -> pd.DataFrame:
    """Set each cell to NaN independently with the given probability (fixed seed per severity/repetition)."""
    mask = np.random.default_rng(seed).random(frame.shape) < probability
    return frame.astype(object).mask(mask)


def corrupt_categories(frame: pd.DataFrame, train: pd.DataFrame, probability: float, seed: int) -> pd.DataFrame:
    """Replace each cell with a different value drawn from that column's Train marginal, with the given probability."""
    random_generator = np.random.default_rng(seed)
    mask = random_generator.random(frame.shape) < probability
    corrupted = frame.astype(object).copy()
    for position, column in enumerate(frame.columns):
        marginal = train[column].dropna().astype(object).value_counts(normalize=True)
        rows = np.flatnonzero(mask[:, position])
        original = corrupted[column].to_numpy()
        replacement = random_generator.choice(marginal.index.to_numpy(), size=len(rows), p=marginal.values)
        for _ in range(20):
            same = replacement == original[rows]
            if not same.any():
                break
            replacement[same] = random_generator.choice(marginal.index.to_numpy(), size=int(same.sum()), p=marginal.values)
        corrupted.iloc[rows, position] = replacement
    return corrupted


def robustness(fitted: dict, train, validation, validation_labels) -> pd.DataFrame:
    """Macro-F1 under missing-answer and category-corruption scenarios; same corrupted copies for every model."""
    rows = []
    for scenario in ["missing_features", "category_corruption"]:
        for severity_index, severity in enumerate(config.CORRUPTION_SEVERITIES):
            for repeat in range(config.CORRUPTION_REPEATS):
                seed = config.SEED + config.RNG_OFFSET_CORRUPTION + 100 * (scenario == "category_corruption") + 10 * severity_index + repeat
                corrupted = corrupt_missing(validation, severity, seed) if scenario == "missing_features" else corrupt_categories(validation, train, severity, seed)
                for name, model in fitted.items():
                    predicted = (evaluation.positive_probability(model, corrupted) >= config.DECISION_THRESHOLD).astype(int)
                    rows.append({"scenario": scenario, "severity": severity, "repeat": repeat + 1, "model": name,
                                 "macro_f1": evaluation.fast_macro_f1(validation_labels, predicted)})
    return pd.DataFrame(rows)


def robustness_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Mean Macro-F1 per severity, normalized area under the degradation curve and relative drop at p=0.3."""
    rows = []
    for (scenario, name), subset in results.groupby(["scenario", "model"]):
        curve = subset.groupby("severity").macro_f1.agg(["mean", "std"])
        severities = curve.index.to_numpy(dtype=float)
        area = np.sum((curve["mean"].to_numpy()[1:] + curve["mean"].to_numpy()[:-1]) / 2 * np.diff(severities))
        row = {"scenario": scenario, "model": name}
        row.update({f"macro_f1_p{severity:g}": value for severity, value in curve["mean"].items()})
        row["normalized_auc"] = area / (curve["mean"].iloc[0] * (severities[-1] - severities[0]))
        row["relative_drop_at_0.3"] = (curve["mean"].iloc[0] - curve.loc[0.3, "mean"]) / curve["mean"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_robustness(results: pd.DataFrame) -> None:
    """Required: Macro-F1 vs severity (mean ± std over repetitions), one line per model, per scenario."""
    for scenario in results.scenario.unique():
        figure, axis = plotting.new_figure(0.7)
        for name, subset in results[results.scenario == scenario].groupby("model"):
            curve = subset.groupby("severity").macro_f1.agg(["mean", "std"])
            axis.errorbar(curve.index, curve["mean"], yerr=curve["std"], marker="o", markersize=3, capsize=2,
                          color=plotting.model_color(name), label=plotting.MODEL_LABELS[name])
        axis.set_xlabel("Corruption probability per cell" + (" (missing answers)" if scenario == "missing_features" else " (category swaps)"))
        axis.set_ylabel("Val Macro-F1")
        axis.legend(fontsize=6)
        plotting.save_figure(figure, QUESTION, f"robustness_{scenario}")


def bootstrap_pairs(ranking: list[str]) -> list[tuple[str, str]]:
    """Top-2 by CV Macro-F1, plus best ensemble vs best linear/probabilistic if that is a different pair."""
    pairs = [(ranking[0], ranking[1])]
    best_ensemble = next(name for name in ranking if name in config.ENSEMBLE_MODELS)
    best_linear = next(name for name in ranking if name in config.LINEAR_PROBABILISTIC_MODELS)
    if {best_ensemble, best_linear} != set(pairs[0]):
        pairs.append((best_ensemble, best_linear))
    return pairs


def paired_bootstrap(pairs, predictions: dict) -> tuple[pd.DataFrame, dict]:
    """Paired bootstrap of the Macro-F1 difference on Val and OOF predictions, row- and respondent-level."""
    rows, distributions = [], {}
    for first, second in pairs:
        for source, (true_labels, predicted, groups) in predictions.items():
            for cluster in [False, True]:
                differences = evaluation.bootstrap_difference(true_labels, predicted[first], predicted[second], groups, config.BOOTSTRAP_RESAMPLES,
                                                              config.SEED + config.RNG_OFFSET_BOOTSTRAP, cluster)
                point = evaluation.fast_macro_f1(true_labels, predicted[first]) - evaluation.fast_macro_f1(true_labels, predicted[second])
                unit = "respondent (cluster)" if cluster else "row"
                low, high = np.percentile(differences, [2.5, 97.5])
                distributions[(first, second, source, unit)] = differences
                rows.append({"model_a": first, "model_b": second, "predictions": source, "sampling_unit": unit, "resamples": config.BOOTSTRAP_RESAMPLES,
                             "n_units": len(np.unique(groups)) if cluster else len(true_labels), "delta_macro_f1": point,
                             "ci95_low": low, "ci95_high": high, "fraction_delta_gt0": float((differences > 0).mean())})
    return pd.DataFrame(rows), distributions


def plot_bootstrap(distributions: dict) -> None:
    """Histograms of bootstrap differences with 95% CI lines, one figure per pair."""
    for pair in dict.fromkeys((first, second) for first, second, *_ in distributions):
        figure, axes = plotting.new_figure(0.8, columns=2, rows=2, width_scale=1.2, sharex=True)
        for axis, ((source, unit), differences) in zip(axes.ravel(), [((key[2], key[3]), value) for key, value in distributions.items() if key[:2] == pair]):
            axis.hist(differences, bins=60, color="#9ecae1")
            for bound in np.percentile(differences, [2.5, 97.5]):
                axis.axvline(bound, color="black", linestyle="--", linewidth=0.8)
            axis.axvline(0, color="red", linewidth=0.8)
            axis.set_title(f"{source}, unit = {unit}", fontsize=6)
            axis.set_xlabel(f"ΔMacro-F1 ({plotting.MODEL_LABELS[pair[0]]} − {plotting.MODEL_LABELS[pair[1]]})", fontsize=6)
        plotting.save_figure(figure, QUESTION, f"bootstrap_{pair[0]}_vs_{pair[1]}")


def timings(specs: dict, train, labels, validation) -> pd.DataFrame:
    """Median fit seconds (full Train) and inference ms per 1,000 rows (Val) for every candidate."""
    rows = []
    for name, spec in specs.items():
        seconds, fitted = evaluation.median_fit_seconds(candidate_model(spec, train), train, labels)
        rows.append({"model": name, "fit_time_s": seconds, "inference_ms_per_1k": evaluation.median_inference_milliseconds_per_thousand(fitted, validation)})
    return pd.DataFrame(rows)


def normalize(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    """Min-max or rank normalization to [0, 1]; cost criteria are inverted so higher is always better."""
    normalized = pd.DataFrame(index=raw.index)
    for criterion in CRITERIA:
        values = -raw[criterion] if criterion in COST_CRITERIA else raw[criterion]
        if method == "minmax":
            span = values.max() - values.min()
            normalized[criterion] = (values - values.min()) / span if span > 0 else 1.0
        else:
            ranks = values.rank(method="average")
            normalized[criterion] = (ranks - 1) / (len(ranks) - 1)
    return normalized


def weighted_winner(normalized: pd.DataFrame, weights: dict) -> str:
    """Model with the highest weighted sum."""
    vector = np.array([weights[criterion] for criterion in CRITERIA])
    return (normalized[CRITERIA].to_numpy() @ (vector / vector.sum())).argmax()


def mcda(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, str]:
    """Weighted-sum MCDA with one-at-a-time, Dirichlet and normalization sensitivity analyses."""
    weights = config.MCDA_WEIGHTS
    normalized = normalize(raw, "minmax")
    vector = np.array([weights[criterion] for criterion in CRITERIA])
    scores = normalized.assign(score=normalized[CRITERIA].to_numpy() @ vector).sort_values("score", ascending=False)
    scores["rank"] = np.arange(1, len(scores) + 1)
    winner = scores.index[0]
    one_at_a_time = []
    for criterion in CRITERIA:
        for factor in config.MCDA_WEIGHT_FACTORS:
            changed = dict(weights) | {criterion: weights[criterion] * factor}
            one_at_a_time.append({"criterion": criterion, "factor": factor, "winner": normalized.index[weighted_winner(normalized, changed)]})
    one_at_a_time = pd.DataFrame(one_at_a_time)
    random_generator = np.random.default_rng(config.SEED + config.RNG_OFFSET_MCDA)
    matrix = normalized[CRITERIA].to_numpy()
    frequencies = {}
    for label, alphas in [("dirichlet_centred", config.MCDA_DIRICHLET_CONCENTRATION * vector), ("dirichlet_uniform", np.ones(len(CRITERIA)))]:
        draws = random_generator.dirichlet(alphas, config.MCDA_DIRICHLET_DRAWS)
        winners = (draws @ matrix.T).argmax(axis=1)
        frequencies[label] = pd.Series(np.bincount(winners, minlength=len(normalized)) / len(draws), index=normalized.index)
    frequency_table = pd.DataFrame(frequencies).rename_axis("model").reset_index()
    rank_winner = normalized.index[weighted_winner(normalize(raw, "rank"), weights)]
    return scores, one_at_a_time, frequency_table, frequencies, rank_winner


def plot_mcda(one_at_a_time: pd.DataFrame, frequency_table: pd.DataFrame, names: list[str]) -> None:
    """Heatmap of the winner per weight x factor and bar chart of Dirichlet first-place frequencies."""
    pivot = one_at_a_time.pivot(index="criterion", columns="factor", values="winner").reindex(CRITERIA)
    codes = pivot.apply(lambda column: column.map(names.index))
    figure, axis = plotting.new_figure(0.6)
    colors = [plotting.model_color(name) for name in names]
    from matplotlib.colors import ListedColormap
    axis.imshow(codes.values, cmap=ListedColormap(colors), vmin=-0.5, vmax=len(names) - 0.5, aspect="auto")
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            axis.text(column, row, plotting.MODEL_LABELS[pivot.values[row, column]].replace(" ", "\n"), ha="center", va="center", fontsize=5, color="white")
    axis.set_xticks(range(pivot.shape[1]), [f"×{factor}" for factor in pivot.columns])
    axis.set_yticks(range(pivot.shape[0]), pivot.index)
    axis.set_xlabel("Weight scaling factor (then renormalized)")
    axis.grid(False)
    plotting.save_figure(figure, QUESTION, "mcda_one_at_a_time")
    figure, axis = plotting.new_figure(0.6)
    positions = np.arange(len(frequency_table))
    axis.bar(positions - 0.2, frequency_table.dirichlet_centred, 0.4, label="Dirichlet centred on base weights", color="#1f77b4")
    axis.bar(positions + 0.2, frequency_table.dirichlet_uniform, 0.4, label="Uniform Dirichlet (α=1)", color="#ff7f0e")
    axis.set_xticks(positions, [plotting.MODEL_LABELS[name] for name in frequency_table.model], rotation=30, ha="right")
    axis.set_ylabel("Share of draws ranked first")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "mcda_dirichlet_frequency")


def final_test(specs: dict, selected: str, validation_scores: dict, force: bool) -> list[str]:
    """Freeze everything, then refit on Train+Val and evaluate every candidate once on Test."""
    marker = question_directory(QUESTION, "artifacts") / "test_evaluated.json"
    if marker.exists() and not force:
        stored = pd.read_csv(question_directory(QUESTION, "tables") / "test_results.csv")
        print("Final test evaluation already done; reporting stored results (use --force to re-run, it will be logged).")
        return ["- Final test evaluation already done earlier (not re-run); stored results:"] + [
            f"- TEST {row.model}{' (selected)' if row.selected else ''}: Macro-F1 {row.macro_f1:.3f} [{row.macro_f1_ci95_low:.3f}, {row.macro_f1_ci95_high:.3f}], "
            f"accuracy {row.accuracy:.3f}, ROC-AUC {row.roc_auc:.3f}" for row in stored.itertuples()]
    splits.final_evaluation_guard(marker, force)
    development, development_labels, _ = coupon_data.load_coupon_partition("dev")
    frozen = {"candidates": {name: {**spec, "representation": candidate_model(spec, development).named_steps["preprocess"].name}
                             for name, spec in specs.items()},
              "decision_threshold": config.DECISION_THRESHOLD, "selection_rule": "winner of MCDA with base weights (config.MCDA_WEIGHTS)",
              "mcda_weights": config.MCDA_WEIGHTS, "selected_model": selected, "refit_on": "Train + Validation",
              "split_hashes": splits.all_split_hashes()}
    config.CLASSIFICATION_FROZEN.write_text(json.dumps(frozen, indent=2, default=str), encoding="utf-8")
    test, test_labels, test_groups = coupon_data.load_coupon_partition("test", allow_test=True)
    rows, per_class = [], []
    for name, spec in specs.items():
        model = candidate_model(spec, development).fit(development, development_labels)
        probability = evaluation.positive_probability(model, test)
        predicted = (probability >= config.DECISION_THRESHOLD).astype(int)
        interval = np.percentile(evaluation.bootstrap_metric(test_labels, predicted, test_groups, config.BOOTSTRAP_RESAMPLES,
                                                             config.SEED + config.RNG_OFFSET_BOOTSTRAP), [2.5, 97.5])
        rows.append({"model": name, "selected": name == selected, **evaluation.classification_metrics(test_labels, probability),
                     "macro_f1_ci95_low": interval[0], "macro_f1_ci95_high": interval[1]})
        per_class.append(evaluation.per_class_table(test_labels, predicted, name))
        if name == selected:
            matrix = confusion_matrix(test_labels, predicted, labels=[0, 1])
            save_table(pd.DataFrame(matrix, index=["true reject", "true accept"], columns=["pred reject", "pred accept"]).reset_index(names="true"),
                       QUESTION, "test_confusion_selected")
    table = pd.DataFrame(rows)
    save_table(table, QUESTION, "test_results")
    save_table(pd.concat(per_class), QUESTION, "test_per_class")
    comparison = pd.DataFrame({"model": table.model, "val_macro_f1": table.model.map(validation_scores), "test_macro_f1": table.macro_f1})
    comparison["test_minus_val"] = comparison.test_macro_f1 - comparison.val_macro_f1
    save_table(comparison, QUESTION, "val_vs_test")
    marker.write_text(json.dumps({"evaluated": True, "forced": force}), encoding="utf-8")
    return [f"- Frozen before test: {config.CLASSIFICATION_FROZEN.name}; selected (MCDA base weights): {selected}; test rows {len(test_labels)}, groups {len(set(test_groups))}"] + [
        f"- TEST {row.model}{' (selected)' if row.selected else ''}: Macro-F1 {row.macro_f1:.3f} [{row.macro_f1_ci95_low:.3f}, {row.macro_f1_ci95_high:.3f}], "
        f"accuracy {row.accuracy:.3f}, balanced acc {row.balanced_accuracy:.3f}, ROC-AUC {row.roc_auc:.3f}, PR-AUC(1) {row.pr_auc_class1:.3f}, Brier {row.brier:.3f}"
        for row in table.itertuples()] + [f"- Val vs Test Macro-F1 {row.model}: {row.val_macro_f1:.3f} -> {row.test_macro_f1:.3f}" for row in comparison.itertuples()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-run the final test evaluation (logged)")
    parser.add_argument("--skip-final", action="store_true", help="stop before freezing and test access")
    add_checkpoint_argument(parser)
    arguments = parser.parse_args()
    set_fresh_run(arguments.fresh)
    specs = load_candidate_specs()
    train, labels, groups = coupon_data.load_coupon_partition("train")
    validation, validation_labels, validation_groups = coupon_data.load_coupon_partition("val")
    per_fold, out_of_fold = checkpoint(QUESTION, "repeated_cv", lambda: repeated_cv(specs, train, labels, groups))
    per_fold.to_csv(question_directory(QUESTION, "tables") / "cv_per_fold.csv", index=False)
    cv_table = per_fold.groupby("model").agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"), macro_f1_min=("macro_f1", "min"),
                                             macro_f1_max=("macro_f1", "max"), accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                                             roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std")).reset_index()
    cv_table = cv_table.sort_values("macro_f1_mean", ascending=False)
    save_table(cv_table, QUESTION, "cv_comparison")
    ranking = cv_table.model.tolist()
    figure, axis = plotting.new_figure(0.6)
    for position, name in enumerate(ranking):
        values = per_fold[per_fold.model == name].macro_f1
        axis.boxplot(values, positions=[position], widths=0.5, showfliers=False)
        axis.scatter(np.full(len(values), position) + np.random.default_rng(config.SEED).uniform(-0.12, 0.12, len(values)), values,
                     s=6, color=plotting.model_color(name), zorder=3)
    axis.set_xticks(range(len(ranking)), [plotting.MODEL_LABELS[name] for name in ranking], rotation=30, ha="right")
    axis.set_ylabel("Fold Macro-F1 (3 × 5 group CV)")
    plotting.save_figure(figure, QUESTION, "cv_per_fold_boxplot")
    summary = [f"- Candidates (frozen from Q2/Q4): {list(specs)}",
               "- Repeated CV: 3 x 5-fold StratifiedGroupKFold (seeds 42, 43, 44), identical folds for all models (repetition 1 = tuning folds, asserted)"]
    summary += [f"- CV {row.model}: Macro-F1 {format_mean_std(row.macro_f1_mean, row.macro_f1_std)} [min {row.macro_f1_min:.3f}, max {row.macro_f1_max:.3f}], "
                f"accuracy {format_mean_std(row.accuracy_mean, row.accuracy_std)}, ROC-AUC {format_mean_std(row.roc_auc_mean, row.roc_auc_std)}" for row in cv_table.itertuples()]

    fitted = {name: candidate_model(spec, train).fit(train, labels) for name, spec in specs.items()}
    results = checkpoint(QUESTION, "robustness", lambda: robustness(fitted, train, validation, validation_labels))
    results.to_csv(question_directory(QUESTION, "tables") / "robustness_raw.csv", index=False)
    robust_table = robustness_summary(results)
    save_table(robust_table, QUESTION, "robustness_summary")
    plot_robustness(results)
    summary.append(f"- Robustness: severities {config.CORRUPTION_SEVERITIES}, {config.CORRUPTION_REPEATS} masks each, identical corrupted copies of Val for all models, models trained on clean Train")
    summary += [f"- {row['scenario']} {row['model']}: clean {row['macro_f1_p0']:.3f}, p=0.3 {row['macro_f1_p0.3']:.3f}, p=0.5 {row['macro_f1_p0.5']:.3f}, "
                f"normalized AUC {row['normalized_auc']:.3f}, relative drop at 0.3 {row['relative_drop_at_0.3'] * 100:.1f}%" for _, row in robust_table.iterrows()]

    validation_predictions = {name: (evaluation.positive_probability(model, validation) >= config.DECISION_THRESHOLD).astype(int) for name, model in fitted.items()}
    out_of_fold_predictions = {name: (probability >= config.DECISION_THRESHOLD).astype(int) for name, probability in out_of_fold.items()}
    pairs = bootstrap_pairs(ranking)
    bootstrap, distributions = checkpoint(QUESTION, "paired_bootstrap", lambda: paired_bootstrap(
        pairs, {"validation": (validation_labels, validation_predictions, validation_groups),
                "out-of-fold (Train, rep 1)": (labels, out_of_fold_predictions, groups)}))
    save_table(bootstrap, QUESTION, "paired_bootstrap")
    plot_bootstrap(distributions)
    summary.append(f"- Bootstrap pairs (rule: top-2 by mean repeated-CV Macro-F1; plus best ensemble vs best linear/probabilistic if different): {pairs}")
    summary += [f"- Δ({row.model_a} - {row.model_b}) {row.predictions}, unit={row.sampling_unit} (n={row.n_units}, B={row.resamples}): {row.delta_macro_f1:.4f} "
                f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}], P(Δ>0)={row.fraction_delta_gt0:.3f}" for row in bootstrap.itertuples()]

    timing = checkpoint(QUESTION, "timings", lambda: timings(specs, train, labels, validation)).set_index("model")
    raw = pd.DataFrame(index=list(specs))
    raw["predictive"] = cv_table.set_index("model").macro_f1_mean
    raw["robustness"] = robust_table[robust_table.scenario == "missing_features"].set_index("model").normalized_auc
    raw["interpretability"] = pd.Series(config.MCDA_INTERPRETABILITY)
    raw["training_cost"] = timing.fit_time_s
    raw["inference_cost"] = timing.inference_ms_per_1k
    raw["simplicity"] = pd.Series(config.MCDA_SIMPLICITY)
    save_table(raw.rename_axis("model").reset_index(), QUESTION, "mcda_raw")
    scores, one_at_a_time, frequency_table, _, rank_winner = mcda(raw)
    save_table(scores.rename_axis("model").reset_index(), QUESTION, "mcda_scores")
    save_table(one_at_a_time, QUESTION, "mcda_sensitivity_one_at_a_time")
    save_table(frequency_table, QUESTION, "mcda_sensitivity_dirichlet")
    plot_mcda(one_at_a_time, frequency_table, list(specs))
    selected = scores.index[0]
    summary += [f"- MCDA weights (PLACEHOLDER, student to justify): {config.MCDA_WEIGHTS}; rubric interpretability {config.MCDA_INTERPRETABILITY}; simplicity {config.MCDA_SIMPLICITY}",
                "- MCDA base-weight ranking: " + ", ".join(f"{rank}. {name} ({score:.3f})" for name, rank, score in zip(scores.index, scores["rank"], scores.score)),
                f"- One-at-a-time sensitivity: winner changes in {int((one_at_a_time.winner != selected).sum())} of {len(one_at_a_time)} settings "
                f"({sorted(set(one_at_a_time.winner))})",
                "- Dirichlet first-place frequency (centred / uniform): " + ", ".join(f"{row.model} {row.dirichlet_centred:.3f}/{row.dirichlet_uniform:.3f}"
                                                                                   for row in frequency_table.itertuples()),
                f"- Rank-based normalization winner: {rank_winner} ({'same' if rank_winner == selected else 'different'} as min-max winner {selected})"]
    if not arguments.skip_final:
        validation_scores = {name: evaluation.fast_macro_f1(validation_labels, prediction) for name, prediction in validation_predictions.items()}
        summary += final_test(specs, selected, validation_scores, arguments.force)
    summary.append("- TODO(student): interpret")
    update_summary(QUESTION, summary)
    print("\n".join(summary))


if __name__ == "__main__":
    with runtime_logger("q5_selection.py"):
        main()
