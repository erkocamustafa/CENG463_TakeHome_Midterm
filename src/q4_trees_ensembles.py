"""Q4: decision tree, random forest, AdaBoost, gradient boosting; curves, timing and feature importance."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import config
import coupon_data
import evaluation
import models
import plotting
import preprocessing
from reporting import question_directory, add_checkpoint_argument, checkpoint, format_mean_std, log_change, set_fresh_run, runtime_logger, save_json, save_table, update_summary

QUESTION = "q4"
TREE_MODELS = ["decision_tree", "random_forest", "adaboost", "gradient_boosting"]


def tune(name: str, train, labels, folds) -> SimpleNamespace:
    """Grid search with the shared folds and scorers (no refit, so the result stays small enough to checkpoint)."""
    base = models.build_model({"name": name}, train)
    if name == "random_forest":
        base.set_params(model__oob_score=True, model__n_jobs=1)
    search = GridSearchCV(base, models.pipeline_grid(name), scoring=config.CLASSIFICATION_SCORING, refit=False,
                          cv=folds, n_jobs=config.N_JOBS, return_train_score=True).fit(train, labels)
    results = search.cv_results_
    best_index = int(np.argmin(results["rank_test_macro_f1"]))
    return SimpleNamespace(cv_results_=results, best_index_=best_index, best_params_=results["params"][best_index],
                           best_score_=results["mean_test_macro_f1"][best_index])


def clean_params(params: dict) -> dict:
    """Make best_params_ JSON friendly."""
    return {key: (value.item() if isinstance(value, np.generic) else value) for key, value in params.items()}


def readable_names(pipeline) -> list[str]:
    """Original column names in the order produced by the tree preprocessor."""
    return [name.split("__")[-1] for name in pipeline.named_steps["preprocess"].get_feature_names_out()]


def category_lookup(pipeline) -> dict:
    """Map each encoded categorical column to its category list (code -> category)."""
    transformer = pipeline.named_steps["preprocess"].transformer_
    lookup = {}
    for block in ["nominal", "ordinal"]:
        encoder = transformer.named_transformers_[block].named_steps["encode"]
        for column, categories in zip(transformer.transformers_[[name for name, *_ in transformer.transformers_].index(block)][2], encoder.categories_):
            lookup[column] = list(categories)
    return lookup


def condition_text(feature: str, threshold: float, goes_left: bool, lookup: dict) -> str:
    """Translate a split on an ordinal code into the set of categories it keeps."""
    if feature not in lookup:
        return f"{feature} {'<=' if goes_left else '>'} {threshold:.2f}"
    categories = lookup[feature]
    kept = [category for code, category in enumerate(categories) if (code <= threshold) == goes_left]
    if goes_left:
        kept = ["missing/unknown"] + kept
    return f"{feature} in {{{', '.join(map(str, kept))}}}"


def tree_paths(pipeline, train, labels, validation, validation_labels) -> pd.DataFrame:
    """Every root-to-leaf path with Train support, class distribution, prediction and leaf Val accuracy."""
    tree = pipeline.named_steps["model"].tree_
    names = readable_names(pipeline)
    lookup = category_lookup(pipeline)
    train_leaves = pipeline.named_steps["model"].apply(pipeline.named_steps["preprocess"].transform(train))
    validation_leaves = pipeline.named_steps["model"].apply(pipeline.named_steps["preprocess"].transform(validation))
    rows = []

    def walk(node: int, conditions: list[str]) -> None:
        if tree.children_left[node] == -1:
            in_leaf = train_leaves == node
            predicted = int(np.argmax(tree.value[node][0]))
            validation_mask = validation_leaves == node
            rows.append({"rule": " AND ".join(conditions), "train_samples": int(in_leaf.sum()),
                         "train_reject": int((labels[in_leaf] == 0).sum()), "train_accept": int((labels[in_leaf] == 1).sum()),
                         "prediction": config.CLASS_NAMES[predicted], "val_samples": int(validation_mask.sum()),
                         "leaf_val_accuracy": float((validation_labels[validation_mask] == predicted).mean()) if validation_mask.any() else np.nan})
            return
        feature, threshold = names[tree.feature[node]], tree.threshold[node]
        walk(tree.children_left[node], conditions + [condition_text(feature, threshold, True, lookup)])
        walk(tree.children_right[node], conditions + [condition_text(feature, threshold, False, lookup)])

    walk(0, [])
    return pd.DataFrame(rows)


def decision_tree_section(search, train, labels, validation, validation_labels) -> list[str]:
    """Criterion comparison, depth curves, heatmap and a small interpretable tree."""
    results = pd.DataFrame(search.cv_results_)
    entropy = results[results.param_model__criterion == "entropy"].sort_values(["param_model__max_depth", "param_model__min_samples_leaf", "param_model__ccp_alpha"], na_position="last")
    log_loss = results[results.param_model__criterion == "log_loss"].sort_values(["param_model__max_depth", "param_model__min_samples_leaf", "param_model__ccp_alpha"], na_position="last")
    identical = float(np.max(np.abs(entropy.mean_test_macro_f1.to_numpy() - log_loss.mean_test_macro_f1.to_numpy())))
    figure, axis = plotting.new_figure(0.65)
    depth_labels = [str(depth) for depth in config.DECISION_TREE_GRID["max_depth"]]
    for criterion, style in [("gini", "-"), ("entropy", "--"), ("log_loss", ":")]:
        subset = results[results.param_model__criterion == criterion]
        best_per_depth = subset.loc[subset.groupby(subset.param_model__max_depth.astype(str)).mean_test_macro_f1.idxmax()]
        best_per_depth = best_per_depth.set_index(best_per_depth.param_model__max_depth.astype(str)).reindex(depth_labels)
        axis.plot(depth_labels, best_per_depth.mean_test_macro_f1, style, marker="o", markersize=3, label=f"{criterion} CV")
        axis.plot(depth_labels, best_per_depth.mean_train_macro_f1, style, marker="x", markersize=3, alpha=0.6, label=f"{criterion} train")
    axis.set_xlabel("max_depth (best other params per depth)")
    axis.set_ylabel("Macro-F1")
    axis.legend(ncol=2)
    plotting.save_figure(figure, QUESTION, "dt_macro_f1_vs_depth")
    gini = results[results.param_model__criterion == "gini"]
    heat = gini.groupby([gini.param_model__max_depth.astype(str), "param_model__min_samples_leaf"]).mean_test_macro_f1.max().unstack().reindex(depth_labels)
    figure, axis = plotting.new_figure(0.7)
    image = axis.imshow(heat.values, cmap="viridis", aspect="auto")
    axis.set_yticks(range(len(heat.index)), heat.index)
    axis.set_xticks(range(len(heat.columns)), heat.columns)
    for row in range(heat.shape[0]):
        for column in range(heat.shape[1]):
            axis.text(column, row, f"{heat.values[row, column]:.3f}", ha="center", va="center", fontsize=5, color="white")
    axis.set_xlabel("min_samples_leaf")
    axis.set_ylabel("max_depth")
    axis.grid(False)
    figure.colorbar(image, ax=axis, label="CV Macro-F1 (gini, best ccp_alpha)")
    plotting.save_figure(figure, QUESTION, "dt_heatmap_gini")
    criterion = search.best_params_["model__criterion"]
    small = models.build_model({"name": "decision_tree", "params": {"model__criterion": criterion, "model__max_depth": 3}}, train).fit(train, labels)
    figure, axis = plotting.new_figure(0.6, width_scale=1.6)
    plot_tree(small.named_steps["model"], feature_names=readable_names(small), class_names=config.CLASS_NAMES, filled=True,
              proportion=True, impurity=False, fontsize=4, ax=axis)
    plotting.save_figure(figure, QUESTION, "small_tree_depth3")
    (question_directory(QUESTION, "tables") / "small_tree_depth3.txt").write_text(
        export_text(small.named_steps["model"], feature_names=readable_names(small)), encoding="utf-8")
    paths = tree_paths(small, train, labels, validation, validation_labels)
    save_table(paths, QUESTION, "tree_paths")
    return [f"- DT best: {search.best_params_}; CV Macro-F1 {format_mean_std(search.best_score_, search.cv_results_['std_test_macro_f1'][search.best_index_])}",
            f"- entropy vs log_loss: max |difference| in CV Macro-F1 over the whole grid = {identical:.2e} ({'identical' if identical == 0 else 'different'})",
            f"- Small tree (depth 3, criterion {criterion}): {len(paths)} leaves; paths saved to tree_paths"]


CURVE_STYLES = {"train": "#1f77b4", "OOB": "#ff7f0e", "validation": "#2ca02c"}


def plot_forest_curves(size_curve: pd.DataFrame, other_curves: dict) -> None:
    """Train/OOB/Val Macro-F1 vs number of trees, max_depth (None = unlimited, plotted last) and max_features."""
    figure, axes = plotting.new_figure(0.42, columns=3, width_scale=1.4)
    for label, column in [("train", "train_macro_f1"), ("OOB", "oob_macro_f1"), ("validation", "val_macro_f1")]:
        axes[0].plot(size_curve.n_estimators, size_curve[column], marker="o", markersize=3, color=CURVE_STYLES[label], label=label)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Number of trees (log)")
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend()
    for axis, parameter in zip(axes[1:], ["max_depth", "max_features"]):
        curve = other_curves[parameter].copy()
        curve[parameter] = curve[parameter].astype(str).replace({"None": "None (unlimited)", "nan": "None (unlimited)"})
        if parameter == "max_depth":
            curve = pd.concat([curve[curve[parameter] != "None (unlimited)"], curve[curve[parameter] == "None (unlimited)"]])
        for label, column in [("train", "train_macro_f1"), ("validation", "val_macro_f1")]:
            axis.plot(curve[parameter], curve[column], marker="o", markersize=3, color=CURVE_STYLES[label], label=label)
        axis.set_xlabel(parameter)
        axis.tick_params(axis="x", labelsize=6)
        axis.legend()
    plotting.save_figure(figure, QUESTION, "rf_curves")


def forest_curves(best_params: dict, train, labels, validation, validation_labels) -> list[str]:
    """Train/OOB/Val Macro-F1 vs trees (warm start), and vs max_depth and max_features."""
    preprocess = preprocessing.make_tree_preprocessor(list(train.columns)).fit(train)
    encoded_train, encoded_validation = preprocess.transform(train), preprocess.transform(validation)
    forest = models.base_estimator("random_forest", None, train)[1].set_params(
        **{key.replace("model__", ""): value for key, value in best_params.items()}, warm_start=True, oob_score=True)
    rows = []
    for count in config.FOREST_SIZE_CURVE:
        forest.set_params(n_estimators=count).fit(encoded_train, labels)
        oob = forest.oob_decision_function_
        valid = ~np.isnan(oob).any(axis=1)
        rows.append({"n_estimators": count, "train_macro_f1": f1_score(labels, forest.predict(encoded_train), average="macro"),
                     "oob_macro_f1": f1_score(labels[valid], oob[valid].argmax(axis=1), average="macro"), "oob_coverage": valid.mean(),
                     "val_macro_f1": f1_score(validation_labels, forest.predict(encoded_validation), average="macro")})
    size_curve = pd.DataFrame(rows)
    save_table(size_curve, QUESTION, "rf_curve_n_estimators")
    other_curves = {}
    for parameter, values in [("max_depth", config.RANDOM_FOREST_GRID["max_depth"]), ("max_features", config.RANDOM_FOREST_GRID["max_features"])]:
        rows = []
        for value in values:
            params = {key.replace("model__", ""): item for key, item in best_params.items()} | {parameter: value}
            model = models.base_estimator("random_forest", None, train)[1].set_params(**params).fit(encoded_train, labels)
            rows.append({parameter: str(value), "train_macro_f1": f1_score(labels, model.predict(encoded_train), average="macro"),
                         "val_macro_f1": f1_score(validation_labels, model.predict(encoded_validation), average="macro")})
        other_curves[parameter] = pd.DataFrame(rows)
        save_table(other_curves[parameter], QUESTION, f"rf_curve_{parameter}")
    plot_forest_curves(size_curve, other_curves)
    return [f"- RF size curve (train/OOB/Val Macro-F1): " + "; ".join(f"{row.n_estimators}: {row.train_macro_f1:.3f}/{row.oob_macro_f1:.3f}/{row.val_macro_f1:.3f}"
                                                                     for row in size_curve.itertuples())]


def tree_correlation(train, labels, validation, validation_labels) -> pd.DataFrame:
    """Mean pairwise correlation of tree P(accept), mean single-tree and ensemble Macro-F1 for several max_features."""
    preprocess = preprocessing.make_tree_preprocessor(list(train.columns)).fit(train)
    encoded_train, encoded_validation = preprocess.transform(train), preprocess.transform(validation)
    rows = []
    for max_features in [1, "sqrt", 0.5, 1.0]:
        forest = models.base_estimator("random_forest", None, train)[1].set_params(n_estimators=200, max_features=max_features).fit(encoded_train, labels)
        chosen = np.random.default_rng(config.SEED + config.RNG_OFFSET_TREE_SAMPLE).choice(200, 100, replace=False)
        tree_probabilities = np.array([forest.estimators_[index].predict_proba(encoded_validation)[:, 1] for index in chosen])
        correlation = np.corrcoef(tree_probabilities)
        pairwise = correlation[np.triu_indices(100, 1)]
        tree_scores = [f1_score(validation_labels, (probability >= 0.5).astype(int), average="macro") for probability in tree_probabilities]
        rows.append({"max_features": str(max_features) + (" (bagging)" if isinstance(max_features, float) and max_features == 1.0 else ""), "mean_pairwise_correlation": np.nanmean(pairwise),
                     "pairs": int(np.isfinite(pairwise).sum()), "mean_single_tree_macro_f1": np.mean(tree_scores),
                     "ensemble_macro_f1": f1_score(validation_labels, forest.predict(encoded_validation), average="macro")})
    table = pd.DataFrame(rows)
    figure, axis = plotting.new_figure(0.6)
    axis.plot(table.max_features, table.mean_pairwise_correlation, marker="o", color="black", label="mean tree correlation")
    axis.set_ylabel("Mean pairwise correlation of tree P(accept)")
    axis.set_xlabel("max_features")
    second = axis.twinx()
    second.plot(table.max_features, table.mean_single_tree_macro_f1, marker="s", color="#8c564b", label="single tree Macro-F1")
    second.plot(table.max_features, table.ensemble_macro_f1, marker="^", color="#d62728", label="forest Macro-F1")
    second.set_ylabel("Val Macro-F1")
    second.grid(False)
    handles = axis.get_legend_handles_labels()[0] + second.get_legend_handles_labels()[0]
    axis.legend(handles, [handle.get_label() for handle in handles], fontsize=6)
    plotting.save_figure(figure, QUESTION, "rf_tree_correlation")
    return table


def staged_curves(name: str, best_params: dict, train, labels, validation, validation_labels) -> pd.DataFrame:
    """Train and Val Macro-F1 per boosting iteration for each learning rate (other params at best)."""
    learning_rates = config.ADABOOST_GRID["learning_rate"] if name == "adaboost" else config.GRADIENT_BOOSTING_GRID["learning_rate"]
    maximum = max(config.ADABOOST_GRID["n_estimators"] if name == "adaboost" else config.GRADIENT_BOOSTING_GRID["n_estimators"])
    rows = []
    for rate in learning_rates:
        params = best_params | {"model__learning_rate": rate, "model__n_estimators": maximum}
        model = models.build_model({"name": name, "params": params}, train).fit(train, labels)
        encoded_train = model.named_steps["preprocess"].transform(train)
        encoded_validation = model.named_steps["preprocess"].transform(validation)
        for iteration, (train_prediction, validation_prediction) in enumerate(zip(model.named_steps["model"].staged_predict(encoded_train),
                                                                                   model.named_steps["model"].staged_predict(encoded_validation)), start=1):
            rows.append({"model": name, "learning_rate": rate, "iteration": iteration,
                         "train_macro_f1": evaluation.fast_macro_f1(labels, train_prediction),
                         "val_macro_f1": evaluation.fast_macro_f1(validation_labels, validation_prediction)})
    return pd.DataFrame(rows)


def plot_staged(curves: pd.DataFrame) -> None:
    """Required plot: Macro-F1 vs boosting iterations, one line per learning rate, best iteration marked."""
    figure, axes = plotting.new_figure(0.5, columns=2, width_scale=1.3, sharey=True)
    for axis, name in zip(axes, ["adaboost", "gradient_boosting"]):
        subset = curves[curves.model == name]
        for rate, group in subset.groupby("learning_rate"):
            line = axis.plot(group.iteration, group.val_macro_f1, linewidth=1, label=f"lr={rate} (val)")
            axis.plot(group.iteration, group.train_macro_f1, linewidth=0.7, linestyle="--", color=line[0].get_color(), alpha=0.7)
            best = group.loc[group.val_macro_f1.idxmax()]
            axis.plot(best.iteration, best.val_macro_f1, marker="*", color=line[0].get_color(), markersize=6)
        axis.set_xscale("log")
        axis.set_xlabel(f"Boosting iterations ({plotting.MODEL_LABELS[name]}, log)")
    axes[0].set_ylabel("Macro-F1 (solid: Val, dashed: train)")
    axes[0].legend(fontsize=5)
    axes[1].legend(fontsize=5)
    plotting.save_figure(figure, QUESTION, "boosting_staged_macro_f1")


def comparison(specs: dict, cv_scores: dict, train, labels, validation, validation_labels) -> tuple[pd.DataFrame, dict]:
    """Macro-F1, accuracy, ROC-AUC, fit time and inference time for the four tree models and the Q2 reference."""
    rows, fitted = [], {}
    for name, spec in specs.items():
        model = models.build_model(spec, train)
        if name == "random_forest":
            model.set_params(model__n_jobs=config.TIMING_N_JOBS, model__oob_score=False)
        if name == "knn":
            model.set_params(model__n_jobs=config.TIMING_N_JOBS)
        seconds, fitted[name] = evaluation.median_fit_seconds(model, train, labels)
        probability = evaluation.positive_probability(fitted[name], validation)
        metrics = evaluation.classification_metrics(validation_labels, probability)
        rows.append({"model": name, "cv_macro_f1_mean": cv_scores[name][0], "cv_macro_f1_std": cv_scores[name][1],
                     "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"], "val_roc_auc": metrics["roc_auc"],
                     "fit_time_s": seconds, "inference_ms_per_1k": evaluation.median_inference_milliseconds_per_thousand(fitted[name], validation)})
    return pd.DataFrame(rows), fitted


def importance_section(fitted: dict, validation, validation_labels) -> tuple[pd.DataFrame, list[str]]:
    """MDI vs permutation importance (Val, Macro-F1, 20 repeats) with Spearman rank correlation."""
    tables, lines = [], []
    for name in ["decision_tree", "random_forest", "gradient_boosting"]:
        model = fitted[name]
        mdi = pd.Series(model.named_steps["model"].feature_importances_, index=readable_names(model))
        permutation = checkpoint(QUESTION, f"permutation_{name}", lambda: permutation_importance(
            model, validation, validation_labels, scoring="f1_macro", n_repeats=config.PERMUTATION_REPEATS, random_state=config.SEED, n_jobs=config.N_JOBS))
        permuted = pd.Series(permutation.importances_mean, index=validation.columns)
        table = pd.DataFrame({"model": name, "feature": mdi.index, "mdi": mdi.values, "permutation_mean": permuted[mdi.index].values,
                              "permutation_std": pd.Series(permutation.importances_std, index=validation.columns)[mdi.index].values})
        tables.append(table)
        rho = spearmanr(table.mdi, table.permutation_mean).statistic
        lines.append(f"- {name}: Spearman rho(MDI, permutation) = {rho:.3f}; top-5 MDI {mdi.sort_values(ascending=False).index[:5].tolist()}; "
                     f"top-5 permutation {permuted.sort_values(ascending=False).index[:5].tolist()}")
    combined = pd.concat(tables, ignore_index=True)
    figure, axes = plotting.new_figure(1.1, columns=2, rows=3, width_scale=1.3)
    for row_axes, name in zip(axes, ["decision_tree", "random_forest", "gradient_boosting"]):
        subset = combined[combined.model == name]
        for axis, column, label in [(row_axes[0], "mdi", "MDI (impurity)"), (row_axes[1], "permutation_mean", "Permutation (Val Macro-F1 drop)")]:
            top = subset.sort_values(column, ascending=False).head(15).iloc[::-1]
            axis.barh(top.feature, top[column], xerr=top.permutation_std if column == "permutation_mean" else None, color=plotting.model_color(name))
            axis.tick_params(axis="y", labelsize=5)
            axis.set_xlabel(f"{label}", fontsize=6)
        row_axes[0].set_title(plotting.MODEL_LABELS[name], fontsize=7, loc="left")
    plotting.save_figure(figure, QUESTION, "importance_mdi_vs_permutation")
    return combined, lines


def misleading_importance(spec: dict, train, labels, validation, validation_labels) -> pd.DataFrame:
    """Add-on: random high-cardinality/binary columns and a duplicated 'coupon' column vs MDI and permutation importance."""
    random_generator = np.random.default_rng(config.SEED + config.RNG_OFFSET_IMPORTANCE_DEMO)
    columns = list(train.columns)
    rows = []
    augmented = {}
    for frame_name, frame in [("train", train), ("val", validation)]:
        augmented[frame_name] = frame.assign(random_high_cardinality=random_generator.integers(0, 200, len(frame)),
                                             random_binary=random_generator.integers(0, 2, len(frame)), coupon_copy=frame["coupon"].to_numpy())
    forest = models.base_estimator("random_forest", None, train)[1].set_params(**{key.replace("model__", ""): value for key, value in spec["params"].items()})
    for experiment, extra_numeric, extra_categorical in [("random columns", ["random_high_cardinality", "random_binary"], []),
                                                         ("duplicated coupon", [], ["coupon_copy"])]:
        transformers = [("base", preprocessing.make_tree_preprocessor(columns), columns)]
        if extra_numeric:
            transformers.append(("extra_numeric", "passthrough", extra_numeric))
        if extra_categorical:
            transformers.append(("extra_categorical", Pipeline(preprocessing.text_imputer() + [("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), extra_categorical))
        model = Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", forest)])
        used = columns + extra_numeric + extra_categorical
        model.fit(augmented["train"][used], labels)
        mdi = pd.Series(model.named_steps["model"].feature_importances_, index=[name.split("__")[-1] for name in model.named_steps["preprocess"].get_feature_names_out()])
        permutation = permutation_importance(model, augmented["val"][used], validation_labels, scoring="f1_macro", n_repeats=config.PERMUTATION_REPEATS,
                                             random_state=config.SEED, n_jobs=config.N_JOBS)
        permuted = pd.Series(permutation.importances_mean, index=used)
        for feature in extra_numeric + extra_categorical + ["coupon"]:
            rows.append({"experiment": f"ADD-ON: {experiment}", "feature": feature, "mdi": mdi[feature], "mdi_rank": int(mdi.rank(ascending=False)[feature]),
                         "permutation_mean": permuted[feature], "permutation_rank": int(permuted.rank(ascending=False)[feature]), "n_features": len(used)})
    log_change("Q4 misleading-importance add-on uses the tuned RF hyperparameters; random columns are generated with seed SEED+700.")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_checkpoint_argument(parser)
    set_fresh_run(parser.parse_args().fresh)
    train, labels, _ = coupon_data.load_coupon_partition("train")
    validation, validation_labels, _ = coupon_data.load_coupon_partition("val")
    folds = coupon_data.load_tuning_folds()
    summary, specs, cv_scores = [], {}, {}
    searches = {name: checkpoint(QUESTION, f"grid_{name}", lambda: tune(name, train, labels, folds)) for name in TREE_MODELS}
    for name, search in searches.items():
        pd.DataFrame(search.cv_results_).drop(columns=["params"]).to_csv(question_directory(QUESTION, "tables") / f"cv_results_{name}.csv", index=False)
    for name, search in searches.items():
        specs[name] = {"name": name, "variant": None, "params": clean_params(search.best_params_)}
        cv_scores[name] = (search.best_score_, search.cv_results_["std_test_macro_f1"][search.best_index_])
        summary.append(f"- {name}: grid {models.grid_size(models.pipeline_grid(name))} configs; best {specs[name]['params']}; "
                       f"CV Macro-F1 {format_mean_std(*cv_scores[name])}, train Macro-F1 {search.cv_results_['mean_train_macro_f1'][search.best_index_]:.3f}")
    summary += decision_tree_section(searches["decision_tree"], train, labels, validation, validation_labels)
    summary += checkpoint(QUESTION, "forest_curves", lambda: forest_curves(specs["random_forest"]["params"], train, labels, validation, validation_labels))
    correlation = checkpoint(QUESTION, "tree_correlation", lambda: tree_correlation(train, labels, validation, validation_labels))
    save_table(correlation, QUESTION, "rf_tree_correlation")
    summary += [f"- RF max_features={row.max_features}: mean tree correlation {row.mean_pairwise_correlation:.3f}, mean single-tree Val Macro-F1 "
                f"{row.mean_single_tree_macro_f1:.3f}, forest Val Macro-F1 {row.ensemble_macro_f1:.3f}" for row in correlation.itertuples()]
    staged = checkpoint(QUESTION, "boosting_staged", lambda: pd.concat(
        [staged_curves(name, specs[name]["params"], train, labels, validation, validation_labels) for name in ["adaboost", "gradient_boosting"]])).reset_index(drop=True)
    staged.to_csv(question_directory(QUESTION, "tables") / "boosting_staged_curves.csv", index=False)
    plot_staged(staged)
    best_iterations = staged.loc[staged.groupby(["model", "learning_rate"]).val_macro_f1.idxmax()]
    save_table(best_iterations, QUESTION, "boosting_best_iterations")
    summary += [f"- {row.model} lr={row.learning_rate}: best Val iteration {row.iteration} (Val Macro-F1 {row.val_macro_f1:.3f}, train {row.train_macro_f1:.3f})"
                for row in best_iterations.itertuples()]

    q2 = json.loads((config.RESULTS / "q2" / "artifacts" / "best_configs.json").read_text(encoding="utf-8"))
    reference = q2["finalized_candidate"]
    specs[reference] = q2["specs"][reference]
    q2_cv = pd.read_csv(config.RESULTS / "q2" / "tables" / "cv_summary.csv").set_index("model")
    cv_scores[reference] = (q2_cv.loc[reference, "cv_macro_f1_mean"], q2_cv.loc[reference, "cv_macro_f1_std"])
    table, fitted = comparison(specs, cv_scores, train, labels, validation, validation_labels)
    save_table(table, QUESTION, "q4_comparison")
    summary.append(f"- Timing: fit = median of {config.FIT_TIME_RUNS} runs on full Train, inference = median of {config.INFERENCE_TIME_RUNS} predict_proba runs on Val; "
                   f"n_jobs={config.TIMING_N_JOBS}; hardware-dependent (see environment.txt)")
    summary += [f"- {row.model}: CV Macro-F1 {format_mean_std(row.cv_macro_f1_mean, row.cv_macro_f1_std)}, Val Macro-F1 {row.val_macro_f1:.3f}, "
                f"Val acc {row.val_accuracy:.3f}, Val ROC-AUC {row.val_roc_auc:.3f}, fit {row.fit_time_s:.3f} s, inference {row.inference_ms_per_1k:.2f} ms/1k rows"
                for row in table.itertuples()]
    importance, importance_lines = importance_section(fitted, validation, validation_labels)
    save_table(importance, QUESTION, "importance_mdi_vs_permutation")
    summary += importance_lines
    misleading = checkpoint(QUESTION, "misleading_importance", lambda: misleading_importance(specs["random_forest"], train, labels, validation, validation_labels))
    save_table(misleading, QUESTION, "misleading_importance_addon")
    summary += [f"- {row.experiment} {row.feature}: MDI {row.mdi:.4f} (rank {row.mdi_rank}/{row.n_features}), permutation {row.permutation_mean:.4f} "
                f"(rank {row.permutation_rank}/{row.n_features})" for row in misleading.itertuples()]
    save_json({"specs": {name: specs[name] for name in TREE_MODELS}, "q2_reference": reference,
               "selection_metric": "CV Macro-F1 on 5 saved group-aware folds"}, QUESTION, "best_configs")
    summary.append("- TODO(student): interpret (3 decision paths from tree_paths, bagging vs boosting, misleading importance)")
    update_summary(QUESTION, summary)
    print("\n".join(summary))


if __name__ == "__main__":
    with runtime_logger("q4_trees_ensembles.py"):
        main()
