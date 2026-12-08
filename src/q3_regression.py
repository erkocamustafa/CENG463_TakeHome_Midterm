"""Q3: regression audit, models, complexity curves, Ridge vs Lasso, residual analysis, single test evaluation."""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import skew
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

import config
import evaluation
import plotting
import splits
import supercon_data
from reporting import question_directory, add_checkpoint_argument, checkpoint, format_mean_std, log_change, runtime_logger, set_fresh_run, save_json, save_table, update_summary

QUESTION = "q3"
LINEAR_MODELS = ["ols", "ridge", "lasso"]
NONLINEAR_MODELS = ["decision_tree", "random_forest", "hist_gradient_boosting"]
FAMILIES = {"atomic_mass": "atomic_mass", "ThermalConductivity": "ThermalConductivity"}


def build_regressor(name: str, params: dict | None = None):
    """Unfitted regressor; linear models are scaled inside the pipeline."""
    estimators = {
        "dummy": DummyRegressor(strategy="mean"),
        "ols": Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
        "ridge": Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
        "lasso": Pipeline([("scale", StandardScaler()), ("model", Lasso(max_iter=100000, tol=1e-4, precompute=True))]),
        "decision_tree": DecisionTreeRegressor(random_state=config.SEED),
        "random_forest": RandomForestRegressor(n_estimators=config.REGRESSION_FOREST_TREES, random_state=config.SEED, n_jobs=config.N_JOBS),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=config.SEED),
    }
    return estimators[name].set_params(**(params or {}))


def outer_jobs(name: str) -> int:
    """Random forest parallelises internally, so its outer CV loop runs sequentially."""
    return 1 if name == "random_forest" else config.N_JOBS


def regression_grids() -> dict:
    """Search spaces per model (pipeline parameter names)."""
    return {"dummy": {}, "ols": {}, "hist_gradient_boosting": {},
            "ridge": {"model__alpha": np.logspace(*config.RIDGE_ALPHA_LOG_RANGE, config.RIDGE_ALPHA_COUNT)},
            "lasso": {"model__alpha": np.logspace(*config.LASSO_ALPHA_LOG_RANGE, config.LASSO_ALPHA_COUNT)},
            "decision_tree": config.REGRESSION_TREE_GRID, "random_forest": config.REGRESSION_FOREST_GRID}


def make_partitions(frame: pd.DataFrame) -> dict:
    """Group-aware 60/20/20 split by material and seeded GroupKFold tuning folds."""
    materials = frame.material.to_numpy()
    positions = np.arange(len(frame))
    rest, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=config.SEED).split(positions, groups=materials))
    inner_train, inner_val = next(GroupShuffleSplit(1, test_size=0.25, random_state=config.SEED).split(rest, groups=materials[rest]))
    train, val = rest[inner_train], rest[inner_val]
    parts = {"train": train, "val": val, "test": test}
    for first, second in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(materials[parts[first]]) & set(materials[parts[second]]), "Material in two partitions"
    splits.save_split("supercon", parts, {"method": "GroupShuffleSplit by material (test 20%, then val 25% of rest)", "seed": config.SEED,
                                          "sizes": {name: len(indices) for name, indices in parts.items()}})
    train_materials = materials[train]
    unique_materials = np.unique(train_materials)
    shuffled_code = dict(zip(unique_materials, np.random.default_rng(config.SEED + config.RNG_OFFSET_GROUP_PERMUTATION).permutation(len(unique_materials))))
    codes = np.array([shuffled_code[material] for material in train_materials])
    folds = list(GroupKFold(5).split(train, groups=codes))
    splits.save_folds("supercon_tuning_folds", folds, {"splitter": "GroupKFold(5) on seeded permutation of material labels", "seed": config.SEED})
    return parts


def audit(frame: pd.DataFrame, features: list[str]) -> list[str]:
    """Missing values, duplicate feature rows and material multiplicity on the full data (pre-split description)."""
    duplicate_rows = frame.duplicated(subset=features, keep=False)
    targets_per_vector = frame[duplicate_rows].groupby(features)[config.REGRESSION_TARGET].nunique()
    rows_per_material = frame.material.value_counts()
    distribution = rows_per_material.value_counts().sort_index()
    save_table(pd.DataFrame({"rows_per_material": distribution.index, "n_materials": distribution.values}), QUESTION, "rows_per_material")
    save_table(pd.DataFrame({"column": frame.columns, "missing": frame.isna().sum().values}), QUESTION, "missing_per_column")
    return [f"- Shape: {frame.shape[0]} rows, {len(features)} features (+ critical_temp, material group id); missing values total: {int(frame.isna().sum().sum())}",
            f"- Exact duplicate feature rows (excl. first): {int(frame.duplicated(subset=features).sum())}; duplicated feature vectors with >1 distinct Tc: {int((targets_per_vector > 1).sum())}",
            f"- Unique materials: {frame.material.nunique()}; rows per material min/median/max = {rows_per_material.min()}/{rows_per_material.median():.0f}/{rows_per_material.max()}; "
            f"materials with >1 row: {int((rows_per_material > 1).sum())}"]


def target_distribution(target: np.ndarray) -> list[str]:
    """Histogram (linear and log1p), skewness, quantiles of Tc on Train."""
    figure, axes = plotting.new_figure(0.45, columns=2, width_scale=1.2)
    axes[0].hist(target, bins=60, color="#1f77b4")
    axes[0].axvline(config.HIGH_TC_KELVIN, color="black", linestyle="--", linewidth=0.8, label="77 K")
    axes[0].set_xlabel("Critical temperature (K)")
    axes[0].set_ylabel("Train rows")
    axes[0].legend()
    axes[1].hist(np.log1p(target), bins=60, color="#ff7f0e")
    axes[1].set_xlabel("log(1 + Tc)")
    plotting.save_figure(figure, QUESTION, "target_distribution")
    quantiles = np.quantile(target, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    save_table(pd.DataFrame({"quantile": [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], "tc_kelvin": quantiles}), QUESTION, "target_quantiles_train")
    return [f"- Train Tc: min {target.min():.3f} K, max {target.max():.1f} K, mean {target.mean():.2f}, median {np.median(target):.2f}, "
            f"skewness {skew(target):.3f} (log1p: {skew(np.log1p(target)):.3f}); Tc < 1 K: {int((target < 1).sum())}; Tc > 77 K: {int((target > config.HIGH_TC_KELVIN).sum())}"]


def correlation_analysis(train: pd.DataFrame, target: np.ndarray) -> tuple[list[str], list[str]]:
    """Pearson correlations, clustered heatmap, condition number and VIF on Train; returns top-10 target-correlated features."""
    correlation = train.corr()
    upper = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), 1)).stack()
    top_pairs = upper.abs().sort_values(ascending=False).head(25)
    save_table(pd.DataFrame([{"feature_1": first, "feature_2": second, "pearson_r": correlation.loc[first, second]}
                             for first, second in top_pairs.index]), QUESTION, "top_correlated_pairs")
    distance = 1 - correlation.abs().values
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    figure, axis = plotting.new_figure(0.9, width_scale=1.3)
    image = axis.imshow(correlation.values[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(order)), correlation.columns[order], rotation=90, fontsize=3)
    axis.set_yticks(range(len(order)), correlation.columns[order], fontsize=3)
    axis.grid(False)
    figure.colorbar(image, ax=axis, label="Pearson r (Train)")
    plotting.save_figure(figure, QUESTION, "correlation_heatmap_clustered")
    standardized = StandardScaler().fit_transform(train)
    condition_number = np.linalg.cond(standardized)
    target_correlation = train.apply(lambda column: np.corrcoef(column, target)[0, 1]).abs().sort_values(ascending=False)
    top_ten = target_correlation.head(config.POLYNOMIAL_TOP_FEATURES).index.tolist()
    variance_inflation = np.diag(np.linalg.inv(correlation.values))
    vif_table = pd.DataFrame({"feature": top_ten, "abs_corr_with_target": target_correlation[top_ten].values,
                              "vif": [variance_inflation[correlation.columns.get_loc(feature)] for feature in top_ten]})
    save_table(vif_table, QUESTION, "vif_top10")
    save_json({"top10_by_abs_corr_train": top_ten, "ranking_all": target_correlation.index.tolist()}, QUESTION, "feature_ranking_train")
    lines = [f"- Train correlation pairs: |r| > 0.95: {int((upper.abs() > 0.95).sum())}, |r| > 0.9: {int((upper.abs() > 0.9).sum())} (of {len(upper)})",
             f"- Condition number of standardized Train design matrix: {condition_number:.1f}",
             "- VIF (top-10 target-correlated): " + ", ".join(f"{row.feature}={row.vif:.1f}" for row in vif_table.itertuples())]
    return lines, target_correlation.index.tolist()


def outlier_report(train: pd.DataFrame, target: np.ndarray) -> list[str]:
    """Robust z-scores (median/MAD) per feature and IQR target outliers; nothing is removed."""
    median = train.median()
    mad = (train - median).abs().median() * 1.4826
    usable = mad > 0
    robust_z = (train.loc[:, usable] - median[usable]) / mad[usable]
    any_extreme = (robust_z.abs() > 5).any(axis=1)
    per_feature = (robust_z.abs() > 5).sum().sort_values(ascending=False)
    save_table(per_feature.rename("rows_with_abs_robust_z_gt5").rename_axis("feature").reset_index(), QUESTION, "robust_z_outliers_train")
    first_quartile, third_quartile = np.percentile(target, [25, 75])
    upper_fence = third_quartile + 1.5 * (third_quartile - first_quartile)
    return [f"- Outliers (Train, reported not removed): rows with any |robust z| > 5: {int(any_extreme.sum())} of {len(train)}; "
            f"features with MAD = 0 skipped: {int((~usable).sum())}; target IQR outliers (> {upper_fence:.1f} K): {int((target > upper_fence).sum())}"]


def group_leakage_demo(train, target, groups, folds) -> pd.DataFrame:
    """RF CV RMSE with row-level KFold (INVALID) vs the saved GroupKFold."""
    model = build_regressor("random_forest", {"max_features": 0.33, "n_estimators": 100})
    rows = []
    for name, splitter in [("valid_GroupKFold", folds), ("INVALID_row_level_KFold", KFold(5, shuffle=True, random_state=config.SEED))]:
        scores = cross_validate(model, train, target, cv=splitter, scoring=config.REGRESSION_SCORING, n_jobs=1)
        rows.append({"procedure": name, "cv_rmse_mean": -scores["test_rmse"].mean(), "cv_rmse_std": scores["test_rmse"].std(),
                     "cv_r2_mean": scores["test_r2"].mean()})
    log_change("Q3 group-leakage demo uses a 100-tree RF with max_features=0.33 to save time (same model for both procedures).")
    return pd.DataFrame(rows)


def grid_search(name: str, train, target, folds) -> dict:
    """GridSearchCV without refit; returns cv_results, the best index (lowest CV RMSE) and best params."""
    search = GridSearchCV(build_regressor(name), regression_grids()[name] or {}, scoring=config.REGRESSION_SCORING, refit=False, cv=folds,
                          n_jobs=outer_jobs(name), return_train_score=True).fit(train, target)
    best_index = int(np.argmin(search.cv_results_["rank_test_rmse"]))
    best_params = {key: (float(value) if isinstance(value, np.floating) else value) for key, value in search.cv_results_["params"][best_index].items()}
    return {"cv_results": search.cv_results_, "best_index": best_index, "best_params": best_params}


def tune_all(train, target, folds) -> tuple[dict, dict]:
    """Checkpointed grid search per model, then refit of each best configuration on Train."""
    searches = {}
    for name in regression_grids():
        searches[name] = checkpoint(QUESTION, f"grid_{name}", lambda: grid_search(name, train, target, folds))
        pd.DataFrame(searches[name]["cv_results"]).drop(columns=["params"]).to_csv(question_directory(QUESTION, "tables") / f"cv_results_{name}.csv", index=False)
        searches[name]["model"] = build_regressor(name, searches[name]["best_params"]).fit(train, target)
    return searches, {name: search["best_params"] for name, search in searches.items()}


def metrics_table(searches: dict, train, target, validation, validation_target) -> pd.DataFrame:
    """MAE/RMSE/R2 on Train (resubstitution), CV (mean ± std) and Val, all in Kelvin."""
    rows = []
    for name, search in searches.items():
        index, results, model = search["best_index"], search["cv_results"], search["model"]
        train_metrics = evaluation.regression_metrics(target, model.predict(train))
        validation_metrics = evaluation.regression_metrics(validation_target, model.predict(validation))
        rows.append({"model": name, "train_mae": train_metrics["mae"], "train_rmse": train_metrics["rmse"], "train_r2": train_metrics["r2"],
                     "cv_mae_mean": -results["mean_test_mae"][index], "cv_mae_std": results["std_test_mae"][index],
                     "cv_rmse_mean": -results["mean_test_rmse"][index], "cv_rmse_std": results["std_test_rmse"][index],
                     "cv_r2_mean": results["mean_test_r2"][index], "cv_r2_std": results["std_test_r2"][index],
                     "val_mae": validation_metrics["mae"], "val_rmse": validation_metrics["rmse"], "val_r2": validation_metrics["r2"]})
    return pd.DataFrame(rows)


def complexity_curve(make_model, values, train, target, validation, validation_target, folds) -> pd.DataFrame:
    """Train RMSE, CV RMSE (mean ± std) and Val RMSE for each complexity value."""
    rows = []
    for value in values:
        model = make_model(value)
        scores = cross_validate(model, train, target, cv=folds, scoring="neg_root_mean_squared_error", n_jobs=config.N_JOBS, return_train_score=True)
        fitted = model.fit(train, target)
        rows.append({"complexity": value, "train_rmse_cv_mean": -scores["train_score"].mean(), "cv_rmse_mean": -scores["test_score"].mean(),
                     "cv_rmse_std": scores["test_score"].std(),
                     "train_rmse_full": evaluation.regression_metrics(target, fitted.predict(train))["rmse"],
                     "val_rmse": evaluation.regression_metrics(validation_target, fitted.predict(validation))["rmse"]})
    return pd.DataFrame(rows)


def learning_curve_table(model, train, target, folds, jobs: int) -> pd.DataFrame:
    """Train and CV RMSE for 10%...100% of the training rows with the saved folds."""
    sizes, train_scores, test_scores = learning_curve(model, train, target, train_sizes=np.linspace(0.1, 1.0, 7), cv=folds,
                                                      scoring="neg_root_mean_squared_error", n_jobs=jobs, shuffle=True, random_state=config.SEED)
    return pd.DataFrame({"complexity": sizes, "train_rmse_cv_mean": -train_scores.mean(axis=1), "cv_rmse_mean": -test_scores.mean(axis=1),
                         "cv_rmse_std": test_scores.std(axis=1), "val_rmse": np.nan})


def plot_complexity(curves: dict) -> None:
    """2x2 panel of train vs CV vs Val RMSE curves."""
    figure, axes = plotting.new_figure(0.85, columns=2, rows=2, width_scale=1.3)
    for axis, (label, curve) in zip(axes.ravel(), curves.items()):
        x_values = curve.complexity.astype(float)
        axis.plot(x_values, curve.train_rmse_cv_mean, marker="o", markersize=3, label="train (CV folds)")
        axis.plot(x_values, curve.cv_rmse_mean, marker="o", markersize=3, label="CV (mean ± std)")
        axis.fill_between(x_values, curve.cv_rmse_mean - curve.cv_rmse_std, curve.cv_rmse_mean + curve.cv_rmse_std, alpha=0.2, color="#ff7f0e")
        axis.plot(x_values, curve.val_rmse, marker="s", markersize=3, label="validation")
        axis.set_xlabel(label)
        axis.set_ylabel("RMSE (K)")
        if label.startswith("Number of features"):
            axis.set_xscale("log")
        if label.startswith("Polynomial"):
            axis.set_xticks(config.POLYNOMIAL_DEGREES)
    axes[0, 0].legend()
    plotting.save_figure(figure, QUESTION, "complexity_curves")


def regularization_curves(searches: dict) -> list[str]:
    """CV RMSE vs alpha with std band; marks best and 1-SE alpha for Ridge and Lasso."""
    figure, axes = plotting.new_figure(0.45, columns=2, width_scale=1.3)
    lines = []
    for axis, name in zip(axes, ["ridge", "lasso"]):
        results = searches[name]["cv_results"]
        alphas = results["param_model__alpha"].astype(float)
        mean, std = -results["mean_test_rmse"], results["std_test_rmse"]
        best = int(np.argmin(mean))
        standard_error = std[best] / np.sqrt(5)
        one_se_alpha = alphas[mean <= mean[best] + standard_error].max()
        axis.plot(alphas, mean, color=plotting.model_color(name), marker="o", markersize=2)
        axis.fill_between(alphas, mean - std, mean + std, alpha=0.2, color=plotting.model_color(name))
        axis.axvline(alphas[best], color="black", linestyle="--", linewidth=0.8, label=f"best α={alphas[best]:.3g}")
        axis.axvline(one_se_alpha, color="grey", linestyle=":", linewidth=0.8, label=f"1-SE α={one_se_alpha:.3g}")
        axis.set_xscale("log")
        axis.set_xlabel(f"{name.capitalize()} α (log scale)")
        axis.set_ylabel("CV RMSE (K)")
        axis.legend()
        lines.append(f"- {name}: best alpha {alphas[best]:.4g} (CV RMSE {mean[best]:.3f} ± {std[best]:.3f}), 1-SE alpha {one_se_alpha:.4g}")
    plotting.save_figure(figure, QUESTION, "ridge_lasso_cv_vs_alpha")
    return lines


def coefficient_paths(train, target, features) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Standardized coefficients across alpha for Ridge and Lasso; counts Lasso convergence warnings."""
    scaled = StandardScaler().fit_transform(train)
    ridge_rows, lasso_rows = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for alpha in np.logspace(*config.RIDGE_ALPHA_LOG_RANGE, config.RIDGE_ALPHA_COUNT):
            ridge_rows.append(pd.Series(Ridge(alpha=alpha).fit(scaled, target).coef_, index=features, name=alpha))
        lasso = Lasso(max_iter=100000, tol=1e-4, precompute=True, warm_start=True)
        for alpha in np.logspace(*config.LASSO_ALPHA_LOG_RANGE, config.LASSO_ALPHA_COUNT)[::-1]:
            lasso_rows.append(pd.Series(lasso.set_params(alpha=alpha).fit(scaled, target).coef_, index=features, name=alpha))
        lasso_rows = lasso_rows[::-1]
    warning_count = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
    return pd.DataFrame(ridge_rows), pd.DataFrame(lasso_rows), warning_count


def plot_coefficient_paths(ridge_paths: pd.DataFrame, lasso_paths: pd.DataFrame, best_alphas: dict) -> None:
    """Paths with the atomic-mass family highlighted, plus Lasso non-zero count vs alpha."""
    family = [column for column in ridge_paths.columns if column.endswith("atomic_mass")]
    figure, axes = plotting.new_figure(0.42, columns=3, width_scale=1.4)
    for axis, (name, paths) in zip(axes[:2], [("ridge", ridge_paths), ("lasso", lasso_paths)]):
        for column in paths.columns:
            if column not in family:
                axis.plot(paths.index, paths[column], color="lightgrey", linewidth=0.5)
        for column in family:
            axis.plot(paths.index, paths[column], linewidth=1, label=column.replace("_atomic_mass", ""))
        axis.axvline(best_alphas[name], color="black", linestyle="--", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_xlabel(f"{name.capitalize()} α (log scale)")
        axis.set_ylabel("Standardized coefficient")
    axes[0].legend(fontsize=4.5, title="atomic_mass family", title_fontsize=5)
    axes[2].plot(lasso_paths.index, (lasso_paths.abs() > 0).sum(axis=1), marker="o", markersize=2, color=plotting.model_color("lasso"))
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Lasso α (log scale)")
    axes[2].set_ylabel("Non-zero coefficients")
    plotting.save_figure(figure, QUESTION, "coefficient_paths")


def standardized_coefficients(train, target, best_params: dict) -> pd.DataFrame:
    """OLS, best Ridge and best Lasso coefficients on standardized features."""
    columns = {}
    for name in LINEAR_MODELS:
        model = build_regressor(name, best_params[name]).fit(train, target)
        columns[name] = model.named_steps["model"].coef_
    return pd.DataFrame(columns, index=train.columns)


def coefficient_stability(train, target, groups, best_params: dict) -> pd.DataFrame:
    """Group bootstrap (materials resampled) of OLS/Ridge/Lasso coefficients: std and Lasso selection frequency."""
    random_generator = np.random.default_rng(config.SEED + config.RNG_OFFSET_REGRESSION_BOOTSTRAP)
    unique_groups, codes = np.unique(groups, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    boundaries = np.searchsorted(codes[order], np.arange(len(unique_groups) + 1))
    coefficients = {name: [] for name in LINEAR_MODELS}
    for _ in range(config.REGRESSION_BOOTSTRAP_RESAMPLES):
        chosen = random_generator.integers(0, len(unique_groups), len(unique_groups))
        rows = np.concatenate([order[boundaries[code]:boundaries[code + 1]] for code in chosen])
        for name in LINEAR_MODELS:
            model = build_regressor(name, best_params[name]).fit(train.iloc[rows], target[rows])
            coefficients[name].append(model.named_steps["model"].coef_)
    table = pd.DataFrame(index=train.columns)
    for name in LINEAR_MODELS:
        stacked = np.vstack(coefficients[name])
        table[f"{name}_coef_std"] = stacked.std(axis=0)
        table[f"{name}_coef_mean"] = stacked.mean(axis=0)
    table["lasso_selection_frequency"] = (np.abs(np.vstack(coefficients["lasso"])) > 0).mean(axis=0)
    return table


def residual_figures(name: str, true_values, predicted_values) -> pd.DataFrame:
    """Predicted vs actual, residuals vs predicted (binned mean), residual histogram and RMSE per Tc bin."""
    residuals = true_values - predicted_values
    figure, axes = plotting.new_figure(0.85, columns=2, rows=2, width_scale=1.2)
    limit = max(true_values.max(), predicted_values.max()) * 1.05
    axes[0, 0].scatter(true_values, predicted_values, s=2, alpha=0.3)
    axes[0, 0].plot([0, limit], [0, limit], "k--", linewidth=0.8)
    axes[0, 0].set_xlim(0, limit)
    axes[0, 0].set_ylim(min(0, predicted_values.min()), limit)
    axes[0, 0].set_aspect("equal", adjustable="box")
    axes[0, 0].set_xlabel("Actual Tc (K)")
    axes[0, 0].set_ylabel("Predicted Tc (K)")
    axes[0, 1].scatter(predicted_values, residuals, s=2, alpha=0.3)
    bins = np.linspace(predicted_values.min(), predicted_values.max(), 21)
    centres, means = [], []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (predicted_values >= low) & (predicted_values < high)
        if mask.sum() >= 10:
            centres.append((low + high) / 2)
            means.append(residuals[mask].mean())
    axes[0, 1].plot(centres, means, color="red", label="binned mean")
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    axes[0, 1].set_xlabel("Predicted Tc (K)")
    axes[0, 1].set_ylabel("Residual = actual - predicted (K)")
    axes[0, 1].legend()
    axes[1, 0].hist(residuals, bins=60)
    axes[1, 0].set_xlabel("Residual (K)")
    axes[1, 0].set_ylabel("Val rows")
    labels = ["0-10", "10-30", "30-77", ">77"]
    bin_index = np.digitize(true_values, config.TC_BINS[1:-1])
    bin_rows = [{"model": name, "tc_bin_kelvin": label, "rows": int((bin_index == index).sum()),
                 "rmse": float(np.sqrt(np.mean(residuals[bin_index == index] ** 2))), "mean_residual": float(residuals[bin_index == index].mean())}
                for index, label in enumerate(labels)]
    axes[1, 1].bar(labels, [row["rmse"] for row in bin_rows], color=plotting.model_color(name if name in plotting.MODEL_COLORS else "ols"))
    axes[1, 1].set_xlabel("True Tc bin (K)")
    axes[1, 1].set_ylabel("RMSE (K)")
    plotting.save_figure(figure, QUESTION, f"residuals_{name}")
    return pd.DataFrame(bin_rows)


def largest_residuals(model, validation, validation_target, validation_groups, train_target, train_groups) -> pd.DataFrame:
    """Top-20 absolute Val residuals with formula tags and comparison to Train materials of the same element set."""
    predicted = model.predict(validation)
    residuals = validation_target - predicted
    top = np.argsort(-np.abs(residuals))[:20]
    train_by_elements = pd.DataFrame({"elements": ["-".join(sorted(supercon_data.elements_of(material))) for material in train_groups], "tc": train_target})
    element_stats = train_by_elements.groupby("elements").tc.agg(["size", "median"])
    rows = []
    for position in top:
        material = validation_groups[position]
        elements = supercon_data.elements_of(material)
        same_material = validation_target[validation_groups == material]
        key = "-".join(sorted(elements))
        train_count = int(element_stats.loc[key, "size"]) if key in element_stats.index else 0
        train_median = float(element_stats.loc[key, "median"]) if key in element_stats.index else np.nan
        rows.append({"material": material, "true_tc": validation_target[position], "predicted_tc": predicted[position],
                     "residual": residuals[position], "number_of_elements": validation.iloc[position]["number_of_elements"],
                     "contains_Cu_and_O": {"Cu", "O"} <= elements, "contains_Fe": "Fe" in elements, "contains_Mg_and_B": {"Mg", "B"} <= elements,
                     "contains_H": "H" in elements, "same_material_rows_in_val": len(same_material),
                     "same_material_tc_range_val": float(same_material.max() - same_material.min()),
                     "train_rows_same_element_set": train_count, "train_median_tc_same_element_set": train_median,
                     "train_same_element_set_differs_gt20K": bool(train_count and abs(train_median - validation_target[position]) > 20),
                     "student_comment": ""})
    return pd.DataFrame(rows)


def final_test_evaluation(best_params: dict, metrics: pd.DataFrame, force: bool) -> list[str]:
    """Freeze configs, refit on Train+Val, evaluate once on Test (guarded and logged)."""
    marker = question_directory(QUESTION, "artifacts") / "test_evaluated.json"
    if marker.exists() and not force:
        previous = pd.read_csv(question_directory(QUESTION, "tables") / "test_results.csv")
        print("Final test evaluation already done; reporting stored results (use --force to re-run, it will be logged).")
        return ["- Final test evaluation already done earlier (not re-run); stored results:"] + [
            f"- TEST {row.model}{' (selected)' if row.selected else ''}: MAE {row.mae:.3f} K, RMSE {row.rmse:.3f} K, R2 {row.r2:.3f}" for row in previous.itertuples()]
    splits.final_evaluation_guard(marker, force)
    candidates = metrics[metrics.model != "dummy"]
    selected = candidates.loc[candidates.cv_rmse_mean.idxmin(), "model"]
    frozen = {"best_params": best_params, "selection_metric": "CV RMSE (5-fold GroupKFold on Train)",
              "selection_rule": "lowest CV RMSE among non-dummy models", "selected_model": selected,
              "split_hashes": splits.all_split_hashes()}
    config.REGRESSION_FROZEN.write_text(json.dumps(frozen, indent=2, default=str), encoding="utf-8")
    development, development_target, _ = supercon_data.load_supercon_partition("dev")
    test, test_target, _ = supercon_data.load_supercon_partition("test", allow_test=True)
    rows = []
    for name, params in best_params.items():
        model = build_regressor(name, params).fit(development, development_target)
        rows.append({"model": name, "selected": name == selected, **evaluation.regression_metrics(test_target, model.predict(test))})
    table = pd.DataFrame(rows)
    save_table(table, QUESTION, "test_results")
    marker.write_text(json.dumps({"evaluated": True, "forced": force}), encoding="utf-8")
    return [f"- Frozen selection rule: lowest CV RMSE among non-dummy models -> selected: {selected}"] + [
        f"- TEST {row.model}{' (selected)' if row.selected else ''}: MAE {row.mae:.3f} K, RMSE {row.rmse:.3f} K, R2 {row.r2:.3f}" for row in table.itertuples()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-run the final test evaluation (logged)")
    parser.add_argument("--skip-final", action="store_true", help="development only, no test access")
    add_checkpoint_argument(parser)
    arguments = parser.parse_args()
    set_fresh_run(arguments.fresh)
    frame = supercon_data.load_supercon()
    features = supercon_data.feature_names(frame)
    summary = audit(frame, features)
    make_partitions(frame)
    train, target, groups = supercon_data.load_supercon_partition("train")
    validation, validation_target, validation_groups = supercon_data.load_supercon_partition("val")
    folds = supercon_data.load_regression_folds()
    metadata = splits.split_metadata("supercon")
    summary.append(f"- Partitions (group-aware by material, no overlap asserted): {metadata['sizes']}; "
                   f"materials train/val = {len(set(groups))}/{len(set(validation_groups))}")
    summary += target_distribution(target)
    correlation_lines, ranking = correlation_analysis(train, target)
    summary += correlation_lines
    summary += outlier_report(train, target)
    leakage = checkpoint(QUESTION, "group_leakage_demo", lambda: group_leakage_demo(train, target, groups, folds))
    save_table(leakage, QUESTION, "q3_group_leakage")
    summary += [f"- Group leakage demo RF {row.procedure}: CV RMSE {format_mean_std(row.cv_rmse_mean, row.cv_rmse_std)} K, CV R2 {row.cv_r2_mean:.3f}"
                for row in leakage.itertuples()]

    searches, best_params = tune_all(train, target, folds)
    log_change("Q3 HistGradientBoostingRegressor (optional extra) is included with default hyperparameters (no tuning).")
    log_change("Q3 Lasso uses precompute=True (Gram matrix; same objective, max_iter=100000, tol=1e-4) and a warm-started coefficient path: "
               "without it single fits on the collinear features took up to ~10 min and the first run was interrupted after ~4 h.")
    metrics = metrics_table(searches, train, target, validation, validation_target)
    save_table(metrics, QUESTION, "reg_val_metrics")
    summary += [f"- {row.model} (best {best_params[row.model]}): train RMSE {row.train_rmse:.3f}; CV MAE {format_mean_std(row.cv_mae_mean, row.cv_mae_std)}, "
                f"CV RMSE {format_mean_std(row.cv_rmse_mean, row.cv_rmse_std)}, CV R2 {format_mean_std(row.cv_r2_mean, row.cv_r2_std)}; "
                f"Val MAE {row.val_mae:.3f}, RMSE {row.val_rmse:.3f}, R2 {row.val_r2:.3f} (Kelvin)" for row in metrics.itertuples()]

    top_ten = ranking[: config.POLYNOMIAL_TOP_FEATURES]
    curves = {
        "Decision tree max_depth": checkpoint(QUESTION, "curve_tree_depth", lambda: complexity_curve(
            lambda depth: build_regressor("decision_tree", {"max_depth": depth}), config.TREE_DEPTH_CURVE, train, target, validation, validation_target, folds)),
        "Polynomial degree (top-10 features, Ridge α=1e-3)": checkpoint(QUESTION, "curve_polynomial_degree", lambda: complexity_curve(
            lambda degree: Pipeline([("poly", PolynomialFeatures(degree, include_bias=False)), ("scale", StandardScaler()),
                                     ("model", Ridge(alpha=config.POLYNOMIAL_RIDGE_ALPHA))]),
            config.POLYNOMIAL_DEGREES, train[top_ten], target, validation[top_ten], validation_target, folds)),
    }
    curves["Number of features k (OLS, Train-corr rank)"] = checkpoint(QUESTION, "curve_feature_count", lambda: pd.concat(
        [complexity_curve(lambda _: build_regressor("ols"), [count], train[ranking[:count]], target, validation[ranking[:count]], validation_target, folds)
         for count in config.FEATURE_COUNT_CURVE], ignore_index=True))
    for size_model, size_label in [("ridge", "Ridge"), ("random_forest", "Random forest")]:
        curves[f"Training rows ({size_label}, learning curve)"] = checkpoint(QUESTION, f"learning_curve_{size_model}", lambda: learning_curve_table(
            build_regressor(size_model, best_params[size_model]), train, target, folds, outer_jobs(size_model)))
    for table_name, curve in zip(["curve_tree_depth", "curve_polynomial_degree", "curve_feature_count", "learning_curve_ridge",
                                  "learning_curve_random_forest"], curves.values()):
        save_table(curve, QUESTION, table_name)
    plot_complexity({label: curve for label, curve in curves.items() if "learning" not in label} |
                    {"Training rows (Random forest)": curves["Training rows (Random forest, learning curve)"]})
    figure, axes = plotting.new_figure(0.45, columns=2, width_scale=1.2, sharey=False)
    for axis, label in zip(axes, [label for label in curves if "learning" in label]):
        curve = curves[label]
        axis.plot(curve.complexity, curve.train_rmse_cv_mean, marker="o", markersize=3, label="train")
        axis.plot(curve.complexity, curve.cv_rmse_mean, marker="o", markersize=3, label="CV")
        axis.fill_between(curve.complexity, curve.cv_rmse_mean - curve.cv_rmse_std, curve.cv_rmse_mean + curve.cv_rmse_std, alpha=0.2, color="#ff7f0e")
        axis.set_xlabel(label.replace(", learning curve", ""))
        axis.set_ylabel("RMSE (K)")
    axes[0].legend()
    plotting.save_figure(figure, QUESTION, "learning_curves")
    depth_curve = curves["Decision tree max_depth"]
    summary.append(f"- DT depth curve: CV RMSE minimum at depth {int(depth_curve.loc[depth_curve.cv_rmse_mean.idxmin(), 'complexity'])} "
                   f"({depth_curve.cv_rmse_mean.min():.3f} K); train RMSE at depth 25: {depth_curve.train_rmse_cv_mean.iloc[-1]:.3f} K")
    polynomial = curves["Polynomial degree (top-10 features, Ridge α=1e-3)"]
    summary.append("- Polynomial curve (train/CV/Val RMSE): " + "; ".join(f"deg {int(row.complexity)}: {row.train_rmse_cv_mean:.2f}/{row.cv_rmse_mean:.2f}/{row.val_rmse:.2f}"
                                                                          for row in polynomial.itertuples()))
    features_curve = curves["Number of features k (OLS, Train-corr rank)"]
    summary.append("- Feature-count curve OLS (train/CV/Val RMSE): " + "; ".join(f"k={int(row.complexity)}: {row.train_rmse_cv_mean:.2f}/{row.cv_rmse_mean:.2f}/{row.val_rmse:.2f}"
                                                                                for row in features_curve.itertuples()))

    summary += regularization_curves(searches)
    ridge_paths, lasso_paths, lasso_warnings = checkpoint(QUESTION, "coefficient_paths", lambda: coefficient_paths(train, target, features))
    best_alphas = {name: best_params[name]["model__alpha"] for name in ["ridge", "lasso"]}
    plot_coefficient_paths(ridge_paths, lasso_paths, best_alphas)
    save_table(lasso_paths.abs().gt(0).sum(axis=1).rename("nonzero").rename_axis("alpha").reset_index(), QUESTION, "lasso_nonzero_vs_alpha")
    coefficients = checkpoint(QUESTION, "standardized_coefficients", lambda: standardized_coefficients(train, target, best_params))
    top_twenty = coefficients.ols.abs().sort_values(ascending=False).head(20).index
    save_table(coefficients.loc[top_twenty].reset_index(names="feature"), QUESTION, "coef_compare")
    family_rows = coefficients[[any(column.endswith(family) for family in FAMILIES) for column in coefficients.index]]
    save_table(family_rows.reset_index(names="feature"), QUESTION, "coef_compare_families")
    stability = checkpoint(QUESTION, "coefficient_stability", lambda: coefficient_stability(train, target, groups, best_params))
    save_table(stability.reset_index(names="feature"), QUESTION, "coef_stability")
    family = [column for column in features if column.endswith("atomic_mass")]
    figure, axis = plotting.new_figure(0.6)
    positions = np.arange(len(family))
    for offset, name in enumerate(["ols", "ridge", "lasso"]):
        axis.bar(positions + (offset - 1) * 0.27, stability.loc[family, f"{name}_coef_std"], 0.27, label=name.upper() if name == "ols" else name.capitalize(),
                 color=plotting.model_color(name))
    axis.set_xticks(positions, [column.replace("_atomic_mass", "") for column in family], rotation=45, ha="right")
    axis.set_yscale("log")
    axis.set_ylabel("Bootstrap std of std. coefficient (log)")
    axis.set_xlabel("atomic_mass family feature")
    axis.legend()
    plotting.save_figure(figure, QUESTION, "coef_stability_family")
    summary += [f"- Lasso ConvergenceWarnings over the alpha path (full Train): {lasso_warnings}",
                f"- Non-zero coefficients: OLS {int((coefficients.ols.abs() > 0).sum())}, Ridge {int((coefficients.ridge.abs() > 0).sum())}, "
                f"Lasso(best) {int((coefficients.lasso.abs() > 0).sum())} of {len(features)}",
                f"- atomic_mass family coefficient std (30 group bootstraps) OLS mean {stability.loc[family, 'ols_coef_std'].mean():.3f}, "
                f"Ridge mean {stability.loc[family, 'ridge_coef_std'].mean():.3f}, Lasso mean {stability.loc[family, 'lasso_coef_std'].mean():.3f}",
                f"- Lasso features selected in 100% of bootstraps: {int((stability.lasso_selection_frequency == 1).sum())}; never selected: {int((stability.lasso_selection_frequency == 0).sum())}"]

    linear_best = metrics[metrics.model.isin(LINEAR_MODELS)].sort_values("cv_rmse_mean").model.iloc[0]
    nonlinear_best = metrics[metrics.model.isin(NONLINEAR_MODELS)].sort_values("cv_rmse_mean").model.iloc[0]
    bins = pd.concat([residual_figures(name, validation_target, searches[name]["model"].predict(validation)) for name in [linear_best, nonlinear_best]])
    save_table(bins, QUESTION, "rmse_by_tc_bin")
    summary.append(f"- Best linear (CV): {linear_best}; best nonlinear (CV): {nonlinear_best}")
    summary += [f"- Val RMSE by true-Tc bin {row.model} {row.tc_bin_kelvin} K: {row.rmse:.2f} (n={row.rows}, mean residual {row.mean_residual:.2f})" for row in bins.itertuples()]
    residual_table = largest_residuals(searches[nonlinear_best]["model"], validation, validation_target, validation_groups, target, groups)
    residual_table.to_csv(question_directory(QUESTION, "tables") / "largest_residuals_val.csv", index=False)
    summary.append(f"- Top-20 Val residuals ({nonlinear_best}): cuprate-like {int(residual_table.contains_Cu_and_O.sum())}, Fe {int(residual_table.contains_Fe.sum())}, "
                   f"MgB {int(residual_table.contains_Mg_and_B.sum())}, H {int(residual_table.contains_H.sum())}, "
                   f"Train same-element-set median differs > 20 K: {int(residual_table.train_same_element_set_differs_gt20K.sum())}")
    logged = TransformedTargetRegressor(regressor=build_regressor(linear_best, best_params[linear_best]), func=np.log1p, inverse_func=np.expm1)
    log_scores = checkpoint(QUESTION, "log_target_cv", lambda: cross_validate(logged, train, target, cv=folds, scoring=config.REGRESSION_SCORING,
                                                                               n_jobs=config.N_JOBS))
    log_validation = evaluation.regression_metrics(validation_target, logged.fit(train, target).predict(validation))
    summary.append(f"- log1p-target {linear_best} (metrics in K): CV RMSE {-log_scores['test_rmse'].mean():.3f}, Val MAE {log_validation['mae']:.3f}, "
                   f"RMSE {log_validation['rmse']:.3f}, R2 {log_validation['r2']:.3f}")
    save_json({"best_params": best_params, "best_linear": linear_best, "best_nonlinear": nonlinear_best}, QUESTION, "best_configs")
    if not arguments.skip_final:
        summary += final_test_evaluation(best_params, metrics, arguments.force)
    summary.append("- TODO(student): interpret")
    update_summary(QUESTION, summary)
    print("\n".join(summary))


if __name__ == "__main__":
    with runtime_logger("q3_regression.py"):
        main()
