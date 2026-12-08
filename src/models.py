"""Classifier pipelines built from JSON-serialisable specs, and their tuning grids."""
import itertools

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config
from preprocessing import Representation, nb_min_categories


def base_estimator(name: str, variant: str | None, train_features):
    """Return (representation name, unfitted estimator) for a model name."""
    if name == "dummy":
        return "onehot", DummyClassifier(strategy=variant or "most_frequent", random_state=config.SEED)
    if name == "logistic_regression":
        return "onehot", LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000)
    if name == "naive_bayes":
        if variant == "categorical":
            return "nb_categorical", CategoricalNB(min_categories=nb_min_categories(train_features))
        return "nb_bernoulli", BernoulliNB()
    if name == "knn":
        return "onehot", KNeighborsClassifier(n_jobs=1)
    if name == "decision_tree":
        return "tree", DecisionTreeClassifier(random_state=config.SEED)
    if name == "random_forest":
        return "tree", RandomForestClassifier(random_state=config.SEED, n_jobs=config.N_JOBS, bootstrap=True)
    if name == "adaboost":
        return "tree", AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=config.SEED), random_state=config.SEED)
    if name == "gradient_boosting":
        return "tree", GradientBoostingClassifier(random_state=config.SEED)
    raise ValueError(name)


def build_model(spec: dict, train_features) -> Pipeline:
    """Build an unfitted Pipeline(preprocess, model) from {'name', 'variant', 'params'}."""
    representation, estimator = base_estimator(spec["name"], spec.get("variant"), train_features)
    pipeline = Pipeline([("preprocess", Representation(representation, list(train_features.columns))), ("model", estimator)])
    return pipeline.set_params(**spec.get("params", {}))


def pipeline_grid(name: str) -> dict:
    """Translate a config grid to pipeline parameter names."""
    if name == "logistic_regression":
        grid = config.LOGISTIC_GRID
        return {"preprocess__name": grid["representation"], "model__C": grid["C"], "model__class_weight": grid["class_weight"]}
    if name == "naive_bayes":
        return {"model__alpha": config.NAIVE_BAYES_GRID["alpha"], "model__fit_prior": config.NAIVE_BAYES_GRID["fit_prior"]}
    if name == "knn":
        grid = config.KNN_GRID
        return {"preprocess__name": grid["representation"], "model__n_neighbors": grid["n_neighbors"],
                "model__weights": grid["weights"], "model__metric": grid["metric"]}
    if name == "decision_tree":
        return {f"model__{key}": values for key, values in config.DECISION_TREE_GRID.items()}
    if name == "random_forest":
        return {f"model__{key}": values for key, values in config.RANDOM_FOREST_GRID.items()}
    if name == "adaboost":
        grid = config.ADABOOST_GRID
        return {"model__estimator__max_depth": grid["estimator_depth"], "model__n_estimators": grid["n_estimators"],
                "model__learning_rate": grid["learning_rate"]}
    if name == "gradient_boosting":
        return {f"model__{key}": values for key, values in config.GRADIENT_BOOSTING_GRID.items()}
    raise ValueError(name)


def grid_size(grid: dict) -> int:
    """Number of configurations in a grid."""
    return len(list(itertools.product(*grid.values())))
