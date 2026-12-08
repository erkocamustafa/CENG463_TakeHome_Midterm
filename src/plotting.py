"""Consistent figure style; saves every figure as vector PDF and 200-dpi PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reporting import question_directory

FIGURE_WIDTH_INCHES = 4.7
MODEL_COLORS = {
    "dummy": "#7f7f7f",
    "logistic_regression": "#1f77b4",
    "naive_bayes": "#ff7f0e",
    "knn": "#2ca02c",
    "decision_tree": "#8c564b",
    "random_forest": "#d62728",
    "adaboost": "#9467bd",
    "gradient_boosting": "#e377c2",
    "ols": "#17becf",
    "ridge": "#1f77b4",
    "lasso": "#ff7f0e",
    "random_forest_regressor": "#d62728",
    "decision_tree_regressor": "#8c564b",
}
MODEL_LABELS = {
    "dummy": "Dummy",
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "knn": "k-NN",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
}

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})


def new_figure(height_ratio: float = 0.7, columns: int = 1, rows: int = 1, width_scale: float = 1.0, **keywords):
    """Create a figure sized for an LNCS text width."""
    width = FIGURE_WIDTH_INCHES * width_scale
    return plt.subplots(rows, columns, figsize=(width, width * height_ratio), **keywords)


def save_figure(figure, question: str, name: str) -> None:
    """Save as PDF and PNG in results/<question>/figures/ and close it."""
    directory = question_directory(question, "figures")
    figure.tight_layout()
    figure.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(directory / f"{name}.png", dpi=200)
    plt.close(figure)


def model_color(name: str) -> str:
    """Return the fixed colour for a model name."""
    return MODEL_COLORS.get(name, "#000000")
