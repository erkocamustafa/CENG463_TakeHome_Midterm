"""Central configuration: seed, paths, column groups, grids, MCDA settings."""
import os
from pathlib import Path

SEED = 42
# Random stream offsets used with numpy.random.default_rng(SEED + offset)
RNG_OFFSET_SPLIT_COMPARISON = 100
RNG_OFFSET_NOISE_COLUMNS = 200
RNG_OFFSET_IMBALANCE_SUBSAMPLE = 300
RNG_OFFSET_ERROR_SAMPLE = 400
RNG_OFFSET_REGRESSION_BOOTSTRAP = 500
RNG_OFFSET_TREE_SAMPLE = 600
RNG_OFFSET_IMPORTANCE_DEMO = 700
RNG_OFFSET_CORRUPTION = 800
RNG_OFFSET_BOOTSTRAP = 900
RNG_OFFSET_MCDA = 1000
RNG_OFFSET_GROUP_PERMUTATION = 1100

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_SPLITS = PROJECT_ROOT / "data" / "splits"
RESULTS = Path(os.environ.get("CENG463_RESULTS", PROJECT_ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
COUPON_CSV = DATA_RAW / "coupon" / "in-vehicle-coupon-recommendation.csv"
SUPERCON_TRAIN_CSV = DATA_RAW / "superconductivity" / "train.csv"
SUPERCON_UNIQUE_CSV = DATA_RAW / "superconductivity" / "unique_m.csv"
SUMMARY_FILE = RESULTS / "summary_for_report.md"
CHANGES_FILE = RESULTS / "CHANGES.md"
RUNTIME_FILE = RESULTS / "runtime.csv"
TEST_ACCESS_LOG = RESULTS / "TEST_ACCESS_LOG.txt"
CLASSIFICATION_FROZEN = RESULTS / "q5" / "artifacts" / "frozen_configs.json"
REGRESSION_FROZEN = RESULTS / "q3" / "artifacts" / "frozen_configs.json"

DATASET_URLS = {
    "coupon": "https://archive.ics.uci.edu/static/public/603/in+vehicle+coupon+recommendation.zip",
    "superconductivity": "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
}

N_JOBS = -1

# ---------- Coupon dataset ----------
TARGET = "Y"
NOMINAL_COLUMNS = ["destination", "passenger", "weather", "coupon", "gender", "maritalStatus", "occupation", "car"]
FREQUENCY_ORDER = ["never", "less1", "1~3", "4~8", "gt8"]
ORDINAL_ORDERS = {
    "time": ["7AM", "10AM", "2PM", "6PM", "10PM"],
    "expiration": ["2h", "1d"],
    "age": ["below21", "21", "26", "31", "36", "41", "46", "50plus"],
    "education": [
        "Some High School",
        "High School Graduate",
        "Some college - no degree",
        "Associates degree",
        "Bachelors degree",
        "Graduate degree (Masters or Doctorate)",
    ],
    "income": [
        "Less than $12500",
        "$12500 - $24999",
        "$25000 - $37499",
        "$37500 - $49999",
        "$50000 - $62499",
        "$62500 - $74999",
        "$75000 - $87499",
        "$87500 - $99999",
        "$100000 or More",
    ],
    "Bar": FREQUENCY_ORDER,
    "CoffeeHouse": FREQUENCY_ORDER,
    "CarryAway": FREQUENCY_ORDER,
    "RestaurantLessThan20": FREQUENCY_ORDER,
    "Restaurant20To50": FREQUENCY_ORDER,
}
ORDINAL_COLUMNS = list(ORDINAL_ORDERS)
NUMERIC_COLUMNS = ["temperature", "has_children", "toCoupon_GEQ5min", "toCoupon_GEQ15min",
                   "toCoupon_GEQ25min", "direction_same", "direction_opp"]
RESPONDENT_COLUMNS = ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income",
                      "car", "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]
GROUP_MIN_COUNT = 100
GROUP_MAX_SHARE = 0.05
CLASS_NAMES = ["reject", "accept"]

# ---------- Q1 ----------
SPLIT_COMPARISON_SEEDS = 200
STRESS_SAMPLE_SIZES = [200, 500, 1000, 5000]
LEAKAGE_REPEAT_SEEDS = 5
NOISE_COLUMN_COUNT = 1000
SELECT_K_BEST = 20

# ---------- Q2 ----------
CLASSIFICATION_SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc",
                          "balanced_accuracy": "balanced_accuracy"}
LOGISTIC_GRID = {
    "representation": ["onehot", "ordinal_numeric"],
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "class_weight": [None, "balanced"],
}
NAIVE_BAYES_GRID = {
    "variant": ["categorical", "bernoulli"],
    "alpha": [0.01, 0.1, 0.5, 1, 2, 5, 10],
    "fit_prior": [True, False],
}
KNN_GRID = {
    "representation": ["onehot", "ordinal_numeric"],
    "n_neighbors": [3, 5, 11, 21, 31, 51, 75, 101],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"],
}
THRESHOLD_GRID_START, THRESHOLD_GRID_STOP, THRESHOLD_GRID_STEP = 0.05, 0.95, 0.01
IMBALANCE_CLASS0_SHARES = ["original", 0.30, 0.20, 0.10, 0.05]
ERROR_SAMPLE_SIZE = 15
ERROR_BREAKDOWN_COLUMNS = ["coupon", "destination", "passenger", "time", "expiration", "weather", "income"]

# ---------- Q3 ----------
REGRESSION_TARGET = "critical_temp"
REGRESSION_SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
REGRESSION_TREE_GRID = {"max_depth": [2, 4, 6, 8, 10, 12, 15, 20, None], "min_samples_leaf": [1, 5, 20]}
REGRESSION_FOREST_GRID = {"max_features": [0.33, 0.5, 1.0], "min_samples_leaf": [1, 3]}
REGRESSION_FOREST_TREES = 300
RIDGE_ALPHA_COUNT, RIDGE_ALPHA_LOG_RANGE = 33, (-4, 4)
LASSO_ALPHA_COUNT, LASSO_ALPHA_LOG_RANGE = 26, (-4, 1)
POLYNOMIAL_DEGREES = [1, 2, 3, 4]
POLYNOMIAL_RIDGE_ALPHA = 1e-3
POLYNOMIAL_TOP_FEATURES = 10
FEATURE_COUNT_CURVE = [1, 2, 5, 10, 20, 40, 81]
TREE_DEPTH_CURVE = list(range(1, 26))
REGRESSION_BOOTSTRAP_RESAMPLES = 30
HIGH_TC_KELVIN = 77
TC_BINS = [0, 10, 30, 77, float("inf")]

# ---------- Q4 ----------
DECISION_TREE_GRID = {
    "criterion": ["gini", "entropy", "log_loss"],
    "max_depth": [2, 3, 4, 5, 7, 10, 15, 20, None],
    "min_samples_leaf": [1, 5, 10, 20, 50, 100],
    "ccp_alpha": [0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2],
}
RANDOM_FOREST_GRID = {
    "n_estimators": [100, 300, 600],
    "max_depth": [None, 8, 15, 25],
    "max_features": ["sqrt", "log2", 0.5, 1.0],
}
FOREST_SIZE_CURVE = [1, 5, 10, 25, 50, 100, 200, 400, 600]
ADABOOST_GRID = {
    "estimator_depth": [1, 2],
    "n_estimators": [50, 100, 200, 400, 800],
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
}
GRADIENT_BOOSTING_GRID = {
    "n_estimators": [100, 200, 400, 800],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [2, 3, 4],
    "subsample": [1.0, 0.8],
}
PERMUTATION_REPEATS = 20
FIT_TIME_RUNS = 3
INFERENCE_TIME_RUNS = 5
TIMING_N_JOBS = 1

# ---------- Q5 ----------
CANDIDATE_MODELS = ["logistic_regression", "naive_bayes", "knn", "decision_tree", "random_forest",
                    "adaboost", "gradient_boosting"]
LINEAR_PROBABILISTIC_MODELS = ["logistic_regression", "naive_bayes"]
ENSEMBLE_MODELS = ["random_forest", "adaboost", "gradient_boosting"]
REPEATED_CV_REPEATS = 3
CORRUPTION_SEVERITIES = [0.0, 0.1, 0.2, 0.3, 0.5]
CORRUPTION_REPEATS = 5
BOOTSTRAP_RESAMPLES = 10_000
MCDA_DIRICHLET_DRAWS = 10_000
MCDA_DIRICHLET_CONCENTRATION = 20
MCDA_WEIGHT_FACTORS = [0.5, 0.75, 1.25, 1.5, 2.0]
# PLACEHOLDER rubric scores and weights: student must review and justify.
MCDA_INTERPRETABILITY = {"logistic_regression": 5, "decision_tree": 5, "naive_bayes": 4, "knn": 2,
                         "random_forest": 2, "adaboost": 2, "gradient_boosting": 2}
MCDA_SIMPLICITY = {"logistic_regression": 5, "naive_bayes": 5, "decision_tree": 5, "knn": 4,
                   "random_forest": 3, "adaboost": 3, "gradient_boosting": 2}
MCDA_WEIGHTS = {"predictive": 0.40, "robustness": 0.20, "interpretability": 0.15, "training_cost": 0.05,
                "inference_cost": 0.10, "simplicity": 0.10}
DECISION_THRESHOLD = 0.5
STUDENT_ID = "300201052"
