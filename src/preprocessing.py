"""Unfitted ColumnTransformer factories per model family; all accept NaN in any column."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

import config

MISSING = "missing"


def cell_to_text(cell):
    """Return NaN unchanged, integral floats as '80' (not '80.0'), anything else as str."""
    if pd.isna(cell):
        return np.nan
    if isinstance(cell, (float, np.floating)) and float(cell).is_integer():
        return str(int(cell))
    return str(cell)


def cast_to_text(values):
    """Cast every cell to text and keep NaN as NaN (so it can be imputed as 'missing')."""
    frame = pd.DataFrame(values)
    return frame.apply(lambda column: column.map(cell_to_text)).astype(object)


def cast_to_float(values):
    """Cast numeric columns to float (a fully-NaN column may arrive as object)."""
    return pd.DataFrame(values).astype(float)


def column_groups(columns: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split the given feature columns into nominal, ordinal and numeric lists."""
    nominal = [column for column in columns if column in config.NOMINAL_COLUMNS]
    ordinal = [column for column in columns if column in config.ORDINAL_COLUMNS]
    numeric = [column for column in columns if column in config.NUMERIC_COLUMNS]
    return nominal, ordinal, numeric


def text_imputer() -> list:
    """Steps that turn any column into text with NaN replaced by 'missing'."""
    return [("to_text", FunctionTransformer(cast_to_text, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING))]


def numeric_pipeline(scale: bool) -> Pipeline:
    """Median imputation, optionally followed by standard scaling."""
    steps = [("to_float", FunctionTransformer(cast_to_float, feature_names_out="one-to-one")),
             ("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def onehot_pipeline() -> Pipeline:
    """Constant 'missing' imputation, then one-hot encoding that ignores unknown categories."""
    return Pipeline(text_imputer() + [("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])


def make_onehot_preprocessor(columns: list[str]) -> ColumnTransformer:
    """LR/kNN: one-hot for all categorical columns, median + scaling for numeric columns."""
    nominal, ordinal, numeric = column_groups(columns)
    return ColumnTransformer([("categorical", onehot_pipeline(), nominal + ordinal),
                              ("numeric", numeric_pipeline(scale=True), numeric)])


def make_ordinal_numeric_preprocessor(columns: list[str]) -> ColumnTransformer:
    """LR/kNN alternative: ordinal columns as integer ranks (median-imputed, scaled), nominal one-hot."""
    nominal, ordinal, numeric = column_groups(columns)
    rank_encoder = OrdinalEncoder(categories=[config.ORDINAL_ORDERS[column] for column in ordinal],
                                  handle_unknown="use_encoded_value", unknown_value=np.nan,
                                  encoded_missing_value=np.nan)
    ranks = Pipeline([("to_text", FunctionTransformer(cast_to_text, feature_names_out="one-to-one")),
                      ("rank", rank_encoder), ("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([("nominal", onehot_pipeline(), nominal), ("ordinal", ranks, ordinal),
                              ("numeric", numeric_pipeline(scale=True), numeric)])


def make_tree_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Trees: integer codes per column, unknown/missing -> -1, ordinal columns keep true order."""
    nominal, ordinal, numeric = column_groups(columns)
    # Scaling is irrelevant for trees: splits are thresholds on one feature, invariant to monotone rescaling.
    nominal_codes = Pipeline(text_imputer() + [("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    ordinal_codes = Pipeline(text_imputer() + [("encode", OrdinalEncoder(
        categories=[config.ORDINAL_ORDERS[column] for column in ordinal], handle_unknown="use_encoded_value", unknown_value=-1))])
    return ColumnTransformer([("nominal", nominal_codes, nominal), ("ordinal", ordinal_codes, ordinal),
                              ("numeric", numeric_pipeline(scale=False), numeric)])


class TrainingCategoryEncoder(BaseEstimator, TransformerMixin):
    """Codes each column with categories seen in training plus 'missing'; unseen values get a reserved code."""

    def fit(self, values, target=None):
        frame = pd.DataFrame(values)
        self.categories_ = [sorted(set(frame[column].astype(str)) | {MISSING}) for column in frame.columns]
        self.reserved_codes_ = [len(categories) for categories in self.categories_]
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, values):
        frame = pd.DataFrame(values)
        encoded = np.empty(frame.shape, dtype=np.int64)
        for position, column in enumerate(frame.columns):
            lookup = {category: code for code, category in enumerate(self.categories_[position])}
            encoded[:, position] = frame[column].astype(str).map(lookup).fillna(self.reserved_codes_[position]).to_numpy()
        return encoded

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_nb_categorical_preprocessor(columns: list[str]) -> ColumnTransformer:
    """CategoricalNB: every column (also temperature and binaries) as a category code."""
    return ColumnTransformer([("categorical", Pipeline(text_imputer() + [("encode", TrainingCategoryEncoder())]), list(columns))])


def nb_min_categories(train_features: pd.DataFrame) -> list[int]:
    """Per-column category count for CategoricalNB: training values + 'missing' + reserved unseen code."""
    return [int(train_features[column].nunique(dropna=True)) + 2 for column in train_features.columns]


def make_nb_bernoulli_preprocessor(columns: list[str]) -> ColumnTransformer:
    """BernoulliNB: one-hot of every column, including numeric/binary ones."""
    return ColumnTransformer([("all", onehot_pipeline(), list(columns))])


class Representation(BaseEstimator, TransformerMixin):
    """Selects a representation by name so it can be tuned as a grid-search parameter."""

    def __init__(self, name: str = "onehot", columns: list[str] | None = None):
        self.name = name
        self.columns = columns

    def fit(self, values, target=None):
        self.transformer_ = REPRESENTATIONS[self.name](self.columns).fit(values, target)
        self.n_features_in_ = len(self.columns)
        return self

    def transform(self, values):
        return self.transformer_.transform(values)

    def get_feature_names_out(self, input_features=None):
        return self.transformer_.get_feature_names_out()


REPRESENTATIONS = {"onehot": make_onehot_preprocessor, "ordinal_numeric": make_ordinal_numeric_preprocessor,
                   "tree": make_tree_preprocessor, "nb_categorical": make_nb_categorical_preprocessor,
                   "nb_bernoulli": make_nb_bernoulli_preprocessor}
