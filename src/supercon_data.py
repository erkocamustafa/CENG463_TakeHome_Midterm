"""Superconductivity dataset: loading, row alignment check, material group id, partition access."""
import re

import numpy as np
import pandas as pd

import config
import splits


def load_supercon() -> pd.DataFrame:
    """Return the 81 features + critical_temp, with 'material' attached as a group id (never a feature)."""
    features = pd.read_csv(config.SUPERCON_TRAIN_CSV)
    composition = pd.read_csv(config.SUPERCON_UNIQUE_CSV)
    assert len(features) == len(composition), "Row counts differ"
    assert np.array_equal(features[config.REGRESSION_TARGET].to_numpy(), composition[config.REGRESSION_TARGET].to_numpy()), "Rows are not aligned"
    return features.assign(material=composition["material"].to_numpy())


def feature_names(frame: pd.DataFrame) -> list[str]:
    """All columns except the target and the group id."""
    return [column for column in frame.columns if column not in (config.REGRESSION_TARGET, "material")]


def elements_of(formula: str) -> set[str]:
    """Chemical element symbols in a formula string."""
    return set(re.findall(r"[A-Z][a-z]?", formula))


def load_supercon_partition(part: str, allow_test: bool = False) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return X, y (Kelvin) and material groups for train/val/dev/test."""
    frame = load_supercon()
    rows = frame.iloc[splits.load_split("supercon", part, allow_test=allow_test)].reset_index(drop=True)
    return rows[feature_names(frame)], rows[config.REGRESSION_TARGET].to_numpy(), rows["material"].to_numpy()


def load_regression_folds() -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the saved 5 GroupKFold folds (positions inside Train)."""
    return splits.load_folds("supercon_tuning_folds")
