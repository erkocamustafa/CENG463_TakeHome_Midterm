"""Coupon dataset: loading, type cleaning, pseudo-respondent id, partition access."""
import hashlib
import json

import numpy as np
import pandas as pd

import config
import splits

MISSING_TOKEN = "<NA>"


def load_raw_coupon() -> pd.DataFrame:
    """Read the raw CSV with empty strings as NaN, strip whitespace and fix the 'passanger' typo."""
    frame = pd.read_csv(config.COUPON_CSV, na_values=[""], keep_default_na=False)
    frame = frame.rename(columns={"passanger": "passenger"})
    for column in frame.select_dtypes(include="object").columns:
        frame[column] = frame[column].str.strip().replace("", np.nan)
    validate_ordinal_categories(frame)
    return frame


def validate_ordinal_categories(frame: pd.DataFrame) -> None:
    """Raise if any ordinal column holds a value outside its declared order."""
    problems = {}
    for column, order in config.ORDINAL_ORDERS.items():
        unknown = sorted(set(frame[column].dropna().unique()) - set(order))
        if unknown:
            problems[column] = unknown
    if problems:
        raise ValueError(f"Undeclared ordinal categories: {problems}")


def respondent_identifier(frame: pd.DataFrame) -> pd.Series:
    """Hash the personal columns (NaN as its own value) into a pseudo-respondent id."""
    personal = frame[config.RESPONDENT_COLUMNS].astype(object).where(frame[config.RESPONDENT_COLUMNS].notna(), MISSING_TOKEN)
    joined = personal.astype(str).agg("|".join, axis=1)
    return joined.map(lambda text: "R" + hashlib.md5(text.encode()).hexdigest()[:10])


def load_clean_coupon() -> tuple[pd.DataFrame, int]:
    """Return the deduplicated frame (with respondent_id) and the number of removed exact duplicates."""
    frame = load_raw_coupon()
    duplicate_mask = frame.duplicated(keep="first")
    clean = frame.loc[~duplicate_mask].reset_index(drop=True)
    clean["respondent_id"] = respondent_identifier(clean)
    return clean, int(duplicate_mask.sum())


def audit_decisions() -> dict:
    """Load the audit decisions written by Q1."""
    path = config.RESULTS / "q1" / "artifacts" / "audit_decisions.json"
    return json.loads(path.read_text(encoding="utf-8"))


def feature_columns(dropped: list[str] | None = None) -> list[str]:
    """Return all feature columns in a fixed order, minus the dropped ones."""
    dropped = audit_decisions()["dropped_columns"] if dropped is None else dropped
    all_columns = config.NOMINAL_COLUMNS + config.ORDINAL_COLUMNS + config.NUMERIC_COLUMNS
    return [column for column in all_columns if column not in dropped]


def load_coupon_partition(part: str, allow_test: bool = False) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return X (feature columns only), y and respondent groups for train/val/dev/test."""
    frame, _ = load_clean_coupon()
    indices = splits.load_split("coupon", part, allow_test=allow_test)
    rows = frame.iloc[indices].reset_index(drop=True)
    return rows[feature_columns()], rows[config.TARGET].to_numpy(), rows["respondent_id"].to_numpy()


def load_tuning_folds() -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the saved 5 group-aware folds as positions inside the Train partition."""
    return splits.load_folds("coupon_tuning_folds")
