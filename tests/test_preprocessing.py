import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline

import config
import preprocessing
from coupon_data import feature_columns, load_clean_coupon

DROPPED = ["car", "toCoupon_GEQ5min", "direction_opp"]


@pytest.fixture(scope="module")
def train_and_validation():
    frame, _ = load_clean_coupon()
    columns = feature_columns(DROPPED)
    train = frame.iloc[:2000][columns].reset_index(drop=True)
    validation = frame.iloc[2000:2300][columns].reset_index(drop=True).astype(object)
    validation.loc[0, "occupation"] = "Astronaut"
    validation.loc[1, "income"] = "Unseen income bracket"
    validation.loc[2, "temperature"] = 999
    for position, column in enumerate(columns):
        validation.loc[3 + position, column] = np.nan
    return train, frame.iloc[:2000][config.TARGET].to_numpy(), validation, columns


@pytest.mark.parametrize("name", list(preprocessing.REPRESENTATIONS))
def test_fit_on_train_transform_validation(name, train_and_validation):
    train, _, validation, columns = train_and_validation
    transformer = preprocessing.REPRESENTATIONS[name](columns)
    train_output = transformer.fit_transform(train)
    validation_output = transformer.transform(validation)
    assert train_output.shape[1] == validation_output.shape[1]
    assert validation_output.shape[0] == len(validation)
    assert not np.isnan(np.asarray(validation_output, dtype=float)).any()


@pytest.mark.parametrize("name", list(preprocessing.REPRESENTATIONS))
def test_not_fitted_before_fit(name, train_and_validation):
    _, _, validation, columns = train_and_validation
    with pytest.raises(NotFittedError):
        preprocessing.REPRESENTATIONS[name](columns).transform(validation)


def test_fully_missing_validation_column(train_and_validation):
    train, _, validation, columns = train_and_validation
    validation = validation.copy()
    validation["temperature"] = np.nan
    validation["coupon"] = np.nan
    for name, factory in preprocessing.REPRESENTATIONS.items():
        output = factory(columns).fit(train).transform(validation)
        assert not np.isnan(np.asarray(output, dtype=float)).any(), name


def test_categorical_naive_bayes_unseen_category(train_and_validation):
    train, labels, validation, columns = train_and_validation
    model = Pipeline([("preprocess", preprocessing.make_nb_categorical_preprocessor(columns)),
                      ("model", CategoricalNB(min_categories=preprocessing.nb_min_categories(train)))])
    model.fit(train, labels)
    probabilities = model.predict_proba(validation.iloc[:3])
    assert probabilities.shape == (3, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_integral_float_maps_to_same_category():
    assert preprocessing.cell_to_text(80.0) == preprocessing.cell_to_text(80) == "80"
    assert pd.isna(preprocessing.cell_to_text(np.nan))
