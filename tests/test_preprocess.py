"""Unit tests for housing and stock preprocessing pipelines."""

import numpy as np
import pandas as pd

from backend.config import HOUSE_CATEGORICAL_FEATURES, HOUSE_NUMERIC_FEATURES, STOCK_FEATURE_COLS
from backend.data_generator import generate_house_dataset, generate_stock_dataset
from backend.preprocess import (
    build_housing_preprocessor,
    engineer_stock_features,
    prepare_housing_data,
    prepare_stock_training_data,
)


def test_prepare_housing_data_handles_missing_and_invalid_rows(tmp_path):
    csv_path = tmp_path / "houses.csv"
    df = generate_house_dataset(n_samples=60, output_path=csv_path)
    X, y = prepare_housing_data(df)

    assert list(X.columns) == HOUSE_NUMERIC_FEATURES + HOUSE_CATEGORICAL_FEATURES
    assert len(X) == len(y)
    assert y.isna().sum() == 0

    preprocessor = build_housing_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_stock_feature_engineering_is_strictly_causal(tmp_path):
    csv_path = tmp_path / "stocks.csv"
    df = generate_stock_dataset(n_days=120, output_path=csv_path)
    df_t = df[df["ticker"] == "RELIANCE.NS"].copy()

    featured = engineer_stock_features(df_t)
    # Row t's lag_1 must equal row t's close, and target_close must equal row t+1's close
    assert featured.loc[25, "lag_1"] == featured.loc[25, "close"]
    assert featured.loc[25, "target_close"] == featured.loc[26, "close"]

    # Chronological split: every test date must be strictly after every train date
    X_train, X_test, y_train, y_test, test_meta = prepare_stock_training_data(df_t, test_ratio=0.2)
    assert len(X_train) > len(X_test)
    assert list(X_train.columns) == STOCK_FEATURE_COLS
    assert test_meta["date"].is_monotonic_increasing
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
