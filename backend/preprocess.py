"""Preprocessing pipelines for housing tabular data and stock time-series data."""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.config import (
    HOUSE_CATEGORICAL_FEATURES,
    HOUSE_NUMERIC_FEATURES,
    HOUSE_TARGET,
    STOCK_FEATURE_COLS,
    STOCK_TARGET,
)


def build_housing_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for housing features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, HOUSE_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, HOUSE_CATEGORICAL_FEATURES),
        ]
    )


def prepare_housing_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Clean raw housing DataFrame and return feature matrix X and target y."""
    cleaned = df.dropna(subset=[HOUSE_TARGET]).copy()
    cleaned = cleaned[cleaned["area_sqft"] > 0]
    X = cleaned[HOUSE_NUMERIC_FEATURES + HOUSE_CATEGORICAL_FEATURES].copy()
    y = cleaned[HOUSE_TARGET].astype(float).copy()
    return X, y


def engineer_stock_features(df_ticker: pd.DataFrame) -> pd.DataFrame:
    """
    Build strictly causal (no future leakage) lag, moving-average, and volatility features
    for a single ticker sorted chronologically.

    Each row at index t uses only information up to and including day t to predict
    the closing price at day t + 1 (`target_close`).
    """
    df = df_ticker.sort_values("date").reset_index(drop=True).copy()
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    df["lag_1"] = close
    df["lag_2"] = close.shift(1)
    df["lag_3"] = close.shift(2)
    df["lag_5"] = close.shift(4)

    df["ma_5"] = close.rolling(window=5, min_periods=5).mean()
    df["ma_10"] = close.rolling(window=10, min_periods=10).mean()
    df["ma_20"] = close.rolling(window=20, min_periods=20).mean()

    daily_ret = close.pct_change()
    df["return_1d"] = daily_ret
    df["volatility_10"] = daily_ret.rolling(window=10, min_periods=10).std()

    vol_ma_10 = volume.rolling(window=10, min_periods=10).mean().replace(0.0, np.nan)
    df["volume_ratio"] = volume / vol_ma_10

    # Target is next trading session's close
    df[STOCK_TARGET] = close.shift(-1)
    return df


def prepare_stock_training_data(
    df_ticker: pd.DataFrame,
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Engineer features and perform a chronological train/test split without leakage.

    Returns (X_train, X_test, y_train, y_test, test_meta_df).
    """
    featured = engineer_stock_features(df_ticker)
    valid = featured.dropna(subset=STOCK_FEATURE_COLS + [STOCK_TARGET]).reset_index(drop=True)

    split_idx = int(len(valid) * (1.0 - test_ratio))
    if split_idx < 10 or (len(valid) - split_idx) < 5:
        raise ValueError("Insufficient stock rows after feature engineering for chronological split.")

    train_df = valid.iloc[:split_idx]
    test_df = valid.iloc[split_idx:]

    X_train = train_df[STOCK_FEATURE_COLS].copy()
    y_train = train_df[STOCK_TARGET].astype(float).copy()
    X_test = test_df[STOCK_FEATURE_COLS].copy()
    y_test = test_df[STOCK_TARGET].astype(float).copy()

    test_meta = test_df[["date", "close", STOCK_TARGET]].copy()
    return X_train, X_test, y_train, y_test, test_meta
