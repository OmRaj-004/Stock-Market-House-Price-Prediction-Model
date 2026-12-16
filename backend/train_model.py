"""Train, evaluate, and persist housing and stock prediction models."""

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from backend.config import (
    ARTIFACTS_DIR,
    HOUSE_DATA_PATH,
    HOUSING_ARTIFACT_PATH,
    METRICS_ARTIFACT_PATH,
    RANDOM_SEED,
    STOCK_ARTIFACT_PATH,
    STOCK_DATA_PATH,
    STOCK_FEATURE_COLS,
    STOCK_TICKERS,
)
from backend.data_generator import ensure_datasets_exist
from backend.preprocess import (
    build_housing_preprocessor,
    prepare_housing_data,
    prepare_stock_training_data,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, and safe MAPE."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    non_zero = np.abs(y_true_arr) > 1e-8
    if np.any(non_zero):
        mape = float(np.mean(np.abs((y_true_arr[non_zero] - y_pred_arr[non_zero]) / y_true_arr[non_zero])) * 100.0)
    else:
        mape = 0.0

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
    }


def _extract_feature_importance(pipeline: Pipeline) -> List[Dict[str, Any]]:
    """Extract aggregated feature importances from a fitted housing pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    raw_names = list(preprocessor.get_feature_names_out())

    if hasattr(regressor, "feature_importances_"):
        weights = np.asarray(regressor.feature_importances_, dtype=float)
    elif hasattr(regressor, "coef_"):
        weights = np.abs(np.asarray(regressor.coef_, dtype=float))
        total = weights.sum()
        if total > 0:
            weights = weights / total
    else:
        return []

    grouped: Dict[str, float] = {}
    for name, weight in zip(raw_names, weights):
        clean_name = name.split("__", 1)[-1]
        if clean_name.startswith("location_"):
            clean_name = "location"
        grouped[clean_name] = grouped.get(clean_name, 0.0) + float(weight)

    total_w = sum(grouped.values()) or 1.0
    items = [
        {"feature": feat, "importance": round(val / total_w, 4)}
        for feat, val in grouped.items()
    ]
    items.sort(key=lambda item: item["importance"], reverse=True)
    return items


def train_housing_models(df: pd.DataFrame) -> Dict[str, Any]:
    """Train candidate housing models, evaluate against median baseline, and select best."""
    X, y = prepare_housing_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    median_pred = np.full(len(y_test), float(np.median(y_train)))
    baseline_metrics = compute_metrics(y_test.to_numpy(), median_pred)

    candidates = {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_SEED),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=150, max_depth=14, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=RANDOM_SEED
        ),
    }

    fitted_models: Dict[str, Pipeline] = {}
    model_metrics: Dict[str, Dict[str, float]] = {}
    predictions_by_model: Dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_housing_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted_models[name] = pipe
        predictions_by_model[name] = preds
        model_metrics[name] = compute_metrics(y_test.to_numpy(), preds)

    best_name = min(model_metrics.keys(), key=lambda k: model_metrics[k]["rmse"])
    best_preds = predictions_by_model[best_name]
    residual_std = float(np.std(y_test.to_numpy() - best_preds))

    # Location-level market statistics from full cleaned dataset
    location_stats = (
        df.dropna(subset=["price_inr"])
        .assign(price_per_sqft=lambda d: d["price_inr"] / d["area_sqft"])
        .groupby("location", as_index=False)
        .agg(
            avg_price=("price_inr", "mean"),
            median_price=("price_inr", "median"),
            avg_price_per_sqft=("price_per_sqft", "mean"),
            count=("price_inr", "count"),
        )
        .sort_values("avg_price", ascending=False)
    )

    # Sample actual vs predicted pairs (up to 60 points for charting)
    sample_idx = np.linspace(0, len(y_test) - 1, min(60, len(y_test)), dtype=int)
    actual_vs_pred = [
        {
            "actual": round(float(y_test.iloc[i]), 0),
            "predicted": round(float(best_preds[i]), 0),
            "location": str(X_test.iloc[i]["location"]),
        }
        for i in sample_idx
    ]

    return {
        "models": fitted_models,
        "best_model_name": best_name,
        "baseline_name": "MedianBaseline",
        "baseline_metrics": baseline_metrics,
        "model_metrics": model_metrics,
        "residual_std": round(residual_std, 2),
        "feature_importance": _extract_feature_importance(fitted_models[best_name]),
        "location_stats": [
            {
                "location": row["location"],
                "avg_price": round(float(row["avg_price"]), 0),
                "median_price": round(float(row["median_price"]), 0),
                "avg_price_per_sqft": round(float(row["avg_price_per_sqft"]), 0),
                "count": int(row["count"]),
            }
            for _, row in location_stats.iterrows()
        ],
        "actual_vs_predicted_sample": actual_vs_pred,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }


def train_stock_models(df: pd.DataFrame) -> Dict[str, Any]:
    """Train chronological stock models per ticker and compare against naive persistence."""
    ticker_bundles: Dict[str, Any] = {}
    summary_metrics: Dict[str, Any] = {}

    for ticker in STOCK_TICKERS:
        df_t = df[df["ticker"] == ticker].copy()
        if df_t.empty:
            continue

        X_train, X_test, y_train, y_test, test_meta = prepare_stock_training_data(df_t, test_ratio=0.2)

        # Naive baseline: tomorrow's close == today's close (lag_1)
        naive_preds = X_test["lag_1"].to_numpy(dtype=float)
        baseline_metrics = compute_metrics(y_test.to_numpy(), naive_preds)

        candidates = {
            "LinearRegression": Pipeline(
                [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", LinearRegression())]
            ),
            "RidgeRegression": Pipeline(
                [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", Ridge(alpha=2.0))]
            ),
            "RandomForestRegressor": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("reg", RandomForestRegressor(n_estimators=120, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1)),
                ]
            ),
            "GradientBoostingRegressor": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("reg", GradientBoostingRegressor(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=RANDOM_SEED)),
                ]
            ),
        }

        fitted_models: Dict[str, Pipeline] = {}
        model_metrics: Dict[str, Dict[str, float]] = {}
        predictions_by_model: Dict[str, np.ndarray] = {}

        for name, pipe in candidates.items():
            pipe.fit(X_train[STOCK_FEATURE_COLS], y_train)
            preds = pipe.predict(X_test[STOCK_FEATURE_COLS])
            fitted_models[name] = pipe
            predictions_by_model[name] = preds
            model_metrics[name] = compute_metrics(y_test.to_numpy(), preds)

        best_name = min(model_metrics.keys(), key=lambda k: model_metrics[k]["rmse"])
        best_preds = predictions_by_model[best_name]
        residual_std = float(np.std(y_test.to_numpy() - best_preds))

        backtest_series = [
            {
                "date": str(test_meta.iloc[i]["date"]),
                "actual": round(float(y_test.iloc[i]), 2),
                "predicted": round(float(best_preds[i]), 2),
                "naive": round(float(naive_preds[i]), 2),
            }
            for i in range(len(y_test))
        ]

        ticker_bundles[ticker] = {
            "models": fitted_models,
            "best_model_name": best_name,
            "baseline_name": "NaivePersistence",
            "baseline_metrics": baseline_metrics,
            "model_metrics": model_metrics,
            "residual_std": round(residual_std, 2),
            "backtest_series": backtest_series[-60:],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }

        summary_metrics[ticker] = {
            "best_model_name": best_name,
            "baseline_name": "NaivePersistence",
            "baseline_metrics": baseline_metrics,
            "model_metrics": model_metrics,
            "residual_std": round(residual_std, 2),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }

    return {"tickers": ticker_bundles, "summary_metrics": summary_metrics}


_TRAIN_LOCK = threading.Lock()


def _atomic_joblib_dump(obj: Any, target_path: Path) -> None:
    """Write a joblib artifact atomically via a temp file in the target directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".tmp", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(content: str, target_path: Path) -> None:
    """Write UTF-8 text atomically via a temp file in the target directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".tmp", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def run_training_pipeline() -> Dict[str, Any]:
    """Ensure datasets exist, train all housing & stock models, and save artifacts atomically."""
    with _TRAIN_LOCK:
        ensure_datasets_exist()
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        house_df = pd.read_csv(HOUSE_DATA_PATH)
        stock_df = pd.read_csv(STOCK_DATA_PATH)

        housing_bundle = train_housing_models(house_df)
        stock_bundle = train_stock_models(stock_df)

        trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        evaluation_report = {
            "trained_at": trained_at,
            "datasets": {
                "housing_rows": int(len(house_df)),
                "stock_rows": int(len(stock_df)),
                "housing_source": "data/house_prices.csv (open-source GitHub Indian housing)",
                "stock_source": "data/stock_prices.csv (Yahoo Finance NSE OHLCV)",
            },
            "housing": {
                "best_model_name": housing_bundle["best_model_name"],
                "baseline_name": housing_bundle["baseline_name"],
                "baseline_metrics": housing_bundle["baseline_metrics"],
                "model_metrics": housing_bundle["model_metrics"],
                "residual_std": housing_bundle["residual_std"],
                "feature_importance": housing_bundle["feature_importance"],
                "location_stats": housing_bundle["location_stats"],
                "actual_vs_predicted_sample": housing_bundle["actual_vs_predicted_sample"],
                "train_rows": housing_bundle["train_rows"],
                "test_rows": housing_bundle["test_rows"],
            },
            "stock": stock_bundle["summary_metrics"],
        }

        _atomic_joblib_dump(housing_bundle, HOUSING_ARTIFACT_PATH)
        _atomic_joblib_dump(stock_bundle, STOCK_ARTIFACT_PATH)
        _atomic_write_text(json.dumps(evaluation_report, indent=2), METRICS_ARTIFACT_PATH)
        return evaluation_report


if __name__ == "__main__":
    report = run_training_pipeline()
    print("Training complete.")
    print("Housing best model:", report["housing"]["best_model_name"], report["housing"]["model_metrics"][report["housing"]["best_model_name"]])
    for t, info in report["stock"].items():
        print(f"Stock {t} best model:", info["best_model_name"], info["model_metrics"][info["best_model_name"]])
