"""Tests for model training, baseline comparisons, and evaluation metrics."""

import numpy as np

from backend.data_generator import generate_house_dataset, generate_stock_dataset
from backend.train_model import compute_metrics, train_housing_models, train_stock_models


def test_compute_metrics_values():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    m = compute_metrics(y_true, y_pred)

    assert m["mae"] == round(20.0 / 3.0, 2)
    assert m["rmse"] > m["mae"]
    assert 0.9 < m["r2"] <= 1.0
    assert m["mape"] > 0.0


def test_housing_models_beat_median_baseline(tmp_path):
    df = generate_house_dataset(n_samples=300, output_path=tmp_path / "h.csv")
    bundle = train_housing_models(df)

    best_name = bundle["best_model_name"]
    best_rmse = bundle["model_metrics"][best_name]["rmse"]
    baseline_rmse = bundle["baseline_metrics"]["rmse"]

    assert best_rmse < baseline_rmse
    assert bundle["model_metrics"][best_name]["r2"] > 0.7
    assert len(bundle["feature_importance"]) > 0
    assert len(bundle["location_stats"]) == 6


def test_stock_models_train_for_all_tickers(tmp_path):
    df = generate_stock_dataset(n_days=160, output_path=tmp_path / "s.csv")
    bundle = train_stock_models(df)

    assert "RELIANCE.NS" in bundle["tickers"]
    assert "TCS.NS" in bundle["tickers"]
    for ticker, info in bundle["summary_metrics"].items():
        assert info["best_model_name"] in info["model_metrics"]
        assert info["baseline_name"] == "NaivePersistence"
        assert info["test_rows"] >= 5
