"""Inference service for housing price estimation and stock market forecasting."""

from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from backend.config import (
    HOUSING_ARTIFACT_PATH,
    HOUSING_LOCATIONS,
    STOCK_ARTIFACT_PATH,
    STOCK_DATA_PATH,
    STOCK_FEATURE_COLS,
    STOCK_TICKERS,
)
from backend.train_model import run_training_pipeline


class PredictionService:
    """Loads trained model bundles and serves validated predictions."""

    def __init__(self) -> None:
        self._housing_bundle: Optional[Dict[str, Any]] = None
        self._stock_bundle: Optional[Dict[str, Any]] = None
        self._stock_df: Optional[pd.DataFrame] = None

    def ensure_loaded(self) -> None:
        """Load artifacts from disk, training them first if missing."""
        if not HOUSING_ARTIFACT_PATH.exists() or not STOCK_ARTIFACT_PATH.exists():
            run_training_pipeline()

        if self._housing_bundle is None:
            self._housing_bundle = joblib.load(HOUSING_ARTIFACT_PATH)
        if self._stock_bundle is None:
            self._stock_bundle = joblib.load(STOCK_ARTIFACT_PATH)
        if self._stock_df is None:
            self._stock_df = pd.read_csv(STOCK_DATA_PATH)

    def reload(self) -> None:
        """Force reload of artifacts from disk."""
        self._housing_bundle = None
        self._stock_bundle = None
        self._stock_df = None
        self.ensure_loaded()

    def predict_house_price(
        self,
        area_sqft: float,
        bedrooms: int,
        bathrooms: int,
        property_age: float,
        location: str,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Predict property price in INR with confidence range and model comparison."""
        self.ensure_loaded()
        assert self._housing_bundle is not None

        if location not in HOUSING_LOCATIONS:
            raise ValueError(f"Unsupported location '{location}'. Choose from: {list(HOUSING_LOCATIONS.keys())}")
        if area_sqft < 200 or area_sqft > 20000:
            raise ValueError("area_sqft must be between 200 and 20,000.")
        if bedrooms < 1 or bedrooms > 10:
            raise ValueError("bedrooms must be between 1 and 10.")
        if bathrooms < 1 or bathrooms > 10:
            raise ValueError("bathrooms must be between 1 and 10.")
        if property_age < 0 or property_age > 100:
            raise ValueError("property_age must be between 0 and 100.")

        chosen_model = model_name or self._housing_bundle["best_model_name"]
        models = self._housing_bundle["models"]
        if chosen_model not in models:
            raise ValueError(f"Unknown model '{chosen_model}'. Available: {list(models.keys())}")

        features = pd.DataFrame(
            [
                {
                    "area_sqft": float(area_sqft),
                    "bedrooms": int(bedrooms),
                    "bathrooms": int(bathrooms),
                    "property_age": float(property_age),
                    "location": str(location),
                }
            ]
        )

        pred = float(models[chosen_model].predict(features)[0])
        pred = max(500000.0, pred)

        # Estimate uncertainty band using test residual std (1.28 * sigma ~ 80% interval)
        sigma = float(self._housing_bundle["residual_std"])
        margin = max(pred * 0.05, 1.28 * sigma)

        all_model_predictions = {
            name: round(max(500000.0, float(m.predict(features)[0])), 0)
            for name, m in models.items()
        }

        return {
            "predicted_price": round(pred, 0),
            "currency": "INR",
            "model": chosen_model,
            "price_low": round(max(500000.0, pred - margin), 0),
            "price_high": round(pred + margin, 0),
            "price_per_sqft": round(pred / float(area_sqft), 0),
            "all_model_predictions": all_model_predictions,
            "metrics": self._housing_bundle["model_metrics"][chosen_model],
        }

    def forecast_stock(
        self,
        ticker: str,
        horizon: int = 5,
        model_name: Optional[str] = None,
        history_days: int = 60,
    ) -> Dict[str, Any]:
        """
        Produce iterative multi-step forecast for the next `horizon` business days
        alongside recent historical closes, moving averages, and uncertainty bands.
        """
        self.ensure_loaded()
        assert self._stock_bundle is not None and self._stock_df is not None

        if ticker not in STOCK_TICKERS:
            raise ValueError(f"Unsupported ticker '{ticker}'. Choose from: {list(STOCK_TICKERS.keys())}")
        if horizon < 1 or horizon > 15:
            raise ValueError("horizon must be between 1 and 15 trading sessions.")

        ticker_bundle = self._stock_bundle["tickers"][ticker]
        chosen_model = model_name or ticker_bundle["best_model_name"]
        models = ticker_bundle["models"]
        if chosen_model not in models:
            raise ValueError(f"Unknown model '{chosen_model}'. Available: {list(models.keys())}")

        model = models[chosen_model]
        df_t = self._stock_df[self._stock_df["ticker"] == ticker].sort_values("date").reset_index(drop=True)

        closes: List[float] = df_t["close"].astype(float).tolist()
        volumes: List[float] = df_t["volume"].astype(float).tolist()
        dates: List[str] = df_t["date"].astype(str).tolist()

        # Recent historical window with moving averages
        history_slice = df_t.tail(max(20, history_days)).copy()
        history_slice["ma_5"] = df_t["close"].rolling(5).mean().iloc[-len(history_slice):]
        history_slice["ma_20"] = df_t["close"].rolling(20).mean().iloc[-len(history_slice):]

        historical = [
            {
                "date": str(row["date"]),
                "close": round(float(row["close"]), 2),
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "volume": int(row["volume"]),
                "ma_5": round(float(row["ma_5"]), 2) if pd.notna(row["ma_5"]) else None,
                "ma_20": round(float(row["ma_20"]), 2) if pd.notna(row["ma_20"]) else None,
            }
            for _, row in history_slice.iterrows()
        ]

        # Iterative multi-step forecast using only past & previously forecasted closes
        last_date = pd.Timestamp(dates[-1])
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
        sigma = float(ticker_bundle["residual_std"])
        avg_vol_10 = float(np.mean(volumes[-10:]))

        working_closes = list(closes)
        forecasts: List[Dict[str, Any]] = []

        for step in range(horizon):
            s = pd.Series(working_closes, dtype=float)
            rets = s.pct_change().dropna()
            feature_row = pd.DataFrame(
                [
                    {
                        "lag_1": working_closes[-1],
                        "lag_2": working_closes[-2],
                        "lag_3": working_closes[-3],
                        "lag_5": working_closes[-5],
                        "ma_5": float(np.mean(working_closes[-5:])),
                        "ma_10": float(np.mean(working_closes[-10:])),
                        "ma_20": float(np.mean(working_closes[-20:])),
                        "volatility_10": float(rets.tail(10).std()) if len(rets) >= 2 else 0.01,
                        "volume_ratio": float(volumes[-1] / avg_vol_10) if avg_vol_10 > 0 else 1.0,
                        "return_1d": float((working_closes[-1] - working_closes[-2]) / working_closes[-2]),
                    }
                ]
            )[STOCK_FEATURE_COLS]

            next_close = max(1.0, float(model.predict(feature_row)[0]))
            # Uncertainty grows with sqrt(step + 1)
            band = 1.28 * sigma * np.sqrt(step + 1)

            forecasts.append(
                {
                    "step": step + 1,
                    "date": future_dates[step].strftime("%Y-%m-%d"),
                    "predicted_close": round(next_close, 2),
                    "lower_bound": round(max(1.0, next_close - band), 2),
                    "upper_bound": round(next_close + band, 2),
                }
            )
            working_closes.append(next_close)

        recent_rets = pd.Series(closes).pct_change().dropna()
        ann_vol = float(recent_rets.tail(20).std() * np.sqrt(252) * 100.0) if len(recent_rets) >= 5 else 0.0
        last_close = closes[-1]
        final_forecast = forecasts[-1]["predicted_close"]
        projected_change_pct = ((final_forecast - last_close) / last_close) * 100.0

        return {
            "ticker": ticker,
            "company_name": STOCK_TICKERS[ticker]["name"],
            "currency": "INR",
            "model": chosen_model,
            "last_close": round(last_close, 2),
            "last_date": dates[-1],
            "horizon": horizon,
            "projected_change_pct": round(projected_change_pct, 2),
            "annualized_volatility_pct": round(ann_vol, 2),
            "historical": historical,
            "forecasts": forecasts,
            "backtest": ticker_bundle["backtest_series"],
            "metrics": ticker_bundle["model_metrics"][chosen_model],
            "baseline_metrics": ticker_bundle["baseline_metrics"],
            "disclaimer": (
                "Stock forecasts are statistical estimates based on historical patterns and "
                "must not be treated as guaranteed future prices or financial advice."
            ),
        }
