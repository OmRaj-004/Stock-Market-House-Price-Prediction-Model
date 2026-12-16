"""Fetch latest open-source stock (Yahoo Finance) and Indian housing (GitHub) datasets."""

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from backend.config import HOUSE_DATA_PATH, RANDOM_SEED, STOCK_DATA_PATH, STOCK_TICKERS

GITHUB_HOUSING_BASE = "https://raw.githubusercontent.com/anish2105/House-Price-Prediction/master"
CITY_FILES: Dict[str, str] = {
    "Mumbai": "Mumbai.csv",
    "Delhi NCR": "Delhi.csv",
    "Bengaluru": "Bangalore.csv",
    "Hyderabad": "Hyderabad.csv",
    "Chennai": "Chennai.csv",
    "Kolkata": "Kolkata.csv",
}


def fetch_open_stock_data(
    output_path: Path = STOCK_DATA_PATH,
    range_period: str = "2y",
) -> pd.DataFrame:
    """Download daily OHLCV history for configured NSE tickers from Yahoo Finance."""
    frames: List[pd.DataFrame] = []

    for ticker in STOCK_TICKERS:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={range_period}&interval=1d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        result = payload["chart"]["result"][0]
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]

        df_t = pd.DataFrame(
            {
                "date": [
                    datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                    for ts in timestamps
                ],
                "ticker": ticker,
                "open": quote["open"],
                "high": quote["high"],
                "low": quote["low"],
                "close": quote["close"],
                "volume": quote["volume"],
            }
        )

        df_t = df_t.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
        df_t = df_t[df_t["volume"] > 0].drop_duplicates(subset=["date"]).sort_values("date")
        for col in ("open", "high", "low", "close"):
            df_t[col] = df_t[col].astype(float).round(2)
        df_t["volume"] = df_t["volume"].astype(int)
        frames.append(df_t)

    df = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def fetch_open_housing_data(
    output_path: Path = HOUSE_DATA_PATH,
    max_per_city: int = 350,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Download real Indian metro housing listings from anish2105/House-Price-Prediction
    and normalize into the application's schema.
    """
    rng = np.random.default_rng(seed)
    frames: List[pd.DataFrame] = []

    for city_label, filename in CITY_FILES.items():
        url = f"{GITHUB_HOUSING_BASE}/{filename}"
        raw = pd.read_csv(url)

        # Clean valid ranges and remove sentinel/outlier values
        df = raw[["Price", "Area", "No. of Bedrooms", "Resale"]].copy()
        df = df.dropna()
        df = df[
            (df["Area"] >= 250)
            & (df["Area"] <= 10000)
            & (df["Price"] >= 500_000)
            & (df["Price"] <= 250_000_000)
            & (df["No. of Bedrooms"] >= 1)
            & (df["No. of Bedrooms"] <= 6)
            & (df["Resale"].isin([0, 1]))
        ].copy()

        if len(df) > max_per_city:
            df = df.sample(n=max_per_city, random_state=seed)

        bedrooms = df["No. of Bedrooms"].astype(int).to_numpy()
        area = df["Area"].astype(int).to_numpy()
        resale = df["Resale"].astype(int).to_numpy()

        # Derive bathrooms and approximate property_age from available listing attributes
        bathrooms = np.clip(bedrooms + np.where(area > bedrooms * 600, 0, -1), 1, 6)
        property_age = np.where(
            resale == 0,
            rng.integers(0, 3, size=len(df)),
            rng.integers(4, 18, size=len(df)),
        ).astype(float)

        frames.append(
            pd.DataFrame(
                {
                    "location": city_label,
                    "area_sqft": area,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms.astype(float),
                    "property_age": property_age,
                    "price_inr": df["Price"].astype(float).round(0),
                }
            )
        )

    combined = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    return combined


if __name__ == "__main__":
    stock_df = fetch_open_stock_data()
    print(f"Saved {len(stock_df)} open-source stock rows to {STOCK_DATA_PATH}")
    print(stock_df.groupby("ticker")["date"].agg(["min", "max", "count"]))

    house_df = fetch_open_housing_data()
    print(f"\nSaved {len(house_df)} open-source housing rows to {HOUSE_DATA_PATH}")
    print(house_df.groupby("location")["price_inr"].agg(["count", "median"]))
