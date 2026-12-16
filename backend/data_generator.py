"""Deterministic synthetic dataset generator for housing and stock market data."""

from pathlib import Path
import numpy as np
import pandas as pd

from backend.config import (
    DATA_DIR,
    HOUSE_DATA_PATH,
    HOUSING_LOCATIONS,
    RANDOM_SEED,
    STOCK_DATA_PATH,
    STOCK_TICKERS,
)


def generate_house_dataset(
    n_samples: int = 1500,
    output_path: Path = HOUSE_DATA_PATH,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a realistic tabular housing dataset across Indian metro cities."""
    rng = np.random.default_rng(seed)
    locations = list(HOUSING_LOCATIONS.keys())
    probs = [0.20, 0.16, 0.22, 0.18, 0.13, 0.11]

    chosen_locations = rng.choice(locations, size=n_samples, p=probs)
    bedrooms = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.14, 0.36, 0.32, 0.13, 0.05])

    # Area scales with bedroom count plus realistic variation
    base_area = 420 + bedrooms * 360 + rng.normal(0, 180, size=n_samples)
    area_sqft = np.clip(np.round(base_area, -1), 380, 4500).astype(int)

    # Bathrooms correlate with bedrooms
    bathrooms = np.clip(bedrooms + rng.choice([-1, 0, 1], size=n_samples, p=[0.15, 0.65, 0.20]), 1, 5)
    property_age = np.clip(rng.exponential(scale=7.5, size=n_samples).round(0), 0, 35).astype(float)

    prices = np.zeros(n_samples, dtype=float)
    for i in range(n_samples):
        loc_cfg = HOUSING_LOCATIONS[chosen_locations[i]]
        rate = loc_cfg["base_rate"]
        # Non-linear size premium, bathroom utility, and age depreciation
        size_factor = 1.0 + 0.08 * np.log1p(max(area_sqft[i] - 800, 0) / 500.0)
        bhk_bonus = bedrooms[i] * 220000 + bathrooms[i] * 140000
        age_factor = max(0.72, 1.0 - 0.0085 * property_age[i])
        noise = rng.normal(1.0, loc_cfg["spread"] * 0.45)

        raw_price = (area_sqft[i] * rate * size_factor + bhk_bonus) * age_factor * noise
        prices[i] = max(1200000.0, round(raw_price, -3))

    df = pd.DataFrame(
        {
            "location": chosen_locations,
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms.astype(float),
            "property_age": property_age,
            "price_inr": prices,
        }
    )

    # Inject a small fraction of missing values in non-target columns to exercise imputation
    missing_age_idx = rng.choice(df.index, size=max(1, int(0.02 * n_samples)), replace=False)
    missing_bath_idx = rng.choice(df.index, size=max(1, int(0.01 * n_samples)), replace=False)
    df.loc[missing_age_idx, "property_age"] = np.nan
    df.loc[missing_bath_idx, "bathrooms"] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def generate_stock_dataset(
    n_days: int = 500,
    output_path: Path = STOCK_DATA_PATH,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate realistic multi-ticker OHLCV daily stock data with autocorrelation."""
    rng = np.random.default_rng(seed + 1)
    dates = pd.bdate_range(end="2026-12-09", periods=n_days)
    frames = []

    for ticker, cfg in STOCK_TICKERS.items():
        closes = np.zeros(n_days, dtype=float)
        opens = np.zeros(n_days, dtype=float)
        highs = np.zeros(n_days, dtype=float)
        lows = np.zeros(n_days, dtype=float)
        volumes = np.zeros(n_days, dtype=int)

        price = cfg["start_price"]
        prev_ret = 0.0

        for t in range(n_days):
            # Mild momentum + mean-reversion + regime noise
            shock = rng.normal(0.0, cfg["vol"])
            ret = cfg["drift"] + 0.18 * prev_ret + shock
            ret = float(np.clip(ret, -0.06, 0.06))

            open_p = price * (1.0 + rng.normal(0.0, 0.0025))
            close_p = price * (1.0 + ret)
            intraday_range = abs(rng.normal(0.008, 0.004)) * max(open_p, close_p)
            high_p = max(open_p, close_p) + intraday_range * rng.uniform(0.3, 1.0)
            low_p = max(1.0, min(open_p, close_p) - intraday_range * rng.uniform(0.3, 1.0))

            vol_base = 1_800_000 if "RELIANCE" in ticker else 1_200_000
            volume = int(vol_base * (1.0 + 18.0 * abs(ret)) * rng.uniform(0.7, 1.4))

            opens[t] = round(open_p, 2)
            highs[t] = round(high_p, 2)
            lows[t] = round(low_p, 2)
            closes[t] = round(close_p, 2)
            volumes[t] = volume

            price = close_p
            prev_ret = ret

        frames.append(
            pd.DataFrame(
                {
                    "date": dates.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "open": opens,
                    "high": highs,
                    "low": lows,
                    "close": closes,
                    "volume": volumes,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def ensure_datasets_exist() -> None:
    """Generate default datasets if they do not already exist on disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not HOUSE_DATA_PATH.exists():
        generate_house_dataset()
    if not STOCK_DATA_PATH.exists():
        generate_stock_dataset()


if __name__ == "__main__":
    generate_house_dataset()
    generate_stock_dataset()
    print(f"Generated datasets in {DATA_DIR}")
