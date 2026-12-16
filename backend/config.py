"""Central configuration and domain constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
FRONTEND_DIR = BASE_DIR / "frontend"

APP_BASE_PATH = "/StockMarketPricePrediction"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 80

HOUSE_DATA_PATH = DATA_DIR / "house_prices.csv"
STOCK_DATA_PATH = DATA_DIR / "stock_prices.csv"

HOUSING_ARTIFACT_PATH = ARTIFACTS_DIR / "housing_bundle.joblib"
STOCK_ARTIFACT_PATH = ARTIFACTS_DIR / "stock_bundle.joblib"
METRICS_ARTIFACT_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"

HOUSING_LOCATIONS = {
    "Mumbai": {"base_rate": 18500, "spread": 0.14},
    "Delhi NCR": {"base_rate": 11500, "spread": 0.13},
    "Bengaluru": {"base_rate": 9800, "spread": 0.12},
    "Hyderabad": {"base_rate": 7800, "spread": 0.11},
    "Chennai": {"base_rate": 7400, "spread": 0.11},
    "Kolkata": {"base_rate": 6800, "spread": 0.11},
}

HOUSE_NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms", "property_age"]
HOUSE_CATEGORICAL_FEATURES = ["location"]
HOUSE_TARGET = "price_inr"

STOCK_TICKERS = {
    "RELIANCE.NS": {"name": "Reliance Industries", "start_price": 2450.0, "drift": 0.00045, "vol": 0.014},
    "TCS.NS": {"name": "Tata Consultancy Services", "start_price": 3550.0, "drift": 0.00038, "vol": 0.012},
    "INFY.NS": {"name": "Infosys Ltd", "start_price": 1480.0, "drift": 0.00042, "vol": 0.015},
    "HDFCBANK.NS": {"name": "HDFC Bank Ltd", "start_price": 1620.0, "drift": 0.00032, "vol": 0.013},
}

STOCK_FEATURE_COLS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "ma_5",
    "ma_10",
    "ma_20",
    "volatility_10",
    "volume_ratio",
    "return_1d",
]
STOCK_TARGET = "target_close"

RANDOM_SEED = 42
