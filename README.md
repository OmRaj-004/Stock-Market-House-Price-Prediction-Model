# PricePulse ML — House Price & Stock Market Prediction

Full-stack machine learning application built with **Python (Flask + Scikit-learn + Pandas + NumPy)** and a **zero-dependency Vanilla JavaScript + HTML5 Canvas** frontend (no Node.js, npm, or external JS frameworks).

## Project Structure

```text
├── backend/
│   ├── app.py               # Flask REST API & static frontend server
│   ├── config.py            # Paths, city/ticker configs, feature lists
│   ├── data_generator.py    # Deterministic housing & OHLCV stock datasets
│   ├── preprocess.py        # ColumnTransformer & causal time-series features
│   ├── train_model.py       # Trains & evaluates candidate models vs baselines
│   ├── predictor.py         # Inference service (house price + multi-step stock)
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/
│       ├── api.js           # Fetch API wrapper
│       ├── charts.js        # Pure Vanilla JS Canvas 2D charts
│       └── app.js           # UI state & event handlers
├── data/                    # Generated CSV datasets
└── tests/                   # Pytest unit & integration suite
```

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r backend/requirements.txt
   ```
2. **Train models & generate datasets**
   ```bash
   python -m backend.train_model
   ```
3. **Run the web application**
   ```bash
   python -m backend.app
   ```
   Open `http://localhost/StockMarketPricePrediction` in your browser.

4. **Run automated tests**
   ```bash
   pytest -v
   ```
