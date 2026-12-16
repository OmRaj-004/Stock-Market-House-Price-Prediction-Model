"""Integration tests for the Flask REST API and static Vanilla JS frontend."""

import pytest

from backend.app import create_app
from backend.config import APP_BASE_PATH
from backend.predictor import PredictionService


@pytest.fixture(scope="module")
def client():
    service = PredictionService()
    service.ensure_loaded()
    app = create_app(prediction_service=service)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_root_and_base_redirects(client):
    root_resp = client.get("/")
    assert root_resp.status_code == 302
    assert root_resp.headers["Location"].endswith(f"{APP_BASE_PATH}/")

    no_slash = client.get(APP_BASE_PATH)
    assert no_slash.status_code == 302
    assert no_slash.headers["Location"].endswith(f"{APP_BASE_PATH}/")


def test_index_serves_vanilla_js_without_node_or_cdn(client):
    resp = client.get(f"{APP_BASE_PATH}/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "PricePulse ML" in html
    assert "js/app.js" in html
    assert "cdn" not in html.lower()
    assert "react" not in html.lower()

    js_resp = client.get(f"{APP_BASE_PATH}/js/app.js")
    assert js_resp.status_code == 200


def test_health_and_metadata(client):
    assert client.get(f"{APP_BASE_PATH}/api/health").get_json()["status"] == "ok"

    meta = client.get(f"{APP_BASE_PATH}/api/metadata").get_json()
    assert "Mumbai" in meta["locations"]
    assert len(meta["housing_models"]) == 4
    assert len(meta["tickers"]) == 4
    assert "housing" in meta["evaluation"]
    assert "stock" in meta["evaluation"]


def test_predict_house_valid_and_invalid(client):
    resp = client.post(
        f"{APP_BASE_PATH}/api/predict/house",
        json={
            "area_sqft": 1200,
            "bedrooms": 2,
            "bathrooms": 2,
            "property_age": 5,
            "location": "Mumbai",
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["currency"] == "INR"
    assert data["predicted_price"] > 1_000_000
    assert data["price_low"] < data["predicted_price"] < data["price_high"]
    assert len(data["all_model_predictions"]) == 4

    bad_loc = client.post(
        f"{APP_BASE_PATH}/api/predict/house",
        json={
            "area_sqft": 1200,
            "bedrooms": 2,
            "bathrooms": 2,
            "property_age": 5,
            "location": "Atlantis",
        },
    )
    assert bad_loc.status_code == 400
    assert "error" in bad_loc.get_json()

    missing = client.post(f"{APP_BASE_PATH}/api/predict/house", json={"area_sqft": 1200})
    assert missing.status_code == 400


def test_predict_stock_valid_and_invalid(client):
    resp = client.post(
        f"{APP_BASE_PATH}/api/predict/stock",
        json={"ticker": "RELIANCE.NS", "horizon": 5},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ticker"] == "RELIANCE.NS"
    assert len(data["forecasts"]) == 5
    assert len(data["historical"]) >= 20
    assert "disclaimer" in data

    bad_horizon = client.post(
        f"{APP_BASE_PATH}/api/predict/stock",
        json={"ticker": "RELIANCE.NS", "horizon": 50},
    )
    assert bad_horizon.status_code == 400


def test_metadata_provenance_retrain_and_api_404(client):
    not_found = client.get(f"{APP_BASE_PATH}/api/does-not-exist")
    assert not_found.status_code == 404
    assert "error" in not_found.get_json()

    retrain_resp = client.post(f"{APP_BASE_PATH}/api/retrain")
    assert retrain_resp.status_code == 200
    retrain_data = retrain_resp.get_json()
    assert retrain_data["status"] == "retrained"
    assert "trained_at" in retrain_data["evaluation"]
    assert retrain_data["evaluation"]["datasets"]["housing_rows"] == 2100
    assert retrain_data["evaluation"]["datasets"]["stock_rows"] == 1976

    meta = client.get(f"{APP_BASE_PATH}/api/metadata").get_json()
    assert "trained_at" in meta["evaluation"]
    assert "datasets" in meta["evaluation"]
