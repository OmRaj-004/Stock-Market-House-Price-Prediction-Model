"""Flask application serving the prediction REST API and Vanilla JS frontend."""

import json
import os
from typing import Any, Dict
from flask import Blueprint, Flask, jsonify, redirect, request, send_from_directory

from backend.config import (
    APP_BASE_PATH,
    DEFAULT_HOST,
    DEFAULT_PORT,
    FRONTEND_DIR,
    HOUSING_LOCATIONS,
    METRICS_ARTIFACT_PATH,
    STOCK_TICKERS,
)
from backend.predictor import PredictionService
from backend.train_model import run_training_pipeline


def create_app(prediction_service: PredictionService | None = None) -> Flask:
    """Create and configure the Flask application mounted under APP_BASE_PATH."""
    app = Flask(
        __name__,
        static_folder=str(FRONTEND_DIR),
        static_url_path=APP_BASE_PATH,
    )
    service = prediction_service or PredictionService()
    bp = Blueprint("main", __name__, url_prefix=APP_BASE_PATH)

    @app.get("/")
    def root_redirect() -> Any:
        return redirect(f"{APP_BASE_PATH}/", code=302)

    @bp.get("")
    def base_no_slash() -> Any:
        return redirect(f"{APP_BASE_PATH}/", code=302)

    @bp.get("/")
    def index() -> Any:
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    @bp.get("/api/health")
    def health() -> Any:
        service.ensure_loaded()
        return jsonify({"status": "ok"})

    @bp.get("/api/metadata")
    def metadata() -> Any:
        service.ensure_loaded()
        evaluation: Dict[str, Any] = {}
        if METRICS_ARTIFACT_PATH.exists():
            evaluation = json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))

        return jsonify(
            {
                "locations": list(HOUSING_LOCATIONS.keys()),
                "housing_models": list(evaluation.get("housing", {}).get("model_metrics", {}).keys()),
                "tickers": [
                    {"symbol": symbol, "name": cfg["name"]}
                    for symbol, cfg in STOCK_TICKERS.items()
                ],
                "stock_models": [
                    "LinearRegression",
                    "RidgeRegression",
                    "RandomForestRegressor",
                    "GradientBoostingRegressor",
                ],
                "evaluation": evaluation,
            }
        )

    @bp.post("/api/predict/house")
    def predict_house() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        required = ("area_sqft", "bedrooms", "bathrooms", "property_age", "location")
        missing = [field for field in required if field not in payload]
        if missing:
            return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

        try:
            area_sqft = float(payload["area_sqft"])
            bedrooms = int(payload["bedrooms"])
            bathrooms = int(payload["bathrooms"])
            property_age = float(payload["property_age"])
            location = str(payload["location"]).strip()
            model_name = payload.get("model")
            if model_name is not None:
                model_name = str(model_name).strip() or None

            result = service.predict_house_price(
                area_sqft=area_sqft,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                property_age=property_age,
                location=location,
                model_name=model_name,
            )
            return jsonify(result)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.post("/api/predict/stock")
    def predict_stock() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        if "ticker" not in payload:
            return jsonify({"error": "Missing required field: ticker"}), 400

        try:
            ticker = str(payload["ticker"]).strip()
            horizon = int(payload.get("horizon", 5))
            model_name = payload.get("model")
            if model_name is not None:
                model_name = str(model_name).strip() or None

            result = service.forecast_stock(
                ticker=ticker,
                horizon=horizon,
                model_name=model_name,
            )
            return jsonify(result)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.post("/api/retrain")
    def retrain() -> Any:
        try:
            report = run_training_pipeline()
            service.reload()
            return jsonify({"status": "retrained", "evaluation": report})
        except Exception:
            return jsonify({"error": "Model retraining failed. Existing artifacts were preserved."}), 500

    @app.errorhandler(404)
    def handle_not_found(err: Any) -> Any:
        if request.path.startswith(f"{APP_BASE_PATH}/api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        return err

    @app.errorhandler(500)
    def handle_internal_error(err: Any) -> Any:
        if request.path.startswith(f"{APP_BASE_PATH}/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return err

    app.register_blueprint(bp)
    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", DEFAULT_HOST)
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    print(f"Serving PricePulse ML at http://localhost{APP_BASE_PATH}")
    app.run(host=host, port=port, debug=False)
