"""
Prediction Service: Integrates the trained machine learning pipeline
with FastAPI request models, validates input payload, and returns formatted predictions.
"""

from typing import Dict, Any
from ml.predict import FloodRiskPredictor
from backend.services.data_service import data_service


class PredictionService:
    def __init__(self):
        self.predictor = None

    def initialize_model(self):
        """Loads model once at server startup."""
        if self.predictor is None:
            self.predictor = FloodRiskPredictor()

    def is_ready(self) -> bool:
        return self.predictor is not None and self.predictor.model_rf is not None

    def predict(self, req) -> Dict[str, Any]:
        if not self.is_ready():
            self.initialize_model()

        # Lookup station metadata to enrich missing environmental fields
        station_meta = data_service.get_location_by_id(req.location_id)
        if not station_meta:
            raise ValueError(f"Unknown location identifier: '{req.location_id}'")

        payload = req.model_dump()
        payload["station_name"] = station_meta["station_name"]
        payload["river_basin"] = req.river_basin or station_meta["river_basin"]
        payload["soil_type"] = req.soil_type or station_meta["soil_type"]
        payload["elevation_m"] = req.elevation_m or station_meta["elevation_m"]
        payload["terrain_slope_deg"] = req.terrain_slope_deg or station_meta["terrain_slope_deg"]

        model_choice = getattr(req, "model_choice", "random_forest")
        result = self.predictor.predict_single(payload, model_type=model_choice)

        return {
            "model_used": result["model_used"],
            "location_id": req.location_id,
            "station_name": station_meta["station_name"],
            "river_basin": station_meta["river_basin"],
            "estimated_flood_probability": result["estimated_flood_probability"],
            "estimated_flood_probability_pct": result["estimated_flood_probability_pct"],
            "risk_category": result["risk_category"],
            "advisory": result["advisory"],
            "future_24h_early_warning_probability": result["future_24h_early_warning_probability"],
            "future_24h_early_warning_pct": result["future_24h_early_warning_pct"],
            "future_risk_category": result["future_risk_category"],
            "forecast_horizon_hours": result["forecast_horizon_hours"],
            "alert_triggered": result["alert_triggered"],
            "alert_severity": result["alert_severity"],
            "input_summary": {
                "rainfall_last_6h_mm": req.rainfall_last_6h,
                "river_level_m": req.river_level_m,
                "river_danger_level_m": req.river_danger_level_m,
                "soil_moisture_pct": req.soil_moisture_pct,
                "temperature_c": req.temperature_c,
                "humidity_pct": req.humidity_pct
            },
            "disclaimer": result["disclaimer"]
        }


prediction_service = PredictionService()
