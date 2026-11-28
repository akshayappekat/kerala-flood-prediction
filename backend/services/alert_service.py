"""
Alert Generation and Early Warning Management Service.
Manages real-time model-triggered alerts, tracks alert states ('new', 'active', 'resolved'),
prevents duplicate spamming, and enforces academic disaster-preparedness disclaimers.
"""

import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

from backend.services.data_service import data_service


class AlertService:
    def __init__(self):
        # In-memory alert store with seed realistic alerts based on peak monsoon events
        self._alerts: List[Dict[str, Any]] = []
        self._seed_initial_alerts()

    def _seed_initial_alerts(self):
        """Generates realistic demonstration early warning alerts across flood-vulnerable basins."""
        seed_data = [
            {
                "location_id": "LOC_01",
                "station_name": "Dibrugarh Station",
                "river_basin": "Brahmaputra",
                "timestamp": "2024-07-16 12:00:00",
                "estimated_probability": 0.885,
                "risk_category": "Very High",
                "forecast_horizon": "24 Hours Ahead",
                "triggering_threshold": 0.70,
                "alert_source": "Calibrated Random Forest (Early Warning Model)",
                "alert_status": "active"
            },
            {
                "location_id": "LOC_02",
                "station_name": "Patna Gauge Station",
                "river_basin": "Ganga",
                "timestamp": "2024-08-22 06:00:00",
                "estimated_probability": 0.742,
                "risk_category": "Very High",
                "forecast_horizon": "24 Hours Ahead",
                "triggering_threshold": 0.70,
                "alert_source": "Calibrated Random Forest (Early Warning Model)",
                "alert_status": "active"
            },
            {
                "location_id": "LOC_03",
                "station_name": "Bhadrachalam Station",
                "river_basin": "Godavari",
                "timestamp": "2024-07-28 18:00:00",
                "estimated_probability": 0.584,
                "risk_category": "High",
                "forecast_horizon": "24 Hours Ahead",
                "triggering_threshold": 0.40,
                "alert_source": "Calibrated Random Forest (Early Warning Model)",
                "alert_status": "resolved"
            },
            {
                "location_id": "LOC_04",
                "station_name": "Naraj Station",
                "river_basin": "Mahanadi",
                "timestamp": "2024-09-05 00:00:00",
                "estimated_probability": 0.621,
                "risk_category": "High",
                "forecast_horizon": "24 Hours Ahead",
                "triggering_threshold": 0.40,
                "alert_source": "Calibrated Random Forest (Early Warning Model)",
                "alert_status": "new"
            }
        ]

        for item in seed_data:
            self._alerts.append({
                "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
                **item,
                "disclaimer": "Academic Decision Support System. Not a replacement for official CWC / NDMA emergency alerts."
            })

    def get_all_alerts(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns all alerts, optionally filtered by status ('new', 'active', 'resolved')."""
        if status:
            return [a for a in self._alerts if a["alert_status"] == status.lower()]
        return self._alerts

    def record_prediction_alert(self, pred_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Evaluates a prediction result and registers an alert if thresholds are breached,
        preventing duplicate triggers for identical location within 6 hours.
        """
        prob = pred_result.get("future_24h_early_warning_probability", pred_result.get("estimated_flood_probability", 0.0))
        if prob < 0.40:
            return None

        loc_id = pred_result["location_id"]

        # Check for recent active duplicate
        for existing in self._alerts:
            if existing["location_id"] == loc_id and existing["alert_status"] in ["new", "active"]:
                # If existing is active, update probability rather than duplicating
                existing["estimated_probability"] = prob
                existing["risk_category"] = pred_result.get("future_risk_category", "High")
                return existing

        new_alert = {
            "alert_id": f"ALT-{uuid.uuid4().hex[:8].upper()}",
            "location_id": loc_id,
            "station_name": pred_result.get("station_name", loc_id),
            "river_basin": pred_result.get("river_basin", "Unknown Basin"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "estimated_probability": prob,
            "risk_category": pred_result.get("future_risk_category", "High"),
            "forecast_horizon": f"{pred_result.get('forecast_horizon_hours', 24)} Hours Ahead",
            "triggering_threshold": 0.40 if prob < 0.70 else 0.70,
            "alert_source": pred_result.get("model_used", "Calibrated Random Forest"),
            "alert_status": "new",
            "disclaimer": "Academic Decision Support System. Not a replacement for official CWC / NDMA emergency alerts."
        }
        self._alerts.insert(0, new_alert)
        return new_alert

    def update_alert_status(self, alert_id: str, new_status: str) -> Optional[Dict[str, Any]]:
        for alert in self._alerts:
            if alert["alert_id"] == alert_id.upper():
                alert["alert_status"] = new_status.lower()
                return alert
        return None


alert_service = AlertService()
