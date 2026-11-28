"""
Prediction & Inference Module for Kerala Flood Prediction.
Loads saved models, validates 12 monthly rainfall inputs, calculates annual totals,
checks consistency, computes calibrated probabilities, and returns structured predictions.
"""

import os
import json
import joblib
from datetime import datetime
import pandas as pd
import numpy as np


MONTH_COLS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


class KeralaFloodPredictor:
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(__file__), "saved_models")
        self.models_dir = models_dir

        self.model_rf = None
        self.model_lr = None
        self.model_rf_b = None
        self.metadata = None

        self._load_models()

    def _load_models(self):
        rf_path = os.path.join(self.models_dir, "flood_model.pkl")
        if not os.path.exists(rf_path):
            rf_path = os.path.join(self.models_dir, "kerala_rf_model.joblib")
        lr_path = os.path.join(self.models_dir, "kerala_lr_model.joblib")
        rf_b_path = os.path.join(self.models_dir, "kerala_rf_config_b.joblib")
        meta_path = os.path.join(self.models_dir, "feature_metadata.json")

        if not os.path.exists(rf_path):
            raise FileNotFoundError(
                f"Model artifacts not found in {self.models_dir}. Please run 'python ml/train_model.py' first."
            )

        self.model_rf = joblib.load(rf_path)
        if os.path.exists(lr_path):
            self.model_lr = joblib.load(lr_path)
        if os.path.exists(rf_b_path):
            self.model_rf_b = joblib.load(rf_b_path)
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)

    def predict(self, monthly_rainfall: dict, model_type="random_forest", supplied_annual_rainfall=None):
        """
        Accepts dict with keys: 'JAN', 'FEB', ... 'DEC' (case-insensitive).
        Validates values, calculates annual total, checks consistency, and predicts flood category.
        """
        # Normalize keys to uppercase
        norm_inputs = {}
        for m in MONTH_COLS:
            val = None
            for k, v in monthly_rainfall.items():
                if k.strip().upper() == m:
                    val = float(v)
                    break
            if val is None:
                raise ValueError(f"Missing rainfall value for month: '{m}'")
            if val < 0.0:
                raise ValueError(f"Rainfall for month '{m}' cannot be negative ({val} mm).")
            norm_inputs[m] = round(val, 2)

        # Calculate annual total
        calculated_annual = round(sum(norm_inputs[m] for m in MONTH_COLS), 2)

        # Consistency check if user supplied annual rainfall separately
        consistency_warning = None
        if supplied_annual_rainfall is not None:
            supplied_annual = float(supplied_annual_rainfall)
            diff = abs(supplied_annual - calculated_annual)
            if diff > 10.0:
                consistency_warning = (
                    f"Supplied annual rainfall ({supplied_annual} mm) differs by {diff:.1f} mm "
                    f"from sum of 12 monthly inputs ({calculated_annual} mm). Using calculated sum for integrity."
                )

        # Create single-row DataFrame
        df_input = pd.DataFrame([norm_inputs])

        # Model selection
        if model_type == "logistic_regression" and self.model_lr is not None:
            active_model = self.model_lr
            model_name = "Calibrated Logistic Regression (Baseline)"
        elif model_type == "config_b" and self.model_rf_b is not None:
            df_input["ANNUAL RAINFALL"] = calculated_annual
            active_model = self.model_rf_b
            model_name = "Calibrated Random Forest (Config B: Monthly + Annual)"
        else:
            active_model = self.model_rf
            model_name = "Calibrated Random Forest (Candidate - Recommended)"

        # Predict probability of YES (index 1)
        prob_yes = float(active_model.predict_proba(df_input[MONTH_COLS] if "ANNUAL RAINFALL" not in df_input or model_type != "config_b" else df_input[MONTH_COLS + ["ANNUAL RAINFALL"]])[0, 1])
        prob_no = 1.0 - prob_yes

        pred_category = "YES" if prob_yes >= 0.50 else "NO"

        # Risk Tier categorization
        if prob_yes >= 0.70:
            risk_tier = "Very High Flood Risk"
            advisory = "Precipitation profile mirrors catastrophic monsoon deluge years (e.g., 2018, 1924). High flood vulnerability."
        elif prob_yes >= 0.50:
            risk_tier = "High Flood Risk"
            advisory = "Rainfall distribution indicates high probability of historical flood inundation."
        elif prob_yes >= 0.30:
            risk_tier = "Moderate Flood Risk"
            advisory = "Precipitation is near the threshold margin. Routine monitoring advised."
        else:
            risk_tier = "Low Flood Risk"
            advisory = "Rainfall pattern corresponds to normal or deficit years. Low flood vulnerability."

        return {
            "predicted_flood_category": pred_category,
            "estimated_probability": round(prob_yes, 4),
            "estimated_probability_pct": f"{prob_yes * 100:.1f}%",
            "probability_no_pct": f"{prob_no * 100:.1f}%",
            "risk_tier": risk_tier,
            "advisory": advisory,
            "calculated_annual_rainfall_mm": calculated_annual,
            "monsoon_rainfall_mm": round(sum(norm_inputs[m] for m in ["JUN", "JUL", "AUG", "SEP"]), 2),
            "consistency_warning": consistency_warning,
            "model_used": model_name,
            "prediction_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_measurements": norm_inputs,
            "academic_disclaimer": "Academic Decision-Support System. Estimates historical flood category from rainfall distribution. Does not provide short-term 24-hour flood early warnings."
        }


if __name__ == "__main__":
    predictor = KeralaFloodPredictor()
    # Test with 2018 historical values (Catastrophic flood year)
    sample_2018 = {
        "JAN": 29.1, "FEB": 52.1, "MAR": 48.6, "APR": 116.4, "MAY": 183.8,
        "JUN": 625.4, "JUL": 1048.5, "AUG": 1398.9, "SEP": 423.6, "OCT": 356.1,
        "NOV": 125.4, "DEC": 65.1
    }
    res = predictor.predict(sample_2018)
    print("=== Test Prediction Output (2018 Deluge Profile) ===")
    print(json.dumps(res, indent=2))
