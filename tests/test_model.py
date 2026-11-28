"""
Model Inference & Governance Tests for Kerala Flood Prediction.
Verifies model artifact loading, probability bounds [0.0, 1.0],
accurate classification of historical extremes, and consistency checks.
"""

import os
import pytest
from ml.predict import KeralaFloodPredictor


@pytest.fixture(scope="module")
def predictor():
    return KeralaFloodPredictor()


def test_models_exist_and_load(predictor):
    assert predictor.model_rf is not None, "Candidate Random Forest model failed to load"
    assert predictor.model_lr is not None, "Baseline Logistic Regression model failed to load"
    assert predictor.metadata is not None, "Feature metadata failed to load"


def test_prediction_output_structure(predictor):
    sample = {
        "JAN": 12.0, "FEB": 15.0, "MAR": 35.0, "APR": 110.0, "MAY": 230.0,
        "JUN": 650.0, "JUL": 700.0, "AUG": 430.0, "SEP": 250.0, "OCT": 290.0,
        "NOV": 160.0, "DEC": 40.0
    }
    res = predictor.predict(sample, model_type="random_forest")

    assert "predicted_flood_category" in res
    assert res["predicted_flood_category"] in ["YES", "NO"]
    assert "estimated_probability" in res
    assert 0.0 <= res["estimated_probability"] <= 1.0
    assert "risk_tier" in res
    assert "advisory" in res
    assert "academic_disclaimer" in res


def test_extreme_deluge_year_prediction(predictor):
    # 2018 Catastrophic Year Profile (Total: 4,473 mm)
    sample_2018 = {
        "JAN": 29.1, "FEB": 52.1, "MAR": 48.6, "APR": 116.4, "MAY": 183.8,
        "JUN": 625.4, "JUL": 1048.5, "AUG": 1398.9, "SEP": 423.6, "OCT": 356.1,
        "NOV": 125.4, "DEC": 65.1
    }
    res = predictor.predict(sample_2018)
    assert res["predicted_flood_category"] == "YES"
    assert res["estimated_probability"] >= 0.80, f"Expected high probability for 2018, got {res['estimated_probability']}"
    assert "Very High" in res["risk_tier"]


def test_extreme_deficit_year_prediction(predictor):
    # 1976 Drought Deficit Year Profile (Total: 2,068 mm)
    sample_1976 = {
        "JAN": 0.0, "FEB": 0.4, "MAR": 1.1, "APR": 114.3, "MAY": 119.1,
        "JUN": 444.2, "JUL": 597.6, "AUG": 346.0, "SEP": 87.2, "OCT": 162.3,
        "NOV": 152.6, "DEC": 43.9
    }
    res = predictor.predict(sample_1976)
    assert res["predicted_flood_category"] == "NO"
    assert res["estimated_probability"] <= 0.30, f"Expected low probability for 1976, got {res['estimated_probability']}"


def test_annual_consistency_warning(predictor):
    sample = {
        "JAN": 10.0, "FEB": 10.0, "MAR": 10.0, "APR": 10.0, "MAY": 10.0,
        "JUN": 10.0, "JUL": 10.0, "AUG": 10.0, "SEP": 10.0, "OCT": 10.0,
        "NOV": 10.0, "DEC": 10.0
    }
    # True sum is 120.0 mm. Pass contradictory supplied total: 4000.0 mm
    res = predictor.predict(sample, supplied_annual_rainfall=4000.0)
    assert res["consistency_warning"] is not None
    assert "differs" in res["consistency_warning"]


def test_missing_month_raises_error(predictor):
    incomplete_sample = {
        "JAN": 10.0, "FEB": 10.0  # missing 10 months
    }
    with pytest.raises(ValueError, match="Missing rainfall value"):
        predictor.predict(incomplete_sample)
