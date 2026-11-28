"""
FastAPI REST API Test Suite for Kerala Flood Prediction System.
Tests endpoints: /api/health, /api/dataset/summary, /api/analytics/rainfall,
/api/analytics/floods, /api/predict, /api/model/evaluation, /api/model/info.
"""

import pytest
from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_api_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["data_loaded"] is True
    assert "big_data_engine" in data


def test_get_dataset_summary(client):
    res = client.get("/api/dataset/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["total_records"] == 118
    assert data["flood_years_yes"] == 60
    assert data["non_flood_years_no"] == 58
    assert "1901" in data["year_range"]


def test_get_rainfall_analytics(client):
    res = client.get("/api/analytics/rainfall")
    assert res.status_code == 200
    data = res.json()
    assert len(data["time_series"]) == 118
    assert len(data["monthly_averages"]) == 12
    assert len(data["top_wettest_years"]) == 5
    assert len(data["top_driest_years"]) == 5
    assert data["top_wettest_years"][0]["year"] == 2018


def test_get_flood_analytics(client):
    res = client.get("/api/analytics/floods")
    assert res.status_code == 200
    data = res.json()
    assert "class_distribution" in data
    assert "rainfall_by_flood_category" in data
    assert "decadal_trends" in data
    assert len(data["decadal_trends"]) >= 10


def test_predict_endpoint_valid_deluge(client):
    payload = {
        "JAN": 29.1, "FEB": 52.1, "MAR": 48.6, "APR": 116.4, "MAY": 183.8,
        "JUN": 625.4, "JUL": 1048.5, "AUG": 1398.9, "SEP": 423.6, "OCT": 356.1,
        "NOV": 125.4, "DEC": 65.1
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_flood_category"] == "YES"
    assert data["estimated_probability"] >= 0.80
    assert "advisory" in data
    assert "academic_disclaimer" in data


def test_predict_endpoint_valid_deficit(client):
    payload = {
        "JAN": 0.0, "FEB": 0.4, "MAR": 1.1, "APR": 114.3, "MAY": 119.1,
        "JUN": 444.2, "JUL": 597.6, "AUG": 346.0, "SEP": 87.2, "OCT": 162.3,
        "NOV": 152.6, "DEC": 43.9
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_flood_category"] == "NO"
    assert data["estimated_probability"] <= 0.35


def test_predict_endpoint_negative_value_error(client):
    invalid_payload = {
        "JAN": -10.0, "FEB": 15.0, "MAR": 35.0, "APR": 110.0, "MAY": 230.0,
        "JUN": 650.0, "JUL": 700.0, "AUG": 430.0, "SEP": 250.0, "OCT": 290.0,
        "NOV": 160.0, "DEC": 40.0
    }
    res = client.post("/api/predict", json=invalid_payload)
    assert res.status_code == 422


def test_get_model_evaluation(client):
    res = client.get("/api/model/evaluation")
    assert res.status_code == 200
    data = res.json()
    assert "candidate_random_forest" in data
    assert "baseline_logistic_regression" in data
    assert data["candidate_random_forest"]["accuracy"] >= 0.80


def test_get_model_info(client):
    res = client.get("/api/model/info")
    assert res.status_code == 200
    data = res.json()
    assert "features_config_a" in data
    assert len(data["features_config_a"]) == 12
    assert "disclaimer" in data
