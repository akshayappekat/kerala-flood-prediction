"""
Pydantic Schemas for Kerala Flood Prediction & Big Data Analytics API.
Defines request and response validation models for monthly rainfall inference
and Hive analytical aggregations.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator


class MonthlyRainfallInput(BaseModel):
    JAN: float = Field(..., ge=0.0, le=1000.0, description="January rainfall in mm", examples=[12.5])
    FEB: float = Field(..., ge=0.0, le=1000.0, description="February rainfall in mm", examples=[15.0])
    MAR: float = Field(..., ge=0.0, le=1000.0, description="March rainfall in mm", examples=[35.0])
    APR: float = Field(..., ge=0.0, le=1000.0, description="April rainfall in mm", examples=[110.0])
    MAY: float = Field(..., ge=0.0, le=1500.0, description="May rainfall in mm", examples=[230.0])
    JUN: float = Field(..., ge=0.0, le=2500.0, description="June rainfall in mm (Monsoon onset)", examples=[650.0])
    JUL: float = Field(..., ge=0.0, le=2500.0, description="July rainfall in mm (Peak monsoon)", examples=[700.0])
    AUG: float = Field(..., ge=0.0, le=2500.0, description="August rainfall in mm", examples=[430.0])
    SEP: float = Field(..., ge=0.0, le=2000.0, description="September rainfall in mm", examples=[250.0])
    OCT: float = Field(..., ge=0.0, le=1500.0, description="October rainfall in mm", examples=[290.0])
    NOV: float = Field(..., ge=0.0, le=1000.0, description="November rainfall in mm", examples=[160.0])
    DEC: float = Field(..., ge=0.0, le=1000.0, description="December rainfall in mm", examples=[40.0])
    ANNUAL_RAINFALL: Optional[float] = Field(None, ge=0.0, le=10000.0, description="Optional supplied annual rainfall total")
    model_choice: Optional[str] = Field("random_forest", description="Model: 'random_forest' (Config A) or 'logistic_regression'")


class PredictionResponse(BaseModel):
    predicted_flood_category: str
    estimated_probability: float
    estimated_probability_pct: str
    probability_no_pct: str
    risk_tier: str
    advisory: str
    calculated_annual_rainfall_mm: float
    monsoon_rainfall_mm: float
    consistency_warning: Optional[str]
    model_used: str
    prediction_timestamp: str
    input_measurements: Dict[str, float]
    academic_disclaimer: str


class DatasetSummaryResponse(BaseModel):
    dataset_name: str
    geographic_subdivision: str
    total_records: int
    year_range: str
    earliest_year: int
    latest_year: int
    flood_years_yes: int
    non_flood_years_no: int
    flood_prevalence_pct: float
    avg_annual_rainfall_mm: float
    min_annual_rainfall_mm: float
    max_annual_rainfall_mm: float
    big_data_engine: str


class RainfallAnalyticsResponse(BaseModel):
    time_series: List[Dict[str, Any]]
    monthly_averages: Dict[str, float]
    top_wettest_years: List[Dict[str, Any]]
    top_driest_years: List[Dict[str, Any]]


class FloodAnalyticsResponse(BaseModel):
    class_distribution: Dict[str, Any]
    rainfall_by_flood_category: Dict[str, Any]
    decadal_trends: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_loaded: bool
    data_loaded: bool
    big_data_engine: str
    version: str


class ModelInfoResponse(BaseModel):
    model_architecture: str
    features_config_a: List[str]
    features_config_b: List[str]
    target: str
    target_mapping: Dict[str, int]
    train_years: str
    test_years: str
    disclaimer: str
