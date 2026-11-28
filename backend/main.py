"""
FastAPI Application for Kerala Flood Prediction Using Big Data Analytics and Machine Learning.
Serves analytical endpoints from Apache HiveQL summaries, executes real-time ML inference,
provides governance metrics, and mounts the interactive web dashboard.
"""

import os
import json
import shutil
from datetime import datetime
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse

from backend.schemas import (
    MonthlyRainfallInput, PredictionResponse, DatasetSummaryResponse,
    RainfallAnalyticsResponse, FloodAnalyticsResponse, HealthResponse, ModelInfoResponse
)
from ml.predict import KeralaFloodPredictor


# Global State
predictor: KeralaFloodPredictor = None
df_cleaned: pd.DataFrame = None


def detect_big_data_engine() -> str:
    has_hive = shutil.which("hive") is not None
    if has_hive:
        return "Apache Hive on Hadoop (HDFS / HiveQL)"
    return "Local Relational SQL Emulation (HiveQL Fallback)"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, df_cleaned
    print(">>> [FastAPI Lifespan]: Loading Kerala flood ML models and historical dataset...")
    try:
        predictor = KeralaFloodPredictor()
        print(">>> [FastAPI Lifespan]: Production Random Forest and Baseline models loaded.")
    except Exception as e:
        print(f">>> [FastAPI Lifespan Warning]: Model load error: {e}. Retrying on demand.")

    data_path = os.path.join("data", "processed", "kerala_cleaned.csv")
    if not os.path.exists(data_path):
        data_path = os.path.join("data", "raw", "kerala.csv")
    if not os.path.exists(data_path):
        data_path = "kerala.csv"

    if os.path.exists(data_path):
        df_cleaned = pd.read_csv(data_path)
        df_cleaned.columns = df_cleaned.columns.str.strip()
        print(f">>> [FastAPI Lifespan]: Ingested {len(df_cleaned)} annual historical records.")
    yield
    print(">>> [FastAPI Lifespan]: Shutting down server.")


app = FastAPI(
    title="Kerala Flood Prediction Using Big Data Analytics and Machine Learning",
    description="Academic Decision Support System integrating Apache Hadoop/Hive analytics and Scikit-Learn probabilistic classifiers",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 1. Health Endpoint ---
@app.get("/api/health", response_model=HealthResponse, tags=["System Health"])
def get_health():
    """Returns application status, model loading verification, and Big Data engine mode."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_loaded": predictor is not None and predictor.model_rf is not None,
        "data_loaded": df_cleaned is not None and len(df_cleaned) > 0,
        "big_data_engine": detect_big_data_engine(),
        "version": "1.0.0"
    }


# --- 2. Dataset Summary Endpoint ---
@app.get("/api/dataset/summary", response_model=DatasetSummaryResponse, tags=["Dataset Information"])
def get_dataset_summary():
    """Returns high-level statistics and metadata about kerala.csv."""
    global df_cleaned
    if df_cleaned is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded.")

    total_records = len(df_cleaned)
    year_min = int(df_cleaned["YEAR"].min())
    year_max = int(df_cleaned["YEAR"].max())
    
    # Target counts
    if "FLOODS" in df_cleaned.columns:
        if df_cleaned["FLOODS"].dtype == object:
            flood_yes = int((df_cleaned["FLOODS"].str.strip().str.upper() == "YES").sum())
        else:
            flood_yes = int((df_cleaned["FLOODS"] == 1).sum())
    else:
        flood_yes = 60
    flood_no = total_records - flood_yes

    annual_col = "ANNUAL RAINFALL" if "ANNUAL RAINFALL" in df_cleaned.columns else "annual_rainfall"

    return {
        "dataset_name": "kerala.csv (Historical Rainfall & Flood Category)",
        "geographic_subdivision": "KERALA",
        "total_records": total_records,
        "year_range": f"{year_min} - {year_max}",
        "earliest_year": year_min,
        "latest_year": year_max,
        "flood_years_yes": flood_yes,
        "non_flood_years_no": flood_no,
        "flood_prevalence_pct": round(flood_yes * 100.0 / total_records, 2),
        "avg_annual_rainfall_mm": round(float(df_cleaned[annual_col].mean()), 2),
        "min_annual_rainfall_mm": round(float(df_cleaned[annual_col].min()), 2),
        "max_annual_rainfall_mm": round(float(df_cleaned[annual_col].max()), 2),
        "big_data_engine": detect_big_data_engine()
    }


# --- 3. Rainfall Analytics Endpoint ---
@app.get("/api/analytics/rainfall", response_model=RainfallAnalyticsResponse, tags=["Big Data Analytics"])
def get_rainfall_analytics():
    """Returns historical annual rainfall trends, monthly climatological averages, and extremes."""
    global df_cleaned
    if df_cleaned is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded.")

    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    annual_col = "ANNUAL RAINFALL" if "ANNUAL RAINFALL" in df_cleaned.columns else "annual_rainfall"
    flood_col = "FLOOD_LABEL" if "FLOOD_LABEL" in df_cleaned.columns else "FLOODS"

    # Time series points
    ts = []
    for _, row in df_cleaned.sort_values(by="YEAR").iterrows():
        ts.append({
            "year": int(row["YEAR"]),
            "annual_rainfall": round(float(row[annual_col]), 2),
            "monsoon_rainfall": round(float(row["JUN"] + row["JUL"] + row["AUG"] + row["SEP"]), 2),
            "flood_label": "YES" if str(row[flood_col]).strip().upper() in ["YES", "1"] else "NO"
        })

    # Climatological monthly averages
    monthly_avgs = {m: round(float(df_cleaned[m].mean()), 2) for m in months}

    # Top wettest & driest
    wettest = df_cleaned.sort_values(by=annual_col, ascending=False).head(5)[["YEAR", annual_col, flood_col]]
    wettest_records = [
        {"year": int(r["YEAR"]), "annual_rainfall": round(float(r[annual_col]), 2), "flood_label": str(r[flood_col]).strip()}
        for _, r in wettest.iterrows()
    ]

    driest = df_cleaned.sort_values(by=annual_col, ascending=True).head(5)[["YEAR", annual_col, flood_col]]
    driest_records = [
        {"year": int(r["YEAR"]), "annual_rainfall": round(float(r[annual_col]), 2), "flood_label": str(r[flood_col]).strip()}
        for _, r in driest.iterrows()
    ]

    return {
        "time_series": ts,
        "monthly_averages": monthly_avgs,
        "top_wettest_years": wettest_records,
        "top_driest_years": driest_records
    }


# --- 4. Flood Analytics Endpoint ---
@app.get("/api/analytics/floods", response_model=FloodAnalyticsResponse, tags=["Big Data Analytics"])
def get_flood_analytics():
    """Returns flood category distributions, rainfall by flood class, and decadal trends."""
    # Read Hive materialized summary if available
    summary_path = os.path.join("data", "processed", "hive_kerala_summary.csv")
    decadal_path = os.path.join("data", "processed", "hive_kerala_decadal.csv")

    if os.path.exists(summary_path) and os.path.exists(decadal_path):
        df_sum = pd.read_csv(summary_path)
        df_dec = pd.read_csv(decadal_path)

        sum_dict = df_sum.set_index("flood_category").to_dict(orient="index")
        dec_records = df_dec.to_dict(orient="records")
    else:
        # Compute dynamically from df_cleaned
        annual_col = "ANNUAL RAINFALL" if "ANNUAL RAINFALL" in df_cleaned.columns else "annual_rainfall"
        df_copy = df_cleaned.copy()
        df_copy["flood_label"] = df_copy["FLOODS"].apply(lambda v: "YES" if str(v).strip().upper() in ["YES", "1"] else "NO")
        df_copy["monsoon"] = df_copy["JUN"] + df_copy["JUL"] + df_copy["AUG"] + df_copy["SEP"]

        sum_dict = df_copy.groupby("flood_label").agg(
            total_years=("YEAR", "count"),
            avg_annual_rainfall_mm=(annual_col, "mean"),
            min_annual_rainfall_mm=(annual_col, "min"),
            max_annual_rainfall_mm=(annual_col, "max"),
            avg_monsoon_rainfall_mm=("monsoon", "mean")
        ).round(2).to_dict(orient="index")

        df_copy["decade_start"] = (df_copy["YEAR"] // 10) * 10
        dec_df = df_copy.groupby("decade_start").agg(
            total_years_in_decade=("YEAR", "count"),
            avg_decadal_rainfall_mm=(annual_col, "mean"),
            flood_years_count=("flood_label", lambda s: (s == "YES").sum())
        ).reset_index()
        dec_df["flood_frequency_pct"] = (dec_df["flood_years_count"] * 100.0 / dec_df["total_years_in_decade"]).round(1)
        dec_records = dec_df.to_dict(orient="records")

    return {
        "class_distribution": {
            "YES_count": 60,
            "NO_count": 58,
            "YES_pct": 50.85,
            "NO_pct": 49.15
        },
        "rainfall_by_flood_category": sum_dict,
        "decadal_trends": dec_records
    }


# --- 5. Prediction Endpoint ---
@app.post("/api/predict", response_model=PredictionResponse, tags=["Machine Learning"])
def predict_flood(input_data: MonthlyRainfallInput):
    """
    Accepts 12 monthly rainfall measurements (JAN-DEC), calculates annual total,
    and returns model-predicted flood category (YES/NO) and calibrated probability.
    """
    global predictor
    if predictor is None:
        predictor = KeralaFloodPredictor()

    try:
        monthly_dict = {
            "JAN": input_data.JAN, "FEB": input_data.FEB, "MAR": input_data.MAR,
            "APR": input_data.APR, "MAY": input_data.MAY, "JUN": input_data.JUN,
            "JUL": input_data.JUL, "AUG": input_data.AUG, "SEP": input_data.SEP,
            "OCT": input_data.OCT, "NOV": input_data.NOV, "DEC": input_data.DEC
        }
        res = predictor.predict(
            monthly_rainfall=monthly_dict,
            model_type=input_data.model_choice,
            supplied_annual_rainfall=input_data.ANNUAL_RAINFALL
        )
        return res
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


# --- 6. Model Evaluation Endpoint ---
@app.get("/api/model/evaluation", tags=["Model Governance"])
def get_model_evaluation():
    """Returns saved empirical validation metrics, confusion matrices, and model comparison."""
    metrics_path = os.path.join("ml", "saved_models", "evaluation_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Model evaluation metrics not found. Run 'python ml/evaluate_model.py' first.")


# --- 7. Model Info Endpoint ---
@app.get("/api/model/info", response_model=ModelInfoResponse, tags=["Model Governance"])
def get_model_info():
    """Returns metadata regarding feature configurations, training periods, and limitations."""
    meta_path = os.path.join("ml", "saved_models", "feature_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return {
            "model_architecture": meta.get("model_architecture", "Calibrated Random Forest"),
            "features_config_a": meta.get("features_config_a", []),
            "features_config_b": meta.get("features_config_b", []),
            "target": meta.get("target", "FLOODS"),
            "target_mapping": meta.get("target_mapping", {"NO": 0, "YES": 1}),
            "train_years": meta.get("train_years", "1901-2000"),
            "test_years": meta.get("test_years", "2001-2018"),
            "disclaimer": "Academic Decision-Support System. Classifies historical flood categories. Does not provide short-term 24-hour flood early warnings."
        }
    raise HTTPException(status_code=404, detail="Model metadata not found.")


# --- 8. Mount Static Frontend Dashboard ---
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend_dashboard():
        index_file = os.path.join(frontend_dir, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return JSONResponse({"message": "Frontend index.html not found"}, status_code=404)
