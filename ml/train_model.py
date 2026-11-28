"""
Machine Learning Training Pipeline for Kerala Flood Prediction.
Trains Logistic Regression (Baseline), Random Forest (Candidate), and Decision Tree
using chronological splitting (1901-1985 Train, 1986-2000 Val, 2001-2018 Test),
compares Feature Configuration A (Monthly only) vs Configuration B (Monthly + Annual),
calibrates probabilities, and serializes production pipelines.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV


MONTH_COLS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
ANNUAL_COL = ["ANNUAL RAINFALL"]


def load_chronological_data(filepath="data/processed/kerala_cleaned.csv"):
    if not os.path.exists(filepath):
        filepath = os.path.join("data", "raw", "kerala.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Cleaned dataset not found at {filepath}")

    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    df["YEAR"] = df["YEAR"].astype(int)
    df = df.sort_values(by="YEAR").reset_index(drop=True)

    # Chronological Split:
    # Train: 1901 to 1985 (85 years)
    # Val:   1986 to 2000 (15 years)
    # Test:  2001 to 2018 (18 years)
    train_df = df[df["YEAR"] <= 1985].copy().reset_index(drop=True)
    val_df = df[(df["YEAR"] > 1985) & (df["YEAR"] <= 2000)].copy().reset_index(drop=True)
    test_df = df[df["YEAR"] > 2000].copy().reset_index(drop=True)

    print("=== Chronological Dataset Partitioning ===")
    print(f"Train Partition (1901-1985): {len(train_df)} years (YES: {train_df['FLOODS'].sum()}, NO: {len(train_df)-train_df['FLOODS'].sum()})")
    print(f"Val Partition   (1986-2000): {len(val_df)} years (YES: {val_df['FLOODS'].sum()}, NO: {len(val_df)-val_df['FLOODS'].sum()})")
    print(f"Test Partition  (2001-2018): {len(test_df)} years (YES: {test_df['FLOODS'].sum()}, NO: {len(test_df)-test_df['FLOODS'].sum()})")

    return train_df, val_df, test_df


def train_all_models():
    print("\n=== [Machine Learning Model Training Pipeline] ===")
    train_df, val_df, test_df = load_chronological_data()

    # Train + Val combined for final fitting (100 years: 1901-2000)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    y_train = train_val_df["FLOODS"].astype(int).values
    y_test = test_df["FLOODS"].astype(int).values

    saved_dir = os.path.join("ml", "saved_models")
    os.makedirs(saved_dir, exist_ok=True)

    # =========================================================================
    # Configuration A: Monthly Rainfall Only (JAN to DEC) - Zero Annual Sum Leakage
    # =========================================================================
    print("\n--- Training Configuration A (12 Monthly Features: JAN-DEC) ---")
    X_train_a = train_val_df[MONTH_COLS]
    X_test_a = test_df[MONTH_COLS]

    # Model 1: Logistic Regression Baseline
    pipe_lr_a = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", random_state=42, C=1.0, max_iter=500))
    ])
    calibrated_lr_a = CalibratedClassifierCV(estimator=pipe_lr_a, method="sigmoid", cv=3)
    calibrated_lr_a.fit(X_train_a, y_train)

    # Model 2: Random Forest Candidate
    pipe_rf_a = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=4, random_state=42, class_weight="balanced"))
    ])
    calibrated_rf_a = CalibratedClassifierCV(estimator=pipe_rf_a, method="sigmoid", cv=3)
    calibrated_rf_a.fit(X_train_a, y_train)

    # Model 3: Decision Tree
    pipe_dt_a = Pipeline([
        ("clf", DecisionTreeClassifier(max_depth=4, min_samples_split=5, random_state=42, class_weight="balanced"))
    ])
    pipe_dt_a.fit(X_train_a, y_train)

    # =========================================================================
    # Configuration B: Monthly + ANNUAL RAINFALL (Demonstrating Sum Leakage)
    # =========================================================================
    print("--- Training Configuration B (Monthly + ANNUAL RAINFALL) ---")
    config_b_cols = MONTH_COLS + ANNUAL_COL
    X_train_b = train_val_df[config_b_cols]
    X_test_b = test_df[config_b_cols]

    pipe_rf_b = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=4, random_state=42, class_weight="balanced"))
    ])
    calibrated_rf_b = CalibratedClassifierCV(estimator=pipe_rf_b, method="sigmoid", cv=3)
    calibrated_rf_b.fit(X_train_b, y_train)

    # Save models
    joblib.dump(calibrated_rf_a, os.path.join(saved_dir, "kerala_rf_model.joblib"))
    joblib.dump(calibrated_rf_a, os.path.join(saved_dir, "flood_model.pkl"))
    joblib.dump(calibrated_lr_a, os.path.join(saved_dir, "kerala_lr_model.joblib"))
    joblib.dump(pipe_dt_a, os.path.join(saved_dir, "kerala_dt_model.joblib"))
    joblib.dump(calibrated_rf_b, os.path.join(saved_dir, "kerala_rf_config_b.joblib"))

    # Save metadata
    meta = {
        "model_name": "Calibrated Random Forest Classifier",
        "model_file": "flood_model.pkl",
        "model_architecture": "CalibratedClassifierCV(RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=4, class_weight='balanced'), method='sigmoid', cv=3)",
        "features_config_a": MONTH_COLS,
        "features_config_b": config_b_cols,
        "target": "FLOODS",
        "target_mapping": {"NO": 0, "YES": 1},
        "train_years": "1901-2000 (100 years)",
        "test_years": "2001-2018 (18 years)",
        "total_records": len(train_val_df) + len(test_df),
        "thresholds": {
            "flood_decision_threshold": 0.50,
            "warning_advisory_threshold": 0.40
        },
        "preprocessing": "StandardScaler for Logistic Regression; Tree-based feature scaling invariant for Random Forest",
        "version": "1.0.0"
    }
    with open(os.path.join(saved_dir, "feature_metadata.json"), "w") as f:
        json.dump(meta, f, indent=4)

    print(f"\n[Artifacts]: Models successfully saved in {saved_dir}/ (including flood_model.pkl)")
    return calibrated_rf_a, calibrated_lr_a, pipe_dt_a, calibrated_rf_b, test_df


if __name__ == "__main__":
    train_all_models()
