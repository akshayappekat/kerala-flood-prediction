"""
Feature Engineering Module for Flood Prediction.
Computes multi-scale temporal rolling aggregates, rate-of-change metrics,
and hydrological runoff indices strictly grouped by location to prevent data leakage.
"""

import os
import pandas as pd
import numpy as np


class HydrologicalFeatureEngineer:
    def __init__(self, cleaned_filepath="data/processed/cleaned_environmental_data.csv"):
        self.cleaned_filepath = cleaned_filepath

    def build_features(self):
        print("=== [Feature Engineering Pipeline] ===")
        if not os.path.exists(self.cleaned_filepath):
            raise FileNotFoundError(f"Cleaned dataset not found: {self.cleaned_filepath}")

        df = pd.read_csv(self.cleaned_filepath)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(by=["location_id", "timestamp"]).reset_index(drop=True)

        print(f"1. Processing {len(df):,} records across {df['location_id'].nunique()} stations.")

        # --- A. Causal Temporal Rolling Windows (Strictly Past Observations) ---
        print("2. Computing multi-scale precipitation accumulations...")
        
        # In 6-hour interval steps:
        # window=1 -> 6h
        # window=2 -> 12h
        # window=4 -> 24h
        # window=12 -> 72h (3 days)
        df["rainfall_last_6h"] = df["rainfall_mm"]
        df["rainfall_last_12h"] = df.groupby("location_id")["rainfall_mm"].transform(
            lambda s: s.rolling(window=2, min_periods=1).sum()
        )
        df["rainfall_last_24h"] = df.groupby("location_id")["rainfall_mm"].transform(
            lambda s: s.rolling(window=4, min_periods=1).sum()
        )
        df["rainfall_last_72h"] = df.groupby("location_id")["rainfall_mm"].transform(
            lambda s: s.rolling(window=12, min_periods=1).sum()
        )

        print("3. Computing river discharge rates of change...")
        # Rate of change: delta over previous 6h and previous 24h
        df["river_level_change_6h"] = df.groupby("location_id")["river_level_m"].diff().fillna(0.0)
        df["river_level_change_24h"] = df.groupby("location_id")["river_level_m"].diff(periods=4).fillna(0.0)

        print("4. Computing hydrological margins & interaction indices...")
        # Margin to designated CWC danger level:
        # Positive = safe buffer, Negative = exceeded danger level
        df["danger_margin_m"] = df["river_danger_level_m"] - df["river_level_m"]
        df["danger_ratio"] = df["river_level_m"] / (df["river_danger_level_m"] + 1e-5)

        # Hydrological interaction: high soil moisture + high rainfall = severe runoff
        df["soil_saturation_index"] = (df["soil_moisture_pct"] / 100.0) * df["rainfall_last_24h"]

        # Runoff risk proxy incorporating terrain slope and station elevation
        df["runoff_risk_index"] = df["rainfall_last_24h"] / (
            df["elevation_m"] * (1.0 + df["terrain_slope_deg"] * 0.1) + 1.0
        )

        # Temporal cyclics
        df["month"] = df["timestamp"].dt.month
        df["day_of_year"] = df["timestamp"].dt.dayofyear
        df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

        # Round numeric values for consistency
        float_cols = df.select_dtypes(include=["float64", "float32"]).columns
        df[float_cols] = df[float_cols].round(4)

        # Sort back to standard chronological order across stations
        df = df.sort_values(by=["timestamp", "location_id"]).reset_index(drop=True)

        output_path = os.path.join("data", "processed", "featured_flood_dataset.csv")
        df.to_csv(output_path, index=False)
        print(f"5. Saved feature-engineered dataset ({len(df):,} rows, {len(df.columns)} columns) to {output_path}.\n")
        return df


if __name__ == "__main__":
    engineer = HydrologicalFeatureEngineer()
    engineer.build_features()
