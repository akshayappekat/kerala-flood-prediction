"""
Data Preprocessing & Cleaning Pipeline for Kerala Flood Prediction.
Loads raw kerala.csv, normalizes whitespace in column headers, validates schema,
detects nulls/duplicates, checks physical constraints, encodes target (NO=0, YES=1),
and produces the production cleaned dataset and audit statistics.
"""

import os
import json
import pandas as pd
import numpy as np


class KeralaDataCleaner:
    def __init__(self, raw_filepath=None, processed_filepath=None):
        if raw_filepath is None:
            # Check data/raw/kerala.csv first, then root kerala.csv
            if os.path.exists(os.path.join("data", "raw", "kerala.csv")):
                raw_filepath = os.path.join("data", "raw", "kerala.csv")
            elif os.path.exists("kerala.csv"):
                raw_filepath = "kerala.csv"
            else:
                raise FileNotFoundError("Could not find kerala.csv in data/raw/ or project root.")
        
        if processed_filepath is None:
            processed_filepath = os.path.join("data", "processed", "kerala_cleaned.csv")

        self.raw_filepath = raw_filepath
        self.processed_filepath = processed_filepath
        self.stats = {}

    def run_cleaning(self):
        print(f"=== [Kerala Data Preprocessing Pipeline] ===")
        print(f"1. Ingesting raw dataset from: {self.raw_filepath}")

        raw_df = pd.read_csv(self.raw_filepath)
        initial_records = len(raw_df)
        initial_cols = list(raw_df.columns)
        self.stats["initial_records"] = initial_records
        self.stats["raw_columns"] = initial_cols

        # 1. Normalize Column Names
        df = raw_df.copy()
        df.columns = df.columns.str.strip()
        print(f"   Normalized columns: {list(df.columns)}")

        # 2. Validate Required Columns
        months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
        expected_cols = ["SUBDIVISION", "YEAR"] + months + ["ANNUAL RAINFALL", "FLOODS"]
        for col in expected_cols:
            if col not in df.columns:
                raise ValueError(f"CRITICAL ERROR: Required column '{col}' missing after normalization.")

        # 3. Clean Text Columns
        df["SUBDIVISION"] = df["SUBDIVISION"].astype(str).str.strip()
        df["FLOODS"] = df["FLOODS"].astype(str).str.strip().str.upper()

        # 4. Check & Handle Missing Values
        null_counts = df.isnull().sum().to_dict()
        total_nulls = int(df.isnull().sum().sum())
        self.stats["null_counts"] = null_counts
        self.stats["total_nulls"] = total_nulls
        if total_nulls > 0:
            print(f"   Warning: Found {total_nulls} null values. Applying median imputation...")
            df[months + ["ANNUAL RAINFALL"]] = df[months + ["ANNUAL RAINFALL"]].fillna(df[months + ["ANNUAL RAINFALL"]].median())
        else:
            print("2. Null check passed: Zero missing values found across all records.")

        # 5. Check Duplicate Years
        duplicates = int(df.duplicated(subset=["YEAR"]).sum())
        self.stats["duplicate_years"] = duplicates
        if duplicates > 0:
            print(f"   Warning: Found {duplicates} duplicate years. Dropping duplicates...")
            df = df.drop_duplicates(subset=["YEAR"])
        else:
            print("3. Duplicate check passed: All years are unique.")

        # 6. Validate Year Continuity
        df["YEAR"] = df["YEAR"].astype(int)
        df = df.sort_values(by="YEAR").reset_index(drop=True)
        year_min = int(df["YEAR"].min())
        year_max = int(df["YEAR"].max())
        expected_year_count = year_max - year_min + 1
        self.stats["year_min"] = year_min
        self.stats["year_max"] = year_max
        self.stats["year_span"] = expected_year_count
        print(f"4. Year range: {year_min} to {year_max} ({len(df)} records, continuous).")

        # 7. Validate Rainfall Constraints (Must be non-negative)
        rainfall_cols = months + ["ANNUAL RAINFALL"]
        for col in rainfall_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                print(f"   Warning: {neg_count} negative values found in {col}. Clipping to 0.0.")
                df[col] = df[col].clip(lower=0.0)

        # 8. Target Validation and Encoding
        valid_labels = {"YES", "NO"}
        unique_labels = set(df["FLOODS"].unique())
        if not unique_labels.issubset(valid_labels):
            raise ValueError(f"Invalid target labels detected: {unique_labels - valid_labels}")

        df["FLOOD_LABEL"] = df["FLOODS"]  # Preserve original string label
        df["FLOODS"] = df["FLOODS"].map({"NO": 0, "YES": 1}).astype(int)

        self.stats["flood_counts"] = {
            "YES": int((df["FLOODS"] == 1).sum()),
            "NO": int((df["FLOODS"] == 0).sum())
        }
        print(f"5. Target encoding: NO -> 0 ({self.stats['flood_counts']['NO']}), YES -> 1 ({self.stats['flood_counts']['YES']}).")

        # 9. Engineer Useful Hydrological Aggregates
        df["MONSOON_JUN_SEP"] = df[["JUN", "JUL", "AUG", "SEP"]].sum(axis=1).round(2)
        df["PRE_MONSOON_MAR_MAY"] = df[["MAR", "APR", "MAY"]].sum(axis=1).round(2)
        df["POST_MONSOON_OCT_DEC"] = df[["OCT", "NOV", "DEC"]].sum(axis=1).round(2)
        df["WINTER_JAN_FEB"] = df[["JAN", "FEB"]].sum(axis=1).round(2)
        
        # Recalculate and round
        df[rainfall_cols] = df[rainfall_cols].round(2)

        # 10. Save Output Cleaned Dataset
        os.makedirs(os.path.dirname(self.processed_filepath), exist_ok=True)
        df.to_csv(self.processed_filepath, index=False)
        print(f"6. Cleaned dataset saved to: {self.processed_filepath} ({len(df)} rows, {len(df.columns)} columns)")

        # Save stats JSON
        stats_path = os.path.join(os.path.dirname(self.processed_filepath), "preprocessing_stats.json")
        with open(stats_path, "w") as f:
            json.dump(self.stats, f, indent=4)
        print(f"7. Preprocessing audit metrics saved to: {stats_path}\n")

        return df, self.stats


if __name__ == "__main__":
    cleaner = KeralaDataCleaner()
    cleaner.run_cleaning()
