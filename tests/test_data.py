"""
Data Quality & Integrity Tests for Kerala Rainfall Dataset.
Verifies column normalization, schema validation, zero nulls/duplicates,
year continuity (1901-2018), and target encoding consistency.
"""

import os
import pytest
import pandas as pd


RAW_PATH = os.path.join("data", "raw", "kerala.csv")
PROCESSED_PATH = os.path.join("data", "processed", "kerala_cleaned.csv")
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def test_files_exist():
    assert os.path.exists(RAW_PATH) or os.path.exists("kerala.csv"), "Raw kerala.csv missing"
    assert os.path.exists(PROCESSED_PATH), f"Processed dataset missing at {PROCESSED_PATH}"


def test_processed_dataset_schema():
    df = pd.read_csv(PROCESSED_PATH)
    assert len(df) == 118, f"Expected 118 records, found {len(df)}"
    assert "SUBDIVISION" in df.columns
    assert "YEAR" in df.columns
    for m in MONTHS:
        assert m in df.columns, f"Missing monthly column: {m}"
    assert "ANNUAL RAINFALL" in df.columns, "ANNUAL RAINFALL missing or unnormalized"
    assert "FLOODS" in df.columns, "FLOODS target missing"


def test_no_missing_or_duplicate_values():
    df = pd.read_csv(PROCESSED_PATH)
    assert df.isnull().sum().sum() == 0, "Null values detected in processed dataset"
    assert df.duplicated(subset=["YEAR"]).sum() == 0, "Duplicate years detected"


def test_year_range_and_continuity():
    df = pd.read_csv(PROCESSED_PATH)
    assert df["YEAR"].min() == 1901
    assert df["YEAR"].max() == 2018
    # All 118 years continuous
    expected_years = list(range(1901, 2019))
    assert sorted(df["YEAR"].tolist()) == expected_years


def test_target_encoding():
    df = pd.read_csv(PROCESSED_PATH)
    unique_targets = set(df["FLOODS"].unique())
    assert unique_targets == {0, 1}, f"Unexpected target values: {unique_targets}"
    assert (df["FLOODS"] == 1).sum() == 60, "Expected 60 YES flood records"
    assert (df["FLOODS"] == 0).sum() == 58, "Expected 58 NO non-flood records"


def test_rainfall_physical_bounds():
    df = pd.read_csv(PROCESSED_PATH)
    for m in MONTHS + ["ANNUAL RAINFALL"]:
        assert (df[m] >= 0.0).all(), f"Negative rainfall found in {m}"
        assert (df[m] < 10000.0).all(), f"Physically impossible rainfall found in {m}"
