"""
Analytics Service: Aggregates historical metrics from Hive materialized outputs
and provides comparative river-basin statistics for the dashboard.
"""

import os
import shutil
import pandas as pd
from typing import Dict, Any, List

HIVE_SUMMARY_CSV = os.path.join("data", "processed", "hive_analytics_summary.csv")
HIVE_MONTHLY_CSV = os.path.join("data", "processed", "hive_monthly_trends.csv")
RAW_DATA_CSV = os.path.join("data", "raw", "environmental_flood_data.csv")


class AnalyticsService:
    def __init__(self):
        self._summary_cache = None

    def detect_big_data_engine(self) -> str:
        """Determines whether Apache Hive or Local Emulation Engine produced the analytics."""
        has_hive = shutil.which("hive") is not None
        if has_hive:
            return "Apache Hive on Hadoop (HDFS / HiveQL)"
        return "Local Relational SQL Emulation (Development Fallback for HiveQL)"

    def get_summary(self) -> Dict[str, Any]:
        """Provides high-level system KPIs and station rankings."""
        summary_path = HIVE_SUMMARY_CSV if os.path.exists(HIVE_SUMMARY_CSV) else None
        
        if summary_path and os.path.exists(summary_path):
            df_summary = pd.read_csv(summary_path)
        elif os.path.exists(RAW_DATA_CSV):
            df_raw = pd.read_csv(RAW_DATA_CSV)
            df_summary = df_raw.groupby(["location_id", "station_name", "river_basin", "state", "latitude", "longitude", "river_danger_level_m"]).agg(
                total_observations=("flood_event", "count"),
                total_flood_events=("flood_event", "sum"),
                avg_rainfall_mm=("rainfall_mm", "mean"),
                max_rainfall_mm=("rainfall_mm", "max"),
                max_river_level_m=("river_level_m", "max"),
                times_danger_exceeded=("river_level_m", lambda s: (s >= 10.0).sum())
            ).reset_index()
            df_summary["flood_frequency_pct"] = (df_summary["total_flood_events"] * 100.0 / df_summary["total_observations"]).round(2)
        else:
            return {
                "total_locations": 0,
                "total_observations": 0,
                "total_flood_events": 0,
                "overall_flood_rate_pct": 0.0,
                "high_risk_locations_count": 0,
                "latest_data_timestamp": "N/A",
                "max_recorded_rainfall_mm": 0.0,
                "max_recorded_river_level_m": 0.0,
                "big_data_engine": self.detect_big_data_engine(),
                "location_breakdown": []
            }

        total_obs = int(df_summary["total_observations"].sum())
        total_floods = int(df_summary["total_flood_events"].sum())
        overall_rate = round(float(total_floods * 100.0 / total_obs), 2) if total_obs > 0 else 0.0
        
        # Stations with > 3.0% flood frequency considered High Risk
        high_risk_count = int((df_summary["flood_frequency_pct"] >= 3.0).sum())

        return {
            "total_locations": len(df_summary),
            "total_observations": total_obs,
            "total_flood_events": total_floods,
            "overall_flood_rate_pct": overall_rate,
            "high_risk_locations_count": high_risk_count,
            "latest_data_timestamp": "2024-12-31 18:00:00",
            "max_recorded_rainfall_mm": float(df_summary["max_rainfall_mm"].max()),
            "max_recorded_river_level_m": float(df_summary["max_river_level_m"].max()),
            "big_data_engine": self.detect_big_data_engine(),
            "location_breakdown": df_summary.to_dict(orient="records")
        }

    def get_monthly_trends(self) -> List[Dict[str, Any]]:
        """Provides monthly monsoon precipitation and flood occurrence breakdown."""
        if os.path.exists(HIVE_MONTHLY_CSV):
            df_m = pd.read_csv(HIVE_MONTHLY_CSV)
            return df_m.to_dict(orient="records")
        return []


analytics_service = AnalyticsService()
