"""
Data Service: Handles retrieval of station metadata, historical observations,
and time-series slices for interactive charts and downstream services.
"""

import os
import pandas as pd
from typing import List, Dict, Any, Optional

DATA_RAW = os.path.join("data", "raw", "environmental_flood_data.csv")
DATA_PROCESSED = os.path.join("data", "processed", "featured_flood_dataset.csv")

# Metadata dictionary for the 8 primary stations
STATION_METADATA = {
    "LOC_01": {
        "location_id": "LOC_01",
        "station_name": "Dibrugarh Station",
        "river_basin": "Brahmaputra",
        "state": "Assam",
        "latitude": 27.4728,
        "longitude": 94.9120,
        "elevation_m": 108.0,
        "terrain_slope_deg": 1.2,
        "base_river_level_m": 101.5,
        "danger_level_m": 105.70,
        "soil_type": "Alluvial Loam"
    },
    "LOC_02": {
        "location_id": "LOC_02",
        "station_name": "Patna Gauge Station",
        "river_basin": "Ganga",
        "state": "Bihar",
        "latitude": 25.5941,
        "longitude": 85.1376,
        "elevation_m": 53.0,
        "terrain_slope_deg": 0.8,
        "base_river_level_m": 46.2,
        "danger_level_m": 50.52,
        "soil_type": "Fine Silt"
    },
    "LOC_03": {
        "location_id": "LOC_03",
        "station_name": "Bhadrachalam Station",
        "river_basin": "Godavari",
        "state": "Telangana",
        "latitude": 17.6688,
        "longitude": 80.8936,
        "elevation_m": 48.0,
        "terrain_slope_deg": 1.5,
        "base_river_level_m": 45.0,
        "danger_level_m": 53.00,
        "soil_type": "Black Cotton Soil"
    },
    "LOC_04": {
        "location_id": "LOC_04",
        "station_name": "Naraj Station",
        "river_basin": "Mahanadi",
        "state": "Odisha",
        "latitude": 20.4632,
        "longitude": 85.7621,
        "elevation_m": 26.0,
        "terrain_slope_deg": 1.1,
        "base_river_level_m": 21.0,
        "danger_level_m": 26.41,
        "soil_type": "Coastal Alluvium"
    },
    "LOC_05": {
        "location_id": "LOC_05",
        "station_name": "Prakasam Barrage",
        "river_basin": "Krishna",
        "state": "Andhra Pradesh",
        "latitude": 16.5062,
        "longitude": 80.6480,
        "elevation_m": 17.0,
        "terrain_slope_deg": 0.9,
        "base_river_level_m": 13.5,
        "danger_level_m": 17.75,
        "soil_type": "Deltaic Clay"
    },
    "LOC_06": {
        "location_id": "LOC_06",
        "station_name": "Garudeshwar Station",
        "river_basin": "Narmada",
        "state": "Gujarat",
        "latitude": 21.8797,
        "longitude": 73.6657,
        "elevation_m": 32.0,
        "terrain_slope_deg": 2.1,
        "base_river_level_m": 24.5,
        "danger_level_m": 31.09,
        "soil_type": "Sandy Clay Loam"
    },
    "LOC_07": {
        "location_id": "LOC_07",
        "station_name": "Grand Anicut",
        "river_basin": "Cauvery",
        "state": "Tamil Nadu",
        "latitude": 10.8305,
        "longitude": 78.8188,
        "elevation_m": 72.0,
        "terrain_slope_deg": 0.7,
        "base_river_level_m": 68.0,
        "danger_level_m": 73.50,
        "soil_type": "Red Sandy Loam"
    },
    "LOC_08": {
        "location_id": "LOC_08",
        "station_name": "Surat Hope Bridge",
        "river_basin": "Tapi",
        "state": "Gujarat",
        "latitude": 21.1702,
        "longitude": 72.8311,
        "elevation_m": 13.0,
        "terrain_slope_deg": 0.6,
        "base_river_level_m": 5.5,
        "danger_level_m": 9.50,
        "soil_type": "Alluvial Silty Clay"
    }
}


class DataService:
    def __init__(self):
        self._df_cache = None

    def _get_dataframe(self):
        if self._df_cache is None:
            path = DATA_PROCESSED if os.path.exists(DATA_PROCESSED) else DATA_RAW
            if os.path.exists(path):
                self._df_cache = pd.read_csv(path)
            else:
                self._df_cache = pd.DataFrame()
        return self._df_cache

    def get_locations(self) -> List[Dict[str, Any]]:
        """Returns the list of all configured hydrological monitoring stations."""
        return list(STATION_METADATA.values())

    def get_location_by_id(self, location_id: str) -> Optional[Dict[str, Any]]:
        return STATION_METADATA.get(location_id.upper())

    def get_history(self, location_id: str, limit: int = 120) -> List[Dict[str, Any]]:
        """
        Retrieves the most recent chronological observations for a specific station,
        formatted for time-series charts.
        """
        df = self._get_dataframe()
        if df.empty or "location_id" not in df.columns:
            return []

        station_df = df[df["location_id"] == location_id.upper()].copy()
        if station_df.empty:
            return []

        station_df = station_df.sort_values(by="timestamp").tail(limit)
        
        # Select key chart fields
        cols = [
            "timestamp", "location_id", "station_name", "river_basin",
            "rainfall_mm", "river_level_m", "river_danger_level_m",
            "soil_moisture_pct", "temperature_c", "humidity_pct",
            "flood_event", "flood_severity", "flood_within_next_24h"
        ]
        available_cols = [c for c in cols if c in station_df.columns]
        return station_df[available_cols].to_dict(orient="records")

    def get_latest_observation(self, location_id: str) -> Optional[Dict[str, Any]]:
        """Returns the single most recent sensor record for a station."""
        history = self.get_history(location_id, limit=1)
        return history[0] if history else None


data_service = DataService()
