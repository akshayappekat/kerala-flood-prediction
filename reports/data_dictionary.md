# Data Dictionary: Environmental and Flood Monitoring Dataset

## 1. Overview & Purpose
This dataset represents high-resolution hydro-meteorological observations from **8 primary hydrological monitoring stations** located across major river basins in India (Brahmaputra, Ganga, Godavari, Mahanadi, Krishna, Narmada, Cauvery, and Tapi). The schema aligns with the observational standards set by the **India Meteorological Department (IMD)** and the **Central Water Commission (CWC)**.

- **Data Resolution:** 6-hourly temporal observations (`00:00:00`, `06:00:00`, `12:00:00`, `18:00:00`)
- **Observation Period:** 2023-01-01 to 2024-12-31 (2 full calendar years)
- **Total Records:** 23,392 rows (2,924 temporal observations per station)
- **Primary Raw Storage:** `data/raw/environmental_flood_data.csv`
- **Sample Benchmark:** `data/sample/sample_environmental_data.csv` (First 500 records, explicitly flagged as synthetic sample demonstration data for unit testing)

---

## 2. Comprehensive Field Specifications

| Column Name | Data Type | Physical Unit | Permissible Range | Description & Source Standard |
| :--- | :--- | :--- | :--- | :--- |
| `timestamp` | String (`YYYY-MM-DD HH:MM:SS`) | UTC / IST DateTime | 2023-01-01 00:00:00 to 2024-12-31 18:00:00 | Chronological observation timestamp for the reading. |
| `location_id` | Categorical String | Alpha-numeric ID | `LOC_01` to `LOC_08` | Unique station identifier within the river monitoring network. |
| `station_name` | String | Station Name | Non-empty string | Official gauge / barrage monitoring station name. |
| `river_basin` | Categorical String | River Basin | Brahmaputra, Ganga, Godavari, etc. | Major river drainage basin to which the station belongs. |
| `state` | Categorical String | Indian State | Assam, Bihar, Telangana, Odisha, etc. | Administrative state jurisdiction of the station. |
| `latitude` | Float | Decimal Degrees (°N) | 10.0 to 30.0 | Latitude coordinate of the monitoring gauge. |
| `longitude` | Float | Decimal Degrees (°E) | 70.0 to 96.0 | Longitude coordinate of the monitoring gauge. |
| `elevation_m` | Float | Metres (m MSL) | 10.0 to 120.0 | Station elevation above Mean Sea Level. |
| `terrain_slope_deg` | Float | Degrees (°) | 0.5 to 5.0 | Mean slope of upstream catchment terrain. |
| `rainfall_mm` | Float | Millimetres (mm) | 0.0 to 350.0 | Measured precipitation over the preceding 6-hour interval. |
| `river_level_m` | Float | Metres (m) | 4.0 to 110.0 | Current observed river water level at the gauge cross-section. |
| `river_danger_level_m` | Float | Metres (m) | 9.0 to 106.0 | Official CWC designated danger level for evacuation threshold. |
| `temperature_c` | Float | Degrees Celsius (°C) | 12.0 to 48.0 | Ambient surface atmospheric temperature. |
| `humidity_pct` | Float | Percentage (%) | 25.0 to 100.0 | Relative atmospheric humidity. |
| `soil_moisture_pct` | Float | Percentage (%) | 10.0 to 99.0 | Volumetric soil moisture saturation percentage. |
| `soil_type` | Categorical String | Soil Category | Alluvial Loam, Silt, Black Cotton, Clay | Dominant soil classification in catchment affecting infiltration rate. |
| `flood_event` | Integer (Binary) | 0 or 1 | 0, 1 | Ground truth flood status at observation time ($t$). $1$ indicates river level $\ge$ danger level or severe flash runoff. |
| `flood_severity` | Integer (Ordinal) | Severity Grade | 0, 1, 2, 3 | Severity level: 0 = None, 1 = Minor (near warning level), 2 = Moderate (danger exceeded), 3 = Severe (critical inundation). |
| `flood_within_next_24h` | Integer (Binary) | 0 or 1 | 0, 1 | Early warning forecast target: $1$ if an actual flood event occurs in $(t+1, t+4]$ (next 24 hours), strictly causal. |

---

## 3. Hydrological Stations Reference Table

| ID | Station Name | River Basin | State | Coordinates | Danger Level | Base Level | Soil Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `LOC_01` | Dibrugarh Station | Brahmaputra | Assam | 27.4728° N, 94.9120° E | 105.70 m | 101.50 m | Alluvial Loam |
| `LOC_02` | Patna Gauge Station | Ganga | Bihar | 25.5941° N, 85.1376° E | 50.52 m | 46.20 m | Fine Silt |
| `LOC_03` | Bhadrachalam Station | Godavari | Telangana | 17.6688° N, 80.8936° E | 53.00 m | 45.00 m | Black Cotton Soil |
| `LOC_04` | Naraj Station | Mahanadi | Odisha | 20.4632° N, 85.7621° E | 26.41 m | 21.00 m | Coastal Alluvium |
| `LOC_05` | Prakasam Barrage | Krishna | Andhra Pradesh | 16.5062° N, 80.6480° E | 17.75 m | 13.50 m | Deltaic Clay |
| `LOC_06` | Garudeshwar Station | Narmada | Gujarat | 21.8797° N, 73.6657° E | 31.09 m | 24.50 m | Sandy Clay Loam |
| `LOC_07` | Grand Anicut | Cauvery | Tamil Nadu | 10.8305° N, 78.8188° E | 73.50 m | 68.00 m | Red Sandy Loam |
| `LOC_08` | Surat Hope Bridge | Tapi | Gujarat | 21.1702° N, 72.8311° E | 9.50 m | 5.50 m | Alluvial Silty Clay |

---

## 4. Class Distribution & Imbalance
- Total Observations: **23,392**
- Concurrent Flood Observations (`flood_event` = 1): **718 (3.07%)**
- Future 24h Early Warning Target (`flood_within_next_24h` = 1): **1,269 (5.42%)**
- Normal Observations: **22,123 (94.58%)**

This realistic low-prevalence class distribution reflects genuine hydrological disaster scenarios, necessitating balanced evaluation metrics (Precision, Recall, F1-Score, Brier Score, and ROC-AUC) rather than raw accuracy.
