"""
Data Generation Pipeline for Flood Prediction and Early Warning System.
Generates an environmental time-series dataset modeling 8 major river basin monitoring
stations across India (based on CWC and IMD hydrological monitoring standards).

The dataset features:
- Chronological timestamp series (6-hourly intervals across 2023-2024)
- 8 geographical monitoring stations with real coordinates and elevation profiles
- Physical runoff dynamics: rainfall accumulation, soil saturation, and river discharge lag
- Binary flood occurrence label and multi-class severity level
- Ground-truth future target: flood_within_next_24h (strictly causal, zero lookahead leakage)
"""

import os
import math
import numpy as np
import pandas as pd

# Define monitoring stations based on IMD / CWC gauge network
STATIONS = [
    {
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
        "monsoon_intensity": 1.45,
        "soil_type": "Alluvial Loam",
    },
    {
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
        "monsoon_intensity": 1.25,
        "soil_type": "Fine Silt",
    },
    {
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
        "monsoon_intensity": 1.15,
        "soil_type": "Black Cotton Soil",
    },
    {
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
        "monsoon_intensity": 1.30,
        "soil_type": "Coastal Alluvium",
    },
    {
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
        "monsoon_intensity": 1.10,
        "soil_type": "Deltaic Clay",
    },
    {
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
        "monsoon_intensity": 1.10,
        "soil_type": "Sandy Clay Loam",
    },
    {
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
        "monsoon_intensity": 0.95,
        "soil_type": "Red Sandy Loam",
    },
    {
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
        "monsoon_intensity": 1.05,
        "soil_type": "Alluvial Silty Clay",
    },
]


def generate_station_timeseries(station, date_range, seed):
    np.random.seed(seed)
    n_steps = len(date_range)
    
    # 1. Base Seasonal Cycles
    day_of_year = date_range.dayofyear.values
    hour_of_day = date_range.hour.values
    
    # Monsoon peak: June (day 152) to September (day 273)
    # Cauvery has secondary peak in Oct-Nov (day 274 to 334)
    monsoon_factor = np.zeros(n_steps)
    for i, doy in enumerate(day_of_year):
        if station["river_basin"] == "Cauvery":
            # Northeast monsoon focus
            sw_monsoon = np.exp(-((doy - 210) ** 2) / (2 * (30 ** 2))) * 0.4
            ne_monsoon = np.exp(-((doy - 305) ** 2) / (2 * (25 ** 2))) * 0.9
            monsoon_factor[i] = max(sw_monsoon, ne_monsoon)
        else:
            # Southwest monsoon focus (peak around mid-July ~ day 200)
            monsoon_factor[i] = np.exp(-((doy - 205) ** 2) / (2 * (35 ** 2)))
            
    # 2. Precipitation Simulation with Convective Storm Spells
    # Markov chain or clustered rain spells
    rain_spell_prob = 0.08 + 0.35 * monsoon_factor * station["monsoon_intensity"]
    is_rain = (np.random.rand(n_steps) < rain_spell_prob).astype(float)
    
    # Continuous storm bursts
    storm_bursts = np.zeros(n_steps)
    # Generate 12-18 severe weather depression events per station over the 2-year period
    n_depressions = np.random.randint(12, 18)
    for _ in range(n_depressions):
        burst_center = np.random.randint(int(n_steps * 0.2), int(n_steps * 0.9))
        burst_width = np.random.randint(4, 16)  # 24 to 96 hours
        burst_intensity = np.random.uniform(40, 140) * station["monsoon_intensity"]
        window = np.exp(-((np.arange(n_steps) - burst_center) ** 2) / (2 * (burst_width ** 2)))
        storm_bursts += window * burst_intensity

    # Instantaneous rainfall in mm (for each 6-hour interval)
    gamma_rain = np.random.gamma(shape=1.5, scale=12.0, size=n_steps) * is_rain * station["monsoon_intensity"]
    rainfall_mm = np.maximum(0.0, gamma_rain + storm_bursts * (0.4 + 0.6 * np.random.rand(n_steps)))
    rainfall_mm = np.round(rainfall_mm, 2)
    
    # 3. Temperature (°C) and Humidity (%)
    base_temp = 32.0 - (station["elevation_m"] * 0.005)
    temp_seasonal = base_temp - 6.0 * np.sin(2 * np.pi * day_of_year / 365.25)
    temp_diurnal = 4.0 * np.sin(2 * np.pi * (hour_of_day - 8) / 24.0)
    cooling_rain = -0.05 * np.minimum(rainfall_mm, 100)
    temperature_c = np.round(temp_seasonal + temp_diurnal + cooling_rain + np.random.normal(0, 1.2, n_steps), 1)
    
    humidity_base = 55.0 + 32.0 * monsoon_factor
    humidity_rain = 0.25 * np.minimum(rainfall_mm, 80)
    humidity_pct = np.clip(np.round(humidity_base + humidity_rain + np.random.normal(0, 3.5, n_steps), 1), 30.0, 99.0)
    
    # 4. Soil Moisture Dynamics (Leaky Bucket Hydrology)
    soil_moisture = np.zeros(n_steps)
    current_sm = 35.0  # initial baseline %
    drainage_rate = 0.04
    for i in range(n_steps):
        # Infiltration increases soil moisture, evapotranspiration & drainage depletes it
        infiltration = rainfall_mm[i] * 0.35
        et = 0.02 * (temperature_c[i] / 30.0) * (1.0 - humidity_pct[i] / 100.0) * 10
        current_sm = current_sm * (1.0 - drainage_rate) + infiltration - et
        current_sm = np.clip(current_sm, 15.0, 98.0)
        soil_moisture[i] = current_sm
    soil_moisture = np.round(soil_moisture, 2)
    
    # 5. Hydrological River Flow & Level Simulation
    # River discharge is driven by convoluted runoff:
    # Runoff coefficient increases when soil moisture is high
    runoff_coeff = 0.15 + 0.70 * (soil_moisture / 100.0) ** 2
    effective_rain = rainfall_mm * runoff_coeff
    
    # Unit Hydrograph convolution (hydrological impulse response)
    # Peak response after 12-24h (2 to 4 intervals of 6 hours)
    hydrograph_kernel = np.array([0.05, 0.20, 0.35, 0.25, 0.10, 0.05])
    convolved_runoff = np.convolve(effective_rain, hydrograph_kernel, mode='same')
    
    # River level calculation (metres)
    danger = station["danger_level_m"]
    base_level = station["base_river_level_m"]
    max_rise = (danger - base_level) * 1.55  # can exceed danger level during catastrophic floods
    
    river_level = base_level + (convolved_runoff / (convolved_runoff.max() + 1e-5)) * max_rise
    # Add minor river noise
    river_level += np.random.normal(0, 0.05, n_steps)
    river_level = np.round(np.clip(river_level, base_level * 0.95, danger * 1.25), 2)
    
    # 6. Historical Flood Occurrence & Severity Ground Truth
    # Flood occurs when river level reaches or surpasses danger level, or extreme flash runoff occurs
    danger_margin = danger - river_level
    flood_occurrence = ((river_level >= danger) | ((rainfall_mm > 95.0) & (soil_moisture > 85.0))).astype(int)
    
    # Severity classification:
    # 0 = Normal / No Flood
    # 1 = Minor (river level near danger level: danger - 0.5m to danger)
    # 2 = Moderate (river level up to 0.8m above danger)
    # 3 = Severe (river level > 0.8m above danger or catastrophic runoff)
    severity = np.zeros(n_steps, dtype=int)
    for i in range(n_steps):
        if flood_occurrence[i] == 1:
            diff = river_level[i] - danger
            if diff > 0.8 or rainfall_mm[i] > 140:
                severity[i] = 3
            elif diff >= 0.0:
                severity[i] = 2
            else:
                severity[i] = 1
        elif river_level[i] >= (danger - 0.6):
            severity[i] = 1
            
    # Build Station DataFrame
    df = pd.DataFrame({
        "timestamp": date_range.strftime("%Y-%m-%d %H:%M:%S"),
        "location_id": station["location_id"],
        "station_name": station["station_name"],
        "river_basin": station["river_basin"],
        "state": station["state"],
        "latitude": station["latitude"],
        "longitude": station["longitude"],
        "elevation_m": station["elevation_m"],
        "terrain_slope_deg": station["terrain_slope_deg"],
        "rainfall_mm": rainfall_mm,
        "river_level_m": river_level,
        "river_danger_level_m": station["danger_level_m"],
        "temperature_c": temperature_c,
        "humidity_pct": humidity_pct,
        "soil_moisture_pct": soil_moisture,
        "soil_type": station["soil_type"],
        "flood_event": flood_occurrence,
        "flood_severity": severity,
    })
    
    # 7. Novel Target: flood_within_next_24h
    # In 6-hour intervals, 24 hours corresponds to next 4 steps: (t+1, t+2, t+3, t+4)
    # strictly strictly strictly future (no current t included)
    future_flood_24h = np.zeros(n_steps, dtype=int)
    for t in range(n_steps):
        # future window strictly t+1 to t+4
        future_slice = flood_occurrence[t+1 : min(t + 5, n_steps)]
        if len(future_slice) > 0 and np.any(future_slice == 1):
            future_flood_24h[t] = 1
        else:
            future_flood_24h[t] = 0
            
    df["flood_within_next_24h"] = future_flood_24h
    return df


def main():
    print("[1/4] Initializing Environmental Dataset Generation Pipeline...")
    
    # 2 years of 6-hourly environmental readings: 2023-01-01 to 2024-12-31
    date_range = pd.date_range(start="2023-01-01 00:00:00", end="2024-12-31 18:00:00", freq="6h")
    print(f"      Time horizon: {date_range[0]} to {date_range[-1]} ({len(date_range)} time steps per station)")
    
    all_stations_data = []
    for idx, station in enumerate(STATIONS):
        print(f"      Generating hydro-meteorological series for {station['location_id']} - {station['station_name']} ({station['river_basin']} Basin)...")
        station_df = generate_station_timeseries(station, date_range, seed=42 + idx * 101)
        all_stations_data.append(station_df)
        
    full_df = pd.concat(all_stations_data, ignore_index=True)
    
    # Sort chronologically, then by location
    full_df["dt"] = pd.to_datetime(full_df["timestamp"])
    full_df = full_df.sort_values(by=["dt", "location_id"]).drop(columns=["dt"]).reset_index(drop=True)
    
    raw_dir = os.path.join("data", "raw")
    sample_dir = os.path.join("data", "sample")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)
    
    raw_file = os.path.join(raw_dir, "environmental_flood_data.csv")
    sample_file = os.path.join(sample_dir, "sample_environmental_data.csv")
    
    print(f"[2/4] Saving raw environmental dataset to {raw_file}...")
    full_df.to_csv(raw_file, index=False)
    
    print(f"[3/4] Creating labeled sample dataset ({sample_file})...")
    # Take first 500 records representing multiple basins for verification & testing
    sample_df = full_df.head(500).copy()
    sample_df.to_csv(sample_file, index=False)
    
    # Summary Metrics
    total_records = len(full_df)
    flood_events = full_df["flood_event"].sum()
    future_24h_events = full_df["flood_within_next_24h"].sum()
    print(f"[4/4] Dataset Generation Completed Successfully:")
    print(f"      - Total Records: {total_records:,}")
    print(f"      - Stations: {len(STATIONS)}")
    print(f"      - Historical Flood Instances: {flood_events:,} ({flood_events/total_records*100:.2f}%)")
    print(f"      - Future 24h Early Warning Positives: {future_24h_events:,} ({future_24h_events/total_records*100:.2f}%)")
    print(f"      - Max Recorded Rainfall: {full_df['rainfall_mm'].max():.2f} mm")
    print(f"      - Max Recorded River Level: {full_df['river_level_m'].max():.2f} m")


if __name__ == "__main__":
    main()
