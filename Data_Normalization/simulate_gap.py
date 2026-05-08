"""
Dengue Outbreak Prediction — Dynamic Gap Simulation

Features:
  1. Automatic "Today" Detection
  2. Stochastic Historical Sampling (Preserves Seasonality)
  3. Dynamic Lag & Rolling Mean Calculation
  4. Future Buffer for "Next 7 Day" Forecasting
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# 0. Config

INPUT_FILE  = "Data/Input/Final_Dataset.xlsx"
OUTPUT_FILE = "Data/Output/Final_Dataset_simulated.xlsx"
RANDOM_SEED = 42
NOISE_SCALE = 0.05

np.random.seed(RANDOM_SEED)

# 1. Load existing dataset
print("Loading dataset for real-time synchronization...")
if not os.path.exists(INPUT_FILE):
    print(f"ERROR: {INPUT_FILE} not found. Run Merge.py first.")
    exit()

df = pd.read_excel(INPUT_FILE)
df["WeekStart"] = pd.to_datetime(df["WeekStart"])
df["WeekEnd"]   = pd.to_datetime(df["WeekEnd"])

# 2. Detect gap between last entry and today
today = pd.Timestamp(datetime.now())
last_entry = df['WeekStart'].max()
target_date = today + timedelta(days=(7 + (6 - today.weekday())))

if last_entry >= target_date:
    print("Dataset is already up to date. No simulation needed.")
    exit()

gap_starts = pd.date_range(start=last_entry + timedelta(days=7), end=target_date, freq="7D")

print("-" * 50)
print(f"Today's Date     : {today.date()}")
print(f"Last Real Entry  : {last_entry.date()}")
print(f"Simulating Until : {target_date.date()} ({len(gap_starts)} weeks)")
print("-" * 50)

weather_cols = [
    "weather_code (wmo code)", "temperature_2m_max (°C)", "temperature_2m_min (°C)",
    "temperature_2m_mean (°C)", "apparent_temperature_max (°C)", "apparent_temperature_min (°C)",
    "apparent_temperature_mean (°C)", "precipitation_sum (mm)", "rain_sum (mm)",
    "precipitation_hours (h)", "wind_speed_10m_max (km/h)", "wind_gusts_10m_max (km/h)",
    "shortwave_radiation_sum (MJ/m²)", "et0_fao_evapotranspiration (mm)"
]

# 3. Prepare simulation variables
col_stds = df[weather_cols].std()
districts = sorted(df["District"].unique())
all_new_rows = []
rolling_df = df.copy().sort_values(["WeekStart", "District"])

# 4. Simulate week by week
for week_idx, week_start in enumerate(gap_starts):
    week_end = week_start + timedelta(days=6)
    woy      = int(week_start.isocalendar().week)
    month    = week_start.month
    year     = week_start.year
    week_rows = []

    for district in districts:
        # Sample historical cases for the same week-of-year
        hist = df[(df["District"] == district) & (df["WeekOfYear"] == woy)]["WeeklyCases"]
        if len(hist) == 0:
            hist = df[(df["District"] == district) & (df["WeekOfYear"].between(woy-1, woy+1))]["WeeklyCases"]

        base_cases = float(hist.sample(1).iloc[0])
        simulated_cases = max(0, round(base_cases + np.random.normal(0, 2)))

        hist_weather = df[(df["District"] == district) & (df["WeekOfYear"] == woy)][weather_cols]
        sample_weather = hist_weather.sample(1).iloc[0].copy()

        # Compute dynamic lag features from rolling history
        dist_history = rolling_df[rolling_df["District"] == district].sort_values("WeekStart")["WeeklyCases"].tolist()
        l1 = dist_history[-1] if len(dist_history) >= 1 else simulated_cases
        l2 = dist_history[-2] if len(dist_history) >= 2 else l1
        l3 = dist_history[-3] if len(dist_history) >= 3 else l2
        l4 = dist_history[-4] if len(dist_history) >= 4 else l3

        dist_info = df[df["District"] == district].iloc[0]
        row = {
            "WeekStart": week_start, "WeekEnd": week_end, "Year": year, "Month": month, "WeekOfYear": woy,
            "District": district, "District_Encoded": int(dist_info["District_Encoded"]),
            "latitude": dist_info["latitude"], "longitude": dist_info["longitude"], "elevation": dist_info["elevation"],
            "WeeklyCases": simulated_cases, "Lag_1": l1, "Lag_2": l2, "Lag_3": l3, "Lag_4": l4,
            "RollingMean_4w": round(np.mean([l1, l2, l3, l4]), 2), "Target_NextWeek": 0
        }
        for col in weather_cols:
            row[col] = round(float(sample_weather[col]), 2)
        week_rows.append(row)

    new_week_df = pd.DataFrame(week_rows)
    rolling_df = pd.concat([rolling_df, new_week_df], ignore_index=True)
    all_new_rows.extend(week_rows)
    print(f"Simulated Week: {week_start.date()} [OK]")

# 5. Recalculate Target_NextWeek for entire dataset
new_df = pd.DataFrame(all_new_rows)
df_extended = pd.concat([df, new_df], ignore_index=True).sort_values(["WeekStart", "District"])
df_extended["Target_NextWeek"] = df_extended.groupby("District")["WeeklyCases"].shift(-1)
df_extended["Target_NextWeek"] = df_extended["Target_NextWeek"].fillna(0)
df_extended["WeekStart"] = df_extended["WeekStart"].dt.strftime('%Y-%m-%d')
df_extended["WeekEnd"]   = df_extended["WeekEnd"].dt.strftime('%Y-%m-%d')

# 6. Save extended dataset
df_extended.to_excel(OUTPUT_FILE, index=False)
print("-" * 50)
print(f"SUCCESS: Dataset synchronized up to {target_date.date()}")
print(f"Final Count: {len(df_extended)} rows saved to {OUTPUT_FILE}")