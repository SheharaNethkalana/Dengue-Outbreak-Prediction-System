"""
Dengue Outbreak Prediction — Merge Script

Inputs : Dengue_Preprocessed.csv, Weather_Weekly.csv, locationData.csv
Output : Final_Dataset.xlsx

Merge logic:
  1. Dengue + Weather  →  on District_Encoded = location_id AND WeekStart, WeekEnd
  2. Result + Location →  on District_Encoded = location_id (adds lat, lon, elevation)
  3. Drop redundant columns, reorder, save
"""

import pandas as pd

# 0. Config

DENGUE_FILE   = "Data/Input/Dengue_Preprocessed.csv"
WEATHER_FILE  = "Data/Input/Weather_Weekly.csv"
LOCATION_FILE = "Data/Input/locationData.csv"
OUTPUT_FILE   = "Data/Output/Final_Dataset.xlsx"

# 1. Load all three datasets
dengue  = pd.read_csv(DENGUE_FILE)
weather = pd.read_csv(WEATHER_FILE)
loc     = pd.read_csv(LOCATION_FILE)

print(f"Dengue  : {dengue.shape[0]} rows × {dengue.shape[1]} columns")
print(f"Weather : {weather.shape[0]} rows × {weather.shape[1]} columns")
print(f"Location: {loc.shape[0]} rows × {loc.shape[1]} columns")

# 2. Merge Dengue + Weather on District & Week
df = dengue.merge(
    weather,
    left_on  = ['District_Encoded', 'WeekStart', 'WeekEnd'],
    right_on = ['location_id',      'WeekStart', 'WeekEnd'],
    how='left'
)
df = df.drop(columns=['location_id'])

print(f"\nAfter Dengue + Weather merge : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  NaN check (weather cols)   : {df['temperature_2m_mean (°C)'].isna().sum()} missing")

# 3. Merge with Location data (lat, lon, elevation)
loc_keep = loc[['location_id', 'latitude', 'longitude', 'elevation']]
df = df.merge(
    loc_keep,
    left_on  = 'District_Encoded',
    right_on = 'location_id',
    how='left'
)
df = df.drop(columns=['location_id'])

print(f"After + Location merge       : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  NaN check (latitude)       : {df['latitude'].isna().sum()} missing")

# 4. Reorder columns for final output
final_cols = [
    'WeekStart', 'WeekEnd',
    'Year', 'Month', 'WeekOfYear',
    'District', 'District_Encoded',
    'latitude', 'longitude', 'elevation',
    'WeeklyCases', 'Lag_1', 'Lag_2', 'Lag_3', 'Lag_4', 'RollingMean_4w',
    'weather_code (wmo code)',
    'temperature_2m_max (°C)', 'temperature_2m_min (°C)', 'temperature_2m_mean (°C)',
    'apparent_temperature_max (°C)', 'apparent_temperature_min (°C)', 'apparent_temperature_mean (°C)',
    'precipitation_sum (mm)', 'rain_sum (mm)', 'precipitation_hours (h)',
    'wind_speed_10m_max (km/h)', 'wind_gusts_10m_max (km/h)',
    'shortwave_radiation_sum (MJ/m²)', 'et0_fao_evapotranspiration (mm)',
    'Target_NextWeek',
]
df = df[final_cols]

# 5. Format dates and save
df['WeekStart'] = pd.to_datetime(df['WeekStart']).dt.strftime('%Y-%m-%d')
df['WeekEnd']   = pd.to_datetime(df['WeekEnd']).dt.strftime('%Y-%m-%d')

df.to_excel(OUTPUT_FILE, index=False)
print(f"\nSaved  → {OUTPUT_FILE}")
print(f"Final shape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\n── NaN check (should all be 0) ──────────────────────")
print(df.isnull().sum())
print("\n── Column overview ──────────────────────────────────")
print(df.dtypes)
print("\n── First 3 rows ─────────────────────────────────────")
print(df.head(3).to_string())