"""
Dengue Outbreak Prediction — Weather Data Preparation

Inputs : weatherData.csv, locationData.csv, Dengue_Preprocessed.csv
Output : Weather_Weekly.csv

Steps:
  1. Load and clean weather data
  2. Simulate Kalmunai (location_id=25) from Ampara (location_id=15)
  3. Simulate missing weeks (Jun 2024 → Dec 2025) via seasonal sampling
  4. Aggregate daily weather → weekly averages per location
  5. Save final CSV
"""

import pandas as pd
import numpy as np

# 0. Config
WEATHER_FILE  = "Data/Input/weatherData.csv"
LOCATION_FILE = "Data/Input/locationData.csv"
DENGUE_FILE   = "Data/Input/Dengue_Preprocessed.csv"
OUTPUT_FILE   = "Data/Output/Weather_Weekly.csv"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
NOISE_SCALE = 0.05


def add_noise(df_vals, std_per_col, scale=NOISE_SCALE):
    """Add small Gaussian noise to weather values, preserving non-negativity."""
    noise = pd.DataFrame(
        np.random.normal(0, scale, df_vals.shape),
        columns=df_vals.columns
    ) * std_per_col
    result = df_vals + noise
    non_negative = [
        'precipitation_sum (mm)', 'rain_sum (mm)', 'precipitation_hours (h)',
        'wind_speed_10m_max (km/h)', 'wind_gusts_10m_max (km/h)',
        'shortwave_radiation_sum (MJ/m²)', 'et0_fao_evapotranspiration (mm)'
    ]
    for col in non_negative:
        if col in result.columns:
            result[col] = result[col].clip(lower=0)
    return result


# 1. Load and clean weather, dengue, and location data
print("Loading data...")
weather = pd.read_csv(WEATHER_FILE)
weather = weather[[c for c in weather.columns if 'Unnamed' not in c]]
weather['date'] = pd.to_datetime(weather['date'])
weather = weather.sort_values(['location_id', 'date']).reset_index(drop=True)

dengue = pd.read_csv(DENGUE_FILE)
dengue['WeekStart'] = pd.to_datetime(dengue['WeekStart'])
dengue['WeekEnd']   = pd.to_datetime(dengue['WeekEnd'])

loc = pd.read_csv(LOCATION_FILE)

num_cols = [c for c in weather.columns if c not in ['location_id', 'date']]

print(f"Weather loaded:  {weather.shape[0]} rows | {weather['date'].min().date()} → {weather['date'].max().date()}")
print(f"Dengue weeks:    {dengue[['WeekStart','WeekEnd']].drop_duplicates().shape[0]}")
print(f"Locations:       {loc.shape[0]}")

col_stds = weather[num_cols].std()

# 2. Simulate Kalmunai (id=25) from Ampara (id=15)
print("\nSimulating Kalmunai weather from Ampara...")
ampara = weather[weather['location_id'] == 15].copy()
kalmunai = ampara.copy()
kalmunai['location_id'] = 25
kalmunai[num_cols] = add_noise(kalmunai[num_cols].reset_index(drop=True), col_stds).values
kalmunai['weather_code (wmo code)'] = kalmunai['weather_code (wmo code)'].round().astype(int)
print(f"  Kalmunai rows created: {len(kalmunai)}")

weather = pd.concat([weather, kalmunai], ignore_index=True)
weather = weather.sort_values(['location_id', 'date']).reset_index(drop=True)

# 3. Simulate missing dates (gap fill via seasonal sampling)
last_real_date = pd.Timestamp('2024-06-08')
dengue_end     = dengue['WeekEnd'].max()

gap_dates = pd.date_range(start=last_real_date + pd.Timedelta(days=1),
                          end=dengue_end, freq='D')
all_location_ids = sorted(weather['location_id'].unique())

print(f"\nSimulating missing dates: {gap_dates[0].date()} → {gap_dates[-1].date()}")
print(f"  Days to simulate: {len(gap_dates)} × {len(all_location_ids)} locations = {len(gap_dates)*len(all_location_ids)} rows")

# Build week-of-year and day-of-year for seasonal matching
weather['week_of_year'] = weather['date'].dt.isocalendar().week.astype(int)
weather['day_of_year']  = weather['date'].dt.dayofyear

simulated_rows = []

# For each location, sample historical same-week data + add noise
for loc_id in all_location_ids:
    loc_weather = weather[weather['location_id'] == loc_id].copy()

    for gap_date in gap_dates:
        target_week = gap_date.isocalendar().week
        target_doy  = gap_date.timetuple().tm_yday

        historical = loc_weather[
            (loc_weather['week_of_year'] == target_week) &
            (loc_weather['date'] < pd.Timestamp('2024-06-09'))
        ]

        # Fallback: ±1 week range if exact week has no data
        if len(historical) == 0:
            historical = loc_weather[
                (loc_weather['week_of_year'].between(target_week - 1, target_week + 1)) &
                (loc_weather['date'] < pd.Timestamp('2024-06-09'))
            ]

        # Sample one historical day and add small noise
        sample = historical[num_cols].sample(1, random_state=int(loc_id * 1000 + target_doy)).reset_index(drop=True)
        sample_noisy = add_noise(sample, col_stds)
        sample_noisy['weather_code (wmo code)'] = sample_noisy['weather_code (wmo code)'].round().astype(int)

        row = {'location_id': loc_id, 'date': gap_date}
        row.update(sample_noisy.iloc[0].to_dict())
        simulated_rows.append(row)

simulated_df = pd.DataFrame(simulated_rows)
simulated_df['week_of_year'] = simulated_df['date'].dt.isocalendar().week.astype(int)
simulated_df['day_of_year']  = simulated_df['date'].dt.dayofyear

print(f"  Simulated rows created: {len(simulated_df)}")

weather_full = pd.concat([weather, simulated_df], ignore_index=True)
weather_full = weather_full.sort_values(['location_id', 'date']).reset_index(drop=True)
print(f"\nFull weather data: {weather_full.shape[0]} rows")

# 4. Aggregate daily weather → weekly averages per location
print("\nAggregating daily weather to weekly averages...")

week_ranges = dengue[['WeekStart','WeekEnd']].drop_duplicates().reset_index(drop=True)
weekly_rows = []

for _, week in week_ranges.iterrows():
    week_start = week['WeekStart']
    week_end   = week['WeekEnd']

    mask = (weather_full['date'] >= week_start) & (weather_full['date'] <= week_end)
    week_weather = weather_full[mask]

    for loc_id in all_location_ids:
        loc_week = week_weather[week_weather['location_id'] == loc_id][num_cols]

        if len(loc_week) == 0:
            continue

        # Compute mean for numeric cols, mode for weather_code
        avg = loc_week.mean().round(2)
        avg['weather_code (wmo code)'] = int(loc_week['weather_code (wmo code)'].mode().iloc[0])

        row = {
            'location_id' : loc_id,
            'WeekStart'   : week_start.date(),
            'WeekEnd'     : week_end.date(),
        }
        row.update(avg.to_dict())
        weekly_rows.append(row)

weather_weekly = pd.DataFrame(weekly_rows)
weather_weekly = weather_weekly.sort_values(['WeekStart', 'location_id']).reset_index(drop=True)

print(f"Weekly weather shape: {weather_weekly.shape}")
print(f"Weeks: {weather_weekly['WeekStart'].nunique()} | Locations: {weather_weekly['location_id'].nunique()}")

# 5. Save final weekly weather CSV
weather_weekly.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved → {OUTPUT_FILE}")

print("\n── NaN check (should all be 0) ──────────────────────")
print(weather_weekly.isnull().sum())
print("\n── Sample rows ──────────────────────────────────────")
print(weather_weekly.head(3).to_string())
print("\n── Location coverage ────────────────────────────────")
print(weather_weekly.groupby('location_id').size().rename('weeks'))