"""
Dengue Outbreak Prediction — Preprocessing Script

Inputs : Dengue_Data_Updated.csv, locationData.csv
Output : Dengue_Preprocessed.csv

Steps:
  1. Fix district name inconsistencies
  2. Drop CumulativeCases
  3. Parse dates and sort chronologically
  4. Engineer temporal features (Year, Month, WeekOfYear)
  5. Engineer lag features (Lag_1 … Lag_4)
  6. Engineer rolling mean (RollingMean_4w)
  7. Create prediction target (Target_NextWeek)
  8. Drop NaN rows
  9. Label-encode District using locationData.csv
 10. Save final CSV
"""

import pandas as pd

# 0. Config
INPUT_FILE    = "Data/Input/Dengue_Data_Updated.csv"
LOCATION_FILE = "Data/Input/locationData.csv"
OUTPUT_FILE   = "Data/Output/Dengue_Preprocessed.csv"

# 1. Load raw dengue data
df = pd.read_csv(INPUT_FILE)
print(f"Loaded:  {df.shape[0]} rows × {df.shape[1]} columns")

# 2. Fix district name inconsistencies
name_fix = {
    "NuwaraEliya" : "Nuwara Eliya",
    "Kalmune"     : "Kalmunai",
    "Anuradhapur" : "Anuradhapura",
    "Monaragala"  : "Moneragala",
}
df["District"] = df["District"].replace(name_fix)
print(f"Districts after fix: {sorted(df['District'].unique())}")

# 3. Drop CumulativeCases (not needed for prediction)
df = df.drop(columns=["CumulativeCases"])

# 4. Parse dates and sort chronologically
df["WeekStart"] = pd.to_datetime(
    df["PublicationDate"].str.split(" - ").str[0].str.strip(),
    format="%Y.%m.%d"
)
df["WeekEnd"] = pd.to_datetime(
    df["PublicationDate"].str.split(" - ").str[1].str.strip(),
    format="%Y.%m.%d"
)
df = df.sort_values(["WeekStart", "District"]).reset_index(drop=True)

# 5. Engineer temporal features
df["Year"]       = df["WeekStart"].dt.year
df["Month"]      = df["WeekStart"].dt.month
df["WeekOfYear"] = df["WeekStart"].dt.isocalendar().week.astype(int)

df = df.sort_values(["District", "WeekStart"]).reset_index(drop=True)

# 6. Engineer lag features (Lag_1 … Lag_4)
for lag in [1, 2, 3, 4]:
    df[f"Lag_{lag}"] = df.groupby("District")["WeeklyCases"].shift(lag)

# 7. Engineer rolling mean (4-week window)
df["RollingMean_4w"] = (
    df.groupby("District")["WeeklyCases"]
    .transform(lambda x: x.shift(1).rolling(4).mean())
    .round(2)
)

# 8. Create prediction target (next week's cases)
df["Target_NextWeek"] = df.groupby("District")["WeeklyCases"].shift(-1)

# 9. Drop NaN rows created by lag/rolling/target
rows_before = len(df)
df = df.dropna().reset_index(drop=True)
print(f"Dropped {rows_before - len(df)} NaN rows  →  {len(df)} rows remaining")

# 10. Label-encode District using locationData.csv
loc = pd.read_csv(LOCATION_FILE)
loc["city_name"] = loc["city_name"].replace({
    "Kilinochchi[1]" : "Kilinochchi",
    "Moneragala"     : "Moneragala",
})

district_map = dict(zip(loc["city_name"], loc["location_id"]))
df["District_Encoded"] = df["District"].map(district_map)

unmatched = df[df["District_Encoded"].isna()]["District"].unique()
if len(unmatched) > 0:
    print(f"\n⚠️  WARNING — these districts had no match in locationData.csv: {unmatched}")
else:
    print("\nAll districts matched to locationData.csv ✓")

print("\nDistrict encoding (from locationData.csv):")
for _, row in loc.sort_values("location_id").iterrows():
    print(f"  {int(row['location_id']):2d}  {row['city_name']}")

# 11. Reorder columns and save
final_cols = [
    "WeekStart", "WeekEnd", "Year", "Month", "WeekOfYear",
    "District", "District_Encoded", "WeeklyCases",
    "Lag_1", "Lag_2", "Lag_3", "Lag_4", "RollingMean_4w",
    "Target_NextWeek",
]
df = df[final_cols].sort_values(["WeekStart", "District"]).reset_index(drop=True)

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved  →  {OUTPUT_FILE}")
print(f"Final shape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\n── Column overview ──────────────────────────────────")
print(df.dtypes)
print("\n── First 3 rows ─────────────────────────────────────")
print(df.head(3).to_string())
print("\n── NaN check (should all be 0) ──────────────────────")
print(df.isnull().sum())