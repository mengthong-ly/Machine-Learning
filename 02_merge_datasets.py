import pandas as pd
import os

# =========================
# 1. LOAD CLEAN DATASETS
# =========================

BASE_DIR = "Cleaned_Data"

weather_df = pd.read_csv(f"{BASE_DIR}/clean_weather.csv")
fashion_df = pd.read_csv(f"{BASE_DIR}/clean_fashion.csv")
perfume_df = pd.read_csv(f"{BASE_DIR}/clean_perfume.csv")
fra_df = pd.read_csv(f"{BASE_DIR}/clean_fra.csv")

print("Clean datasets loaded successfully")

# =========================
# 2. SELECT WEATHER FEATURES FOR ML
# =========================
# We intentionally select only meaningful weather features

weather_features = [
    "country",
    "location_name",
    "temperature_celsius",
    "humidity",
    "wind_kph",
    "precip_mm",
    "condition_text",
    "uv_index",
    "cloud"
]

weather_ml_df = weather_df[weather_features].copy()

print("Weather features selected for ML")

# =========================
# 3. RENAME COLUMNS (STANDARDIZATION)
# =========================

weather_ml_df.rename(columns={
    "temperature_celsius": "temperature",
    "wind_kph": "wind_speed",
    "precip_mm": "rain"
}, inplace=True)

print("Weather columns standardized")

# =========================
# 4. ADD PLACEHOLDER COLUMNS (FOR NEXT STEP)
# =========================
# These will be filled during feature engineering & labeling

weather_ml_df["outfit_label"] = None
weather_ml_df["perfume_label"] = None

print("Target placeholder columns added")

# =========================
# 5. FINAL MERGED DATASET INSPECTION
# =========================

print("\n===== FINAL ML DATASET INFO =====")
print(weather_ml_df.info())

print("\nSample rows:")
print(weather_ml_df.head())

# =========================
# 6. SAVE FINAL ML DATASET
# =========================

OUTPUT_PATH = "Cleaned_Data/final_ml_dataset.csv"
weather_ml_df.to_csv(OUTPUT_PATH, index=False)

print(f"\nFinal ML dataset saved to {OUTPUT_PATH}")
