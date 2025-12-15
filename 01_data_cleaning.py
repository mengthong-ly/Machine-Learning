import pandas as pd
import numpy as np
import os

# =========================
# 0. CREATE OUTPUT FOLDER
# =========================

OUTPUT_DIR = "Cleaned_Data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 1. LOAD DATASETS
# =========================

fashion_df = pd.read_csv("Data/season fashion dataset - multilabel 2.csv")
perfume_df = pd.read_csv("Data/Perfumes_dataset.csv")
weather_df = pd.read_csv("Data/FinalProject-Machine learning - GlobalWeatherRepository.csv")
fra_df = pd.read_csv("Data/FinalProject-Machine learning - fra_cleaned.csv")

print("Datasets loaded successfully")

# =========================
# 2. BASIC INSPECTION FUNCTION
# =========================

def inspect_df(df, name):
    print(f"\n===== {name} DATASET =====")
    print("Shape:", df.shape)
    print("\nInfo:")
    print(df.info())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

inspect_df(fashion_df, "Fashion")
inspect_df(perfume_df, "Perfume")
inspect_df(weather_df, "Weather")
inspect_df(fra_df, "FRA")

# =========================
# 3. CLEAN FASHION DATASET
# =========================

fashion_df = fashion_df.drop_duplicates()
fashion_df.columns = fashion_df.columns.str.lower().str.strip()

threshold = 0.5 * len(fashion_df)
fashion_df = fashion_df.dropna(axis=1, thresh=threshold)
fashion_df = fashion_df.fillna("Unknown")

print("\nFashion dataset cleaned")

# =========================
# 4. CLEAN PERFUME DATASET (UPDATED)
# =========================

perfume_df = perfume_df.drop_duplicates()
perfume_df.columns = perfume_df.columns.str.lower().str.strip()

# Rename columns to standard names (if needed)
rename_map = {
    "perfume": "perfume_name",
    "category": "fragrance_family"
}
perfume_df.rename(columns=rename_map, inplace=True)

# Keep useful columns for ML + UI
keep_columns = [
    "perfume_name",
    "brand",
    "fragrance_family",
    "target_audience",
    "longevity"
]

perfume_df = perfume_df[[c for c in keep_columns if c in perfume_df.columns]]

# Drop rows without fragrance family (critical)
perfume_df = perfume_df.dropna(subset=["fragrance_family"])

# Fill remaining missing values (UI safe)
perfume_df["brand"] = perfume_df["brand"].fillna("Unknown")
perfume_df["target_audience"] = perfume_df["target_audience"].fillna("Unisex")
perfume_df["longevity"] = perfume_df["longevity"].fillna("Unknown")

print("\nPerfume dataset cleaned (ML + UI ready)")

# =========================
# 5. CLEAN WEATHER DATASET
# =========================

weather_df.columns = weather_df.columns.str.lower().str.strip()

numeric_cols = ["temperature", "humidity", "wind_speed", "rain"]
for col in numeric_cols:
    if col in weather_df.columns:
        weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")

weather_df = weather_df.dropna(subset=[c for c in numeric_cols if c in weather_df.columns])

if "temperature" in weather_df.columns:
    weather_df = weather_df[
        (weather_df["temperature"] > -30) &
        (weather_df["temperature"] < 60)
    ]

if "humidity" in weather_df.columns:
    weather_df = weather_df[
        (weather_df["humidity"] >= 0) &
        (weather_df["humidity"] <= 100)
    ]

print("\nWeather dataset cleaned")

# =========================
# 6. VERIFY FRA DATASET
# =========================

fra_df = fra_df.drop_duplicates()
fra_df.columns = fra_df.columns.str.lower().str.strip()

print("\nFRA dataset verified")

# =========================
# 7. DATASET SUMMARY
# =========================

def summarize(df, name):
    return {
        "Dataset": name,
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Missing Values": int(df.isnull().sum().sum())
    }

summary = pd.DataFrame([
    summarize(fashion_df, "Fashion"),
    summarize(perfume_df, "Perfume"),
    summarize(weather_df, "Weather"),
    summarize(fra_df, "FRA")
])

print("\n===== DATASET SUMMARY =====")
print(summary)

# =========================
# 8. SAVE CLEAN DATASETS
# =========================

fashion_df.to_csv(f"{OUTPUT_DIR}/clean_fashion.csv", index=False)
perfume_df.to_csv(f"{OUTPUT_DIR}/clean_perfume.csv", index=False)
weather_df.to_csv(f"{OUTPUT_DIR}/clean_weather.csv", index=False)
fra_df.to_csv(f"{OUTPUT_DIR}/clean_fra.csv", index=False)

print(f"\nAll clean datasets saved in '{OUTPUT_DIR}/' folder successfully")
