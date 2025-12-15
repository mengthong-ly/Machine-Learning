import pandas as pd

# =========================
# 1. LOAD BASE ML DATASET
# =========================

INPUT_PATH = "Cleaned_Data/final_ml_dataset.csv"
df = pd.read_csv(INPUT_PATH)

print("Base ML dataset loaded")

# =========================
# 2. FEATURE ENGINEERING
# =========================

# Temperature buckets (new engineered feature)
def temperature_bucket(temp):
    if temp < 20:
        return "cold"
    elif temp < 28:
        return "mild"
    else:
        return "hot"

df["temp_bucket"] = df["temperature"].apply(temperature_bucket)

# Rain flag
df["is_rainy"] = df["rain"].apply(lambda x: 1 if x > 0 else 0)

# =========================
# 3. OUTFIT LABEL RULES
# =========================

def label_outfit(row):
    if row["is_rainy"] == 1:
        return "Rainwear"
    if row["temp_bucket"] == "cold":
        return "Jacket"
    if row["temp_bucket"] == "hot":
        return "Light"
    if row["wind_speed"] >= 20:
        return "Sporty"
    return "Formal"

df["outfit_label"] = df.apply(label_outfit, axis=1)

print("Outfit labels created")

# =========================
# 4. PERFUME LABEL RULES
# =========================

def label_perfume(row):
    if row["temp_bucket"] == "hot":
        return "Citrus"
    if row["temp_bucket"] == "cold":
        return "Woody"
    if row["is_rainy"] == 1:
        return "Fresh"
    if row["humidity"] >= 70:
        return "Floral"
    return "Floral"

df["perfume_label"] = df.apply(label_perfume, axis=1)

print("Perfume labels created")

# =========================
# 5. FINAL INSPECTION
# =========================

print("\n===== LABELED DATASET INFO =====")
print(df[[
    "temperature",
    "humidity",
    "wind_speed",
    "rain",
    "temp_bucket",
    "outfit_label",
    "perfume_label"
]].head())

print("\nLabel distribution (Outfit):")
print(df["outfit_label"].value_counts())

print("\nLabel distribution (Perfume):")
print(df["perfume_label"].value_counts())

# =========================
# 6. SAVE LABELED DATASET (FIXED)
# =========================

OUTPUT_PATH = "Cleaned_Data/final_ml_labeled_dataset.csv"

df.to_csv(OUTPUT_PATH, index=False)

print(f"\n✅ Labeled dataset successfully saved to: {OUTPUT_PATH}")
print("Columns saved:", list(df.columns))
