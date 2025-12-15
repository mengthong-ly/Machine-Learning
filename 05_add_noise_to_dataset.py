import pandas as pd
import numpy as np

# =========================
# CONFIG
# =========================

INPUT_PATH = "Cleaned_Data/final_ml_labeled_dataset.csv"
OUTPUT_PATH = "Cleaned_Data/final_ml_labeled_dataset_noisy.csv"

NOISE_RATIO = 0.05  # 5% label noise
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# =========================
# LOAD DATA
# =========================

df = pd.read_csv(INPUT_PATH)
print("Labeled dataset loaded")

labels = df["outfit_label"].unique().tolist()
print("Available outfit labels:", labels)

# =========================
# ADD NOISE
# =========================

n_samples = len(df)
n_noisy = int(NOISE_RATIO * n_samples)

noisy_indices = np.random.choice(df.index, size=n_noisy, replace=False)

def random_other_label(current_label):
    choices = [l for l in labels if l != current_label]
    return np.random.choice(choices)

df.loc[noisy_indices, "outfit_label"] = df.loc[
    noisy_indices, "outfit_label"
].apply(random_other_label)

print(f"Injected noise into {n_noisy} samples ({NOISE_RATIO*100:.1f}%)")

# =========================
# SAVE NEW DATASET
# =========================

df.to_csv(OUTPUT_PATH, index=False)
print(f"✅ Noisy dataset saved to {OUTPUT_PATH}")
