import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# =========================
# 0. SETUP
# =========================

os.makedirs("models", exist_ok=True)

# =========================
# 1. LOAD DATA
# =========================

df = pd.read_csv("Cleaned_Data/final_ml_labeled_dataset.csv")
print("Labeled dataset loaded")

# =========================
# 2. FEATURES & TARGET
# =========================

X = df[
    ["temperature", "humidity", "wind_speed", "rain", "uv_index", "cloud", "condition_text"]
]

y = df["outfit_label"]

# =========================
# 3. PREPROCESSING PIPELINE
# =========================

numeric_features = ["temperature", "humidity", "wind_speed", "rain", "uv_index", "cloud"]
categorical_features = ["condition_text"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# =========================
# 4. TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 5. MODELS (FINAL SELECTION)
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    "SVM (Linear)": SVC(kernel="linear")
}

# =========================
# 6. TRAIN & EVALUATE
# =========================

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    f1 = f1_score(y_test, preds, average="weighted")
    results[name] = f1

    model_file = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(pipeline, f"models/{model_file}_outfit.pkl")

    print(f"{name} F1-score: {f1:.4f}")

# =========================
# 7. FINAL COMPARISON
# =========================

print("\n===== FINAL MODEL COMPARISON (OUTFIT) =====")
for model, score in results.items():
    print(f"{model}: {score:.4f}")
