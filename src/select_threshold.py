
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTrain_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "extra_trees.pkl"

print("Loading training dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["class"])
y = df["class"]

# Recreate the same validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load Extra Trees model trained on 80% training data
model = joblib.load(MODEL_PATH)

X_val = X_val[model.feature_names_in_]

classes = list(model.classes_)
anomaly_index = classes.index("anomaly")

probabilities = model.predict_proba(X_val)[:, anomaly_index]

print("\n========== VALIDATION THRESHOLD RESULTS ==========")

results = []

for threshold in np.arange(0.20, 0.71, 0.05):

    predictions = np.where(
        probabilities >= threshold,
        "anomaly",
        "normal"
    )

    precision = precision_score(
        y_val, predictions,
        pos_label="anomaly",
        zero_division=0
    )

    recall = recall_score(
        y_val, predictions,
        pos_label="anomaly",
        zero_division=0
    )

    f1 = f1_score(
        y_val, predictions,
        pos_label="anomaly",
        zero_division=0
    )

    results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

# Choose best F1 among thresholds with at least 90% precision
eligible = [
    result for result in results
    if result["Precision"] >= 0.90
]

if eligible:
    best = max(eligible, key=lambda item: item["F1"])

    print("\n========== SELECTED THRESHOLD ==========")
    print(best)

    predictions = np.where(
        probabilities >= best["Threshold"],
        "anomaly",
        "normal"
    )

    print("\nValidation Confusion Matrix:")
    print(confusion_matrix(
        y_val,
        predictions,
        labels=["anomaly", "normal"]
    ))
else:
    print("\nNo threshold achieved the minimum precision requirement.")

print("\nThreshold selection completed!")
