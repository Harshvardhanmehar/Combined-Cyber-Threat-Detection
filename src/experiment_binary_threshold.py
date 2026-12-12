
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/nsl-kdd/KDDTrain_clean.csv"
MODEL_PATH = BASE_DIR / "models/extra_trees.pkl"

print("Loading training dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["class"])

# Convert original binary labels into anomaly / normal
y = df["class"].astype(str).str.strip().str.lower()

print("\nOriginal classes:")
print(y.value_counts())

print("\nLoading existing Extra Trees model...")
model = joblib.load(MODEL_PATH)

# Separate training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nValidation records:", len(X_val))

# Get anomaly probability
print("\nGenerating validation probabilities...")

probabilities = model.predict_proba(X_val)

classes = list(model.classes_)
anomaly_index = classes.index("anomaly")

anomaly_probabilities = probabilities[:, anomaly_index]

thresholds = [0.50, 0.40, 0.30, 0.20]

results = []

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    predictions = [
        "anomaly" if p >= threshold else "normal"
        for p in anomaly_probabilities
    ]

    accuracy = accuracy_score(y_val, predictions)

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

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=["normal", "anomaly"]
    )

    tn, fp, fn, tp = cm.ravel()

    false_positive_rate = fp / (fp + tn)

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Attack_Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "False_Positive_Rate": round(false_positive_rate, 4),
        "False_Negatives": int(fn),
        "False_Positives": int(fp)
    })

    print(f"\nThreshold: {threshold}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Attack Precision: {precision:.4f}")
    print(f"Attack Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"False Positive Rate: {false_positive_rate:.4f}")
    print("Confusion Matrix:")
    print(cm)

# Save comparison
results_df = pd.DataFrame(results)

REPORT_DIR = BASE_DIR / "reports/multiclass"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORT_DIR / "binary_threshold_comparison.csv"

results_df.to_csv(output_path, index=False)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nReport saved:", output_path)
print("\nExperiment completed!")
