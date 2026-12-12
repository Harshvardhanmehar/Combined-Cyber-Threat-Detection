
from pathlib import Path
import joblib
import pandas as pd

from sklearn.base import clone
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
BASE_MODEL = BASE_DIR / "models/extra_trees.pkl"
NEW_MODEL = BASE_DIR / "models/extra_trees_threshold_candidate.pkl"

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["class"])
y = df["class"].astype(str).str.strip().str.lower()

print("Dataset:", X.shape)
print("\nClass distribution:")
print(y.value_counts())

# Split BEFORE fitting the new model
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))

# Load original pipeline configuration
print("\nLoading Extra Trees configuration...")
original_model = joblib.load(BASE_MODEL)

# Create a fresh, unfitted copy
model = clone(original_model)

print("\nTraining fresh Extra Trees model...")
model.fit(X_train, y_train)

# Save new candidate model
joblib.dump(model, NEW_MODEL)
print("\nNew model saved:", NEW_MODEL)

# Validation probabilities
print("\nEvaluating validation data...")

probabilities = model.predict_proba(X_val)

classes = list(model.classes_)
anomaly_index = classes.index("anomaly")

anomaly_probabilities = probabilities[:, anomaly_index]

thresholds = [0.50, 0.40, 0.30, 0.20]

results = []

print("\n========== PROPER THRESHOLD COMPARISON ==========")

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

    fpr = fp / (fp + tn)

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Attack_Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "False_Positive_Rate": round(fpr, 4),
        "False_Negatives": int(fn),
        "False_Positives": int(fp)
    })

    print(f"\nThreshold: {threshold}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Attack Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"False Positive Rate: {fpr:.4f}")
    print("Confusion Matrix:")
    print(cm)

# Save report
report_dir = BASE_DIR / "reports/multiclass"
report_dir.mkdir(parents=True, exist_ok=True)

report_path = report_dir / "binary_proper_threshold_comparison.csv"

results_df = pd.DataFrame(results)
results_df.to_csv(report_path, index=False)

print("\n========== FINAL RESULTS ==========")
print(results_df.to_string(index=False))

print("\nReport saved:", report_path)
print("\nExperiment completed!")
