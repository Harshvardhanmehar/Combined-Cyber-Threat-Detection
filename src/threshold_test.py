
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "extra_trees.pkl"
TEST_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTest_fixed.arff"

from scipy.io import arff

model = joblib.load(MODEL_PATH)

data, metadata = arff.loadarff(str(TEST_PATH))
df = pd.DataFrame(data)

for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].apply(
        lambda value: value.decode("utf-8").strip()
        if isinstance(value, bytes)
        else str(value).strip()
    )

X_test = df.drop(columns=["class"])
y_test = df["class"]

X_test = X_test[model.feature_names_in_]

# Find anomaly probability column
classes = list(model.classes_)
anomaly_index = classes.index("anomaly")

probabilities = model.predict_proba(X_test)[:, anomaly_index]

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:

    predictions = np.where(
        probabilities >= threshold,
        "anomaly",
        "normal"
    )

    precision = precision_score(
        y_test, predictions,
        pos_label="anomaly",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        pos_label="anomaly",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        pos_label="anomaly",
        zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["anomaly", "normal"]
)

tn_or_fn, fn_or_fp = cm[0]
fp_or_tn, tn_or_fn2 = cm[1]

print("Confusion Matrix:")
print(cm)