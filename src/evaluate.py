
from pathlib import Path
import re
import joblib
import pandas as pd

from scipy.io import arff
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTest+.arff"
FIXED_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTest_fixed.arff"
model_path = BASE_DIR / "models" / "extra_trees.pkl"

print("Loading official test dataset...")

# Correct formatting in ARFF header without changing original data
lines = TEST_PATH.read_text(encoding="utf-8").splitlines(keepends=True)

data_index = next(
    i for i, line in enumerate(lines)
    if line.strip().lower() == "@data"
)

header = lines[:data_index]
rows = lines[data_index:]

header = [
    re.sub(r"([,{])\s+(['\"])", r"\1\2", line)
    for line in header
]
header = [
    re.sub(r",\s+(['\"])", r",\1", line)
    for line in header
]

FIXED_PATH.write_text(
    "".join(header + rows),
    encoding="utf-8"
)

# Load test data
data, metadata = arff.loadarff(str(FIXED_PATH))
df = pd.DataFrame(data)

# Decode categorical and target values
for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].apply(
        lambda value: value.decode("utf-8").strip()
        if isinstance(value, bytes)
        else str(value).strip()
    )

X_test = df.drop(columns=["class"])
y_test = df["class"]

# Load trained pipeline
model = joblib.load(model_path)

# Match training feature order
X_test = X_test[model.feature_names_in_]

print("Test records:", len(df))
print("Test features:", len(X_test.columns))
print("\nTest class distribution:")
print(y_test.value_counts())

# Predict
# Predict using selected validation threshold
THRESHOLD = 0.45

classes = list(model.classes_)
anomaly_index = classes.index("anomaly")

probabilities = model.predict_proba(X_test)[:, anomaly_index]

y_pred = [
    "anomaly" if probability >= THRESHOLD else "normal"
    for probability in probabilities
]

print(f"\nSelected Threshold: {THRESHOLD}")

# Evaluation
print("\n========== OFFICIAL TEST RESULTS ==========")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["anomaly", "normal"]
))

print("\nOfficial test evaluation completed!")
