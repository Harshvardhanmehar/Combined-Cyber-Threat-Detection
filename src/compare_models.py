
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTrain_clean.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["class"])
y = df["class"]

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

print("Total records:", len(df))
print("Categorical features:", categorical_features)
print("Numerical features:", len(numerical_features))

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    anomaly_precision = precision_score(
        y_val,
        predictions,
        pos_label="anomaly",
        zero_division=0
    )

    anomaly_recall = recall_score(
        y_val,
        predictions,
        pos_label="anomaly",
        zero_division=0
    )

    anomaly_f1 = f1_score(
        y_val,
        predictions,
        pos_label="anomaly",
        zero_division=0
    )

    accuracy = accuracy_score(y_val, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Anomaly Precision": anomaly_precision,
        "Anomaly Recall": anomaly_recall,
        "Anomaly F1": anomaly_f1
    })

    print("\nClassification Report:")
    print(classification_report(y_val, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_val,
        predictions,
        labels=["anomaly", "normal"]
    ))

    joblib.dump(
        pipeline,
        MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl"
    )

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Anomaly Recall",
    ascending=False
)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nSaved comparison:",
      REPORT_DIR / "model_comparison.csv")

print("\nAll models trained successfully!")
