
from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "nsl-kdd"
MODEL_DIR = BASE_DIR / "models" / "multiclass"
REPORT_DIR = BASE_DIR / "reports" / "multiclass"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "KDDTrain_multiclass.csv"
TEST_FILE = DATA_DIR / "KDDTest_multiclass.csv"

TARGET = "attack_category"
DROP_COLUMNS = ["attack_name", TARGET]

CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag"
]

def main():
    print("Loading multiclass datasets...")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df.drop(columns=DROP_COLUMNS)
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=DROP_COLUMNS)
    y_test = test_df[TARGET]

    numerical_features = [
        col for col in X_train.columns
        if col not in CATEGORICAL_FEATURES
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                ExtraTreesClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced"
                )
            )
        ]
    )

    print("\nTraining Extra Trees multiclass model...")
    model.fit(X_train, y_train)

    print("\nEvaluating on official test dataset...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    labels = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("\nConfusion Matrix:")
    print(cm)

    model_path = MODEL_DIR / "extra_trees_multiclass.pkl"
    joblib.dump(model, model_path)

    report_path = REPORT_DIR / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(cm))

    print("\nModel saved:", model_path)
    print("Report saved:", report_path)
    print("\nMulticlass training completed!")


if __name__ == "__main__":
    main()
