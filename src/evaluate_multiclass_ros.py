
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "nsl-kdd"
MODEL_DIR = BASE_DIR / "models" / "multiclass"
REPORT_DIR = BASE_DIR / "reports" / "multiclass"

TEST_FILE = DATA_DIR / "KDDTest_multiclass.csv"
MODEL_FILE = MODEL_DIR / "random_forest_ros_full.pkl"

TARGET = "attack_category"
DROP_COLUMNS = ["attack_name", TARGET]

LABELS = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def main():

    print("Loading official test dataset...")

    test_df = pd.read_csv(TEST_FILE)

    X_test = test_df.drop(columns=DROP_COLUMNS)
    y_test = test_df[TARGET]

    print("\nLoading Random Forest model...")

    model = joblib.load(MODEL_FILE)

    print("\nPredicting test data...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=LABELS
    )

    print("\n" + "=" * 55)
    print("RANDOM FOREST - OFFICIAL TEST RESULTS")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print("Labels:", LABELS)
    print(cm)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_file = REPORT_DIR / "random_forest_ros_test_report.txt"

    with open(report_file, "w", encoding="utf-8") as file:
        file.write("Random Forest - Official Test Results\n\n")
        file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
        file.write(f"Macro F1: {macro_f1:.4f}\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(cm))

    print("\nReport saved:", report_file)


if __name__ == "__main__":
    main()
