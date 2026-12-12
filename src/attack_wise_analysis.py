
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "nsl-kdd"
    / "KDDTest_multiclass.csv"
)

MODEL_FILE = (
    BASE_DIR / "models" / "multiclass"
    / "extra_trees_multiclass.pkl"
)

REPORT_DIR = BASE_DIR / "reports" / "multiclass"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "attack_category"
DROP_COLUMNS = ["attack_name", TARGET]


def main():

    print("Loading test dataset...")

    df = pd.read_csv(DATA_FILE)

    X_test = df.drop(columns=DROP_COLUMNS)
    y_test = df[TARGET]

    attack_names = df["attack_name"]

    print("\nLoading Extra Trees model...")

    model = joblib.load(MODEL_FILE)

    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    results = pd.DataFrame({
        "attack_name": attack_names,
        "actual": y_test,
        "predicted": predictions
    })

    results["correct"] = (
        results["actual"] == results["predicted"]
    )

    print("\n" + "=" * 65)
    print("ATTACK-WISE DETECTION PERFORMANCE")
    print("=" * 65)

    summary = (
        results.groupby(["actual", "attack_name"])
        .agg(
            total=("correct", "size"),
            detected=("correct", "sum")
        )
        .reset_index()
    )

    summary["detection_rate"] = (
        summary["detected"] / summary["total"] * 100
    )

    summary["missed"] = (
        summary["total"] - summary["detected"]
    )

    summary = summary.sort_values(
        ["actual", "detection_rate"]
    )

    print(
        summary.to_string(
            index=False,
            formatters={
                "detection_rate": "{:.2f}%".format
            }
        )
    )

    output_file = (
        REPORT_DIR / "attack_wise_analysis.csv"
    )

    summary.to_csv(output_file, index=False)

    print("\nAnalysis saved:", output_file)


if __name__ == "__main__":
    main()
