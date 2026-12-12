
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "nsl-kdd"
REPORT_DIR = BASE_DIR / "reports" / "multiclass"

TRAIN_FILE = DATA_DIR / "KDDTrain_multiclass.csv"
TEST_FILE = DATA_DIR / "KDDTest_multiclass.csv"


def main():

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    train_counts = train["attack_name"].value_counts()
    test_counts = test["attack_name"].value_counts()

    comparison = pd.DataFrame({
        "train_count": train_counts,
        "test_count": test_counts
    }).fillna(0).astype(int)

    comparison["status"] = comparison["train_count"].apply(
        lambda x: "Unseen in training" if x == 0
        else "Very few training samples" if x < 100
        else "Available in training"
    )

    comparison = comparison.sort_values(
        ["train_count", "test_count"]
    )

    print("\nATTACK-WISE TRAIN VS TEST DISTRIBUTION")
    print("=" * 65)
    print(comparison.to_string())

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output = REPORT_DIR / "attack_distribution_comparison.csv"
    comparison.to_csv(output)

    print("\nReport saved:", output)


if __name__ == "__main__":
    main()
