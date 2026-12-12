
from pathlib import Path
import pandas as pd

from scipy.io import arff

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTrain_clean.csv"
TEST_PATH = BASE_DIR / "data" / "nsl-kdd" / "KDDTest_fixed.arff"

# Load training data
train = pd.read_csv(TRAIN_PATH)

# Load official test data
data, metadata = arff.loadarff(str(TEST_PATH))
test = pd.DataFrame(data)

# Decode categorical values
for column in test.select_dtypes(include=["object"]).columns:
    test[column] = test[column].apply(
        lambda x: x.decode("utf-8").strip()
        if isinstance(x, bytes) else str(x).strip()
    )

print("\n========== DATASET COMPARISON ==========")

categorical_columns = ["protocol_type", "service", "flag"]

for column in categorical_columns:
    train_values = set(train[column].astype(str))
    test_values = set(test[column].astype(str))

    unseen = test_values - train_values

    print(f"\nFeature: {column}")
    print("Training unique values:", len(train_values))
    print("Testing unique values:", len(test_values))
    print("Unseen test values:", unseen if unseen else "None")

print("\n========== CLASS DISTRIBUTION ==========")
print("\nTraining:")
print(train["class"].value_counts(normalize=True) * 100)

print("\nTesting:")
print(test["class"].value_counts(normalize=True) * 100)


print("\n========== NUMERICAL FEATURE COMPARISON ==========")

# Use training dataset to identify numeric columns
numeric_columns = train.select_dtypes(
    include=["number"]
).columns.drop("class", errors="ignore")

# Convert corresponding test columns to numeric
for column in numeric_columns:
    test[column] = pd.to_numeric(
        test[column], errors="coerce"
    )

comparison = pd.DataFrame({
    "Training Mean": train[numeric_columns].mean(),
    "Testing Mean": test[numeric_columns].mean(),
    "Training Std": train[numeric_columns].std(),
    "Testing Std": test[numeric_columns].std()
})

comparison["Mean Difference"] = (
    comparison["Testing Mean"] -
    comparison["Training Mean"]
).abs()

print(
    comparison.sort_values(
        "Mean Difference", ascending=False
    ).head(15).round(3)
)

print("\nDiagnosis completed!")
