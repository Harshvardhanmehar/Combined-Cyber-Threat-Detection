
from pathlib import Path
import pandas as pd
from scipy.io import arff


def load_dataset(filepath):
    """Load corrected NSL-KDD ARFF dataset."""
    data, metadata = arff.loadarff(filepath)

    df = pd.DataFrame(data)

    # Decode byte strings and remove unwanted spaces
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].apply(
            lambda value: value.decode("utf-8").strip()
            if isinstance(value, bytes)
            else str(value).strip()
        )

    return df


def preprocess_dataset():
    base_dir = Path(__file__).resolve().parent.parent

    input_path = base_dir / "data" / "nsl-kdd" / "KDDTrain_fixed.arff"
    output_path = base_dir / "data" / "nsl-kdd" / "KDDTrain_clean.csv"

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = load_dataset(input_path)

    # Validate target column
    if "class" not in df.columns:
        raise ValueError("Target column 'class' not found.")

    # Check missing values
    print("Missing values:", df.isnull().sum().sum())

    # Check duplicate records
    print("Duplicate records:", df.duplicated().sum())

    # Save cleaned dataset without encoding categories
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\nPreprocessing completed!")
    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Target column: class")
    print("\nClass distribution:")
    print(df["class"].value_counts())

    print("\nSaved dataset:", output_path)


if __name__ == "__main__":
    preprocess_dataset()
