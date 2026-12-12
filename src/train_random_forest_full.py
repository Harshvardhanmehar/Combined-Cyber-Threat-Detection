
from pathlib import Path
import pandas as pd
import joblib

from imblearn.over_sampling import RandomOverSampler

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "nsl-kdd"
    / "KDDTrain_multiclass.csv"
)

MODEL_DIR = BASE_DIR / "models" / "multiclass"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "attack_category"
DROP_COLUMNS = ["attack_name", TARGET]

CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag"
]


def main():

    print("Loading complete training dataset...")

    df = pd.read_csv(DATA_FILE)

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]

    print("\nOriginal class distribution:")
    print(y.value_counts())

    print("\nApplying Random Oversampling...")

    sampler = RandomOverSampler(random_state=42)
    X_resampled, y_resampled = sampler.fit_resample(X, y)

    print("\nResampled distribution:")
    print(y_resampled.value_counts())

    numerical_features = [
        col for col in X.columns
        if col not in CATEGORICAL_FEATURES
    ]

    preprocessor = ColumnTransformer([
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
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
                class_weight=None
            )
        )
    ])

    print("\nTraining Random Forest on full dataset...")

    model.fit(X_resampled, y_resampled)

    model_path = (
        MODEL_DIR / "random_forest_ros_full.pkl"
    )

    joblib.dump(model, model_path)

    print("\nFull training completed!")
    print("Model saved:", model_path)


if __name__ == "__main__":
    main()
