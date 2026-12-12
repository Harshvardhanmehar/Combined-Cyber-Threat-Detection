
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from imblearn.over_sampling import RandomOverSampler

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "nsl-kdd" / "KDDTrain_multiclass.csv"
REPORT_DIR = BASE_DIR / "reports" / "multiclass"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "attack_category"
DROP_COLUMNS = ["attack_name", TARGET]

CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag"
]

LABELS = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def create_pipeline(classifier):
    return Pipeline([
        (
            "preprocessor",
            ColumnTransformer([
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_FEATURES
                ),
                (
                    "numerical",
                    "passthrough",
                    [
                        col for col in numerical_features
                    ]
                )
            ])
        ),
        ("classifier", classifier)
    ])


def evaluate_model(name, model, X_val, y_val):
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        predictions,
        labels=LABELS,
        zero_division=0
    ))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1
    }


def main():
    global numerical_features

    print("Loading training dataset...")

    df = pd.read_csv(DATA_FILE)

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]

    numerical_features = [
        col for col in X.columns
        if col not in CATEGORICAL_FEATURES
    ]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nOriginal training distribution:")
    print(y_train.value_counts())

    results = []

    # Experiment 1: Extra Trees with class weighting
    print("\nTraining Experiment 1...")

    model1 = create_pipeline(
        ExtraTreesClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        )
    )

    model1.fit(X_train, y_train)

    results.append(evaluate_model(
        "Extra Trees - Class Weighting",
        model1,
        X_val,
        y_val
    ))

    # Experiment 2 and 3: Random Oversampling
    print("\nApplying Random Oversampling...")

    sampler = RandomOverSampler(random_state=42)

    X_resampled, y_resampled = sampler.fit_resample(
        X_train,
        y_train
    )

    print("\nResampled training distribution:")
    print(y_resampled.value_counts())

    # Experiment 2: Extra Trees with oversampling
    print("\nTraining Experiment 2...")

    model2 = create_pipeline(
        ExtraTreesClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight=None
        )
    )

    model2.fit(X_resampled, y_resampled)
    

    results.append(evaluate_model(
        "Extra Trees - Random Oversampling",
        model2,
        X_val,
        y_val
    ))

    # Experiment 3: Random Forest with oversampling
    print("\nTraining Experiment 3...")

    model3 = create_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight=None
        )
    )

       # Train Random Forest model
    model3.fit(X_resampled, y_resampled)

    # Save best validation model
    best_model_path = (
        BASE_DIR / "models" / "multiclass"
        / "random_forest_ros.pkl"
    )

    joblib.dump(model3, best_model_path)
    print("\nBest model saved:", best_model_path)
    

    results.append(evaluate_model(
        "Random Forest - Random Oversampling",
        model3,
        X_val,
        y_val
    ))

    # Save comparison
    comparison = pd.DataFrame(results)

    output_file = REPORT_DIR / "imbalance_comparison.csv"
    comparison.to_csv(output_file, index=False)

    print("\n" + "=" * 55)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 55)

    print(comparison.to_string(index=False))

    print("\nComparison saved:", output_file)


if __name__ == "__main__":
    main()
