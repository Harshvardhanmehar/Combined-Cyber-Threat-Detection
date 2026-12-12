
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------
# 1. LOAD MODELS
# -------------------------------------------------

print("Loading models...")

binary_model = joblib.load(
    "models/extra_trees_threshold_candidate.pkl"
)

multiclass_model = joblib.load(
    "models/multiclass/extra_trees_multiclass.pkl"
)

THRESHOLD = 0.40

print("Binary model loaded.")
print("Multiclass model loaded.")
print("Stage 1 threshold:", THRESHOLD)


# -------------------------------------------------
# 2. LOAD DATASET
# -------------------------------------------------

print("\nLoading test dataset...")

df = pd.read_csv(
    "data/nsl-kdd/KDDTest_multiclass.csv"
)

actual_categories = df["attack_category"]

X = df.drop(
    columns=["attack_name", "attack_category"]
)

binary_features = list(binary_model.feature_names_in_)
multiclass_features = list(multiclass_model.feature_names_in_)

X_binary = X[binary_features]
X_multiclass = X[multiclass_features]

print("Total records:", len(df))


# -------------------------------------------------
# 3. STAGE 1: BINARY DETECTION
# -------------------------------------------------

print("\nRunning Stage 1...")

binary_probabilities = binary_model.predict_proba(X_binary)

binary_classes = list(binary_model.classes_)
anomaly_index = binary_classes.index("anomaly")

anomaly_probabilities = binary_probabilities[:, anomaly_index]

binary_predictions = [
    "anomaly" if probability >= THRESHOLD else "normal"
    for probability in anomaly_probabilities
]

print("Stage 1 completed.")

print("\nStage 1 distribution:")
print(pd.Series(binary_predictions).value_counts())


# -------------------------------------------------
# 4. STAGE 2: MULTICLASS CLASSIFICATION
# -------------------------------------------------

print("\nRunning Stage 2...")

results = []

for i in range(len(df)):

    stage1_prediction = binary_predictions[i]
    anomaly_probability = anomaly_probabilities[i]

    stage1_confidence = (
        anomaly_probability
        if stage1_prediction == "anomaly"
        else 1 - anomaly_probability
    )

    if stage1_prediction == "normal":

        stage2_prediction = "Not Run"
        stage2_confidence = 0.0
        final_prediction = "Normal"

    else:

        row = X_multiclass.iloc[[i]]

        prediction = multiclass_model.predict(row)[0]

        probabilities = multiclass_model.predict_proba(row)[0]

        stage2_confidence = probabilities.max()

        stage2_prediction = prediction

        if prediction == "Normal":
            final_prediction = "Anomaly - Family Uncertain"
        else:
            final_prediction = prediction

    results.append({
        "Actual_Category": actual_categories.iloc[i],
        "Stage1_Prediction": stage1_prediction,
        "Stage1_Anomaly_Probability": anomaly_probability,
        "Stage1_Confidence": stage1_confidence,
        "Stage2_Prediction": stage2_prediction,
        "Stage2_Confidence": stage2_confidence,
        "Final_Prediction": final_prediction
    })


# -------------------------------------------------
# 5. SAVE RESULTS
# -------------------------------------------------

results_df = pd.DataFrame(results)

output_dir = Path("reports/multiclass")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "two_stage_predictions.csv"

results_df.to_csv(output_file, index=False)

print("\nPrediction completed successfully!")

print("\nFinal prediction distribution:")
print(results_df["Final_Prediction"].value_counts())

print("\nResults saved to:", output_file)
