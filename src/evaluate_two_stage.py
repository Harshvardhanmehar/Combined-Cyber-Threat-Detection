
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load generated predictions
df = pd.read_csv(
    "reports/multiclass/two_stage_predictions.csv"
)

# =====================================
# STAGE 1: BINARY EVALUATION
# =====================================

y_true_binary = df["Actual_Category"].apply(
    lambda x: "anomaly" if x != "Normal" else "normal"
)

y_pred_binary = df["Stage1_Prediction"]

print("\n========== STAGE 1: BINARY EVALUATION ==========")

print("Accuracy:", round(
    accuracy_score(y_true_binary, y_pred_binary) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(
    y_true_binary,
    y_pred_binary,
    labels=["normal", "anomaly"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_true_binary,
    y_pred_binary,
    labels=["normal", "anomaly"]
))

# =====================================
# STAGE 2: FAMILY CLASSIFICATION
# Only actual attacks routed to Stage 2
# =====================================

attack_rows = df[
    (df["Actual_Category"] != "Normal") &
    (df["Stage1_Prediction"] == "anomaly")
]

print("\n========== STAGE 2: FAMILY EVALUATION ==========")

print("Actual attacks routed to Stage 2:", len(attack_rows))

if len(attack_rows) > 0:
    print(classification_report(
        attack_rows["Actual_Category"],
        attack_rows["Stage2_Prediction"],
        labels=["DoS", "Probe", "R2L", "U2R"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        attack_rows["Actual_Category"],
        attack_rows["Stage2_Prediction"],
        labels=["DoS", "Probe", "R2L", "U2R"]
    ))

# =====================================
# END-TO-END EVALUATION
# =====================================

print("\n========== END-TO-END EVALUATION ==========")

y_true = df["Actual_Category"]

y_pred = df["Final_Prediction"].replace({
    "Anomaly - Family Uncertain": "Unknown"
})

labels = ["Normal", "DoS", "Probe", "R2L", "U2R", "Unknown"]

print(classification_report(
    y_true,
    y_pred,
    labels=labels,
    zero_division=0
))

print("End-to-end accuracy:",
      round(accuracy_score(y_true, y_pred) * 100, 2), "%")

print("\nEvaluation completed!")
