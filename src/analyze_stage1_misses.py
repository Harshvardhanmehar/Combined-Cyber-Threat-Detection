
import pandas as pd

# Load original test data and two-stage predictions
test_df = pd.read_csv(
    "data/nsl-kdd/KDDTest_multiclass.csv"
)

pred_df = pd.read_csv(
    "reports/multiclass/two_stage_predictions.csv"
)

# Combine attack names with predictions
df = pd.DataFrame({
    "attack_name": test_df["attack_name"],
    "attack_category": test_df["attack_category"],
    "stage1_prediction": pred_df["Stage1_Prediction"]
})

# Actual attacks missed by Stage 1
missed = df[
    (df["attack_category"] != "Normal") &
    (df["stage1_prediction"] == "normal")
]

print("\n========== STAGE 1 MISSED ATTACKS ==========")

print("Total missed attacks:", len(missed))

print("\nMissed attacks by family:")
print(missed["attack_category"].value_counts())

print("\nMissed attacks by individual attack name:")

summary = missed.groupby(
    ["attack_category", "attack_name"]
).size().reset_index(name="missed_count")

total = df.groupby("attack_name").size().rename("total_count")

summary = summary.merge(
    total,
    on="attack_name",
    how="left"
)

summary["miss_rate_percent"] = (
    summary["missed_count"] / summary["total_count"] * 100
).round(2)

print(
    summary.sort_values(
        "missed_count",
        ascending=False
    ).to_string(index=False)
)

# Save report
summary.to_csv(
    "reports/multiclass/stage1_missed_attacks.csv",
    index=False
)

print("\nReport saved successfully!")
