
import pandas as pd

train_path = "data/nsl-kdd/KDDTrain_multiclass.csv"
test_path = "data/nsl-kdd/KDDTest_multiclass.csv"

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("========== TRAINING ATTACK COVERAGE ==========")

test_counts = test["attack_name"].value_counts()
train_counts = train["attack_name"].value_counts()

comparison = pd.DataFrame({
    "Training_Count": train_counts,
    "Testing_Count": test_counts
}).fillna(0).astype(int)

comparison["Present_In_Training"] = (
    comparison["Training_Count"] > 0
)

comparison["Coverage_Status"] = comparison[
    "Present_In_Training"
].map({
    True: "Seen during training",
    False: "Unseen during training"
})

missed_attacks = [
    "guess_passwd",
    "warezmaster",
    "processtable",
    "snmpguess",
    "mailbomb",
    "mscan",
    "apache2",
    "snmpgetattack",
    "httptunnel",
    "buffer_overflow",
    "rootkit"
]

print("\nSelected attack comparison:\n")

print(
    comparison.reindex(missed_attacks).to_string()
)

unseen = comparison[
    comparison["Training_Count"] == 0
]

print("\nTotal unseen attack types:", len(unseen))
print("Total test records belonging to unseen attacks:",
      unseen["Testing_Count"].sum())

print("\nUnseen attack types:")
print(unseen[["Testing_Count"]].to_string())
