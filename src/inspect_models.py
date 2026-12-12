
import joblib
from pathlib import Path

model_files = [
    "models/extra_trees.pkl",
    "models/random_forest.pkl",
    "models/gradient_boosting.pkl",
    "models/threat_detector_rf.pkl",
    "models/multiclass/extra_trees_multiclass.pkl",
    "models/multiclass/random_forest_ros.pkl",
    "models/multiclass/random_forest_ros_full.pkl"
]

for file in model_files:
    print("\n" + "=" * 60)
    print("MODEL:", file)

    try:
        model = joblib.load(file)

        print("Type:", type(model).__name__)

        if hasattr(model, "classes_"):
            print("Classes:", model.classes_)

        if hasattr(model, "n_features_in_"):
            print("Input Features:", model.n_features_in_)

        if hasattr(model, "feature_names_in_"):
            print("Feature Names:", list(model.feature_names_in_))

        if hasattr(model, "named_steps"):
            print("Pipeline Steps:", list(model.named_steps.keys()))

        if isinstance(model, dict):
            print("Dictionary Keys:", list(model.keys()))

    except Exception as e:
        print("ERROR:", e)
