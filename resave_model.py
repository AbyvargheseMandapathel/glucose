"""
Script to wrap the base model with counterfactual logic and re-save it.
The class is imported from models.counterfactual_wrapper so that joblib
serializes the correct module path for deserialization.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import pandas as pd
from config import settings

# CRITICAL: Import from the module path, NOT define the class here.
# This ensures joblib saves the reference as 
# 'models.counterfactual_wrapper.GlucoseModelWithCounterfactuals'
from models.counterfactual_wrapper import GlucoseModelWithCounterfactuals


def main():
    # Load the ORIGINAL base model (not the wrapped one)
    original_model_path = settings.BASE_DIR / "models" / "trained" / "glucose_ffnn_model_public.pkl"
    print(f"Loading original base model from: {original_model_path}")
    base_model = joblib.load(original_model_path)
    print(f"Base model type: {type(base_model)}")

    # Wrap it
    print("Wrapping model with counterfactual logic...")
    wrapped_model = GlucoseModelWithCounterfactuals(base_model)

    # Save
    new_model_path = settings.BASE_DIR / "models" / "glucose_model_with_cf.pkl"
    print(f"Saving wrapped model to: {new_model_path}")
    joblib.dump(wrapped_model, new_model_path)
    print("Saved!")

    # Verify by re-loading
    print("\nVerifying by re-loading...")
    loaded = joblib.load(new_model_path)
    print(f"Loaded type: {type(loaded)}")
    print(f"Has predict_with_counterfactuals: {hasattr(loaded, 'predict_with_counterfactuals')}")

    # Quick test
    feature_names = [
        "Gly_30b", "Gly_25b", "Gly_20b", "Gly_15b", "Gly_10b", "Gly_5b", "Gly_0",
        "Gly_min", "Gly_max", "Gly_mean", "Gly_std", "Gly_ptp", "Gly_median",
        "Bolus", "Ins_history",
        "Energy", "Carbo", "Proteins", "Lipids", "MUFA", "PUFA", "SAFA", "Cholesterol", "Fibers",
        "GI", "GL", "Day", "Hour"
    ]
    features = {
        'Gly_30b': 100, 'Gly_25b': 102, 'Gly_20b': 105, 'Gly_15b': 108,
        'Gly_10b': 110, 'Gly_5b': 112, 'Gly_0': 115,
        'Gly_min': 100, 'Gly_max': 115, 'Gly_mean': 107.5, 'Gly_std': 5.0,
        'Gly_ptp': 15, 'Gly_median': 108,
        'Bolus': 0.5, 'Ins_history': 0.5,
        'Energy': 800, 'Carbo': 150, 'Proteins': 20, 'Lipids': 30,
        'MUFA': 10, 'PUFA': 5, 'SAFA': 15, 'Cholesterol': 50, 'Fibers': 2,
        'GI': 85, 'GL': 120, 'Day': 2, 'Hour': 12
    }
    df = pd.DataFrame([features], columns=feature_names)
    pred, cf = loaded.predict_with_counterfactuals(df)
    print(f"\nPrediction: {pred:.1f} mg/dL")
    print(f"Counterfactual: {cf}")


if __name__ == "__main__":
    main()
