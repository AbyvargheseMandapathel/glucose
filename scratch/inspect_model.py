import joblib
import os
import sys
import pandas as pd
from sklearn.pipeline import Pipeline

# Add project root to path
sys.path.append(os.getcwd())

def inspect():
    model_path = "models/trained/glucose_ffnn_model_public.pkl"
    scaler_path = "models/trained/minmax_scaler_public.pkl"
    
    print(f"--- Inspecting Model: {model_path} ---")
    model = joblib.load(model_path)
    
    print(f"Model Type: {type(model)}")
    
    if hasattr(model, 'feature_names_in_'):
        print(f"Model expects these features: {model.feature_names_in_}")
    
    if isinstance(model, Pipeline):
        print("Model is a Pipeline. Steps:")
        for name, step in model.steps:
            print(f"  - {name}: {type(step)}")
            if hasattr(step, 'feature_names_in_'):
                print(f"    Features in step: {step.feature_names_in_}")
    
    print(f"\n--- Inspecting Scaler: {scaler_path} ---")
    scaler = joblib.load(scaler_path)
    if hasattr(scaler, 'feature_names_in_'):
        print(f"Scaler expects these features: {scaler.feature_names_in_}")
    else:
        print("Scaler has no feature_names_in_ (it might be old or trained on numpy)")

if __name__ == "__main__":
    inspect()
