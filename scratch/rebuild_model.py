import joblib
import os
import sys
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline

# Add project root to path
sys.path.append(os.getcwd())

def stabilize():
    model_path = "models/trained/glucose_ffnn_model_public.pkl"
    scaler_path = "models/trained/minmax_scaler_public.pkl"
    
    print(f"Loading {model_path}...")
    model = joblib.load(model_path)
    
    print(f"Loading {scaler_path}...")
    scaler = joblib.load(scaler_path)
    
    # Save them back using the current scikit-learn version
    print("Re-saving for stability...")
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    print("Success! Model and Scaler have been stabilized for your current environment.")

if __name__ == "__main__":
    stabilize()
