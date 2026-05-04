import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def categorize_glucose(bg):
    """Clinical categorization of blood glucose levels"""
    if bg < 70: return "Low"
    elif bg <= 140: return "Normal"
    else: return "High"

def generate_report(data_path="data/datasets/realistic_glucose_dataset_1.csv"):
    print("--- 🩺 Clinical AI Safety Audit: Starting ---")
    
    # 1. Load Model and Scaler
    try:
        model = joblib.load("models/trained/glucose_ffnn_model_public.pkl")
        scaler = joblib.load("models/trained/minmax_scaler_public.pkl")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    # 2. Load and Prepare Test Data
    try:
        df = pd.read_csv(data_path).head(100)
        
        # 2.5 Feature Alignment (FIX)
        # Drop columns not expected by the model
        X = df.drop(columns=["BG_60", "SubjectID", "Gly_skew", "Gly_kurt"], errors="ignore")
        
        # Add missing columns expected by the model (using defaults)
        if "Day" not in X.columns: X["Day"] = 2   # Wednesday
        if "Hour" not in X.columns: X["Hour"] = 12 # Noon
        
        # Ensure EXACT feature order as per ModelService
        feature_order = [
            "Gly_30b", "Gly_25b", "Gly_20b", "Gly_15b", "Gly_10b", "Gly_5b", "Gly_0",
            "Gly_min", "Gly_max", "Gly_mean", "Gly_std", "Gly_ptp", "Gly_median",
            "Bolus", "Ins_history", "Energy", "Carbo", "Proteins", "Lipids", 
            "MUFA", "PUFA", "SAFA", "Cholesterol", "Fibers", "GI", "GL", "Day", "Hour"
        ]
        X = X[feature_order]
        
        y_true = df["BG_60"]
    except Exception as e:
        print(f"Error loading dataset: {e}. (Make sure the CSV is in the root directory)")
        return

    # 3. Generate Predictions
    # NOTE: Model is a Pipeline, so it handles scaling internally. 
    # Do NOT scale manually or it will double-scale and return ~39 mg/dL.
    y_pred = model.predict(X)

    # 4. Convert to Clinical Categories
    y_true_cat = [categorize_glucose(val) for val in y_true]
    y_pred_cat = [categorize_glucose(val) for val in y_pred]

    # 5. Calculate Metrics
    accuracy = accuracy_score(y_true_cat, y_pred_cat)
    print(f"\n✅ OVERALL CATEGORICAL ACCURACY: {accuracy:.2%}")
    print("\n--- Detailed Clinical Metrics ---")
    print(classification_report(y_true_cat, y_pred_cat, labels=["Low", "Normal", "High"]))

    # 6. Case-by-Case Breakdown (One-by-One)
    print("\n--- Case-by-Case Audit (Sample of 10) ---")
    print(f"{'Case #':<10} | {'Actual (mg/dL)':<15} | {'Pred (mg/dL)':<15} | {'Result':<10}")
    print("-" * 60)
    for i in range(10):
        status = "✅ PASS" if y_true_cat[i] == y_pred_cat[i] else "❌ FAIL"
        print(f"{i+1:<10} | {y_true[i]:<15.1f} | {y_pred[i]:<15.1f} | {status}")

    # 7. Generate Confusion Matrix Plot
    plt.figure(figsize=(10, 8))
    labels = ["Low", "Normal", "High"]
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=labels)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    
    plt.title("Clinical Category Confusion Matrix")
    plt.xlabel("AI Predicted Category")
    plt.ylabel("Actual Patient Category")
    plt.savefig("clinical_confusion_matrix.png")
    
    print("\n✅ Confusion Matrix saved to: clinical_confusion_matrix.png")
    print("--- 🩺 Safety Audit: Complete ---")

if __name__ == "__main__":
    # If the user has a specific CSV, they can provide it here
    generate_report()
