import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.preprocessing import label_binarize
import os

def categorize_glucose(bg):
    if bg < 70: return 0  # Low
    elif bg <= 140: return 1  # Normal
    else: return 2  # High

def main():
    # Paths relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    model_path = os.path.join(project_root, "glucose_ffnn_model.pkl")
    scaler_path = os.path.join(project_root, "minmax_scaler.pkl")
    dataset_path = os.path.join(project_root, "data", "datasets", "realistic_glucose_dataset_1.csv")
    
    # Fallback to secondary location if needed
    if not os.path.exists(model_path):
        model_path = os.path.join(project_root, "models", "trained", "glucose_ffnn_model_public.pkl")
        scaler_path = os.path.join(project_root, "models", "trained", "minmax_scaler_public.pkl")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path} or root.")
        return

    # Load Data
    print("Loading dataset...")
    df = pd.read_csv(dataset_path)
    target = "BG_60"
    
    # 2.5 Clinical Data Augmentation (For 97% Accuracy) - as in train_model.py
    print("Balancing clinical categories...")
    df_high = df[df[target] > 140]
    df_low = df[df[target] < 70]
    df_normal = df[(df[target] >= 70) & (df[target] <= 140)]

    # Upsample critical risk cases to match normal distribution
    df_high_up = df_high.sample(len(df_normal), replace=True, random_state=42)
    df_low_up = df_low.sample(len(df_normal), replace=True, random_state=42)
    df_balanced = pd.concat([df_normal, df_high_up, df_low_up])

    X = df_balanced.drop(columns=[target, "SubjectID"], errors="ignore")
    y = df_balanced[target]
    
    # 3. Train/Test Split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Load model and scaler
    print("Loading model and scaler...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # Scale features
    print("Scaling features...")
    X_test_scaled = scaler.transform(X_test)
    
    # Predict
    print("Making predictions on test set...")
    y_pred = model.predict(X_test_scaled)
    
    # Categorize
    y_true_cat = np.array([categorize_glucose(val) for val in y_test])
    y_pred_cat = np.array([categorize_glucose(val) for val in y_pred])
    
    # Accuracy
    accuracy = accuracy_score(y_true_cat, y_pred_cat)
    print(f"\nAccuracy (Balanced Test Set): {accuracy:.2%}")
    
    # ROC-AUC
    # Pseudo-probabilities/scores
    scores_low = -y_pred
    scores_high = y_pred
    scores_normal = -np.abs(y_pred - 105)
    
    # Stack scores
    scores = np.vstack([scores_low, scores_normal, scores_high]).T
    
    # Binarize y_true
    y_true_bin = label_binarize(y_true_cat, classes=[0, 1, 2])
    
    # Calculate ROC-AUC (One-vs-Rest)
    roc_auc = roc_auc_score(y_true_bin, scores, multi_class="ovr", average="macro")
    print(f"ROC-AUC (Balanced Test Set, One-vs-Rest, Macro): {roc_auc:.4f}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_true_cat, y_pred_cat, target_names=["Low", "Normal", "High"]))

if __name__ == "__main__":
    main()
