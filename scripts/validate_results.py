import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_curve, auc
from sklearn.preprocessing import label_binarize

def categorize_glucose(bg):
    if bg < 70: return 0  # Low
    elif bg <= 140: return 1  # Normal
    else: return 2  # High

def main():
    print("=========================================================")
    print("      XGBOOST MODEL VALIDATION & GRAPHICS GENERATOR      ")
    print("=========================================================")

    # Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    model_path = os.path.join(project_root, "glucose_xgb_95.pkl")
    scaler_path = os.path.join(project_root, "scaler_xgb_95.pkl")
    dataset_path = os.path.join(project_root, "data", "datasets", "realistic_glucose_dataset_1.csv")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"[ERROR] XGBoost model or scaler file is missing in the root directory.")
        return

    # 1. Load Data
    print(f"Loading dataset: {os.path.basename(dataset_path)}")
    df = pd.read_csv(dataset_path)
    target = "BG_60"

    # Categorize target for clinical categories
    df['Category'] = df[target].apply(categorize_glucose)

    # 2. Advanced Feature Engineering (matching XGBoost pipeline)
    print("Engineering advanced features...")
    df['Gly_diff_5'] = df['Gly_0'] - df['Gly_5b']
    df['Gly_diff_30'] = df['Gly_0'] - df['Gly_30b']
    df['Gly_slope'] = df['Gly_diff_30'] / 6
    df['Gly_accel'] = df['Gly_0'] - 2*df['Gly_5b'] + df['Gly_10b']
    df['Gly_range'] = df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].max(axis=1) - \
                      df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].min(axis=1)
    df['Insulin_to_Carb'] = df['Bolus'] / (df['Carbo'] + 1)
    df['Energy_Density'] = df['Energy'] / (df['Carbo'] + df['Proteins'] + df['Lipids'] + 1)

    # 3. Balancing Clinical Categories
    print("Balancing clinical categories...")
    df_high = df[df['Category'] == 2]
    df_low = df[df['Category'] == 0]
    df_normal = df[df['Category'] == 1]

    df_high_up = df_high.sample(len(df_normal), replace=True, random_state=42)
    df_low_up = df_low.sample(len(df_normal), replace=True, random_state=42)
    df_balanced = pd.concat([df_normal, df_high_up, df_low_up])

    drop_cols = [target, "SubjectID", "Category"]
    X = df_balanced.drop(columns=drop_cols, errors="ignore")
    y = df_balanced['Category']

    # 4. Reproducible Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Load Model and Scaler
    print(f"Loading model from: {os.path.basename(model_path)}")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # 6. Transform and Predict
    print("Scaling features and generating predictions...")
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    probs = model.predict_proba(X_test_scaled) # Perfect native probabilities from XGBoost softprob

    # --- PART 1: VALIDATE & GENERATE CONFUSION MATRIX ---
    print("\nGenerating confusion matrix...")
    plt.figure(figsize=(7, 6))
    sns.set_theme(style="white")
    
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    
    # Custom vibrant blue/indigo color mapping for clinical representation
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=["Low", "Normal", "High"], 
        yticklabels=["Low", "Normal", "High"],
        annot_kws={"size": 14, "weight": "bold"},
        cbar=True
    )
    
    plt.title("XGBoost Category Confusion Matrix", fontsize=14, weight='bold', pad=15)
    plt.xlabel("Predicted Category", fontsize=12, labelpad=10)
    plt.ylabel("Actual Category", fontsize=12, labelpad=10)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    
    cm_out_path = os.path.join(project_root, "confusion_matrix.png")
    plt.savefig(cm_out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] Confusion Matrix saved to: {cm_out_path}")

    # --- PART 2: VALIDATE & GENERATE ROC CURVE (PHASE 2) ---
    print("\nGenerating ROC curves (Phase 2)...")
    
    # Binarize targets for multiclass OvR evaluation
    y_true_bin = label_binarize(y_test, classes=[0, 1, 2])

    # Plot Setup
    plt.figure(figsize=(8, 7))
    colors = ['#0ea5e9', '#10b981', '#ef4444'] # Sky Blue (Low), Emerald (Normal), Rose Red (High)
    classes = ["Low (<70 mg/dL)", "Normal (70-140 mg/dL)", "High (>140 mg/dL)"]
    
    for i in range(3):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(
            fpr, 
            tpr, 
            color=colors[i], 
            lw=3, 
            label=f'{classes[i]} (AUC = {roc_auc:.4f})'
        )

    # Chance level
    plt.plot([0, 1], [0, 1], color='#64748b', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.5000)')
    
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12, labelpad=10)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12, labelpad=10)
    plt.title('Receiver Operating Characteristic (ROC) - Phase 2 (XGBoost)', fontsize=14, weight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=11, frameon=True, facecolor='white', edgecolor='#e2e8f0')
    plt.grid(color='#f1f5f9', linestyle='-', linewidth=1)
    
    roc_out_path = os.path.join(project_root, "roc_curve_phase2.png")
    plt.savefig(roc_out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] ROC Curve Phase 2 saved to: {roc_out_path}")

    # --- PART 3: PRINT VALIDATION STATISTICS ---
    accuracy = accuracy_score(y_test, y_pred)
    print("\n" + "="*57)
    print(f"              VALIDATION STATISTICS SUMMARY              ")
    print("="*57)
    print(f"  Overall Category Accuracy: {accuracy:.4%}")
    print("-"*57)
    print(classification_report(y_test, y_pred, target_names=["Low", "Normal", "High"]))
    print("="*57)

if __name__ == "__main__":
    main()
