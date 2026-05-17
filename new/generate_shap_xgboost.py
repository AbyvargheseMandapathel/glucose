import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

print("Loading dataset...")
dataset_path = r"C:\Users\ABY\Desktop\project\glucose\data\datasets\realistic_glucose_dataset_1.csv"
df = pd.read_csv(dataset_path)

target = "BG_60"

def categorize_glucose(bg):
    if bg < 70: return 0  # Low
    elif bg <= 140: return 1  # Normal
    else: return 2  # High

df['Category'] = df[target].apply(categorize_glucose)

print("Engineering advanced features...")
df['Gly_diff_5'] = df['Gly_0'] - df['Gly_5b']
df['Gly_diff_30'] = df['Gly_0'] - df['Gly_30b']
df['Gly_slope'] = df['Gly_diff_30'] / 6
df['Gly_accel'] = df['Gly_0'] - 2*df['Gly_5b'] + df['Gly_10b']
df['Gly_range'] = df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].max(axis=1) - \
                  df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].min(axis=1)
df['Insulin_to_Carb'] = df['Bolus'] / (df['Carbo'] + 1)
df['Energy_Density'] = df['Energy'] / (df['Carbo'] + df['Proteins'] + df['Lipids'] + 1)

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
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load model and scaler
print("Loading model and scaler...")
model = joblib.load(r"C:\Users\ABY\Desktop\project\glucose\new\glucose_xgb_95.pkl")
scaler = joblib.load(r"C:\Users\ABY\Desktop\project\glucose\new\scaler_xgb_95.pkl")

X_test_scaled = scaler.transform(X_test)

print("Running SHAP analysis...")

X_test_sample = X_test_scaled[:500]

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_sample)

plt.figure(figsize=(10, 8))

# SHAP values for High glucose class
shap.summary_plot(
    shap_values[:, :, 2],
    X_test_sample,
    feature_names=feature_names,
    show=False
)

plt.savefig(
    r"C:\Users\ABY\Desktop\project\glucose\new\shap_summary_plot_phase2.png",
    bbox_inches='tight'
)

print("SHAP summary plot saved to shap_summary_plot_phase2.png")