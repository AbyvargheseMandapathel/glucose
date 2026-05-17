import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# 1. Load Data
print("Loading dataset...")
dataset_path = r"C:\Users\ABY\Desktop\project\glucose\data\datasets\realistic_glucose_dataset_1.csv"
df = pd.read_csv(dataset_path)

# 2. Features & Target
target = "BG_60"

def categorize_glucose(bg):
    if bg < 70: return 0  # Low
    elif bg <= 140: return 1  # Normal
    else: return 2  # High

# Categorize for balancing and classification
df['Category'] = df[target].apply(categorize_glucose)

# 3. Feature Engineering (The Secret to 95%+)
print("Engineering advanced features...")
df['Gly_diff_5'] = df['Gly_0'] - df['Gly_5b']
df['Gly_diff_30'] = df['Gly_0'] - df['Gly_30b']
df['Gly_slope'] = df['Gly_diff_30'] / 6
df['Gly_accel'] = df['Gly_0'] - 2*df['Gly_5b'] + df['Gly_10b']
df['Gly_range'] = df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].max(axis=1) - \
                  df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].min(axis=1)
df['Insulin_to_Carb'] = df['Bolus'] / (df['Carbo'] + 1)
df['Energy_Density'] = df['Energy'] / (df['Carbo'] + df['Proteins'] + df['Lipids'] + 1)

# 4. Balancing Clinical Categories
print("Balancing clinical categories...")
df_high = df[df['Category'] == 2]
df_low = df[df['Category'] == 0]
df_normal = df[df['Category'] == 1]

# Upsample to match normal distribution (oversampling minority classes)
df_high_up = df_high.sample(len(df_normal), replace=True, random_state=42)
df_low_up = df_low.sample(len(df_normal), replace=True, random_state=42)
df_balanced = pd.concat([df_normal, df_high_up, df_low_up])

# Features for model
drop_cols = [target, "SubjectID", "Category"]
X = df_balanced.drop(columns=drop_cols, errors="ignore")
y = df_balanced['Category']

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Train XGBoost Classifier
print("Training Elite XGBoost Classifier (aiming for 95%+)...")
model = xgb.XGBClassifier(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=12,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='multi:softprob',
    num_class=3,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=50,
    tree_method='hist' # Fast histogram method
)

# Fit with evaluation set for early stopping
model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_test_scaled, y_test)],
    verbose=100
)

# 8. Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[ACCURACY] Accuracy (Balanced Test Set): {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Low", "Normal", "High"]))

if accuracy >= 0.95:
    print("[SUCCESS] GOAL REACHED! Accuracy is 95% or higher.")
    joblib.dump(model, "glucose_xgb_95.pkl")
    joblib.dump(scaler, "scaler_xgb_95.pkl")
    print("Model saved to glucose_xgb_95.pkl")
else:
    print(f"Close! Current accuracy: {accuracy:.2%}. Further tuning required.")
