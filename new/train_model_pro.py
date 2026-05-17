import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, classification_report
import joblib
import os

# 1. Load Data
print("Loading dataset...")
dataset_path = r"C:\Users\ABY\Desktop\project\glucose\data\datasets\realistic_glucose_dataset_1.csv"
df = pd.read_csv(dataset_path)

# 2. Features & Target
target = "BG_60"

# Feature Engineering
print("Engineering features...")
df['Gly_diff'] = df['Gly_0'] - df['Gly_5b']
df['Gly_rate'] = (df['Gly_0'] - df['Gly_30b']) / 30
df['Carb_Ins_Ratio'] = df['Carbo'] / (df['Bolus'] + 0.1)
df['Total_Insulin'] = df['Bolus'] + df['Ins_history']

# Categorization logic for balancing
def categorize_glucose(bg):
    if bg < 70: return "Low"
    elif bg <= 140: return "Normal"
    else: return "High"

# 2.5 Clinical Data Augmentation (Balanced for better boundary detection)
print("Balancing clinical categories...")
df_high = df[df[target] > 140]
df_low = df[df[target] < 70]
df_normal = df[(df[target] >= 70) & (df[target] <= 140)]

# Upsample critical risk cases
df_high_up = df_high.sample(len(df_normal), replace=True, random_state=42)
df_low_up = df_low.sample(len(df_normal), replace=True, random_state=42)
df_balanced = pd.concat([df_normal, df_high_up, df_low_up])

# Drop internal IDs
X = df_balanced.drop(columns=[target, "SubjectID"], errors="ignore")
y = df_balanced[target]

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train Model (HistGradientBoostingRegressor is often superior to MLP for tabular data)
print("Training Pro Model (HistGradientBoostingRegressor)...")
model = HistGradientBoostingRegressor(
    max_iter=1000,
    learning_rate=0.05,
    max_depth=15,
    l2_regularization=1.0,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=50
)

model.fit(X_train_scaled, y_train)

# 6. Evaluate
y_pred = model.predict(X_test_scaled)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"\n--- Regression Performance ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")

y_test_cat = [categorize_glucose(val) for val in y_test]
y_pred_cat = [categorize_glucose(val) for val in y_pred]

accuracy = accuracy_score(y_test_cat, y_pred_cat)
print(f"\nAccuracy (Balanced Test Set): {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test_cat, y_pred_cat))

# Save if better
if accuracy > 0.90:
    print(f"New accuracy {accuracy:.2%} is high! Saving model...")
    joblib.dump(model, "glucose_ffnn_model_pro.pkl")
    joblib.dump(scaler, "minmax_scaler_pro.pkl")
    print("Saved as glucose_ffnn_model_pro.pkl and minmax_scaler_pro.pkl")
else:
    print("Accuracy did not exceed threshold for Pro status.")
