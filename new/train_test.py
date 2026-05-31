import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ==========================
# 1. Load Dataset
# ==========================
print("Loading dataset...")

dataset_path = r"C:\Users\ABY\Desktop\project\glucose\data\datasets\realistic_glucose_dataset_1.csv"
df = pd.read_csv(dataset_path)

# ==========================
# 2. Target Variable
# ==========================
target = "BG_60"

# ==========================
# 3. Feature Engineering
# ==========================
print("Engineering features...")

glucose_cols = [
    'Gly_30b',
    'Gly_25b',
    'Gly_20b',
    'Gly_15b',
    'Gly_10b',
    'Gly_5b',
    'Gly_0'
]

df['Gly_diff_5'] = df['Gly_0'] - df['Gly_5b']
df['Gly_diff_10'] = df['Gly_0'] - df['Gly_10b']
df['Gly_diff_30'] = df['Gly_0'] - df['Gly_30b']

df['Gly_slope'] = df['Gly_diff_30'] / 30

df['Gly_accel'] = (
    df['Gly_0']
    - 2 * df['Gly_5b']
    + df['Gly_10b']
)

df['Gly_mean'] = df[glucose_cols].mean(axis=1)
df['Gly_std'] = df[glucose_cols].std(axis=1)
df['Gly_min'] = df[glucose_cols].min(axis=1)
df['Gly_max'] = df[glucose_cols].max(axis=1)

df['Gly_range'] = (
    df['Gly_max']
    - df['Gly_min']
)

if 'Bolus' in df.columns and 'Carbo' in df.columns:
    df['Insulin_to_Carb'] = (
        df['Bolus'] /
        (df['Carbo'] + 1)
    )

if all(col in df.columns for col in ['Energy', 'Carbo', 'Proteins', 'Lipids']):
    df['Energy_Density'] = (
        df['Energy'] /
        (df['Carbo'] + df['Proteins'] + df['Lipids'] + 1)
    )

# ==========================
# 4. Features and Target
# ==========================
drop_cols = [target, 'SubjectID']

X = df.drop(columns=drop_cols, errors='ignore')
y = df[target]

# Handle missing values
X = X.fillna(X.median(numeric_only=True))

# ==========================
# 5. Train/Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# 6. Scaling
# ==========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================
# 7. XGBoost Regressor
# ==========================
print("Training XGBoost Regressor...")

model = xgb.XGBRegressor(
    n_estimators=2000,
    learning_rate=0.02,
    max_depth=8,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=50,
    tree_method='hist'
)

model.fit(
    X_train_scaled,
    y_train,
    eval_set=[(X_test_scaled, y_test)],
    verbose=100
)

# ==========================
# 8. Predictions
# ==========================
predictions = model.predict(X_test_scaled)

# ==========================
# 9. Evaluation
# ==========================
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n========== RESULTS ==========")
print(f"MAE  : {mae:.2f} mg/dL")
print(f"RMSE : {rmse:.2f} mg/dL")
print(f"R²   : {r2:.4f}")

# ==========================
# 10. Sample Predictions
# ==========================
comparison = pd.DataFrame({
    "Actual": y_test.values[:20],
    "Predicted": predictions[:20]
})

print("\nSample Predictions:")
print(comparison)

# ==========================
# 11. Feature Importance
# ==========================
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Features:")
print(importance_df.head(15))

# ==========================
# 12. Save Model
# ==========================
joblib.dump(model, "glucose_xgb_regressor.pkl")
joblib.dump(scaler, "glucose_scaler.pkl")

print("\nModel saved:")
print(" - glucose_xgb_regressor.pkl")
print(" - glucose_scaler.pkl")