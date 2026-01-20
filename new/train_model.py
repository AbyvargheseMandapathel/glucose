import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import shap
import joblib
import matplotlib.pyplot as plt

# 1. Load Data
print("Loading dataset...")
df = pd.read_csv("realistic_glucose_dataset_1.csv")

# 2. Features & Target
target = "BG_60"
# Drop other targets if they existed, but we only generated BG_60
X = df.drop(columns=[target])
y = df[target]

feature_names = X.columns.tolist()

# 3. Train/Test Split
# PDF uses LOSO-CV, but for 100k synthetic records, we use standard split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Scaling (Min-Max as per PDF)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train Model (FFNN / MLP)
print("Training FFNN (MLPRegressor)...")
# PDF: 1-3 layers. We'll use 2 layers: (64, 32)
model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True
)
model.fit(X_train_scaled, y_train)

# 6. Evaluate
y_pred = model.predict(X_test_scaled)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"Model Performance (BG_60):")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")

# 7. SHAP Analysis
print("Running SHAP analysis (this may take a while)...")
# Prepare a summary background for KernelExplainer (too slow on full data)
# We use a small random sample of background data (e.g. 50 samples)
background = shap.sample(X_train_scaled, 50) 
explainer = shap.KernelExplainer(model.predict, background)

# Explain a subset of test data (e.g. 50 samples)
X_test_sample = X_test_scaled[:50]
shap_values = explainer.shap_values(X_test_sample)

# Print Feature Importance (Mean |SHAP|)
print("\nFeature Importance (SHAP):")
mean_shap = np.mean(np.abs(shap_values), axis=0)
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP': mean_shap
}).sort_values(by='Mean_SHAP', ascending=False)

print(feature_importance.head(15))

# Plot SHAP Summary
plt.figure()
shap.summary_plot(shap_values, X_test_sample, feature_names=feature_names, show=False)
plt.savefig("shap_summary_plot.png", bbox_inches='tight')
print("\nSHAP summary plot saved to shap_summary_plot.png")

# Save Model
joblib.dump(model, "glucose_ffnn_model.pkl")
joblib.dump(scaler, "minmax_scaler.pkl")
print("\nModel saved to glucose_ffnn_model.pkl")
