import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import shap
import joblib
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter
import os

# 1. Load Data
print("Loading dataset...")
# Construct absolute path to dataset to ensure it works from any directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
dataset_path = os.path.join(project_root, "data", "datasets", "realistic_glucose_dataset_2.csv")

if not os.path.exists(dataset_path):
    dataset_path = "data/datasets/realistic_glucose_dataset_2.csv"

df = pd.read_csv(dataset_path)

# 1.1 Apply Savitzky-Golay Filtering (Extra Feature for Project)
print("Applying Savitzky-Golay filtering to glucose history...")
glucose_cols = ['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']

# Create a demo plot for the report before overwriting data
sample_idx = 0
original_sample = df.iloc[sample_idx][glucose_cols].values
smoothed_sample = savgol_filter(original_sample, window_length=7, polyorder=2)

plt.figure(figsize=(10, 6))
plt.plot(original_sample, label='Original Glucose Data', marker='o', linestyle='--')
plt.plot(smoothed_sample, label='Smoothed (Savitzky-Golay)', linewidth=2)
plt.title("Effect of Savitzky-Golay Filtering on Glucose Trends")
plt.xlabel("Time Points (30 mins before meal)")
plt.ylabel("Glucose (mg/dL)")
plt.legend()
plt.savefig("smoothing_comparison.png")
print("Saved smoothing visualization to 'smoothing_comparison.png'")

# Apply filter to all rows
df[glucose_cols] = savgol_filter(df[glucose_cols], window_length=7, polyorder=2, axis=1)


# 2. Features & Target
target = "BG_60"
# Drop target and metadata (SubjectID is for grouping, not feature)
X = df.drop(columns=[target, "SubjectID"], errors='ignore')
y = df[target]
groups = df["SubjectID"] if "SubjectID" in df.columns else None

feature_names = X.columns.tolist()

# 3. Scaling
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', MinMaxScaler()),
    ('mlp', MLPRegressor(random_state=42, max_iter=500, early_stopping=True, n_iter_no_change=20))
])

# 4. Grid Search with LOSO-CV
param_grid = {
    'mlp__hidden_layer_sizes': [(64,), (64, 32), (64, 32, 16)], # 1, 2, 3 layers
    'mlp__alpha': [1e-4, 1e-3, 0.01], # L2 Regularization (Explicit)
    'mlp__activation': ['relu']
}

if groups is not None:
    logo = LeaveOneGroupOut()
    cv_strategy = logo
    print("Starting Grid Search with LOSO-CV (this may take time)...")
else:
    from sklearn.model_selection import KFold
    cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
    print("Starting Grid Search with 5-Fold CV (no SubjectID found)...")

# Using neg_root_mean_squared_error for scoring
grid_search = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=cv_strategy, 
    scoring='neg_root_mean_squared_error',
    n_jobs=1,
    verbose=2
)

grid_search.fit(X, y, groups=groups)

# 5. Best Model Results
best_model = grid_search.best_estimator_
print("\nBest Parameters found:")
print(grid_search.best_params_)
print(f"Best RMSE (CV average): {-grid_search.best_score_:.2f}")


# 6. SHAP Analysis (using best model)
print("\nRunning SHAP analysis on best model...")
mlp_step = best_model.named_steps['mlp']
scaler_step = best_model.named_steps['scaler']

# Background for SHAP (subset of scaled data)
X_scaled = scaler_step.transform(X)
X_background = shap.sample(X_scaled, 50)
X_test_sample = X_scaled[:50] 

explainer = shap.KernelExplainer(mlp_step.predict, X_background)
shap_values = explainer.shap_values(X_test_sample)

# Feature Importance
mean_shap = np.mean(np.abs(shap_values), axis=0)
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP': mean_shap
}).sort_values(by='Mean_SHAP', ascending=False)

print("\nFeature Importance (SHAP):")
print(feature_importance.head(15))

# Plot SHAP Summary
plt.figure()
shap.summary_plot(shap_values, X_test_sample, feature_names=feature_names, show=False)
plt.savefig("shap_summary_plot.png", bbox_inches='tight')
print("\nSHAP summary plot saved to shap_summary_plot.png")

# 7. Save Best Model
joblib.dump(best_model, "glucose_ffnn_model_public.pkl")
joblib.dump(scaler_step, "minmax_scaler_public.pkl")
joblib.dump(mlp_step, "glucose_mlp_only_public.pkl") 

# Overwrite the pipeline as the main model
joblib.dump(best_model, "glucose_ffnn_model_public.pkl")
print("Best model pipeline saved to glucose_ffnn_model_public.pkl")