import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import shap
import joblib
import matplotlib.pyplot as plt

# 1. Load Data
print("Loading dataset...")
df = pd.read_csv("realistic_glucose_dataset.csv")

# 2. Features & Target
target = "BG_60"
# Drop target and metadata (SubjectID is for grouping, not feature)
X = df.drop(columns=[target, "SubjectID"])
y = df[target]
groups = df["SubjectID"]

feature_names = X.columns.tolist()

# 3. Scaling
# Scale all features (common practice to scale before CV if not leaking, 
# strictly should be inside pipeline but for simplicity we scale globally here 
# or we can use a Pipeline in GridSearchCV. Let's use Pipeline.)
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', MinMaxScaler()),
    ('mlp', MLPRegressor(random_state=42, max_iter=200, early_stopping=False, n_iter_no_change=10))
])

# 4. Grid Search with LOSO-CV
# PDF: Shallow networks (1-3 layers), L2 regularization
param_grid = {
    'mlp__hidden_layer_sizes': [(64,), (64, 32), (64, 32, 16)], # 1, 2, 3 layers
    'mlp__alpha': [1e-4, 1e-3, 0.01], # L2 Regularization (Explicit)
    'mlp__activation': ['relu']
}

logo = LeaveOneGroupOut()

print("Starting Grid Search with LOSO-CV (this may take time)...")
# Using neg_root_mean_squared_error for scoring
grid_search = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=logo, 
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

# Refit on full data is automatic with GridSearchCV (refit=True default)
# But we usually want to verify on a hold-out or just trust the CV score.
# Since we have full synthetic data, the CV score is our robust validation.

# 6. SHAP Analysis (using best model)
print("\nRunning SHAP analysis on best model...")
# Extract the MLP step for shap (KernelExplainer needs the model prediction function)
# And we need to feed scaled data to it.
mlp_step = best_model.named_steps['mlp']
scaler_step = best_model.named_steps['scaler']

# Background for SHAP (subset of scaled data)
X_scaled = scaler_step.transform(X)
X_background = shap.sample(X_scaled, 50)
X_test_sample = X_scaled[:50] # Just take first 50 for visualization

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
# Note: Since we used a pipeline, 'glucose_ffnn_model.pkl' now contains the scaler AND the model.
# We also save scaler separately for compatibility with existing test_model.py, 
# BUT test_model.py expects raw model + scaler loading.
# Modification to test_model.py will be needed if we stick to Pipeline structure.
# For backward compatibility, let's also dump the scaler and mlp separately.
joblib.dump(scaler_step, "minmax_scaler_public.pkl")
joblib.dump(mlp_step, "glucose_mlp_only_public.pkl") # Helper if needed

# Overwrite the pipeline as the main model
joblib.dump(best_model, "glucose_ffnn_model_public.pkl")
print("Best model pipeline saved to glucose_ffnn_model_public.pkl")