import pandas as pd
import numpy as np
import joblib
import warnings

# Suppress sklearn's feature name warnings (harmless in this context)
warnings.filterwarnings('ignore', message='.*MinMaxScaler was fitted with feature names.*')

# 1. Load Model and Scaler
print("Loading model and scaler...")
try:
    model = joblib.load("glucose_ffnn_model.pkl")
    scaler = joblib.load("minmax_scaler.pkl")
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: Model or scaler file not found. Please run train_model.py first.")
    exit()

# 2. Prepare Test Data
# We act as a "new user" coming in with some meal and history data
# Let's create a DataFrame with the same columns as training data
# Columns: ['Gly_30b', 'Gly_25b', ..., 'GL'] (Target BG_60 excluded)

# Let's create 2 scenarios:
# Scenario A: High Carbs, Low Insulin (Expect High BG)
# Scenario B: Low Carbs, High Insulin (Expect Low BG)

feature_columns = [
    "Gly_30b", "Gly_25b", "Gly_20b", "Gly_15b", "Gly_10b", "Gly_5b", "Gly_0",
    "Gly_min", "Gly_max", "Gly_mean", "Gly_std", "Gly_ptp", "Gly_median", "Gly_skew", "Gly_kurt",
    "Bolus", "Ins_history",
    "Energy", "Carbo", "Proteins", "Lipids", "MUFA", "PUFA", "SAFA", "Cholesterol", "Fibers",
    "GI", "GL"
]

# Scenario A: Pizza Party (High Carb, conservative bolus)
scenario_a = {
    "Gly_30b": 100, "Gly_25b": 102, "Gly_20b": 105, "Gly_15b": 108, "Gly_10b": 110, "Gly_5b": 112, "Gly_0": 115,
    "Gly_min": 100, "Gly_max": 115, "Gly_mean": 107, "Gly_std": 5, "Gly_ptp": 15, "Gly_median": 108, "Gly_skew": 0, "Gly_kurt": 0,
    "Bolus": 2.0, "Ins_history": 0.5,
    "Energy": 600, "Carbo": 80, "Proteins": 25, "Lipids": 25, "MUFA": 10, "PUFA": 5, "SAFA": 8, "Cholesterol": 40, "Fibers": 4,
    "GI": 60, "GL": 48
}

# Scenario B: Salad (Low Carb, standard bolus)
scenario_b = {
    "Gly_30b": 120, "Gly_25b": 118, "Gly_20b": 116, "Gly_15b": 114, "Gly_10b": 112, "Gly_5b": 110, "Gly_0": 108,
    "Gly_min": 108, "Gly_max": 120, "Gly_mean": 114, "Gly_std": 4, "Gly_ptp": 12, "Gly_median": 114, "Gly_skew": 0, "Gly_kurt": 0,
    "Bolus": 1.5, "Ins_history": 1.0,
    "Energy": 300, "Carbo": 15, "Proteins": 20, "Lipids": 10, "MUFA": 5, "PUFA": 3, "SAFA": 1, "Cholesterol": 10, "Fibers": 8,
    "GI": 40, "GL": 6
}

# Scenario C: Apple Pie (High Carb, But VERY High Insulin Dose to compensate)
# This tests if the system catches the "Bolus" driving the prediction down despite high carbs.
scenario_c = {
    "Gly_30b": 150, "Gly_25b": 155, "Gly_20b": 150, "Gly_15b": 145, "Gly_10b": 140, "Gly_5b": 135, "Gly_0": 130,
    "Gly_min": 130, "Gly_max": 155, "Gly_mean": 145, "Gly_std": 10, "Gly_ptp": 25, "Gly_median": 145, "Gly_skew": 0, "Gly_kurt": 0,
    "Bolus": 8.0, "Ins_history": 2.0, # Massive insulin
    "Energy": 500, "Carbo": 70, "Proteins": 5, "Lipids": 20, "MUFA": 5, "PUFA": 2, "SAFA": 5, "Cholesterol": 10, "Fibers": 3,
    "GI": 60, "GL": 42
}

test_df = pd.DataFrame([scenario_a, scenario_b, scenario_c])

# Ensure columns are in the same order as training data (eliminates sklearn warnings)
df_train = pd.read_csv("realistic_glucose_dataset.csv")
X_train = df_train.drop(columns=["BG_60", "SubjectID"], errors='ignore')
test_df = test_df[X_train.columns]

# 3. Preprocess
print("\nInput Data:")
print(test_df[["Carbo", "Bolus", "Gly_0", "GL"]])

# Model is now a Pipeline (includes scaler), so we pass raw data
# But SHAP explainer (if used later) might need special handling.
# For prediction:
print("\nPredicting BG_60...")
predictions = model.predict(test_df)

# 5. Show Results
results = test_df.copy()
results["Predicted_BG_60"] = predictions

print("\nResults:")
for i, row in results.iterrows():
    print(f"Scenario {i+1}:")
    print(f"  Meal Carbs: {row['Carbo']}g")
    print(f"  Bolus: {row['Bolus']}U")
    print(f"  Starting BG: {row['Gly_0']} mg/dL")
    print(f"  Predicted BG at 60min: {row['Predicted_BG_60']:.2f} mg/dL")
    print("-" * 30)

# 6. Local Explanation (SHAP)
print("\nGenerating explanations for these specific inputs...")
import shap

# We need some background data for the KernelExplainer
# Load a small sample from the dataset (already loaded above for column reordering)
X_background = shap.sample(X_train, 25) # Smaller sample for speed

# Initialize Explainer
# Since model is a Pipeline, we wrap its predict to avoid SHAP's property setter issue
predict_fn = lambda x: model.predict(x)
explainer = shap.KernelExplainer(predict_fn, X_background)

# Explain the test instances
shap_values_test = explainer.shap_values(test_df)

print("\nExplanation (Top 3 Drivers):")
feature_names = X_train.columns.tolist()

for i in range(len(test_df)):
    print(f"\nScenario {i+1}: Output {predictions[i]:.2f}")
    # Get shap values for this instance
    vals = shap_values_test[i]
    # Sort by absolute impact
    indices = np.argsort(np.abs(vals))[::-1]
    
    print(f"\nScenario {i+1}: Output {predictions[i]:.2f} mg/dL")
    # Get shap values for this instance
    vals = shap_values_test[i]
    # Sort by absolute impact
    indices = np.argsort(np.abs(vals))[::-1]
    
    top_drivers = []
    
    # Feature name map for natural language
    name_map = {
        "Carbo": "carbohydrate intake",
        "Bolus": "insulin dosing",
        "Gly_0": "starting glucose",
        "Gly_30b": "recent glycemic trend",
        "Fibers": "fiber content",
        "Lipids": "fat intake",
        "Ins_history": "active insulin",
        "GL": "glycemic load"
    }

    positive_drivers = []
    negative_drivers = []

    for j in range(3): # Top 3
        idx = indices[j]
        feature = feature_names[idx]
        impact = vals[idx]
        
        feature_desc = name_map.get(feature, feature)
        # Determine "high" or "low" based on value relative to mean (simplified) -> ACTUALLY SHAP handles this implication. 
        # A positive SHAP means this feature value *increased* the result.
        # We can just say "the [feature]" pushed it up/down.
        # Or try to infer "high/low" from the sign of impact if we assume monotonicity? 
        # For Carbs: high -> high output (positive SHAP). Low -> low output (negative SHAP).
        # For Bolus: (In this model) high -> high output (positive SHAP, weirdly). 
        
        # Let's stick to describing the *contribution*.
        
        if impact > 0:
            positive_drivers.append(feature_desc)
        else:
            negative_drivers.append(feature_desc)

        direction = "INCREASED" if impact > 0 else "DECREASED"
        print(f"  - {feature} (= {test_df.iloc[i][feature]}): {direction} prediction by {abs(impact):.2f}")

    # Narrative Generation
    narrative = f"In Scenario {i+1}, "
    
    if predictions[i] > 110: # Assuming 110 is a baseline/average
        if positive_drivers:
            narrative += f"{', '.join(positive_drivers)} dominate, resulting in a predicted rise."
        else:
            narrative += "factors combine to result in a predicted rise."
    else:
        if negative_drivers:
            narrative += f"{', '.join(negative_drivers)} contributed to a lower projection,"
            if positive_drivers:
                 narrative += f" despite the influence of {', '.join(positive_drivers)}."
            else:
                 narrative += " leading to a predicted drop."
        else:
            narrative += "factors combine to result in a stable or lower prediction."

    print(f"\nNarrative: \"{narrative}\"")

print("\nTest with explanations completed.")
