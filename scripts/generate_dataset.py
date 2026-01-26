import numpy as np
import pandas as pd
import json

# Try importing skew/kurtosis, else define vectorized alternatives or placeholders
try:
    from scipy.stats import skew, kurtosis
except ImportError:
    print("Scipy not found. skew/kurtosis will be 0.")
    # Placeholders that return 0s of appropriate shape
    def skew(x, axis=0): return np.zeros(x.shape[0] if axis==1 else x.shape)
    def kurtosis(x, axis=0): return np.zeros(x.shape[0] if axis==1 else x.shape)

np.random.seed(42)

N = 100000  # number of synthetic records
print(f"Generating {N} records...")

# Load meals
with open('meals.json', 'r') as f:
    meals_db = json.load(f)

# Convert meals to DataFrame for easy sampling
meals_df = pd.DataFrame(meals_db)

# ------------------------------------------------
# 1) Vectorized Meal Selection
# ------------------------------------------------
# Randomly select meal indices
meal_indices = np.random.randint(0, len(meals_df), N)
selected_meals = meals_df.iloc[meal_indices].reset_index(drop=True)

# Portion scaling (0.8 to 1.2)
portion_scales = np.random.uniform(0.8, 1.2, N)

# Calculate nutritional features
# Use .get for safety if columns missing, but we know structure
# Fill missing columns with 0 before operation if needed
for col in ['energy', 'mufa', 'pufa', 'safa', 'cholesterol']:
    if col not in selected_meals.columns:
        selected_meals[col] = 0

Carbo = selected_meals['carbs'].values * portion_scales
Proteins = selected_meals['protein'].values * portion_scales
Lipids = selected_meals['fat'].values * portion_scales
Fibers = selected_meals['fiber'].values * portion_scales
Energy = selected_meals['energy'].values * portion_scales
MUFA = selected_meals['mufa'].values * portion_scales
PUFA = selected_meals['pufa'].values * portion_scales
SAFA = selected_meals['safa'].values * portion_scales
Cholesterol = selected_meals['cholesterol'].values * portion_scales
GI = selected_meals['gi'].values
GL = (GI / 100.0) * Carbo

# ------------------------------------------------
# 2) Simulated Glucose History (Vectorized)
# ------------------------------------------------
# Base glucose: N samples
base_glucose = np.random.normal(110, 20, N)
# Trend: N samples
trend = np.random.normal(0.5, 1.0, N)

# Shape (N, 7) for 7 time steps: -30, -25, ... 0
time_steps = np.arange(7)
# Broadcasting: (N, 1) + (N, 1) * (1, 7) + noise
glucose_history = (
    base_glucose[:, None] 
    + trend[:, None] * time_steps[None, :] 
    + np.random.normal(0, 2, (N, 7))
)

Gly_30b = glucose_history[:, 0]
Gly_25b = glucose_history[:, 1]
Gly_20b = glucose_history[:, 2]
Gly_15b = glucose_history[:, 3]
Gly_10b = glucose_history[:, 4]
Gly_5b  = glucose_history[:, 5]
Gly_0   = glucose_history[:, 6]

# Statistical features (axis=1 across the 7 timepoints)
Gly_min = np.min(glucose_history, axis=1)
Gly_max = np.max(glucose_history, axis=1)
Gly_mean = np.mean(glucose_history, axis=1)
Gly_std = np.std(glucose_history, axis=1)
Gly_ptp = np.ptp(glucose_history, axis=1)
Gly_median = np.median(glucose_history, axis=1)

# Check if we can use scipy vectorized, otherwise use loop or simple approximation
# scipy skew/kurtosis handle axis
try:
    Gly_skew = skew(glucose_history, axis=1)
    Gly_kurt = kurtosis(glucose_history, axis=1)
except:
    Gly_skew = np.zeros(N)
    Gly_kurt = np.zeros(N)

# ------------------------------------------------
# 3) Insulin & Bolus
# ------------------------------------------------
Ins_history = np.maximum(0, np.random.normal(2, 1, N))
# Bolus
bolus_denom = np.random.uniform(8, 15, N)
Bolus = np.maximum(0, Carbo / bolus_denom + np.random.normal(0, 0.5, N))

# ------------------------------------------------
# 4) BG_60 Prediction Target (Vectorized)
# ------------------------------------------------
BG_60 = (
    Gly_0
    + 0.45 * Carbo
    + 0.1 * Proteins
    + 0.15 * Lipids
    - 12 * Bolus
    - 1.5 * Fibers
    - 0.5 * Ins_history
    + np.random.normal(0, 10, N)
)
BG_60 = np.maximum(40, BG_60)

# ------------------------------------------------
# 5) Create DataFrame
# ------------------------------------------------
# Assign 15 subjects randomly
SubjectID = np.random.randint(1, 16, N)

data = {
    "SubjectID": SubjectID,
    "Gly_30b": Gly_30b, "Gly_25b": Gly_25b, "Gly_20b": Gly_20b, 
    "Gly_15b": Gly_15b, "Gly_10b": Gly_10b, "Gly_5b": Gly_5b, "Gly_0": Gly_0,
    "Gly_min": Gly_min, "Gly_max": Gly_max, "Gly_mean": Gly_mean, 
    "Gly_std": Gly_std, "Gly_ptp": Gly_ptp, "Gly_median": Gly_median, 
    "Gly_skew": Gly_skew, "Gly_kurt": Gly_kurt,
    "Bolus": Bolus, "Ins_history": Ins_history,
    "Energy": Energy, "Carbo": Carbo, "Proteins": Proteins, "Lipids": Lipids,
    "MUFA": MUFA, "PUFA": PUFA, "SAFA": SAFA, "Cholesterol": Cholesterol, "Fibers": Fibers,
    "GI": GI, "GL": GL,
    "BG_60": BG_60
}

df = pd.DataFrame(data)

# ------------------------------------------------
# Save
# ------------------------------------------------
filename = "realistic_glucose_dataset.csv"
df.to_csv(filename, index=False)
print(f"Generated {N} records with detailed features.")
print(f"Saved to: {filename}")
print(df.head())
