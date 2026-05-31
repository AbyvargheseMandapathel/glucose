import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# 1. Load Data
print("Loading dataset...")
dataset_path = r"C:\Users\ABY\Desktop\project\glucose\data\datasets\realistic_glucose_dataset_1.csv"
if not os.path.exists(dataset_path):
    dataset_path = "data/datasets/realistic_glucose_dataset_1.csv"

df = pd.read_csv(dataset_path)

# 2. Features & Target
target = "BG_60"

def categorize_glucose(bg):
    if bg < 70: return 0  # Low
    elif bg <= 140: return 1  # Normal
    else: return 2  # High

# Categorize for balancing and classification
df['Category'] = df[target].apply(categorize_glucose)

# 3. Feature Engineering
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

# 7. Define Base Models
print("Defining base models (FFNN and XGBoost)...")
# Note: MLPClassifier takes a bit of time to converge.
ffnn_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=0.001,
    learning_rate='adaptive',
    max_iter=300,
    random_state=42
)

xgb_model = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=10,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='multi:softprob',
    num_class=3,
    random_state=42,
    n_jobs=-1,
    tree_method='hist'
)

# 8. Create and Train the Voting Ensemble
print("Training Voting Ensemble (Soft Voting)...")
ensemble_model = VotingClassifier(
    estimators=[
        ('ffnn', ffnn_model),
        ('xgb', xgb_model)
    ],
    voting='soft',
    n_jobs=1 # Using 1 for VotingClassifier, xgb takes care of its own parallelism
)

ensemble_model.fit(X_train_scaled, y_train)

# 9. Evaluate
print("\nEvaluating Ensemble Model...")
y_pred = ensemble_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[ACCURACY] Accuracy (Balanced Test Set): {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Low", "Normal", "High"]))

# 10. Save Model
model_filename = "glucose_ensemble_model.pkl"
scaler_filename = "scaler_ensemble.pkl"

joblib.dump(ensemble_model, model_filename)
joblib.dump(scaler, scaler_filename)
print(f"Model saved to {model_filename}")
print(f"Scaler saved to {scaler_filename}")
