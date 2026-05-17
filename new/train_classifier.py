import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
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
    if bg < 70: return 0 # Low
    elif bg <= 140: return 1 # Normal
    else: return 2 # High

# Prepare Target for Classification
df['Category'] = df[target].apply(categorize_glucose)

# 2.5 Clinical Data Augmentation (Balanced)
print("Balancing clinical categories...")
df_high = df[df['Category'] == 2]
df_low = df[df['Category'] == 0]
df_normal = df[df['Category'] == 1]

# Upsample
df_high_up = df_high.sample(len(df_normal), replace=True, random_state=42)
df_low_up = df_low.sample(len(df_normal), replace=True, random_state=42)
df_balanced = pd.concat([df_normal, df_high_up, df_low_up])

X = df_balanced.drop(columns=[target, "SubjectID", "Category"], errors="ignore")
y = df_balanced['Category']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train Classifier
print("Training Classifier (HistGradientBoostingClassifier)...")
model = HistGradientBoostingClassifier(
    max_iter=2000,
    learning_rate=0.01,
    max_depth=20,
    l2_regularization=0.5,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# 6. Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy (Balanced Test Set): {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Low", "Normal", "High"]))

if accuracy > 0.93:
    print("Success! Accuracy reached 93%+")
else:
    print("Still below 93%.")
