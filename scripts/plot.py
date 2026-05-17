import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    r"C:\Users\ABY\Desktop\project\glucose\data\datasets\realistic_glucose_dataset_1.csv"
)

# Target column
target = "BG_60"

# Categorization function
def categorize_glucose(bg):
    if bg < 70:
        return "Low"
    elif bg <= 120:
        return "Normal"
    else:
        return "High"

# Create category column
df['Category'] = df[target].apply(categorize_glucose)

# Count categories
class_counts = df['Category'].value_counts()

# Print counts
print("\nGlucose Category Distribution:")
print(class_counts)

# Plot pie chart
plt.figure(figsize=(6,6))

plt.pie(
    class_counts,
    labels=class_counts.index,
    autopct='%1.1f%%'
)

plt.title("Glucose Category Distribution")

# Save figure
plt.savefig("dataset_distribution.png")

print("\nSaved dataset_distribution.png")