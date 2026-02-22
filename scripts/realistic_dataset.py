import numpy as np
import pandas as pd
import random
import os

def generate_realistic_dataset(n=5000):

    rows = []
    random.seed(42)
    np.random.seed(42)

    for _ in range(n):

        # -----------------------------
        # Simulate patient physiology
        # -----------------------------
        ICR = random.uniform(8, 15)   # grams covered per 1 unit insulin
        ISF = random.uniform(30, 50)  # mg/dL lowered per 1 unit insulin

        # -----------------------------
        # Glucose history (smooth trend)
        # -----------------------------
        g30 = random.randint(70, 250)
        slope = random.uniform(-2.0, 2.5)

        g25 = g30 + slope*1
        g20 = g30 + slope*2
        g15 = g30 + slope*3
        g10 = g30 + slope*4
        g5  = g30 + slope*5
        g0  = g30 + slope*6

        gly_array = np.array([g30,g25,g20,g15,g10,g5,g0])

        # Stats
        gly_min = np.min(gly_array)
        gly_max = np.max(gly_array)
        gly_mean = np.mean(gly_array)
        gly_std = np.std(gly_array)
        gly_ptp = np.ptp(gly_array)
        gly_median = np.median(gly_array)

        # -----------------------------
        # Nutrition
        # -----------------------------
        carbs = random.randint(0, 120)
        protein = random.randint(0, 50)
        fat = random.randint(0, 50)
        fiber = random.randint(0, 15)

        gi = random.randint(20, 90)
        gl = (gi * carbs) / 100
        energy = carbs*4 + protein*4 + fat*9

        mufa = fat * random.uniform(0.3, 0.5)
        pufa = fat * random.uniform(0.1, 0.3)
        safa = fat - (mufa + pufa)
        cholesterol = random.uniform(0, 150)

        # -----------------------------
        # Insulin
        # -----------------------------
        bolus = round(carbs / ICR + random.uniform(-1, 1), 1)
        bolus = max(0, bolus)

        active_insulin = round(random.uniform(0, 4), 1)
        total_insulin = bolus + active_insulin

        # -----------------------------
        # Physiological BG_60 calculation
        # Use a deterministic formula with small noise
        # -----------------------------

        # Carb effect: Glycemic load drives glucose rise
        # Higher GI means faster absorption → bigger spike in 60 min
        carb_effect = (gl * 1.5) + (carbs * 0.3)

        # Insulin effect: each unit lowers glucose
        insulin_effect = total_insulin * ISF * 0.6

        # Fiber slows absorption
        fiber_effect = fiber * 1.5

        # Fat delays and slightly reduces spike
        fat_effect = fat * 0.3

        # Protein has minor effect
        protein_effect = protein * 0.15

        # Trend momentum: if glucose is already rising, it tends to continue
        trend = (g0 - g30) * 0.5

        # Base: current glucose
        bg_60 = g0 + carb_effect - insulin_effect - fiber_effect - fat_effect + protein_effect + trend

        # Add small physiological noise
        bg_60 += random.gauss(0, 5)

        # Clamp to physiological limits
        bg_60 = max(40, min(400, bg_60))
        bg_60 = round(bg_60, 1)

        # Time
        day = random.randint(0,6)
        hour = random.randint(6,22)  # Meals happen during waking hours

        rows.append([
            g30,g25,g20,g15,g10,g5,g0,
            gly_min,gly_max,gly_mean,gly_std,gly_ptp,gly_median,
            bolus,active_insulin,
            energy,carbs,protein,fat,mufa,pufa,safa,
            cholesterol,fiber,gi,gl,
            day,hour,
            bg_60
        ])

    columns = [
        "Gly_30b","Gly_25b","Gly_20b","Gly_15b","Gly_10b","Gly_5b","Gly_0",
        "Gly_min","Gly_max","Gly_mean","Gly_std","Gly_ptp","Gly_median",
        "Bolus","Ins_history",
        "Energy","Carbo","Proteins","Lipids","MUFA","PUFA","SAFA",
        "Cholesterol","Fibers","GI","GL",
        "Day","Hour",
        "BG_60"
    ]

    return pd.DataFrame(rows, columns=columns)


df = generate_realistic_dataset(5000)

# Save to the data/datasets directory
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "datasets")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "realistic_glucose_dataset_2.csv")
df.to_csv(output_path, index=False)

print(f"Realistic dataset generated: {len(df)} rows")
print(f"Saved to: {output_path}")
print(f"\nBG_60 stats:")
print(df["BG_60"].describe())
print(f"\nSample rows:")
print(df[["Gly_0", "Carbo", "Bolus", "Ins_history", "GI", "GL", "BG_60"]].head(10))