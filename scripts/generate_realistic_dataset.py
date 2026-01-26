"""
Enhanced Realistic Glucose Dataset Generator
Uses physiological glucose dynamics models (Bergman Minimal Model)
Includes: meal absorption, insulin kinetics, circadian rhythm, individual variability, sensor noise
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

class PhysiologicalGlucoseModel:
    """
    Simulates glucose dynamics using simplified Bergman Minimal Model concepts
    Includes: Carb absorption (Ra), Insulin action (X), Glucose utilization (G)
    """
    
    def __init__(self, subject_id, params=None):
        self.subject_id = subject_id
        
        if params is None:
            params = {}
        
        # Individual physiological parameters (vary by subject for realism)
        self.p1 = params.get('p1', np.random.uniform(0.028, 0.045))  # Glucose effectiveness
        self.p2 = params.get('p2', np.random.uniform(0.015, 0.035))  # Insulin action rate
        self.p3 = params.get('p3', np.random.uniform(0.0005, 0.0015))  # Insulin secretion delay
        
        # Insulin kinetics
        self.Vi = params.get('Vi', np.random.uniform(10, 15))  # Insulin distribution volume (L)
        self.Ke = params.get('Ke', np.random.uniform(0.05, 0.10))  # Insulin elimination rate
        
        # Carb absorption
        self.Kabs = params.get('Kabs', np.random.uniform(0.015, 0.025))  # Carb absorption rate
        
        # Basal glucose production
        self.Gb = params.get('Gb', np.random.uniform(85, 100))  # Basal glucose (mg/dL)
        self.Ib = params.get('Ib', np.random.uniform(8, 12))  # Basal insulin (mU/L)
        
        # Circadian rhythm parameters
        self.circ_amplitude = params.get('circ_amplitude', np.random.uniform(0.05, 0.15))
        self.circ_phase = params.get('circ_phase', np.random.uniform(0, 2*np.pi))
    
    def circadian_factor(self, hour_of_day):
        """Circadian variation in insulin sensitivity (lower at dawn, higher at midday)"""
        return 1.0 + self.circ_amplitude * np.sin(2*np.pi*(hour_of_day-6)/24 + self.circ_phase)
    
    def simulate_step(self, G_prev, I_prev, X_prev, Ra, bolus, dt=5):
        """
        Simulate one timestep (dt minutes) of glucose dynamics
        
        G: Glucose (mg/dL)
        I: Insulin (mU/L)
        X: Insulin action (remote compartment)
        Ra: Glucose rate of appearance from meal (mg/kg/min)
        bolus: Insulin bolus (units)
        """
        
        # Insulin compartment
        I_input = bolus / (self.Vi * dt/60)  # Convert bolus to rate
        dI_dt = -self.Ke * (I_prev - self.Ib) + I_input/self.Vi
        I_new = I_prev + dI_dt * (dt/60)
        I_new = max(0, I_new)  # Insulin can't be negative
        
        # Remote insulin action compartment
        dX_dt = self.p2 * (I_prev - self.Ib) - self.p3 * X_prev
        X_new = X_prev + dX_dt * (dt/60)
        X_new = max(0, X_new)
        
        # Glucose dynamics (Bergman model)
        # dG/dt = -p1*G - X*G + Ra + EGP (endogenous glucose production)
        glucose_utilization = self.p1 * G_prev + X_new * G_prev * 0.5
        egp = self.Gb * (1 - X_new / max(X_new + 0.2, 1))  # Basal EGP suppressed by insulin
        
        dG_dt = -glucose_utilization + Ra + egp
        G_new = G_prev + dG_dt * (dt/60)
        
        # Homeostatic regulation - stronger gravity toward basal
        G_new = 0.85 * G_new + 0.15 * self.Gb
        G_new = np.clip(G_new, 40, 400)  # Keep within physiological range (40-400 mg/dL)
        
        return G_new, I_new, X_new
    
    def simulate_meal(self, carbs, duration_min=120):
        """
        Simulate carb absorption (glucose appearance curve)
        Uses exponential rise to peak model
        
        carbs: grams of carbohydrates
        duration_min: absorption duration (typically 90-180 min)
        """
        # Convert carbs to glucose appearance (carbs * 1.0 = glucose equivalents)
        # Peak appearance at ~30% of absorption time
        peak_time = duration_min * 0.3
        
        time_array = np.arange(0, duration_min, 5)
        Ra_array = np.zeros_like(time_array, dtype=float)
        
        # Exponential absorption curve
        for i, t in enumerate(time_array):
            if t < duration_min:
                # Ra in mg/kg/min, assuming 70kg person
                Ra_array[i] = (carbs * 1000 / 70) * self.Kabs * np.exp(-self.Kabs * t)
        
        return time_array, Ra_array


def generate_realistic_glucose_dataset(
    n_subjects=15,
    n_samples_per_subject=6667,  # Total ~100k samples
    save_path="realistic_glucose_dataset_v2.csv"
):
    """
    Generate physiologically realistic glucose dataset
    
    Simulates:
    - 15 subjects with individual parameters
    - Random meal events with varying carbs (0-150g)
    - Insulin boluses (0-15 units)
    - 24-hour monitoring period per subject
    - Circadian variation
    - Sensor noise
    """
    
    print(f"Generating realistic glucose dataset for {n_subjects} subjects...")
    
    data = []
    
    for subject_id in range(1, n_subjects + 1):
        print(f"  Subject {subject_id}/{n_subjects}...", end=" ")
        
        # Initialize individual physiology
        model = PhysiologicalGlucoseModel(subject_id)
        
        # Simulate multiple days to get enough samples
        n_days = n_samples_per_subject // 288  # 288 = 24hrs * 60min / 5min
        
        G = model.Gb  # Start at basal glucose
        I = model.Ib
        X = 0
        
        for day in range(n_days):
            for minute in range(0, 24*60, 5):
                hour = minute / 60.0
                hour_of_day = (hour + day * 24) % 24
                
                # Meal event probability (meals at typical times: breakfast, lunch, dinner, snacks)
                meal_times = [7, 12, 19]  # 7am, 12pm, 7pm
                meal_prob = 0.05
                
                # Check for meals
                Ra = 0
                bolus = 0
                carbs = 0
                
                if (5 <= hour_of_day <= 8 or 11 <= hour_of_day <= 13.5 or 18 <= hour_of_day <= 20):
                    if np.random.random() < meal_prob:
                        carbs = np.random.choice([15, 30, 45, 60, 75, 90, 120])
                        
                        # Bolus calculation: 1 unit per 10g carbs + correction
                        bolus = carbs / 10.0
                        if G > 150:
                            bolus += (G - 150) / 50.0
                        bolus = max(0, bolus)
                        
                        # Simulate carb absorption
                        _, Ra_curve = model.simulate_meal(carbs)
                        Ra = Ra_curve[0] if len(Ra_curve) > 0 else 0
                
                # Circadian modulation
                circ_mod = model.circadian_factor(hour_of_day)
                
                # Simulate step
                G, I, X = model.simulate_step(G, I, X, Ra * circ_mod, bolus)
                
                # Add realistic sensor noise (CGM noise ~±10%)
                G_measured = G + np.random.normal(0, max(G*0.05, 2))
                G_measured = np.clip(G_measured, 40, 400)
                
                # Historical glucose values (5, 10, 15, 20, 25, 30 minutes back)
                # Approximate using simple model
                history_lookback = [5, 10, 15, 20, 25, 30]
                gly_history = [G + np.random.normal(0, max(G*0.03, 1)) for _ in history_lookback]
                gly_history = [np.clip(g, 40, 400) for g in gly_history]
                
                # Statistics
                gly_30b, gly_25b, gly_20b, gly_15b, gly_10b, gly_5b = gly_history
                gly_0 = G_measured
                gly_min = min(gly_history + [gly_0])
                gly_max = max(gly_history + [gly_0])
                gly_mean = np.mean(gly_history + [gly_0])
                gly_std = np.std(gly_history + [gly_0])
                gly_ptp = gly_max - gly_min
                gly_median = np.median(gly_history + [gly_0])
                gly_skew = (3*(gly_mean - gly_median)) / max(gly_std, 1)  # Pearson skew
                gly_kurt = 0  # Simplified
                
                # Insulin history (from previous boluses)
                ins_history = I * 0.3  # Decay factor
                
                # Meal nutrition facts (when bolus is given)
                energy = carbs * 4 if carbs > 0 else np.random.uniform(50, 300)
                proteins = carbs * 0.1 if carbs > 0 else np.random.uniform(5, 30)
                lipids = carbs * 0.08 if carbs > 0 else np.random.uniform(5, 25)
                mufa = lipids * 0.5
                pufa = lipids * 0.2
                safa = lipids * 0.3
                cholesterol = lipids * 2
                fibers = carbs * 0.05 if carbs > 0 else np.random.uniform(0, 5)
                gi = np.random.uniform(40, 70) if carbs > 0 else 0
                gl = carbs * gi / 100 if carbs > 0 else 0
                
                # Target glucose at 60 minutes (next glucose measurement)
                # Simulate 12 more steps (60 minutes)
                G_60 = G
                I_60 = I
                X_60 = X
                for _ in range(12):
                    G_60, I_60, X_60 = model.simulate_step(G_60, I_60, X_60, 0, 0)
                G_60 = np.clip(G_60 + np.random.normal(0, max(G_60*0.05, 2)), 40, 400)
                
                data.append({
                    'Gly_30b': gly_30b,
                    'Gly_25b': gly_25b,
                    'Gly_20b': gly_20b,
                    'Gly_15b': gly_15b,
                    'Gly_10b': gly_10b,
                    'Gly_5b': gly_5b,
                    'Gly_0': gly_0,
                    'Gly_min': gly_min,
                    'Gly_max': gly_max,
                    'Gly_mean': gly_mean,
                    'Gly_std': gly_std,
                    'Gly_ptp': gly_ptp,
                    'Gly_median': gly_median,
                    'Gly_skew': gly_skew,
                    'Gly_kurt': gly_kurt,
                    'Bolus': bolus,
                    'Ins_history': ins_history,
                    'Energy': energy,
                    'Carbo': carbs,
                    'Proteins': proteins,
                    'Lipids': lipids,
                    'MUFA': mufa,
                    'PUFA': pufa,
                    'SAFA': safa,
                    'Cholesterol': cholesterol,
                    'Fibers': fibers,
                    'GI': gi,
                    'GL': gl,
                    'BG_60': G_60,
                    'SubjectID': subject_id
                })
        
        print(f"{len([d for d in data if d['SubjectID']==subject_id])} samples")
    
    # Create DataFrame and save
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)  # Shuffle
    df.to_csv(save_path, index=False)
    
    print(f"\n✓ Dataset saved: {save_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Subjects: {df['SubjectID'].nunique()}")
    print(f"  Glucose range: {df['BG_60'].min():.0f}-{df['BG_60'].max():.0f} mg/dL")
    print(f"  Mean BG: {df['BG_60'].mean():.0f} mg/dL (±{df['BG_60'].std():.0f})")
    
    return df


def compare_datasets():
    """Compare old vs new dataset distributions"""
    try:
        old_df = pd.read_csv('realistic_glucose_dataset.csv')
        print("Comparing with existing dataset...")
        print(f"Old dataset BG_60: mean={old_df['BG_60'].mean():.0f}, std={old_df['BG_60'].std():.0f}")
    except:
        print("No existing dataset found for comparison")


if __name__ == "__main__":
    # Generate new realistic dataset
    df = generate_realistic_glucose_dataset(
        n_subjects=15,
        n_samples_per_subject=6667
    )
    
    # Display statistics
    print("\nDataset Statistics:")
    print(f"Bolus range: {df['Bolus'].min():.1f}-{df['Bolus'].max():.1f} U")
    print(f"Carbs range: {df['Carbo'].min():.0f}-{df['Carbo'].max():.0f} g")
    print(f"Features: {df.shape[1]-2}")  # Exclude SubjectID and BG_60
    
    compare_datasets()
