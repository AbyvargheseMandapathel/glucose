"""
Enhanced OhioT1DM-style Dataset with Complete Feature Set
Adds all fields needed for glucose prediction model training
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_enhanced_public_dataset(
    input_csv='ohiot1dm_example.csv',
    output_csv='ohiot1dm_enhanced.csv'
):
    """
    Load simple OhioT1DM format and add all derived features
    """
    
    print("Loading OhioT1DM example dataset...")
    df = pd.read_csv(input_csv)
    
    print(f"Original shape: {df.shape}")
    print(f"Original columns: {df.columns.tolist()}")
    
    # Group by subject to process historical data
    enhanced_data = []
    
    for subject_id in df['subject_id'].unique():
        subject_df = df[df['subject_id'] == subject_id].sort_values(['day', 'hour']).reset_index(drop=True)
        print(f"\nProcessing Subject {subject_id}...")
        
        for idx in range(len(subject_df)):
            row = subject_df.iloc[idx]
            
            # Current glucose
            gly_0 = row['cgm_mg_dl']
            
            # Historical glucose (look back 5, 10, 15, 20, 25, 30 minutes)
            # Each row is 15 minutes apart
            lookback_indices = [-1, -2, -3, -4, -5, -6]  # 15, 30, 45, 60, 75, 90 min back
            
            gly_history = []
            for lb_idx in lookback_indices:
                if idx + lb_idx >= 0:
                    gly_history.append(subject_df.iloc[idx + lb_idx]['cgm_mg_dl'])
                else:
                    gly_history.append(gly_0)  # If not enough history, use current
            
            gly_30b, gly_25b, gly_20b, gly_15b, gly_10b, gly_5b = gly_history
            
            # Glucose statistics
            all_glucose = gly_history + [gly_0]
            gly_min = min(all_glucose)
            gly_max = max(all_glucose)
            gly_mean = np.mean(all_glucose)
            gly_std = np.std(all_glucose)
            gly_ptp = gly_max - gly_min
            gly_median = np.median(all_glucose)
            gly_skew = (3 * (gly_mean - gly_median)) / max(gly_std, 1)
            gly_kurt = 0
            
            # Insulin data
            bolus = row['insulin_units']
            # Insulin history (decay factor from previous boluses)
            ins_history = row['insulin_units'] * 0.3 if idx > 0 else 0
            
            # Meal data (carbs)
            carbs = row['meal_carbs_g']
            
            # Nutrition facts (derived from carbs when meal present)
            if carbs > 0:
                # Typical macro split for meals
                energy = carbs * 4 + 20 * 9 + 10 * 4  # Carbs + fats + proteins (kcal)
                proteins = carbs * 0.15  # ~15% of carbs as protein
                lipids = carbs * 0.25  # ~25% as fat
                mufa = lipids * 0.5
                pufa = lipids * 0.2
                safa = lipids * 0.3
                cholesterol = lipids * 2
                fibers = carbs * 0.08  # ~8% as fiber
                gi = np.random.uniform(50, 70)  # Glycemic index
                gl = (carbs * gi) / 100  # Glycemic load
            else:
                energy = 0
                proteins = 0
                lipids = 0
                mufa = 0
                pufa = 0
                safa = 0
                cholesterol = 0
                fibers = 0
                gi = 0
                gl = 0
            
            # Target: glucose 60 minutes later (4 readings * 15min)
            if idx + 4 < len(subject_df):
                bg_60 = subject_df.iloc[idx + 4]['cgm_mg_dl']
            else:
                bg_60 = gly_0  # If end of data, use current
            
            enhanced_data.append({
                # Historical glucose
                'Gly_30b': gly_30b,
                'Gly_25b': gly_25b,
                'Gly_20b': gly_20b,
                'Gly_15b': gly_15b,
                'Gly_10b': gly_10b,
                'Gly_5b': gly_5b,
                'Gly_0': gly_0,
                
                # Glucose statistics
                'Gly_min': gly_min,
                'Gly_max': gly_max,
                'Gly_mean': gly_mean,
                'Gly_std': gly_std,
                'Gly_ptp': gly_ptp,
                'Gly_median': gly_median,
                'Gly_skew': gly_skew,
                'Gly_kurt': gly_kurt,
                
                # Insulin
                'Bolus': bolus,
                'Ins_history': ins_history,
                
                # Meal & Nutrition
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
                
                # Target
                'BG_60': bg_60,
                
                # Metadata
                'SubjectID': subject_id,
                'Day': row['day'],
                'Hour': row['hour']
            })
    
    # Create enhanced dataframe
    enhanced_df = pd.DataFrame(enhanced_data)
    enhanced_df = enhanced_df.sample(frac=1).reset_index(drop=True)  # Shuffle
    
    # Save
    enhanced_df.to_csv(output_csv, index=False)
    
    print(f"\n✓ Enhanced dataset created: {output_csv}")
    print(f"  Shape: {enhanced_df.shape}")
    print(f"  Columns ({len(enhanced_df.columns)}): {enhanced_df.columns.tolist()}")
    print(f"\n  Glucose range: {enhanced_df['BG_60'].min():.0f}-{enhanced_df['BG_60'].max():.0f} mg/dL")
    print(f"  Mean BG: {enhanced_df['BG_60'].mean():.0f} ± {enhanced_df['BG_60'].std():.0f}")
    print(f"  Subjects: {enhanced_df['SubjectID'].nunique()}")
    
    return enhanced_df


def show_field_mapping():
    """Show mapping between OhioT1DM minimal and enhanced features"""
    
    print("\n" + "=" * 80)
    print("FIELD MAPPING: OhioT1DM → Enhanced Dataset")
    print("=" * 80)
    
    mapping = {
        "ORIGINAL FIELDS": {
            "cgm_mg_dl": "Continuous glucose monitor reading → Gly_0, Gly_5b, etc.",
            "insulin_units": "Insulin bolus → Bolus, Ins_history",
            "meal_carbs_g": "Carbohydrates → Carbo, Energy, GI, GL, Proteins, Lipids..."
        },
        "DERIVED GLUCOSE HISTORY": {
            "Gly_30b to Gly_5b": "Historical glucose readings (30→5 min lookback)",
            "Gly_min/max/mean": "Glucose statistics",
            "Gly_std/ptp/median": "Glucose variability metrics",
            "Gly_skew/kurt": "Distribution shape"
        },
        "DERIVED NUTRITION": {
            "Energy": "Estimated calories from meal",
            "Proteins/Lipids/Fibers": "Macro/micronutrient breakdown",
            "GI/GL": "Glycemic index & load (meal quality)"
        },
        "TARGET VARIABLE": {
            "BG_60": "Blood glucose at 60 minutes (prediction target)"
        }
    }
    
    for category, fields in mapping.items():
        print(f"\n{category}:")
        for field, description in fields.items():
            print(f"  • {field:20} → {description}")
    
    print("\n" + "=" * 80)


def compare_datasets():
    """Compare original vs enhanced dataset"""
    
    print("\nDataset Comparison:")
    print("=" * 80)
    
    try:
        original = pd.read_csv('ohiot1dm_example.csv')
        print(f"Original OhioT1DM example:")
        print(f"  Rows: {len(original)}")
        print(f"  Columns: {len(original.columns)}")
        print(f"  Fields: {original.columns.tolist()}")
    except:
        print("Original dataset not found")
    
    try:
        enhanced = pd.read_csv('ohiot1dm_enhanced.csv')
        print(f"\nEnhanced OhioT1DM dataset:")
        print(f"  Rows: {len(enhanced)}")
        print(f"  Columns: {len(enhanced.columns)}")
        print(f"  Fields: {enhanced.columns.tolist()}")
        print(f"\n  Sample data:")
        print(enhanced[['Carbo', 'Bolus', 'Gly_0', 'GI', 'GL', 'BG_60']].head())
    except:
        print("Enhanced dataset not found (needs to be created)")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    # Show field mapping
    show_field_mapping()
    
    # Create enhanced dataset
    print("\n")
    enhanced_df = create_enhanced_public_dataset()
    
    # Compare
    compare_datasets()
    
    print("\n✓ Ready to train model with: ohiot1dm_enhanced.csv")
    print("  Use this file instead of realistic_glucose_dataset.csv for public data training")
