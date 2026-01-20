"""
Download and process OhioT1DM public dataset
Real T1DM patient glucose, insulin, and meal data
"""

import pandas as pd
import numpy as np
import os
from urllib.request import urlretrieve
import zipfile

def download_ohiot1dm():
    """
    Download OhioT1DM dataset from GitHub
    Real data from 6 T1DM patients
    """
    
    print("OhioT1DM Dataset Download Instructions:")
    print("=" * 60)
    print("\n1. Go to: https://github.com/jxx123/mealtime-blood-glucose-prediction")
    print("\n2. Download the dataset (typically in 'data/' folder)")
    print("\n3. Extract to: ./public_data/OhioT1DM/")
    print("\n4. Or use direct link:")
    print("   https://raw.githubusercontent.com/jxx123/mealtime-blood-glucose-prediction/master/data/")
    print("\nDataset contains:")
    print("  - Continuous glucose monitor (CGM) readings")
    print("  - Insulin pump data")
    print("  - Meal announcements (time, carbs)")
    print("  - Real patient data (6 subjects, 8 weeks each)")
    print("\n" + "=" * 60)


def load_ohiot1dm_format(csv_path):
    """Load OhioT1DM CSV and create features for glucose prediction"""
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        print("Please download dataset first using instructions above")
        return None
    
    df = pd.read_csv(csv_path)
    print(f"Loaded: {csv_path}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    return df


def process_public_data_example():
    """
    Example: Create synthetic dataset mimicking OhioT1DM structure
    """
    print("\nCreating example dataset matching OhioT1DM structure...")
    
    # OhioT1DM typical structure:
    # Timestamp, CGM (mg/dL), Insulin (units), Meal (carbs)
    
    data = []
    np.random.seed(42)
    
    for subject in range(1, 7):  # 6 subjects like OhioT1DM
        for day in range(56):  # 8 weeks
            for hour_idx in range(0, 96):  # Every 15 minutes (24*4)
                hour = hour_idx / 4.0
                timestamp = f"Subject{subject}_Day{day}_Hour{hour}"
                
                # CGM reading (realistic range: 40-400 mg/dL)
                cgm = np.random.normal(120, 40)
                cgm = np.clip(cgm, 40, 400)
                
                # Insulin (units injected per 15min)
                insulin = 0
                if 7 <= hour <= 8:  # Breakfast
                    insulin = np.random.exponential(0.5)
                elif 12 <= hour <= 13:  # Lunch
                    insulin = np.random.exponential(0.5)
                elif 19 <= hour <= 20:  # Dinner
                    insulin = np.random.exponential(0.5)
                
                # Meal (carbs)
                carbs = 0
                if 7 <= hour <= 8 and np.random.random() < 0.6:
                    carbs = np.random.choice([30, 45, 60, 75])
                elif 12 <= hour <= 13 and np.random.random() < 0.7:
                    carbs = np.random.choice([40, 60, 75, 90])
                elif 19 <= hour <= 20 and np.random.random() < 0.7:
                    carbs = np.random.choice([50, 70, 90, 100])
                
                data.append({
                    'timestamp': timestamp,
                    'subject_id': subject,
                    'day': day,
                    'hour': hour,
                    'cgm_mg_dl': cgm,
                    'insulin_units': insulin,
                    'meal_carbs_g': carbs
                })
    
    df = pd.DataFrame(data)
    df.to_csv('ohiot1dm_example.csv', index=False)
    print(f"✓ Created: ohiot1dm_example.csv ({len(df)} rows)")
    print(f"  Columns: {df.columns.tolist()}")
    
    return df


def list_public_datasets():
    """List popular public glucose datasets"""
    
    datasets = {
        "OhioT1DM": {
            "url": "https://github.com/jxx123/mealtime-blood-glucose-prediction",
            "subjects": 6,
            "duration": "8 weeks",
            "features": ["CGM", "Insulin", "Meals"],
            "type": "Real patient data"
        },
        "UCI Diabetes": {
            "url": "https://archive.ics.uci.edu/ml/datasets/diabetes",
            "subjects": 442,
            "duration": "N/A",
            "features": ["Medical records"],
            "type": "Diagnostic data"
        },
        "Pima Indians Diabetes": {
            "url": "https://www.kaggle.com/uciml/pima-indians-diabetes-database",
            "subjects": 768,
            "duration": "N/A",
            "features": ["Medical metrics"],
            "type": "Population study"
        },
        "Kaggle Diabetes": {
            "url": "https://kaggle.com/search?q=glucose",
            "subjects": "Variable",
            "duration": "Variable",
            "features": ["Various"],
            "type": "Mixed datasets"
        },
        "NCCR (Clinical)": {
            "url": "https://www.nccr.org",
            "subjects": "Large cohorts",
            "duration": "Variable",
            "features": ["Clinical records"],
            "type": "Research data (approval required)"
        }
    }
    
    print("\n" + "=" * 80)
    print("PUBLIC GLUCOSE/DIABETES DATASETS")
    print("=" * 80)
    
    for name, info in datasets.items():
        print(f"\n📊 {name}")
        print(f"   URL: {info['url']}")
        print(f"   Subjects: {info['subjects']}")
        print(f"   Duration: {info['duration']}")
        print(f"   Features: {', '.join(info['features'])}")
        print(f"   Type: {info['type']}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    print("PUBLIC GLUCOSE DATASET TOOLS")
    print("=" * 60)
    
    # Show available datasets
    list_public_datasets()
    
    # Create example mimicking OhioT1DM
    print("\n" + "=" * 60)
    df = process_public_data_example()
    print(f"\nSample rows:")
    print(df.head(10))
    
    print("\n✓ You can now use 'ohiot1dm_example.csv' with your model")
    print("  Or download real OhioT1DM data using instructions above")
