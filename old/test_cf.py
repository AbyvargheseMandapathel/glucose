import sys
import os
sys.path.append(r'c:\Users\ABY\Desktop\project\glucose')

from services.model_service import ModelService
import pandas as pd

def main():
    try:
        print("Initializing ModelService...")
        ms = ModelService()

        # High carb, low bolus meal
        features = {
            'Gly_30b': 100, 'Gly_25b': 102, 'Gly_20b': 105, 'Gly_15b': 108, 'Gly_10b': 110, 'Gly_5b': 112, 'Gly_0': 115,
            'Gly_min': 100, 'Gly_max': 115, 'Gly_mean': 107.5, 'Gly_std': 5.0, 'Gly_ptp': 15, 'Gly_median': 108,
            'Bolus': 0.5, 'Ins_history': 0.5,
            'Energy': 800, 'Carbo': 150, 'Proteins': 20, 'Lipids': 30, 'MUFA': 10, 'PUFA': 5, 'SAFA': 15, 'Cholesterol': 50, 'Fibers': 2,
            'GI': 85, 'GL': 120, 'Day': 2, 'Hour': 12
        }

        df = pd.DataFrame([features], columns=ms.get_feature_names())

        pred = ms.predict(df)
        print(f'\nPrediction with 150g Carbs, 0.5U Bolus: {pred:.1f}')

        cf = ms.get_counterfactual_explanation(df, pred)
        print(f'Counterfactual: {cf}')
        
        # Good prediction test
        features_good = features.copy()
        features_good['Carbo'] = 20
        features_good['Bolus'] = 3.0
        
        df_good = pd.DataFrame([features_good], columns=ms.get_feature_names())
        pred_good = ms.predict(df_good)
        print(f'\nPrediction with 20g Carbs, 3.0U Bolus: {pred_good:.1f}')
        
        cf_good = ms.get_counterfactual_explanation(df_good, pred_good)
        print(f'Counterfactual: {cf_good}')
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
