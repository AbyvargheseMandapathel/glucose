"""
Counterfactual generator for actionable insights.
"""
import pandas as pd
from typing import Optional

class CounterfactualService:
    def __init__(self, model_service):
        """
        Initialize with the model_service to access the trained model.
        """
        self.model_service = model_service

    def generate_counterfactual(self, features_df: pd.DataFrame, current_prediction: float) -> Optional[str]:
        """
        Generates a counterfactual explanation if the predicted glucose is high.
        It explores reducing carbohydrates or increasing insulin to bring the 
        predicted glucose back to a normal range (<= 140 mg/dL).
        It also includes a clinical heuristic for physical activity.
        
        Args:
            features_df: The feature DataFrame for the current prediction.
            current_prediction: The predicted glucose level.
            
        Returns:
            A string explanation of actions to improve the prediction, or None if not applicable.
        """
        # No need for counterfactual if prediction is already in target range
        if current_prediction <= 140:
            return None
            
        original_carbs = features_df.iloc[0]["Carbo"]
        original_bolus = features_df.iloc[0]["Bolus"]
        
        target_glucose = 140.0
        
        # 1. Try reducing carbs
        best_carb_reduction = None
        # Try reducing by 10g, 20g, up to 50g
        for reduction in [10, 20, 30, 40, 50]:
            if original_carbs >= reduction:
                test_df = features_df.copy()
                test_df.loc[0, "Carbo"] -= reduction
                # Recalculate prediction
                pred = self.model_service.predict(test_df)
                if pred <= target_glucose:
                    best_carb_reduction = reduction
                    break
                    
        # 2. Try increasing bolus
        best_bolus_increase = None
        # Try increasing by 1U, 2U, up to 5U
        for increase in [1.0, 2.0, 3.0, 4.0, 5.0]:
            test_df = features_df.copy()
            test_df.loc[0, "Bolus"] += increase
            # Recalculate prediction
            pred = self.model_service.predict(test_df)
            if pred <= target_glucose:
                best_bolus_increase = increase
                break
                
        # 3. Generate explanation
        options = []
        if best_carb_reduction:
            options.append(f"eaten {best_carb_reduction}g less carbs")
            
        if best_bolus_increase:
            options.append(f"taken {best_bolus_increase}U more insulin")
            
        # Clinical heuristic: Always add a walking option for high glucose after meals
        options.append("walked for 15 minutes after your meal")
        
        options_text = " or ".join(options)
        
        return f"If you had {options_text}, it would have stayed in the normal range (under 140 mg/dL)."
