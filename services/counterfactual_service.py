import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple

class CounterfactualService:
    """
    Advanced Clinical-Grade Counterfactual Service
    - Safety-first constraints
    - Distance-aware scoring (minimizes lifestyle change)
    - Clinical explainability (Impact breakdown)
    - Behavioral guidance (Pre-bolus timing)
    """

    # Safety Constraints
    MAX_BOLUS_INCREASE = 5.0  # Never suggest adding more than 5U at once
    MAX_TOTAL_BOLUS = 15.0    # Absolute ceiling for safety
    TARGET_GLUCOSE = 140.0
    MIN_GLUCOSE = 80.0        # Hypoglycemia safety floor

    # Search Space
    CARB_REDUCTIONS = [10, 20, 30, 40, 50, 60]
    BOLUS_INCREASES = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
    GI_TARGETS = [40, 45, 50, 55]
    FIBER_INCREASES = [5, 10, 15]

    def __init__(self, model_service):
        self.model_service = model_service

    def generate_counterfactual(
        self, features_df: pd.DataFrame, current_prediction: float
    ) -> Optional[str]:
        if current_prediction <= self.TARGET_GLUCOSE:
            return None

        # Feature Mapping
        col_map = {name: features_df.columns.get_loc(name) for name in [
            "Carbo", "Bolus", "GL", "Energy", "GI", "Fibers", "Ins_history"
        ]}
        
        orig = {
            "carbs": features_df.iloc[0]["Carbo"],
            "bolus": features_df.iloc[0]["Bolus"],
            "gl": features_df.iloc[0]["GL"],
            "energy": features_df.iloc[0]["Energy"],
            "gi": features_df.iloc[0]["GI"],
            "fiber": features_df.iloc[0]["Fibers"]
        }

        candidates = []

        # 1. Test Insulin-only (High Priority)
        for inc in self.BOLUS_INCREASES:
            if orig["bolus"] + inc > self.MAX_TOTAL_BOLUS: continue
            
            test_df = features_df.copy()
            test_df.iloc[0, col_map["Bolus"]] += inc
            pred = self.model_service.predict(test_df)
            
            if self._is_safe(pred):
                score = self._calculate_score(0, inc, 0, pred, orig)
                candidates.append(({"type": "insulin", "bolus_inc": inc, "pred": pred}, score))

        # 2. Test Carb reduction
        for red in self.CARB_REDUCTIONS:
            if orig["carbs"] < red: continue
            
            test_df = features_df.copy()
            new_carbs = orig["carbs"] - red
            test_df.iloc[0, col_map["Carbo"]] = new_carbs
            test_df.iloc[0, col_map["GL"]] = (new_carbs * orig["gi"]) / 100
            test_df.iloc[0, col_map["Energy"]] = orig["energy"] - (red * 4)
            
            pred = self.model_service.predict(test_df)
            if self._is_safe(pred):
                score = self._calculate_score(red, 0, 0, pred, orig)
                candidates.append(({"type": "carbs", "carb_red": red, "new_gl": test_df.iloc[0, col_map["GL"]], "pred": pred}, score))

        # 3. Test GI Swaps
        for target_gi in self.GI_TARGETS:
            if orig["gi"] <= target_gi: continue
            
            test_df = features_df.copy()
            test_df.iloc[0, col_map["GI"]] = target_gi
            test_df.iloc[0, col_map["GL"]] = (orig["carbs"] * target_gi) / 100
            
            pred = self.model_service.predict(test_df)
            if self._is_safe(pred):
                score = self._calculate_score(0, 0, (orig["gi"] - target_gi), pred, orig)
                candidates.append(({"type": "gi", "target_gi": target_gi, "new_gl": test_df.iloc[0, col_map["GL"]], "pred": pred}, score))

        # 4. Test Fiber Boost
        for f_inc in self.FIBER_INCREASES:
            test_df = features_df.copy()
            test_df.iloc[0, col_map["Fibers"]] += f_inc
            pred = self.model_service.predict(test_df)
            if self._is_safe(pred):
                score = self._calculate_score(0, 0, 0, pred, orig, fiber_inc=f_inc)
                candidates.append(({"type": "fiber", "fiber_inc": f_inc, "pred": pred}, score))

        # Selection Logic
        if not candidates:
            return self._generate_best_effort(features_df, current_prediction, orig, col_map)

        best = min(candidates, key=lambda x: x[1])[0]
        return self._format_advice(best, current_prediction, orig)

    def _is_safe(self, pred: float) -> bool:
        return self.MIN_GLUCOSE <= pred <= self.TARGET_GLUCOSE

    def _calculate_score(self, carb_red, insulin_inc, gi_red, pred, orig, fiber_inc=0) -> float:
        # Penalize distance from target
        target_penalty = abs(pred - self.TARGET_GLUCOSE) * 1.5
        
        # Penalize lifestyle changes (Normalization)
        carb_penalty = (carb_red / (orig["carbs"] + 1)) * 50
        insulin_penalty = (insulin_inc * 10) + (insulin_inc ** 2) # Quadratic penalty for high doses
        gi_penalty = gi_red * 0.5
        fiber_bonus = -fiber_inc * 2
        
        return target_penalty + carb_penalty + insulin_penalty + gi_penalty + fiber_bonus

    def _format_advice(self, best: Dict, current_pred: float, orig: Dict) -> str:
        msg = ""
        tips = []
        drop = current_pred - best["pred"]

        if best["type"] == "insulin":
            msg = f"Tip: Increasing your bolus by **{best['bolus_inc']:.1f}U** could drop your glucose by **{drop:.0f} mg/dL**, reaching a safe {best['pred']:.0f} mg/dL."
            tips.append("Consider taking this dose 15 minutes before eating to match the carb peak.")
            
        elif best["type"] == "carbs":
            gl_drop = orig["gl"] - best["new_gl"]
            msg = f"Tip: Reducing carbs by **{best['carb_red']:.0f}g** lowers your Glycemic Load from {orig['gl']:.0f} to {best['new_gl']:.0f}, preventing a {drop:.0f} mg/dL rise."
            tips.append("Swap starchy sides for non-starchy vegetables like broccoli or spinach.")

        elif best["type"] == "gi":
            msg = f"Tip: Swapping for lower-GI ingredients (GI {best['target_gi']}) would lower your load and keep you under {int(self.TARGET_GLUCOSE)} mg/dL."
            tips.append("Switch from white rice/bread to basmati rice, lentils, or whole grains.")

        elif best["type"] == "fiber":
            msg = f"Tip: Adding **{best['fiber_inc']}g of fiber** would slow down absorption and reduce your predicted peak to {best['pred']:.0f} mg/dL."
            tips.append("Add a side salad or 1 tbsp of chia seeds to this meal.")

        return f"{msg}\n\n**Actionable Step:** {' '.join(tips)}"

    def _generate_best_effort(self, df, current_pred, orig, col_map) -> str:
        # Test a aggressive but safe combo
        test_df = df.copy()
        max_red = min(orig["carbs"] * 0.5, 60)
        max_ins = min(self.MAX_BOLUS_INCREASE, self.MAX_TOTAL_BOLUS - orig["bolus"])
        
        test_df.iloc[0, col_map["Carbo"]] -= max_red
        test_df.iloc[0, col_map["Bolus"]] += max_ins
        test_df.iloc[0, col_map["GL"]] = (test_df.iloc[0, col_map["Carbo"]] * orig["gi"]) / 100
        
        pred = self.model_service.predict(test_df)
        drop = current_pred - pred
        
        if drop > 10:
            return (
                f"Note: Even with a {max_red:.0f}g carb reduction and {max_ins:.1f}U insulin increase, your glucose may stay elevated. "
                f"This combination would still lower your peak by **{drop:.0f} mg/dL**. "
                "Consider splitting this meal into two smaller portions."
            )
        
        return "Advice: This meal is very high-load. Consider a significantly smaller portion or consult your care plan for high-glucose correction."