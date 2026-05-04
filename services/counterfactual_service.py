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
        """
        Professional Natural Language Generation (NLG) Engine.
        Uses a Strategy Map to translate calculated counterfactuals into clinical advice.
        """
        # Computed metrics for the narrative
        impact_mgdl = current_pred - best["pred"]
        
        # Strategy Registry: Maps intervention types to data-driven templates
        STRATEGY_MAP = {
            "insulin": {
                "msg": "Based on your current glucose trend, an optimized bolus of **{bolus_inc:.1f}U** is the most effective intervention. This adjustment is predicted to lower your 60-minute peak by **{impact:.0f} mg/dL**.",
                "tip": "To maximize effectiveness, consider a 15-minute pre-bolus to align insulin activity with the glycemic peak."
            },
            "carbs": {
                "msg": "Our analysis indicates that reducing carbohydrate intake by **{carb_red:.0f}g** (lowering GL from {old_gl:.0f} → {new_gl:.0f}) would stabilize your response and prevent a {impact:.0f} mg/dL spike.",
                "tip": "Substitute high-density starches with fibrous, non-starchy vegetables like leafy greens or cruciferous vegetables."
            },
            "gi": {
                "msg": "Optimization of the meal's Glycemic Index (targeting GI {target_gi}) is the preferred strategy to maintain your target range without reducing portion size.",
                "tip": "Transition from refined grains to complex alternatives like lentils, whole-grain basmati, or ancient grains."
            },
            "fiber": {
                "msg": "Increasing dietary fiber by **{fiber_inc}g** is predicted to significantly attenuate the rate of glucose absorption, lowering your peak to {pred:.0f} mg/dL.",
                "tip": "Incorporate soluble fiber sources like 1 tbsp of chia seeds or a side of fresh spinach to improve the meal's glycemic profile."
            }
        }

        strategy = STRATEGY_MAP.get(best["type"])
        if not strategy:
            return self._generate_best_effort(best, current_pred, orig)

        # Dynamic template hydration
        advice = strategy["msg"].format(
            bolus_inc=best.get("bolus_inc", 0),
            carb_red=best.get("carb_red", 0),
            old_gl=orig["gl"],
            new_gl=best.get("new_gl", 0),
            target_gi=best.get("target_gi", 0),
            fiber_inc=best.get("fiber_inc", 0),
            pred=best.get("pred", 0),
            impact=impact_mgdl
        )
        
        return f"**Clinical Suggestion:** {advice}\n\n**Actionable Step:** {strategy['tip']}"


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