import pandas as pd
from typing import Optional, Dict, List, Tuple


class CounterfactualService:
    """
    Improved counterfactual generator:
    - Finds minimal safe intervention
    - Supports combinations (carbs + insulin)
    - Avoids hypoglycemia risk
    """

    # Fine-grained steps
    # Expanded search space
    CARB_REDUCTIONS = [10, 20, 30, 40, 50, 60]
    BOLUS_INCREASES = [1, 2, 3, 4, 5, 6, 7, 8]
    ACTIVE_INS_INCREASES = [1, 2, 3, 4] # "What if" scenarios
    GI_TARGETS = [40, 45, 50]
    FIBER_INCREASES = [5, 10, 15]



    TARGET_GLUCOSE = 140.0
    MIN_GLUCOSE = 80.0  

    def __init__(self, model_service):
        self.model_service = model_service

    def generate_counterfactual(
        self, features_df: pd.DataFrame, current_prediction: float
    ) -> Optional[str]:

        if current_prediction <= self.TARGET_GLUCOSE:
            return None

        col_carbo = features_df.columns.get_loc("Carbo")
        col_bolus = features_df.columns.get_loc("Bolus")
        col_gl = features_df.columns.get_loc("GL")
        col_energy = features_df.columns.get_loc("Energy")
        col_gi = features_df.columns.get_loc("GI")
        col_fiber = features_df.columns.get_loc("Fibers")
        col_active = features_df.columns.get_loc("Ins_history")

        original_carbs = features_df.iloc[0]["Carbo"]

        original_energy = features_df.iloc[0]["Energy"]
        original_gi = features_df.iloc[0]["GI"]
        original_fiber = features_df.iloc[0]["Fibers"]


        candidates: List[Tuple[Dict, float]] = []

        # -----------------------------
        # 1. Test Carb-only changes
        # -----------------------------
        for carb_red in self.CARB_REDUCTIONS:
            if original_carbs < carb_red:
                continue

            test_df = features_df.copy()
            new_carbs = original_carbs - carb_red
            test_df.iloc[0, col_carbo] = new_carbs
            
            # CRITICAL: Update derived features
            test_df.iloc[0, col_gl] = (new_carbs * original_gi) / 100
            test_df.iloc[0, col_energy] = original_energy - (carb_red * 4)
            
            pred = self.model_service.predict(test_df)

            if self._is_valid(pred):
                score = self._score(carb_red, 0)
                candidates.append((
                    {"carbs": carb_red, "insulin": 0, "type": "carb_only"},
                    score
                ))

        # -----------------------------
        # 2. Test Insulin-only changes
        # -----------------------------
        for insulin in self.BOLUS_INCREASES:
            test_df = features_df.copy()
            test_df.iloc[0, col_bolus] += insulin

            pred = self.model_service.predict(test_df)

            if self._is_valid(pred):
                score = self._score(0, insulin)
                candidates.append((
                    {"carbs": 0, "insulin": insulin, "type": "insulin_only"},
                    score
                ))

        # -----------------------------
        # 3. Test Combination changes
        # -----------------------------
        for carb_red in self.CARB_REDUCTIONS:
            if original_carbs < carb_red:
                continue

            for insulin in self.BOLUS_INCREASES:
                test_df = features_df.copy()
                new_carbs = original_carbs - carb_red
                test_df.iloc[0, col_carbo] = new_carbs
                test_df.iloc[0, col_bolus] += insulin
                
                # CRITICAL: Update derived features
                test_df.iloc[0, col_gl] = (new_carbs * original_gi) / 100
                test_df.iloc[0, col_energy] = original_energy - (carb_red * 4)
                
                pred = self.model_service.predict(test_df)

                if self._is_valid(pred):
                    score = self._score(carb_red, insulin)
                    candidates.append((
                        {
                            "carbs": carb_red,
                            "insulin": insulin,
                            "type": "combined"
                        },
                        score
                    ))

        # -----------------------------
        # 4. Test GI reduction (Swapping foods)
        # -----------------------------
        for target_gi in self.GI_TARGETS:
            if original_gi <= target_gi:
                continue
            
            test_df = features_df.copy()
            test_df.iloc[0, col_gi] = target_gi
            # Update GL accordingly
            test_df.iloc[0, col_gl] = (original_carbs * target_gi) / 100
            
            pred = self.model_service.predict(test_df)
            if self._is_valid(pred):
                score = (original_gi - target_gi) * 0.5 # Low penalty for swaps
                candidates.append(({"gi": target_gi, "type": "gi_swap"}, score))

        # -----------------------------
        # 5. Test Fiber increase
        # -----------------------------
        for fiber_add in self.FIBER_INCREASES:
            test_df = features_df.copy()
            test_df.iloc[0, col_fiber] = original_fiber + fiber_add
            
            pred = self.model_service.predict(test_df)
            if self._is_valid(pred):
                score = fiber_add * 0.2 # Very low penalty for healthy additions
                candidates.append(({"fiber": fiber_add, "type": "fiber_boost"}, score))

        # -----------------------------
        # 6. Test Active Insulin "What-if"
        # -----------------------------
        for active_inc in self.ACTIVE_INS_INCREASES:
            test_df = features_df.copy()
            test_df.iloc[0, col_active] += active_inc
            
            pred = self.model_service.predict(test_df)
            if self._is_valid(pred):
                # Score this lower because it's a "Future advice" scenario
                score = active_inc * 2.0 
                candidates.append(({"active": active_inc, "type": "pre_bolus_test"}, score))

        if not candidates:


            # Fallback: Find the intervention that gets CLOSEST to the target
            # (as long as it's below the starting point)
            print("Target not reachable, finding best-effort intervention...")
            
            # We already have some results in 'candidates' if we allow self._is_valid to be more lenient
            # Let's re-run a simple search for best reduction
            best_effort = self._find_best_effort(features_df, current_prediction)
            if best_effort:
                return self._format_advice(best_effort, current_prediction, best_effort_mode=True)
                
            return "Tip: Even with major adjustments, glucose may stay elevated. Consider splitting this meal into smaller portions or consulting your care plan."


        # -----------------------------
        # 6. Pick BEST option (lowest score)
        # -----------------------------
        # Prioritize insulin_only types if they are among the best
        insulin_only_options = [c for c in candidates if c[0]["type"] == "insulin_only"]
        if insulin_only_options:
            # If any insulin-only option is within 20% of the best score, pick it first
            best_score = min(candidates, key=lambda x: x[1])[1]
            eligible_insulin = [o for o in insulin_only_options if o[1] <= best_score * 1.2]
            if eligible_insulin:
                best_option = min(eligible_insulin, key=lambda x: x[1])[0]
                return self._format_advice(best_option, current_prediction)

        best_option = min(candidates, key=lambda x: x[1])[0]


        return self._format_advice(best_option, current_prediction)

    # -----------------------------
    # Helpers
    # -----------------------------

    def _is_valid(self, pred: float) -> bool:
        """Check safe + target range"""
        return self.MIN_GLUCOSE <= pred <= self.TARGET_GLUCOSE

    def _score(self, carb_red: float, insulin: float) -> float:
        """
        Lower score = better option.
        Updated to PRIORITIZE insulin adjustments (lower penalty).
        """
        return carb_red * 3.0 + insulin * 1.0


    def _format_advice(self, option: Dict, original_pred: float, best_effort_mode: bool = False) -> str:
        advice = ""
        tips = []

        if option.get("type") == "gi_swap":
            advice = f"Tip: Swapping for lower GI ingredients (aim for GI {option['gi']}) could keep your glucose in range."
            tips = ["Switch white rice/bread for brown rice, quinoa, or whole grains.", "Add acidic elements like vinegar or lemon to slow absorption."]
        
        elif option.get("type") == "fiber_boost":
            advice = f"Tip: Adding {option['fiber']}g more fiber to this meal could significantly flatten your glucose spike."
            tips = ["Include a side of leafy greens, broccoli, or chia seeds.", "Eat whole fruits instead of drinking fruit juice."]
        elif option.get("type") == "pre_bolus_test":
            advice = f"Tip: Having {option['active']:.1f}U more Active Insulin would have kept you in range."
            tips = ["Try taking your bolus 15-20 minutes before the meal (Pre-bolusing).", "This ensures insulin is peaking exactly when the carbs hit your bloodstream."]
            
        else:
            parts = []
            if option.get("carbs", 0) > 0:
                parts.append(f"{option['carbs']}g less carbs")
            if option.get("insulin", 0) > 0:
                parts.append(f"{option['insulin']:.1f}U more insulin")
            
            action_text = " and ".join(parts)
            
            if best_effort_mode:
                advice = f"Tip: Reducing {action_text} would significantly lower your glucose, though it might stay slightly above target."
            else:
                advice = f"Tip: Reducing {action_text} could bring your glucose into range."
            
            if option.get("carbs", 0) > 20:
                tips = ["Try replacing starchy sides with roasted vegetables.", "Use cauliflower rice or zucchini noodles as a low-carb base."]

        # Combine into final string
        final_msg = advice
        if tips:
            final_msg += "\n\nTry this: " + " ".join(tips)
            
        return final_msg


    def _find_best_effort(self, features_df: pd.DataFrame, current_prediction: float) -> Optional[Dict]:
        """Finds the intervention that results in the lowest safe glucose prediction"""
        best_pred = current_prediction
        best_option = None
        
        col_carbo = features_df.columns.get_loc("Carbo")
        col_bolus = features_df.columns.get_loc("Bolus")
        col_gl = features_df.columns.get_loc("GL")
        col_energy = features_df.columns.get_loc("Energy")
        
        original_carbs = features_df.iloc[0]["Carbo"]
        original_energy = features_df.iloc[0]["Energy"]
        gi_value = features_df.iloc[0]["GI"]
        
        # Test max carb + max insulin
        max_carb_red = min(60, original_carbs)
        max_insulin = 8.0
        
        test_df = features_df.copy()
        new_carbs = original_carbs - max_carb_red
        test_df.iloc[0, col_carbo] = new_carbs
        test_df.iloc[0, col_bolus] += max_insulin
        
        # Update derived features
        test_df.iloc[0, col_gl] = (new_carbs * original_gi) / 100
        test_df.iloc[0, col_energy] = original_energy - (max_carb_red * 4)
        
        pred = self.model_service.predict(test_df)

        
        if pred < current_prediction and pred >= self.MIN_GLUCOSE:
            return {"carbs": max_carb_red, "insulin": max_insulin}
            
        return None