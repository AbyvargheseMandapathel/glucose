"""
Test data and script to validate the glucose prediction model.
Tests various meal scenarios and checks if predictions are physiologically realistic.
"""
import joblib
import pandas as pd
import numpy as np
import os

# Load model
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
model = joblib.load(os.path.join(project_root, "models", "trained", "glucose_ffnn_model_public.pkl"))

def make_features(gly_0, gly_history, bolus, active_ins, carbs, protein, fat, fiber, gi, cholesterol=10, day=2, hour=12):
    """Helper to build a feature row."""
    gly_array = np.array(gly_history + [gly_0])
    gl = (gi * carbs) / 100
    energy = carbs * 4 + protein * 4 + fat * 9
    mufa = fat * 0.4
    pufa = fat * 0.2
    safa = fat * 0.4

    return {
        "Gly_30b": gly_history[0], "Gly_25b": gly_history[1], "Gly_20b": gly_history[2],
        "Gly_15b": gly_history[3], "Gly_10b": gly_history[4], "Gly_5b": gly_history[5],
        "Gly_0": gly_0,
        "Gly_min": float(np.min(gly_array)), "Gly_max": float(np.max(gly_array)),
        "Gly_mean": float(np.mean(gly_array)), "Gly_std": float(np.std(gly_array)),
        "Gly_ptp": float(np.ptp(gly_array)), "Gly_median": float(np.median(gly_array)),
        "Bolus": bolus, "Ins_history": active_ins,
        "Energy": energy, "Carbo": carbs, "Proteins": protein, "Lipids": fat,
        "MUFA": mufa, "PUFA": pufa, "SAFA": safa,
        "Cholesterol": cholesterol, "Fibers": fiber,
        "GI": gi, "GL": gl, "Day": day, "Hour": hour,
    }

# =============================================================================
# TEST SCENARIOS
# =============================================================================
test_cases = [
    {
        "name": "1. Masala Dosa + Chutney (high carb, low insulin)",
        "params": dict(gly_0=145, gly_history=[120, 130, 135, 140, 143, 145],
                       bolus=1, active_ins=0, carbs=60, protein=6, fat=18, fiber=6, gi=65),
        "expected_range": (170, 250),
        "reason": "High carbs + high GI + minimal insulin → significant spike"
    },
    {
        "name": "2. Grilled Chicken Salad (low carb, no insulin needed)",
        "params": dict(gly_0=100, gly_history=[98, 99, 100, 100, 100, 100],
                       bolus=0, active_ins=0, carbs=10, protein=30, fat=8, fiber=5, gi=30),
        "expected_range": (85, 120),
        "reason": "Very low carbs + low GI → glucose stays stable or drops slightly"
    },
    {
        "name": "3. White Rice + Juice (very high GI, moderate insulin)",
        "params": dict(gly_0=120, gly_history=[110, 112, 114, 116, 118, 120],
                       bolus=4, active_ins=1, carbs=70, protein=5, fat=2, fiber=1, gi=80),
        "expected_range": (130, 200),
        "reason": "High carbs + high GI, but moderate bolus insulin may partially offset"
    },
    {
        "name": "4. Fasting / No meal",
        "params": dict(gly_0=90, gly_history=[95, 93, 92, 91, 90, 90],
                       bolus=0, active_ins=0, carbs=0, protein=0, fat=0, fiber=0, gi=0),
        "expected_range": (70, 100),
        "reason": "No food → glucose should stay low or drift down slightly"
    },
    {
        "name": "5. Large Insulin Dose + Small Meal (hypo risk)",
        "params": dict(gly_0=100, gly_history=[105, 104, 103, 102, 101, 100],
                       bolus=8, active_ins=3, carbs=20, protein=10, fat=5, fiber=2, gi=50),
        "expected_range": (40, 80),
        "reason": "Heavy insulin with small meal → glucose should drop (hypo risk)"
    },
    {
        "name": "6. High starting glucose + High carbs + No insulin",
        "params": dict(gly_0=200, gly_history=[180, 185, 190, 195, 198, 200],
                       bolus=0, active_ins=0, carbs=80, protein=5, fat=5, fiber=2, gi=75),
        "expected_range": (250, 400),
        "reason": "Already high + lots of carbs + no insulin → dangerous spike"
    },
    {
        "name": "7. Well-managed meal (proper insulin coverage)",
        "params": dict(gly_0=110, gly_history=[108, 109, 109, 110, 110, 110],
                       bolus=5, active_ins=1, carbs=50, protein=15, fat=10, fiber=4, gi=55),
        "expected_range": (90, 140),
        "reason": "Moderate carbs with adequate insulin → should stay near normal"
    },
    {
        "name": "8. Biryani (high carb + high fat)",
        "params": dict(gly_0=130, gly_history=[120, 122, 125, 127, 128, 130],
                       bolus=2, active_ins=0, carbs=75, protein=20, fat=25, fiber=3, gi=60),
        "expected_range": (160, 250),
        "reason": "High carbs + moderate GI + low insulin → significant rise"
    },
    {
        "name": "9. Idli + Sambar (moderate GI, moderate carbs)",
        "params": dict(gly_0=105, gly_history=[100, 101, 102, 103, 104, 105],
                       bolus=3, active_ins=0.5, carbs=40, protein=10, fat=5, fiber=4, gi=55),
        "expected_range": (90, 140),
        "reason": "Moderate meal with reasonable insulin → should remain controlled"
    },
    {
        "name": "10. Sugary Drink Only (pure sugar spike)",
        "params": dict(gly_0=100, gly_history=[95, 96, 97, 98, 99, 100],
                       bolus=0, active_ins=0, carbs=50, protein=0, fat=0, fiber=0, gi=90),
        "expected_range": (160, 250),
        "reason": "Pure sugar, no insulin, no fiber/fat to slow it → sharp spike"
    },
]

# =============================================================================
# RUN TESTS
# =============================================================================
print("=" * 80)
print("GLUCOSE PREDICTION MODEL - TEST RESULTS")
print("=" * 80)

results = []
passed = 0
failed = 0

for tc in test_cases:
    features = make_features(**tc["params"])
    df = pd.DataFrame([features])
    prediction = model.predict(df)[0]
    
    low, high = tc["expected_range"]
    status = "✅ PASS" if low <= prediction <= high else "❌ FAIL"
    if low <= prediction <= high:
        passed += 1
    else:
        failed += 1
    
    print(f"\n{tc['name']}")
    print(f"  Current BG: {tc['params']['gly_0']} mg/dL | Carbs: {tc['params']['carbs']}g | "
          f"GI: {tc['params']['gi']} | Bolus: {tc['params']['bolus']}U | Active: {tc['params']['active_ins']}U")
    print(f"  Predicted:  {prediction:.1f} mg/dL")
    print(f"  Expected:   {low}-{high} mg/dL")
    print(f"  Status:     {status}")
    print(f"  Reason:     {tc['reason']}")
    
    results.append({
        "Scenario": tc["name"].split(". ", 1)[1],
        "Current_BG": tc["params"]["gly_0"],
        "Carbs_g": tc["params"]["carbs"],
        "GI": tc["params"]["gi"],
        "Insulin_U": tc["params"]["bolus"] + tc["params"]["active_ins"],
        "Predicted": round(prediction, 1),
        "Expected_Low": low,
        "Expected_High": high,
        "Status": "PASS" if low <= prediction <= high else "FAIL"
    })

print(f"\n{'=' * 80}")
print(f"SUMMARY: {passed}/{len(test_cases)} tests passed, {failed} failed")
print(f"{'=' * 80}")

# Save results as CSV
results_df = pd.DataFrame(results)
output_path = os.path.join(script_dir, "test_results.csv")
results_df.to_csv(output_path, index=False)
print(f"\nResults saved to: {output_path}")
