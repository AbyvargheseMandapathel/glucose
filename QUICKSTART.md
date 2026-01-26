# 🚀 Quick Start Guide

## Prerequisites Checklist

- [x] Python 3.8+ installed
- [x] Virtual environment activated
- [x] Dependencies installed (`pip install -r requirements-api.txt`)
- [ ] Gemini API key added to `.env` file
- [x] Model files in `models/trained/` directory

## Step 1: Add Your Gemini API Key

Edit the `.env` file:

```env
GEMINI_API_KEY=YOUR_ACTUAL_API_KEY_HERE
```

Get your API key from: https://makersuite.google.com/app/apikey

## Step 2: Start the Server

The server is already running! You should see:

```
✓ Configuration validated
✓ Model loaded successfully
✓ API ready to accept requests
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

If not running, start it with:
```bash
uvicorn main:app --reload
```

## Step 3: Test the Application

### Option A: Use the Web Interface (Easiest)

1. Open your browser: **http://localhost:8000**

2. Fill in the form with this sample data:

   **Food Description:**
   ```
   2 slices of pepperoni pizza
   ```

   **Current Blood Glucose:** `115`

   **Glucose History (last 30 minutes):**
   - 30 min ago: `100`
   - 25 min ago: `102`
   - 20 min ago: `105`
   - 15 min ago: `108`
   - 10 min ago: `110`
   - 5 min ago: `112`

   **Bolus Insulin:** `2.0`

   **Active Insulin:** `0.5`

3. Click **"Predict Glucose Level"**

4. View your results! 🎉

### Option B: Test with PowerShell

```powershell
Invoke-RestMethod -Uri 'http://localhost:8000/api/predict' -Method Post -ContentType 'application/json' -Body '{
  "food_description": "2 slices of pepperoni pizza",
  "current_glucose": 115,
  "glucose_history": [100, 102, 105, 108, 110, 112],
  "bolus_insulin": 2.0,
  "active_insulin": 0.5
}'
```

### Option C: Test with curl

```bash
curl -X POST http://localhost:8000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"food_description\":\"2 slices of pizza\",\"current_glucose\":115,\"glucose_history\":[100,102,105,108,110,112],\"bolus_insulin\":2.0,\"active_insulin\":0.5}"
```

## More Test Scenarios

See `sample_data.json` for 6 different test scenarios:

1. **Pizza (High Carb)** - Tests high carbohydrate meal
2. **Salad (Low Carb)** - Tests low carbohydrate meal
3. **Breakfast (Moderate)** - Tests typical breakfast
4. **Fast Food (Very High Carb)** - Tests extreme scenario
5. **Snack (Low Impact)** - Tests small snack
6. **High Insulin Correction** - Tests high insulin dose

## Expected Results

You should see:

```json
{
  "predicted_bg_60": 145.2,
  "risk_level": "HIGH",
  "nutritional_info": {
    "energy": 550,
    "carbs": 60,
    "protein": 20,
    ...
  },
  "top_drivers": [
    {
      "feature": "Carbo",
      "feature_value": 60,
      "shap_value": 12.5,
      "impact": "INCREASED"
    },
    ...
  ],
  "narrative": "Your predicted glucose level is 145.2 mg/dL..."
}
```

## Troubleshooting

### ❌ "GEMINI_API_KEY is required"
**Solution:** Add your API key to `.env` file

### ❌ "Model file not found"
**Solution:** Check that `.pkl` files are in `models/trained/` directory

### ❌ "Port already in use"
**Solution:** Change PORT in `.env` to 8001

### ❌ Gemini API returns error
**Solution:** 
- Verify API key is correct
- Check internet connection
- Ensure you have API quota remaining

## Understanding the Results

### Risk Levels
- **LOW** (< 70 mg/dL): Hypoglycemia risk
- **NORMAL** (70-140 mg/dL): Target range
- **HIGH** (140-180 mg/dL): Elevated
- **VERY_HIGH** (> 180 mg/dL): Hyperglycemia

### Top Drivers
Shows the 3 most important factors affecting your prediction:
- **INCREASED**: Factor pushing glucose up
- **DECREASED**: Factor pushing glucose down

### Nutritional Info
Extracted by Gemini API from your food description:
- Calories, carbs, protein, fat
- Fiber, GI (Glycemic Index), GL (Glycemic Load)

## Next Steps

1. ✅ Test with different food descriptions
2. ✅ Try various insulin doses
3. ✅ Experiment with different glucose trends
4. ✅ Compare predictions with actual results
5. ⚠️ **Remember:** This is educational only - consult your doctor!

## API Documentation

Once running, visit:
- **Interactive API Docs:** http://localhost:8000/docs
- **Alternative Docs:** http://localhost:8000/redoc

## Need Help?

- Check `README.md` for detailed documentation
- Review `sample_data.json` for more examples
- Open an issue if you encounter problems

---

**🎉 Happy Testing!**
