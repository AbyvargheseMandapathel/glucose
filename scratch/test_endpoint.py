import urllib.request
import json

url = "http://127.0.0.1:8000/api/predict"
data = {
    "food_description": "2 slices of pepperoni pizza",
    "image_data": None,
    "current_glucose": 115.0,
    "glucose_history": [112.0, 110.0, 108.0, 105.0, 102.0, 100.0],
    "bolus_insulin": 2.0,
    "active_insulin": 0.5,
    "day": 2,
    "hour": 12
}

req = urllib.request.Request(
    url, 
    data=json.dumps(data).encode('utf-8'), 
    headers={'Content-Type': 'application/json'}
)

try:
    with urllib.request.urlopen(req) as response:
        res = json.loads(response.read().decode())
        print("Success! Prediction Response:")
        print(json.dumps(res, indent=2))
except Exception as e:
    print(f"Error calling predict endpoint: {e}")
