import requests
import json

API_KEY = "AQ.Ab8RN6KOimAAVNbfSV538ZvqSiYrKFqkI4BebVl7I3tkx-toWQ"

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent"

headers = {
    "Content-Type": "application/json"
}

data = {
    "contents": [
        {
            "parts": [
                {"text": "Explain FastAPI in simple terms"}
            ]
        }
    ]
}

response = requests.post(
    f"{url}?key={API_KEY}",
    headers=headers,
    data=json.dumps(data)
)

result = response.json()

# Print full response
print(json.dumps(result, indent=2))

# Extract only text output (safe way)
try:
    output = result["candidates"][0]["content"]["parts"][0]["text"]
    print("\n🧾 Output:\n", output)
except:
    print("⚠️ Could not parse response:", result)