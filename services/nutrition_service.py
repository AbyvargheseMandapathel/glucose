import httpx
import json
import re
import base64
from typing import Dict, Optional, List
from config import settings

class NutritionProvider:
    """Base interface for nutrition providers"""
    async def analyze_food(self, food_description: Optional[str], image_data: Optional[str]) -> Dict[str, float]:
        raise NotImplementedError

class GeminiProvider(NutritionProvider):
    """Gemini implementation for food analysis"""
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.api_url = settings.GEMINI_API_URL

    async def analyze_food(self, food_description: Optional[str], image_data: Optional[str]) -> Dict[str, float]:
        prompt = self._create_prompt(food_description, bool(image_data))
        url = f"{self.api_url}?key={self.api_key}"
        
        # Try different model aliases if one fails
        # Try modern 2026 model aliases
        model_aliases = ["gemini-3.1-flash", "gemini-3.1-pro", "gemini-3-flash"]

        
        last_err = None
        for model in model_aliases:
            try:
                # Update URL with current model alias
                # Dynamically replace model name in the URL
                # The URL format is .../models/{model_name}:generateContent
                current_url = re.sub(r"/models/[^:]+:", f"/models/{model}:", url)

                
                parts = []
                if image_data:
                    # Ensure base64 is clean
                    clean_image = image_data.split("base64,")[-1] if "base64," in image_data else image_data
                    parts.append({"inlineData": {"mimeType": "image/jpeg", "data": clean_image}})
                
                parts.append({"text": prompt})
                
                payload = {
                    "contents": [{"parts": parts}],
                    "generationConfig": {
                        "temperature": 0.1,
                        "maxOutputTokens": 2048,
                        "responseMimeType": "application/json"
                    }
                }

                async with httpx.AsyncClient(timeout=60.0) as client:
                    print(f"DEBUG: Trying Gemini model: {model}")
                    response = await client.post(current_url, json=payload)
                    if response.status_code == 404:
                        print(f"DEBUG: Model {model} not found (404)")
                        continue
                    response.raise_for_status()
                    result = response.json()
                    text = result["candidates"][0]["content"]["parts"][0]["text"]
                    return self._parse_response(text)
            except Exception as e:
                last_err = e
                print(f"DEBUG: Gemini {model} failed: {e}")
                continue
        
        raise last_err or Exception("All Gemini models failed")

    def _create_prompt(self, food_description: Optional[str], has_image: bool) -> str:
        item = f"'{food_description}'" if food_description else "the food in this image"
        return f"""Analyze {item} and estimate nutrition per serving. 
        Return ONLY pure JSON with numeric fields: 
        {{"energy":0,"carbs":0,"protein":0,"fat":0,"mufa":0,"pufa":0,"safa":0,"cholesterol":0,"fiber":0,"gi":0}}"""

    def _parse_response(self, text: str) -> Dict[str, float]:
        text = re.sub(r'```json\s*|```\s*', '', text).strip()
        data = json.loads(text)
        nutrition = {k: float(data.get(k, 0)) for k in ["energy", "carbs", "protein", "fat", "mufa", "pufa", "safa", "cholesterol", "fiber"]}
        nutrition["gi"] = float(data.get("gi", 55))
        nutrition["gl"] = (nutrition["gi"] * nutrition["carbs"]) / 100
        return nutrition

class GroqProvider(NutritionProvider):
    """Groq implementation using Llama 3.2 Vision"""
    def __init__(self):
        self.api_key = settings.GROQ_API_KEY
        self.model = settings.GROQ_MODEL
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"

    async def analyze_food(self, food_description: Optional[str], image_data: Optional[str]) -> Dict[str, float]:
        if not self.api_key or "your_groq_key" in self.api_key:
            raise ValueError("Groq API Key not configured")

        prompt = self._create_prompt(food_description, bool(image_data))
        
        messages = []
        # Simplified message for Groq Vision
        content = []
        if food_description:
            content.append({"type": "text", "text": f"User description: {food_description}"})
        content.append({"type": "text", "text": prompt})
        
        if image_data:
            clean_image = image_data.split("base64,")[-1] if "base64," in image_data else image_data
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{clean_image}"}
            })
            
        messages.append({"role": "user", "content": content})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            # Some models might not support json_object with vision yet
            "response_format": {"type": "json_object"}
        }

        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=60.0) as client:
            print(f"DEBUG: Calling Groq with model {self.model}")
            response = await client.post(self.api_url, json=payload, headers=headers)
            if response.status_code != 200:
                print(f"DEBUG: Groq error response: {response.text}")
            response.raise_for_status()
            result = response.json()
            text = result["choices"][0]["message"]["content"]
            print(f"DEBUG: Groq raw response: {text}")
            return self._parse_response(text)

    def _create_prompt(self, food_description: Optional[str], has_image: bool) -> str:
        item = f"'{food_description}'" if food_description else "the food in this image"
        return f"""Analyze {item} and estimate nutrition per serving. 
        Return a JSON object with these numeric fields: 
        energy (kcal), carbs (g), protein (g), fat (g), mufa (g), pufa (g), safa (g), cholesterol (mg), fiber (g), gi (Glycemic Index 0-100)."""

    def _parse_response(self, text: str) -> Dict[str, float]:
        data = json.loads(text)
        # Normalize keys to match app expectations
        mapping = {
            "energy": ["energy", "calories", "kcal"],
            "carbs": ["carbs", "carbohydrates"],
            "protein": ["protein", "proteins"],
            "fat": ["fat", "lipids", "total_fat"],
            "mufa": ["mufa"], "pufa": ["pufa"], "safa": ["safa"],
            "cholesterol": ["cholesterol"], "fiber": ["fiber", "fibers"],
            "gi": ["gi", "glycemic_index"]
        }
        
        nutrition = {}
        for key, aliases in mapping.items():
            val = 0
            for alias in aliases:
                if alias in data:
                    val = data[alias]
                    break
            nutrition[key] = float(val)
            
        nutrition["gl"] = (nutrition.get("gi", 55) * nutrition.get("carbs", 0)) / 100
        return nutrition

class NutritionService:
    """Unified service that coordinates between providers"""
    def __init__(self):
        self.providers = {
            "gemini": GeminiProvider(),
            "groq": GroqProvider()
        }
        self.primary = settings.NUTRITION_PROVIDER

    async def analyze_food(self, food_description: Optional[str], image_data: Optional[str]) -> Dict[str, float]:
        # Try primary provider first
        provider_names = [self.primary] + [p for p in self.providers if p != self.primary]
        
        last_error = None
        for name in provider_names:
            try:
                print(f"🔍 [NutritionService] Trying provider: {name}")
                result = await self.providers[name].analyze_food(food_description, image_data)
                print(f"✅ [NutritionService] Provider {name} SUCCEEDED!")
                return result
            except Exception as e:
                print(f"❌ [NutritionService] Provider {name} FAILED: {e}")
                last_error = e
                continue
                
        # If all fail, return defaults
        print("⚠️ [NutritionService] All nutrition providers failed, using defaults")
        return {
            "energy": 300.0, "carbs": 40.0, "protein": 15.0, "fat": 10.0,
            "mufa": 4.0, "pufa": 2.0, "safa": 3.0, "cholesterol": 20.0,
            "fiber": 5.0, "gi": 55.0, "gl": 22.0
        }
