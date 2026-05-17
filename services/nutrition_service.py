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
        return f"""You are a clinical nutrition analysis AI. Analyze {item} and estimate nutrition per serving.
        To achieve maximum accuracy, analyze the meal step-by-step using these clinical rules:
        1. **Portion Size & Serving Estimation**: Carefully identify the described portions (e.g. number of slices, ounces/milliliters, cups, standard fast-food sizing). Map each component to its estimated weight in grams inside the "ingredient_breakdown" field.
        2. **Beverage Absorption Profile**: Differentiate between beverages. Refined liquid sugars (soda, juice, sweetened tea) lack any structural fiber or fat matrix, absorbing almost instantly to cause extreme glycemic spikes (GI: 80-95). Conversely, dairy beverages, shakes, or unsweetened drinks contain protein, fats, or complex structures that buffer glucose absorption.
        3. **Cheese Composition**: Correctly analyze cheese. Cheese is virtually lactose-free (carbs near 0, GI near 0-10) but is highly concentrated in saturated fat (SAFA), sodium, protein, and cholesterol.
        4. **Processed Meat Profile**: Processed meats (like pepperoni, bacon, sausage) contain moderate protein, zero carbohydrates (GI near 0-10), but are highly concentrated in saturated fat (SAFA), cholesterol, and sodium.
        5. **Oils and Fats Breakdown**: Budget the exact culinary fats/oils used. Oils have the highest energy density (9 kcal/g, 0 carbs, 0 GI). Break them down accurately:
           - Saturated Fat (SAFA): high in butter, ghee, coconut oil, palm oil.
           - Monounsaturated Fat (MUFA): high in olive oil, avocado oil, canola oil.
           - Polyunsaturated Fat (PUFA): high in soybean oil, corn oil, sunflower/seed oils.
        6. **Fast-Food Calorie Density**: Fast-food items typically combine highly refined starches/sugars with heavy fats/oils, yielding a extremely high energy density (2.5 to 4.5+ kcal per gram) compared to standard home-cooked meals.
        
        Using the above clinical rules, fill in:
        1. In the "ingredient_breakdown" field, list all ingredients with estimated weights in grams, taking portion sizes into account.
        2. In the "macronutrient_calculation" field, explain how the carbs, protein, fat, fat subtypes (mufa, pufa, safa), cholesterol, and calories are calculated using ingredient weights and calorie densities.
        3. In the "glycemic_index_reasoning" field, analyze the glycemic index (GI) based on beverage quality, fast-food refined starch content, and glycemic-lowering factors (fiber, fat, protein, acidity), and determine the precise GI (0-100).
        
        Ensure that:
        - MUFA, PUFA, and SAFA are calculated as subsets of total fat (their sum should be less than or equal to total fat in grams).
        - Fiber content is estimated realistically.
        - Cholesterol is in mg (animal products contain cholesterol; pure plant foods have 0 cholesterol).
        - Energy is in kcal (approx. carbs * 4 + protein * 4 + fat * 9).
        - GI is the Glycemic Index (0-100 scale). Give realistic values (e.g., Pepperoni Pizza slice: 60-65, Masala Dosa: 60-65, Salad: 25-35, Sugary Drink: 80-95).

        You must return a valid JSON object matching this schema:
        {{
          "ingredient_breakdown": "detailed text describing components and portion weights in grams",
          "macronutrient_calculation": "detailed text showing math for macros and calories",
          "glycemic_index_reasoning": "detailed clinical analysis of GI",
          "energy": 0.0,
          "carbs": 0.0,
          "protein": 0.0,
          "fat": 0.0,
          "mufa": 0.0,
          "pufa": 0.0,
          "safa": 0.0,
          "cholesterol": 0.0,
          "fiber": 0.0,
          "gi": 0.0
        }}"""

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
        return f"""You are a clinical nutrition analysis AI. Analyze {item} and estimate nutrition per serving.
        To achieve maximum accuracy, analyze the meal step-by-step using these clinical rules:
        1. **Portion Size & Serving Estimation**: Carefully identify the described portions (e.g. number of slices, ounces/milliliters, cups, standard fast-food sizing). Map each component to its estimated weight in grams inside the "ingredient_breakdown" field.
        2. **Beverage Absorption Profile**: Differentiate between beverages. Refined liquid sugars (soda, juice, sweetened tea) lack any structural fiber or fat matrix, absorbing almost instantly to cause extreme glycemic spikes (GI: 80-95). Conversely, dairy beverages, shakes, or unsweetened drinks contain protein, fats, or complex structures that buffer glucose absorption.
        3. **Cheese Composition**: Correctly analyze cheese. Cheese is virtually lactose-free (carbs near 0, GI near 0-10) but is highly concentrated in saturated fat (SAFA), sodium, protein, and cholesterol.
        4. **Processed Meat Profile**: Processed meats (like pepperoni, bacon, sausage) contain moderate protein, zero carbohydrates (GI near 0-10), but are highly concentrated in saturated fat (SAFA), cholesterol, and sodium.
        5. **Oils and Fats Breakdown**: Budget the exact culinary fats/oils used. Oils have the highest energy density (9 kcal/g, 0 carbs, 0 GI). Break them down accurately:
           - Saturated Fat (SAFA): high in butter, ghee, coconut oil, palm oil.
           - Monounsaturated Fat (MUFA): high in olive oil, avocado oil, canola oil.
           - Polyunsaturated Fat (PUFA): high in soybean oil, corn oil, sunflower/seed oils.
        6. **Fast-Food Calorie Density**: Fast-food items typically combine highly refined starches/sugars with heavy fats/oils, yielding a extremely high energy density (2.5 to 4.5+ kcal per gram) compared to standard home-cooked meals.
        
        Using the above clinical rules, fill in:
        1. In the "ingredient_breakdown" field, list all ingredients with estimated weights in grams, taking portion sizes into account.
        2. In the "macronutrient_calculation" field, explain how the carbs, protein, fat, fat subtypes (mufa, pufa, safa), cholesterol, and calories are calculated using ingredient weights and calorie densities.
        3. In the "glycemic_index_reasoning" field, analyze the glycemic index (GI) based on beverage quality, fast-food refined starch content, and glycemic-lowering factors (fiber, fat, protein, acidity), and determine the precise GI (0-100).
        
        Ensure that:
        - MUFA, PUFA, and SAFA are calculated as subsets of total fat (their sum should be less than or equal to total fat in grams).
        - Fiber content is estimated realistically.
        - Cholesterol is in mg (animal products contain cholesterol; pure plant foods have 0 cholesterol).
        - Energy is in kcal (approx. carbs * 4 + protein * 4 + fat * 9).
        - GI is the Glycemic Index (0-100 scale). Give realistic values (e.g., Pepperoni Pizza slice: 60-65, Masala Dosa: 60-65, Salad: 25-35, Sugary Drink: 80-95).

        You must return a valid JSON object matching this schema:
        {{
          "ingredient_breakdown": "detailed text describing components and portion weights in grams",
          "macronutrient_calculation": "detailed text showing math for macros and calories",
          "glycemic_index_reasoning": "detailed clinical analysis of GI",
          "energy": 0.0,
          "carbs": 0.0,
          "protein": 0.0,
          "fat": 0.0,
          "mufa": 0.0,
          "pufa": 0.0,
          "safa": 0.0,
          "cholesterol": 0.0,
          "fiber": 0.0,
          "gi": 0.0
        }}"""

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
                print(f"[INFO] [NutritionService] Trying provider: {name}")
                result = await self.providers[name].analyze_food(food_description, image_data)
                print(f"[INFO] [NutritionService] Provider {name} SUCCEEDED!")
                return result
            except Exception as e:
                print(f"[ERROR] [NutritionService] Provider {name} FAILED: {str(e)}")
                last_error = e
                continue
                
        # If all fail, return defaults
        print("[WARNING] [NutritionService] All nutrition providers failed, using defaults")
        return {
            "energy": 300.0, "carbs": 40.0, "protein": 15.0, "fat": 10.0,
            "mufa": 4.0, "pufa": 2.0, "safa": 3.0, "cholesterol": 20.0,
            "fiber": 5.0, "gi": 55.0, "gl": 22.0
        }
