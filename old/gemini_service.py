import httpx
import json
import re
from typing import Dict, Optional
from config import settings


class GeminiService:
    """Service for interacting with Gemini API to analyze food (NO CACHE)"""

    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.api_url = settings.GEMINI_API_URL

    async def analyze_food(
        self,
        food_description: Optional[str] = None,
        image_data: Optional[str] = None
    ) -> Dict[str, float]:

        if not food_description and not image_data:
            raise ValueError("Must provide either food description or image data")

        prompt = self._create_nutrition_prompt(
            food_description,
            has_image=bool(image_data)
        )

        # Retry up to 3 times
        for attempt in range(3):
            try:
                return await self._call_gemini_api(prompt, image_data)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Gemini API attempt {attempt + 1} failed: {e}")

                if attempt == 2:
                    print("All Gemini API attempts failed, using defaults")
                    return self._get_default_nutrition()

    def _create_nutrition_prompt(self, food_description: Optional[str], has_image: bool) -> str:
        if has_image and not food_description:
            item_desc = "the food in this image"
        elif has_image and food_description:
            item_desc = f"the food in this image and this description: '{food_description}'"
        else:
            item_desc = f"this food: '{food_description}'"

        return f"""Analyze {item_desc} and estimate its nutrition per serving.

Return ONLY pure JSON with these numeric fields (no markdown blocks, no other text):
{{"energy":0,"carbs":0,"protein":0,"fat":0,"mufa":0,"pufa":0,"safa":0,"cholesterol":0,"fiber":0,"gi":0}}"""

    async def _call_gemini_api(self, prompt: str, image_data: Optional[str] = None) -> Dict[str, float]:

        url = f"{self.api_url}?key={self.api_key}"

        parts = []

        if image_data:
            if "base64," in image_data:
                image_data = image_data.split("base64,")[1]

            parts.append({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": image_data
                }
            })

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
            response = await client.post(url, json=payload)
            response.raise_for_status()

            result = response.json()

            try:
                text_content = result["candidates"][0]["content"]["parts"][0]["text"]
                try:
                    nutrition_data = self._parse_nutrition_response(text_content)
                    return nutrition_data
                except ValueError as ve:
                    print(f"DEBUG: Gemini raw text: {text_content}")
                    raise ve

            except (KeyError, IndexError) as e:
                raise ValueError(f"Could not extract text from Gemini response: {e}")

    def _parse_nutrition_response(self, text: str) -> Dict[str, float]:

        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()

        try:
            data = json.loads(text)

            nutrition = {
                "energy": float(data.get("energy", 0)),
                "carbs": float(data.get("carbs", 0)),
                "protein": float(data.get("protein", 0)),
                "fat": float(data.get("fat", 0)),
                "mufa": float(data.get("mufa", 0)),
                "pufa": float(data.get("pufa", 0)),
                "safa": float(data.get("safa", 0)),
                "cholesterol": float(data.get("cholesterol", 0)),
                "fiber": float(data.get("fiber", 0)),
                "gi": float(data.get("gi", 55)),
            }

            # Glycemic Load
            nutrition["gl"] = (nutrition["gi"] * nutrition["carbs"]) / 100

            return nutrition

        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON from Gemini: {e}")

    def _get_default_nutrition(self) -> Dict[str, float]:
        return {
            "energy": 300.0,
            "carbs": 40.0,
            "protein": 15.0,
            "fat": 10.0,
            "mufa": 4.0,
            "pufa": 2.0,
            "safa": 3.0,
            "cholesterol": 20.0,
            "fiber": 5.0,
            "gi": 55.0,
            "gl": 22.0
        }