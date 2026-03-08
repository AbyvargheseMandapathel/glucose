"""
Gemini API Service for extracting nutritional information from food descriptions
"""
import httpx
import json
import re
from typing import Dict, Optional
from config import settings


class GeminiService:
    """Service for interacting with Gemini API to analyze food"""
    
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.api_url = settings.GEMINI_API_URL
        
    async def analyze_food(self, food_description: Optional[str] = None, image_data: Optional[str] = None) -> Dict[str, float]:
        """
        Analyze food description and/or image and extract nutritional information
        
        Args:
            food_description: Natural language description of food/meal (optional)
            image_data: Base64 encoded image string (optional)
            
        Returns:
            Dictionary with nutritional values
        """
        # We need at least one input
        if not food_description and not image_data:
            raise ValueError("Must provide either food description or image data")
            
        prompt = self._create_nutrition_prompt(food_description, has_image=bool(image_data))
        
        # Retry up to 3 times
        for attempt in range(3):
            try:
                nutrition_data = await self._call_gemini_api(prompt, image_data)
                return nutrition_data
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Gemini API attempt {attempt + 1} failed: {e}")
                if attempt == 2:
                    print("All Gemini API attempts failed, using defaults")
                    return self._get_default_nutrition()
    
    def _create_nutrition_prompt(self, food_description: Optional[str], has_image: bool) -> str:
        """Create a structured prompt for Gemini API"""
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
        """
        Call Gemini API with the prompt and optional image
        
        Args:
            prompt: The prompt to send to Gemini
            image_data: Optional base64 encoded image
            
        Returns:
            Parsed nutritional data
        """
        # Use API key as query parameter (standard Gemini REST API pattern)
        url = f"{self.api_url}?key={self.api_key}"
        
        parts = []
        if image_data:
            # Strip data url prefix if accidentally included
            if "base64," in image_data:
                image_data = image_data.split("base64,")[1]
            
            parts.append({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": image_data
                }
            })
            
        parts.append({
            "text": prompt
        })
        
        payload = {
            "contents": [
                {
                    "parts": parts
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json"
            }
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            
            # Debug: log finish reason
            try:
                candidate = result["candidates"][0]
                finish_reason = candidate.get("finishReason", "UNKNOWN")
                print(f"Gemini finishReason: {finish_reason}")
            except (KeyError, IndexError):
                print(f"Unexpected response structure: {json.dumps(result, indent=2)}")
            
            # Extract text from Gemini response
            try:
                text_content = result["candidates"][0]["content"]["parts"][0]["text"]
                print(f"Gemini response ({len(text_content)} chars): {text_content}")
                nutrition_data = self._parse_nutrition_response(text_content)
                return nutrition_data
            except (KeyError, IndexError) as e:
                print(f"Error extracting text from Gemini response: {e}")
                print(f"Full response: {json.dumps(result, indent=2)}")
                raise ValueError(f"Could not extract text from Gemini response: {e}")
    
    def _parse_nutrition_response(self, text: str) -> Dict[str, float]:
        """
        Parse Gemini's text response to extract JSON
        
        Args:
            text: Response text from Gemini
            
        Returns:
            Dictionary with nutritional values
        """
        # Remove markdown code blocks if present
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()
        
        try:
            data = json.loads(text)
            
            # Validate and convert to float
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
            
            # Calculate Glycemic Load (GL = (GI × Carbs) / 100)
            nutrition["gl"] = (nutrition["gi"] * nutrition["carbs"]) / 100
            
            return nutrition
            
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON from Gemini response: {e}")
            print(f"Text: {text}")
            raise ValueError(f"Invalid JSON from Gemini: {e}")
    
    def _get_default_nutrition(self) -> Dict[str, float]:
        """Return default nutritional values if API fails"""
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
