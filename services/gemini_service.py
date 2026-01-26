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
        
    async def analyze_food(self, food_description: str) -> Dict[str, float]:
        """
        Analyze food description and extract nutritional information
        
        Args:
            food_description: Natural language description of food/meal
            
        Returns:
            Dictionary with nutritional values
        """
        prompt = self._create_nutrition_prompt(food_description)
        
        try:
            nutrition_data = await self._call_gemini_api(prompt)
            return nutrition_data
        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            # Return default values if API fails
            return self._get_default_nutrition()
    
    def _create_nutrition_prompt(self, food_description: str) -> str:
        """Create a structured prompt for Gemini API"""
        return f"""Analyze the following food/meal and provide detailed nutritional information.

Food Description: {food_description}

Please provide the nutritional information in the following JSON format (use realistic estimates based on typical serving sizes):

{{
  "energy": <total calories in kcal>,
  "carbs": <carbohydrates in grams>,
  "protein": <protein in grams>,
  "fat": <total fat in grams>,
  "mufa": <monounsaturated fatty acids in grams>,
  "pufa": <polyunsaturated fatty acids in grams>,
  "safa": <saturated fatty acids in grams>,
  "cholesterol": <cholesterol in mg>,
  "fiber": <dietary fiber in grams>,
  "gi": <glycemic index, value between 0-100>
}}

Important:
- Provide realistic estimates based on standard serving sizes
- Ensure MUFA + PUFA + SAFA approximately equals total fat
- GI should be between 0-100 (low GI: <55, medium: 55-70, high: >70)
- Return ONLY the JSON object, no additional text or explanation
"""
    
    async def _call_gemini_api(self, prompt: str) -> Dict[str, float]:
        """
        Call Gemini API with the prompt
        
        Args:
            prompt: The prompt to send to Gemini
            
        Returns:
            Parsed nutritional data
        """
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json"
        }
        
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,  # Lower temperature for more consistent outputs
                "maxOutputTokens": 500
            }
        }
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                self.api_url,
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            
            # Extract text from Gemini response
            try:
                text_content = result["candidates"][0]["content"]["parts"][0]["text"]
                nutrition_data = self._parse_nutrition_response(text_content)
                return nutrition_data
            except (KeyError, IndexError) as e:
                print(f"Error parsing Gemini response: {e}")
                print(f"Response: {result}")
                return self._get_default_nutrition()
    
    def _parse_nutrition_response(self, text: str) -> Dict[str, float]:
        """
        Parse Gemini's text response to extract JSON
        
        Args:
            text: Response text from Gemini
            
        Returns:
            Dictionary with nutritional values
        """
        # Try to find JSON in the response
        # Remove markdown code blocks if present
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()
        
        try:
            # Try to parse as JSON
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
                "gi": float(data.get("gi", 55)),  # Default to medium GI
            }
            
            # Calculate Glycemic Load (GL = (GI × Carbs) / 100)
            nutrition["gl"] = (nutrition["gi"] * nutrition["carbs"]) / 100
            
            return nutrition
            
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON from Gemini response: {e}")
            print(f"Text: {text}")
            return self._get_default_nutrition()
    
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
