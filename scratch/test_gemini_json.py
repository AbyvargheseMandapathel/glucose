import asyncio
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from services.gemini_service import GeminiService
from dotenv import load_dotenv

load_dotenv()

async def test_gemini():
    service = GeminiService()
    try:
        print("Testing Gemini food analysis...")
        result = await service.analyze_food(food_description="2 slices of pepperoni pizza")
        print("\nSuccess!")
        print(result)
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    asyncio.run(test_gemini())
