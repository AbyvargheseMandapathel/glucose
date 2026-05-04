"""
Configuration management for the FastAPI Glucose Prediction App
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings:
    """Application settings loaded from environment variables"""
    
    # Gemini API Configuration
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_API_URL: str = os.getenv("GEMINI_API_URL", "")
    
    # Groq API Configuration
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.2-11b-vision-preview")
    
    # Nutrition Provider
    NUTRITION_PROVIDER: str = os.getenv("NUTRITION_PROVIDER", "gemini")
    # Model Configuration
    BASE_DIR: Path = Path(__file__).parent
    MODEL_PATH: str = os.getenv("MODEL_PATH", "models/trained/glucose_ffnn_model_public.pkl")
    SCALER_PATH: str = os.getenv("SCALER_PATH", "models/trained/minmax_scaler_public.pkl")
    
    # Server Configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    
    # CORS Configuration
    ALLOWED_ORIGINS: list = [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
    ]
    
    @property
    def model_full_path(self) -> Path:
        """Get full path to model file"""
        return self.BASE_DIR / self.MODEL_PATH
    
    @property
    def scaler_full_path(self) -> Path:
        """Get full path to scaler file"""
        return self.BASE_DIR / self.SCALER_PATH
    
    def validate(self):
        """Validate required settings"""
        if not self.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required. Please set it in .env file")
        
        if not self.model_full_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_full_path}")
        
        if not self.scaler_full_path.exists():
            raise FileNotFoundError(f"Scaler file not found: {self.scaler_full_path}")

# Global settings instance
settings = Settings()
