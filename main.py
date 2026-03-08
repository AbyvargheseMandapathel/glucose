"""
FastAPI Glucose Prediction Web Application

This application predicts blood glucose levels 60 minutes after a meal
by combining a trained ML model with Gemini API for nutritional analysis.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from config import settings
from models.schemas import (
    PredictionRequest,
    PredictionResponse,
    FoodAnalysisRequest,
    NutritionalInfo,
    HealthCheckResponse,
    SHAPExplanation
)
from services.gemini_service import GeminiService
from services.model_service import ModelService

# Initialize FastAPI app
app = FastAPI(
    title="Glucose Prediction API",
    description="Predict blood glucose levels using ML and Gemini API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize services
gemini_service = GeminiService()
model_service = ModelService()


@app.on_event("startup")
async def startup_event():
    """Validate configuration on startup"""
    try:
        settings.validate()
        print("✓ Configuration validated")
        print("✓ Model loaded successfully")
        print("✓ API ready to accept requests")
    except Exception as e:
        print(f"✗ Startup validation failed: {e}")
        raise


@app.get("/")
async def root():
    """Serve the main HTML page"""
    return FileResponse("static/index.html")


@app.get("/api/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint"""
    return HealthCheckResponse(
        status="healthy",
        model_loaded=model_service._model is not None,
        gemini_api_configured=bool(settings.GEMINI_API_KEY)
    )


@app.post("/api/analyze-food", response_model=NutritionalInfo)
async def analyze_food(request: FoodAnalysisRequest):
    """
    Analyze food description and return nutritional information
    
    This endpoint uses Gemini API to extract nutritional data from
    a natural language food description and/or image.
    """
    try:
        nutrition_data = await gemini_service.analyze_food(
            food_description=request.food_description,
            image_data=request.image_data
        )
        return NutritionalInfo(**nutrition_data)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing food: {str(e)}"
        )


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_glucose(request: PredictionRequest):
    """
    Predict blood glucose level 60 minutes after a meal
    
    This endpoint:
    1. Uses Gemini API to extract nutritional info from food description/image
    2. Prepares features from glucose history and nutrition data
    3. Makes prediction using trained ML model
    4. Generates SHAP explanations for the prediction
    """
    try:
        # Step 1: Get nutritional information from Gemini API
        print(f"Analyzing food: {request.food_description}")
        if request.image_data:
            print("Image data provided")
        nutrition_data = await gemini_service.analyze_food(
            food_description=request.food_description,
            image_data=request.image_data
        )
        print(f"Nutrition data: {nutrition_data}")
        
        # Step 2: Prepare features for model
        features_df = model_service.prepare_features(
            glucose_history=request.glucose_history,
            current_glucose=request.current_glucose,
            bolus_insulin=request.bolus_insulin,
            active_insulin=request.active_insulin,
            nutrition=nutrition_data,
            day=request.day if request.day is not None else 2,
            hour=request.hour if request.hour is not None else 12
        )
        print(f"Features prepared: {features_df.shape}")
        
        # Step 3: Make prediction
        prediction = model_service.predict(features_df)
        print(f"Prediction: {prediction:.2f} mg/dL")
        
        # Step 4: Get SHAP explanation
        top_drivers, narrative = model_service.get_shap_explanation(
            features_df,
            prediction
        )
        
        # Step 4.5: Get Counterfactual Explanation
        counterfactual = model_service.get_counterfactual_explanation(
            features_df,
            prediction
        )
        
        # Step 5: Build response
        response = PredictionResponse(
            predicted_bg_60=prediction,
            risk_level="",  # Will be set by validator
            nutritional_info=NutritionalInfo(**nutrition_data),
            top_drivers=[SHAPExplanation(**driver) for driver in top_drivers],
            narrative=narrative,
            counterfactual=counterfactual
        )
        
        return response
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Error making prediction: {str(e)}"
        )


if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True
    )
