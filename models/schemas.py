"""
Pydantic models for API request/response validation
"""
from typing import List, Optional, Dict
from pydantic import BaseModel, Field, validator


class PredictionRequest(BaseModel):
    """Request model for glucose prediction"""
    
    food_description: Optional[str] = Field(
        None, 
        description="Natural language description of the food/meal",
        example="2 slices of pepperoni pizza with a side salad"
    )
    image_data: Optional[str] = Field(
        None,
        description="Base64 encoded image data (without data:image/... prefix)"
    )
    current_glucose: float = Field(
        ..., 
        description="Current blood glucose level in mg/dL",
        ge=40,
        le=400,
        example=115
    )
    glucose_history: List[float] = Field(
        ...,
        description="Last 6 glucose readings at 5-minute intervals (30, 25, 20, 15, 10, 5 minutes ago)",
        min_items=6,
        max_items=6,
        example=[112, 110, 108, 105, 102, 100]
    )
    bolus_insulin: float = Field(
        ...,
        description="Bolus insulin dose in units",
        ge=0,
        le=50,
        example=2.0
    )
    active_insulin: float = Field(
        ...,
        description="Active insulin on board in units",
        ge=0,
        le=50,
        example=0.5
    )
    day: Optional[int] = Field(
        None,
        description="Day of week (0=Monday, 6=Sunday). Defaults to Wednesday if not provided.",
        ge=0,
        le=6,
        example=2
    )
    hour: Optional[int] = Field(
        None,
        description="Hour of day (0-23). Defaults to 12 (noon) if not provided.",
        ge=0,
        le=23,
        example=12
    )
    
    @validator('glucose_history')
    def validate_glucose_values(cls, v):
        """Validate glucose readings are in reasonable range"""
        for reading in v:
            if reading < 40 or reading > 400:
                raise ValueError(f"Glucose reading {reading} is out of range (40-400 mg/dL)")
        return v


class NutritionalInfo(BaseModel):
    """Nutritional information extracted from Gemini API"""
    
    energy: float = Field(..., description="Energy in kcal")
    carbs: float = Field(..., description="Carbohydrates in grams")
    protein: float = Field(..., description="Protein in grams")
    fat: float = Field(..., description="Total fat in grams")
    mufa: float = Field(..., description="Monounsaturated fatty acids in grams")
    pufa: float = Field(..., description="Polyunsaturated fatty acids in grams")
    safa: float = Field(..., description="Saturated fatty acids in grams")
    cholesterol: float = Field(..., description="Cholesterol in mg")
    fiber: float = Field(..., description="Dietary fiber in grams")
    gi: float = Field(..., description="Glycemic Index (0-100)")
    gl: float = Field(..., description="Glycemic Load (calculated)")


class SHAPExplanation(BaseModel):
    """SHAP explanation for a single feature"""
    
    feature: str = Field(..., description="Feature name")
    feature_value: float = Field(..., description="Feature value")
    shap_value: float = Field(..., description="SHAP contribution value")
    impact: str = Field(..., description="Impact direction (INCREASED/DECREASED)")


class PredictionResponse(BaseModel):
    """Response model for glucose prediction"""
    
    predicted_bg_60: float = Field(..., description="Predicted blood glucose at 60 minutes in mg/dL")
    risk_level: str = Field(..., description="Risk level: LOW, NORMAL, HIGH, or VERY_HIGH")
    nutritional_info: NutritionalInfo
    top_drivers: List[SHAPExplanation] = Field(..., description="Top 3 contributing factors")
    narrative: str = Field(..., description="Natural language explanation")
    counterfactual: Optional[str] = Field(None, description="Actionable advice on how to improve the prediction (e.g. fewer carbs, more insulin, or exercise)")
    debug_info: Optional[Dict] = Field(None, description="Internal debug information")
    
    @validator('risk_level', pre=True, always=True)
    def determine_risk_level(cls, v, values):
        """Determine risk level based on predicted glucose"""
        if 'predicted_bg_60' not in values:
            return "UNKNOWN"
        
        bg = values['predicted_bg_60']
        if bg < 70:
            return "LOW"
        elif bg < 140:
            return "NORMAL"
        elif bg < 180:
            return "HIGH"
        else:
            return "VERY_HIGH"


class FoodAnalysisRequest(BaseModel):
    """Request model for food analysis only"""
    
    food_description: Optional[str] = Field(
        None,
        description="Natural language description of the food/meal",
        example="grilled chicken breast with steamed broccoli"
    )
    image_data: Optional[str] = Field(
        None,
        description="Base64 encoded image data (without data:image/... prefix)"
    )


class HealthCheckResponse(BaseModel):
    """Health check response"""
    
    status: str = Field(default="healthy")
    model_loaded: bool
    nutrition_service_ready: bool
