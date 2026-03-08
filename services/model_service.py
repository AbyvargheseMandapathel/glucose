"""
Model Service for loading and using the trained glucose prediction model
"""
import joblib
import numpy as np
import pandas as pd
import shap
from typing import Dict, List, Tuple, Optional
from config import settings
from models.counterfactual_wrapper import GlucoseModelWithCounterfactuals


class ModelService:
    """Service for loading model and making predictions"""
    
    _instance = None
    _model = None
    _scaler = None
    _background_data = None
    
    def __new__(cls):
        """Singleton pattern - load model only once"""
        if cls._instance is None:
            cls._instance = super(ModelService, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize model service"""
        if self._model is None:
            self.load_model()
    
    def load_model(self):
        """Load the trained model and scaler, then wrap with counterfactual support"""
        try:
            print(f"Loading model from: {settings.model_full_path}")
            base_model = joblib.load(settings.model_full_path)
            
            # Wrap the base model with counterfactual logic
            self._model = GlucoseModelWithCounterfactuals(base_model)
            print("✓ Model wrapped with counterfactual support")
            
            print(f"Loading scaler from: {settings.scaler_full_path}")
            self._scaler = joblib.load(settings.scaler_full_path)
            
            # Load background data for SHAP (if dataset exists)
            self._load_background_data()
            
            print("Model and scaler loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def _load_background_data(self):
        """Load background data for SHAP explanations"""
        try:
            # Try to load from the dataset
            df = pd.read_csv(settings.BASE_DIR / "data" / "datasets" / "realistic_glucose_dataset.csv")
            X = df.drop(columns=["BG_60", "SubjectID"], errors='ignore')
            
            # Ensure dataset has the same 30 features as required by the scaler ("Day" and "Hour" might be missing)
            if 'Day' not in X.columns:
                X['Day'] = 2
            if 'Hour' not in X.columns:
                X['Hour'] = 12
            
            # Reorder correctly
            X = X[self.get_feature_names()]
            
            # Sample 50 rows for SHAP background
            self._background_data = shap.sample(X, min(50, len(X)))
            print(f"Loaded {len(self._background_data)} samples for SHAP background")
        except Exception as e:
            print(f"Could not load background data for SHAP: {e}")
            self._background_data = None
    
    def get_feature_names(self) -> List[str]:
        """Get the expected feature names in order"""
        return [
            "Gly_30b", "Gly_25b", "Gly_20b", "Gly_15b", "Gly_10b", "Gly_5b", "Gly_0",
            "Gly_min", "Gly_max", "Gly_mean", "Gly_std", "Gly_ptp", "Gly_median",
            "Bolus", "Ins_history",
            "Energy", "Carbo", "Proteins", "Lipids", "MUFA", "PUFA", "SAFA", "Cholesterol", "Fibers",
            "GI", "GL", "Day", "Hour"
        ]
    
    def prepare_features(
        self,
        glucose_history: List[float],
        current_glucose: float,
        bolus_insulin: float,
        active_insulin: float,
        nutrition: Dict[str, float],
        day: int = 2,  # Default to Wednesday
        hour: int = 12  # Default to noon
    ) -> pd.DataFrame:
        """
        Prepare features for prediction
        
        Args:
            glucose_history: Last 6 readings (30, 25, 20, 15, 10, 5 min ago)
            current_glucose: Current glucose reading
            bolus_insulin: Bolus insulin dose
            active_insulin: Active insulin on board
            nutrition: Nutritional information dictionary
            
        Returns:
            DataFrame with features in correct order
        """
        # Combine glucose history with current reading
        all_glucose = glucose_history + [current_glucose]
        
        # Calculate glucose statistics
        gly_array = np.array(all_glucose)
        
        features = {
            # Historical glucose readings
            "Gly_30b": glucose_history[0],
            "Gly_25b": glucose_history[1],
            "Gly_20b": glucose_history[2],
            "Gly_15b": glucose_history[3],
            "Gly_10b": glucose_history[4],
            "Gly_5b": glucose_history[5],
            "Gly_0": current_glucose,
            
            # Glucose statistics
            "Gly_min": float(np.min(gly_array)),
            "Gly_max": float(np.max(gly_array)),
            "Gly_mean": float(np.mean(gly_array)),
            "Gly_std": float(np.std(gly_array)),
            "Gly_ptp": float(np.ptp(gly_array)),  # peak-to-peak (max - min)
            "Gly_median": float(np.median(gly_array)),
            
            # Insulin
            "Bolus": bolus_insulin,
            "Ins_history": active_insulin,
            
            # Nutrition (map from API response to model features)
            "Energy": nutrition["energy"],
            "Carbo": nutrition["carbs"],
            "Proteins": nutrition["protein"],
            "Lipids": nutrition["fat"],
            "MUFA": nutrition["mufa"],
            "PUFA": nutrition["pufa"],
            "SAFA": nutrition["safa"],
            "Cholesterol": nutrition["cholesterol"],
            "Fibers": nutrition["fiber"],
            "GI": nutrition["gi"],
            "GL": nutrition["gl"],
            
            # Time features (use defaults since we don't collect these from user)
            # Day: 0-6 (Monday-Sunday), default to midweek (Wednesday = 2)
            # Hour: 0-23, default to typical meal time (12 = noon)
            "Day": day,
            "Hour": hour
        }
        
        # Create DataFrame with features in correct order
        feature_names = self.get_feature_names()
        df = pd.DataFrame([features], columns=feature_names)
        
        return df
    
    def predict(self, features_df: pd.DataFrame) -> float:
        """
        Make prediction using the model
        
        Args:
            features_df: DataFrame with features
            
        Returns:
            Predicted blood glucose at 60 minutes
        """
        # The model is a pipeline that includes scaling, so we pass raw data
        prediction = self._model.predict(features_df)
        return float(prediction[0])
    
    def get_shap_explanation(
        self,
        features_df: pd.DataFrame,
        prediction: float
    ) -> Tuple[List[Dict], str]:
        """
        Get SHAP explanation for the prediction
        
        Args:
            features_df: DataFrame with features
            prediction: The predicted value
            
        Returns:
            Tuple of (top_drivers list, narrative string)
        """
        if self._background_data is None:
            # Return simple explanation without SHAP
            return self._simple_explanation(features_df, prediction)
        
        try:
            # Create explainer
            predict_fn = lambda x: self._model.predict(x)
            explainer = shap.KernelExplainer(predict_fn, self._background_data)
            
            # Get SHAP values
            shap_values = explainer.shap_values(features_df)
            
            # Get top 3 drivers
            feature_names = self.get_feature_names()
            shap_vals = shap_values[0]
            
            # Sort by absolute impact
            indices = np.argsort(np.abs(shap_vals))[::-1]
            
            top_drivers = []
            for i in range(min(3, len(indices))):
                idx = indices[i]
                feature = feature_names[idx]
                impact = shap_vals[idx]
                
                top_drivers.append({
                    "feature": feature,
                    "feature_value": float(features_df.iloc[0][feature]),
                    "shap_value": float(impact),
                    "impact": "INCREASED" if impact > 0 else "DECREASED"
                })
            
            # Generate narrative
            narrative = self._generate_narrative(top_drivers, prediction, features_df)
            
            return top_drivers, narrative
            
        except Exception as e:
            print(f"Error generating SHAP explanation: {e}")
            return self._simple_explanation(features_df, prediction)
            
    def get_counterfactual_explanation(self, features_df: pd.DataFrame, prediction: float) -> Optional[str]:
        """
        Get counterfactual explanation for the prediction.
        The model is always wrapped at load time, so this should always work.
        """
        try:
            _, cf_text = self._model.predict_with_counterfactuals(features_df)
            return cf_text
        except Exception as e:
            print(f"Error generating counterfactual: {e}")
            return None
    
    def _simple_explanation(
        self,
        features_df: pd.DataFrame,
        prediction: float
    ) -> Tuple[List[Dict], str]:
        """Generate simple explanation without SHAP"""
        # Use heuristics based on feature values
        carbs = features_df.iloc[0]["Carbo"]
        bolus = features_df.iloc[0]["Bolus"]
        current_bg = features_df.iloc[0]["Gly_0"]
        
        top_drivers = [
            {
                "feature": "Carbo",
                "feature_value": float(carbs),
                "shap_value": carbs * 0.5,
                "impact": "INCREASED"
            },
            {
                "feature": "Bolus",
                "feature_value": float(bolus),
                "shap_value": -bolus * 2.0,
                "impact": "DECREASED"
            },
            {
                "feature": "Gly_0",
                "feature_value": float(current_bg),
                "shap_value": (current_bg - 100) * 0.3,
                "impact": "INCREASED" if current_bg > 100 else "DECREASED"
            }
        ]
        
        narrative = f"Based on {carbs:.1f}g of carbohydrates and {bolus:.1f}U of insulin, your glucose is predicted to be {prediction:.1f} mg/dL in 60 minutes."
        
        return top_drivers, narrative
    
    def _generate_narrative(
        self,
        top_drivers: List[Dict],
        prediction: float,
        features_df: pd.DataFrame
    ) -> str:
        """Generate natural language narrative"""
        # Feature name mapping
        name_map = {
            "Carbo": "carbohydrate intake",
            "Bolus": "insulin dosing",
            "Gly_0": "starting glucose",
            "Gly_30b": "recent glycemic trend",
            "Fibers": "fiber content",
            "Lipids": "fat intake",
            "Ins_history": "active insulin",
            "GL": "glycemic load",
            "GI": "glycemic index",
            "Energy": "caloric intake"
        }
        
        positive_drivers = []
        negative_drivers = []
        
        for driver in top_drivers:
            feature_desc = name_map.get(driver["feature"], driver["feature"])
            if driver["shap_value"] > 0:
                positive_drivers.append(feature_desc)
            else:
                negative_drivers.append(feature_desc)
        
        # Build narrative
        narrative = f"Your predicted glucose level is {prediction:.1f} mg/dL in 60 minutes. "
        
        if prediction > 140:
            if positive_drivers:
                narrative += f"The main factors driving this increase are {', '.join(positive_drivers)}. "
            if negative_drivers:
                narrative += f"Despite {', '.join(negative_drivers)} working to lower it, "
                narrative += "the glucose rise is still significant. "
        elif prediction < 70:
            if negative_drivers:
                narrative += f"The main factors causing this decrease are {', '.join(negative_drivers)}. "
            narrative += "Monitor for hypoglycemia symptoms. "
        else:
            narrative += "This is within the normal range. "
            if positive_drivers and negative_drivers:
                narrative += f"The effects of {', '.join(positive_drivers)} are balanced by {', '.join(negative_drivers)}."
        
        return narrative
