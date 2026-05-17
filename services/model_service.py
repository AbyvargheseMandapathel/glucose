"""
Model Service for loading and using the trained glucose prediction model
"""
import joblib
import numpy as np
import pandas as pd
import shap
from typing import Dict, List, Tuple, Optional
from sklearn.pipeline import Pipeline
from config import settings
from services.counterfactual_service import CounterfactualService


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
        # Always re-initialize counterfactual service so it has a valid self reference
        self._counterfactual_service = CounterfactualService(self)

    def load_model(self):
        """Load the trained model and scaler, then wrap with counterfactual support"""
        try:
            # Load the base model
            self._model = joblib.load(settings.model_full_path)
            print("Model loaded successfully")
            
            print(f"Loading scaler from: {settings.scaler_full_path}")
            self._scaler = joblib.load(settings.scaler_full_path)
            
            # Dynamically determine the features expected by the model/scaler
            if hasattr(self._scaler, "feature_names_in_"):
                self._feature_names = list(self._scaler.feature_names_in_)
                print(f"Detected features from scaler: {self._feature_names}")
            elif hasattr(self._model, "feature_names_in_"):
                self._feature_names = list(self._model.feature_names_in_)
                print(f"Detected features from model: {self._feature_names}")
            else:
                # Fallback to standard lists depending on configuration
                if "xgb" in str(settings.MODEL_PATH).lower():
                    self._feature_names = self._get_xgb_feature_names()
                else:
                    self._feature_names = self._get_ffnn_feature_names()
                print(f"Using fallback features: {self._feature_names}")
            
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
            dataset_path = settings.BASE_DIR / "data" / "datasets" / "realistic_glucose_dataset_1.csv"
            df = pd.read_csv(dataset_path)
            
            # Engineer features if they are not in the dataset
            if 'Gly_diff_5' not in df.columns:
                df['Gly_diff_5'] = df['Gly_0'] - df['Gly_5b']
            if 'Gly_diff_30' not in df.columns:
                df['Gly_diff_30'] = df['Gly_0'] - df['Gly_30b']
            if 'Gly_slope' not in df.columns:
                df['Gly_slope'] = df['Gly_diff_30'] / 6
            if 'Gly_accel' not in df.columns:
                df['Gly_accel'] = df['Gly_0'] - 2*df['Gly_5b'] + df['Gly_10b']
            if 'Gly_range' not in df.columns:
                df['Gly_range'] = df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].max(axis=1) - \
                                  df[['Gly_30b', 'Gly_25b', 'Gly_20b', 'Gly_15b', 'Gly_10b', 'Gly_5b', 'Gly_0']].min(axis=1)
            if 'Insulin_to_Carb' not in df.columns:
                df['Insulin_to_Carb'] = df['Bolus'] / (df['Carbo'] + 1)
            if 'Energy_Density' not in df.columns:
                df['Energy_Density'] = df['Energy'] / (df['Carbo'] + df['Proteins'] + df['Lipids'] + 1)
            if 'Day' not in df.columns:
                df['Day'] = 2
            if 'Hour' not in df.columns:
                df['Hour'] = 12

            X = df.drop(columns=["BG_60", "SubjectID", "Category"], errors='ignore')
            
            # Reorder correctly
            X = X[self.get_feature_names()]
            
            # Sample 50 rows for SHAP background
            self._background_data = shap.sample(X, min(50, len(X)))
            print(f"Loaded {len(self._background_data)} samples for SHAP background")
        except Exception as e:
            print(f"Could not load background data for SHAP: {e}")
            self._background_data = None
    
    def _get_xgb_feature_names(self) -> List[str]:
        """Fallback feature names for XGBoost model"""
        return [
            "Gly_30b", "Gly_25b", "Gly_20b", "Gly_15b", "Gly_10b", "Gly_5b", "Gly_0",
            "Gly_min", "Gly_max", "Gly_mean", "Gly_std", "Gly_ptp", "Gly_median",
            "Gly_skew", "Gly_kurt", "Bolus", "Ins_history",
            "Energy", "Carbo", "Proteins", "Lipids", "MUFA", "PUFA", "SAFA", "Cholesterol", "Fibers",
            "GI", "GL",
            "Gly_diff_5", "Gly_diff_30", "Gly_slope", "Gly_accel", "Gly_range",
            "Insulin_to_Carb", "Energy_Density"
        ]

    def _get_ffnn_feature_names(self) -> List[str]:
        """Fallback feature names for FFNN model"""
        return [
            "Gly_30b", "Gly_25b", "Gly_20b", "Gly_15b", "Gly_10b", "Gly_5b", "Gly_0",
            "Gly_min", "Gly_max", "Gly_mean", "Gly_std", "Gly_ptp", "Gly_median",
            "Bolus", "Ins_history",
            "Energy", "Carbo", "Proteins", "Lipids", "MUFA", "PUFA", "SAFA", "Cholesterol", "Fibers",
            "GI", "GL",
            "Day", "Hour"
        ]

    def get_feature_names(self) -> List[str]:
        """Get the expected feature names in order"""
        if hasattr(self, "_feature_names") and self._feature_names is not None:
            return self._feature_names
            
        # Fallback if load_model has not run or did not set it
        if "xgb" in str(settings.MODEL_PATH).lower():
            return self._get_xgb_feature_names()
        return self._get_ffnn_feature_names()
    
    def prepare_features(
        self,
        glucose_history: List[float],
        current_glucose: float,
        bolus_insulin: float,
        active_insulin: float,
        nutrition: Dict[str, float],
        day: int = 2,
        hour: int = 12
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
        from scipy.stats import skew, kurtosis
        gly_min = float(np.min(gly_array))
        gly_max = float(np.max(gly_array))
        gly_mean = float(np.mean(gly_array))
        gly_std = float(np.std(gly_array))
        gly_ptp = float(np.ptp(gly_array))
        gly_median = float(np.median(gly_array))
        gly_skew = float(skew(gly_array)) if len(gly_array) > 2 else 0.0
        gly_kurt = float(kurtosis(gly_array)) if len(gly_array) > 2 else 0.0
        
        # Handle NaNs
        if np.isnan(gly_skew): gly_skew = 0.0
        if np.isnan(gly_kurt): gly_kurt = 0.0

        # Calculate engineered features
        gly_diff_5 = current_glucose - glucose_history[5]
        gly_diff_30 = current_glucose - glucose_history[0]
        gly_slope = gly_diff_30 / 6
        gly_accel = current_glucose - 2 * glucose_history[5] + glucose_history[4]
        gly_range = gly_max - gly_min
        insulin_to_carb = bolus_insulin / (nutrition["carbs"] + 1)
        energy_density = nutrition["energy"] / (nutrition["carbs"] + nutrition["protein"] + nutrition["fat"] + 1)
        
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
            "Gly_min": gly_min,
            "Gly_max": gly_max,
            "Gly_mean": gly_mean,
            "Gly_std": gly_std,
            "Gly_ptp": gly_ptp,
            "Gly_median": gly_median,
            "Gly_skew": gly_skew,
            "Gly_kurt": gly_kurt,
            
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
            
            # Engineered features
            "Gly_diff_5": gly_diff_5,
            "Gly_diff_30": gly_diff_30,
            "Gly_slope": gly_slope,
            "Gly_accel": gly_accel,
            "Gly_range": gly_range,
            "Insulin_to_Carb": insulin_to_carb,
            "Energy_Density": energy_density,
            
            # Time features
            "Day": day,
            "Hour": hour
        }
        
        # Create DataFrame with features in correct order
        feature_names = self.get_feature_names()
        df = pd.DataFrame([features], columns=feature_names)
        
        return df
    
    def predict(self, features_df: pd.DataFrame) -> float:
        """Make a single prediction (raw data in -> float out)"""
        results = self.predict_batch(features_df)
        return float(results[0])

    def predict_batch(self, X: pd.DataFrame) -> np.ndarray:
        """Make batch predictions (raw data in -> array out)"""
        try:
            # SHAP and other callers might pass numpy arrays. 
            # We must convert them back to DataFrames with feature names.
            if isinstance(X, np.ndarray):
                X = pd.DataFrame(X, columns=self.get_feature_names())
                
            # Check if model is a Pipeline (which usually includes its own scaling)
            if isinstance(self._model, Pipeline):
                # Pass raw data to pipeline
                scaled_X = X
            elif self._scaler is not None:
                # Ensure we use the correct feature names to avoid warnings
                scaled_X = self._scaler.transform(X)
            else:
                scaled_X = X
                
            # If the model is a classifier, use predict_proba to interpolate a continuous predicted value.
            # This is key since the web application expects blood glucose values in mg/dL.
            if hasattr(self._model, "predict_proba"):
                proba = self._model.predict_proba(scaled_X)
                # Map classes: 0 (Low <70), 1 (Normal 70-140), 2 (High >140)
                # We interpolate expected glucose level using midpoints: Low=60, Normal=105, High=185
                expected_bg = proba[:, 0] * 60.0 + proba[:, 1] * 105.0 + proba[:, 2] * 185.0
                return expected_bg
            
            # Otherwise, use the standard predict method (for regressor models)
            if isinstance(self._model, Pipeline):
                return self._model.predict(X)
            return self._model.predict(scaled_X)
            
        except Exception as e:
            print(f"Batch prediction error: {e}")
            # Fallback
            if hasattr(self._model, "predict_proba"):
                proba = self._model.predict_proba(X)
                return proba[:, 0] * 60.0 + proba[:, 1] * 105.0 + proba[:, 2] * 185.0
            return self._model.predict(X)


    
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
            # Create explainer using the batch prediction method (which handles scaling)
            explainer = shap.KernelExplainer(self.predict_batch, self._background_data)

            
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

    def get_counterfactual_explanation(
        self, features_df: pd.DataFrame, prediction: float
    ) -> Optional[str]:
        """
        Get counterfactual explanation using CounterfactualService.

        Each suggestion (reduce carbs, increase insulin) is independently
        verified by the model before being shown to the user — so every
        piece of advice is guaranteed to actually bring glucose under 140.
        """
        try:
            return self._counterfactual_service.generate_counterfactual(
                features_df, prediction
            )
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