"""
Package modèles ML — Paludisme, Nutrition, Météo, Explicabilité.
"""

from src.models.base_model import BasePredictor, ModelRegistry, PredictionResult
from src.models.malaria_annual_predictor import MalariaAnnualPredictor
from src.models.nutrition_predictor import NutritionPredictor
from src.models.weather_forecaster import WeatherForecaster

__all__ = [
    "BasePredictor",
    "ModelRegistry",
    "PredictionResult",
    "MalariaAnnualPredictor",
    "NutritionPredictor",
    "WeatherForecaster",
]