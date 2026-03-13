"""
Prediction pipeline for the Food Calorie Image Classifier.

Loads a trained model and nutrition database, then provides functions to
predict food classes from images and look up nutritional information.
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image
from tensorflow import keras

import config
from preprocessing import preprocess_single_image


# ---------------------------------------------------------------------------
# Nutrition database
# ---------------------------------------------------------------------------


def load_nutrition_db(csv_path: str = config.NUTRITION_DB_PATH) -> pd.DataFrame:
    """
    Load the nutrition database from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the nutrition CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``food_class``.
    """
    df = pd.read_csv(csv_path)
    return df


def get_nutrition_info(
    food_class: str,
    nutrition_db: pd.DataFrame,
) -> dict:
    """
    Look up nutritional information for a given food class.

    Parameters
    ----------
    food_class : str
        The predicted class name (must match ``food_class`` column).
    nutrition_db : pd.DataFrame
        The nutrition database loaded via :func:`load_nutrition_db`.

    Returns
    -------
    dict
        Dictionary with keys: food_name_display, serving_size, serving_weight_g,
        calories, protein_g, carbs_g, fat_g, fiber_g.  Returns a default
        "Unknown" entry if the class is not found.
    """
    matches = nutrition_db[nutrition_db["food_class"] == food_class]
    if matches.empty:
        return {
            "food_name_display": food_class.replace("_", " ").title(),
            "serving_size": "N/A",
            "serving_weight_g": 0,
            "calories": 0,
            "protein_g": 0,
            "carbs_g": 0,
            "fat_g": 0,
            "fiber_g": 0,
        }
    row = matches.iloc[0]
    return row.to_dict()


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_food(
    model: keras.Model,
    image: Image.Image | np.ndarray,
    class_names: list[str],
    top_k: int = config.TOP_K,
) -> list[tuple[str, float]]:
    """
    Predict the food class of an image.

    Parameters
    ----------
    model : keras.Model
        Trained food classification model.
    image : PIL.Image.Image or np.ndarray
        The input image.
    class_names : list[str]
        Ordered list of class names matching model output indices.
    top_k : int
        Number of top predictions to return.

    Returns
    -------
    list[tuple[str, float]]
        List of ``(class_name, confidence)`` tuples sorted by confidence
        descending.
    """
    preprocessed = preprocess_single_image(image)
    predictions = model.predict(preprocessed, verbose=0)[0]

    top_indices = predictions.argsort()[-top_k:][::-1]
    results = [(class_names[i], float(predictions[i])) for i in top_indices]
    return results


def is_food_image(
    predictions: list[tuple[str, float]],
    threshold: float = config.CONFIDENCE_THRESHOLD,
) -> bool:
    """
    Determine whether the model is confident enough that the image is food.

    Parameters
    ----------
    predictions : list[tuple[str, float]]
        Output from :func:`predict_food`.
    threshold : float
        Minimum confidence for the top prediction.

    Returns
    -------
    bool
        ``True`` if the top prediction confidence exceeds the threshold.
    """
    if not predictions:
        return False
    return predictions[0][1] >= threshold


def predict_with_nutrition(
    model: keras.Model,
    image_path: str,
    class_names: list[str],
    nutrition_db: pd.DataFrame,
    top_k: int = config.TOP_K,
) -> dict:
    """
    Full prediction pipeline: classify the image and attach nutritional data.

    Parameters
    ----------
    model : keras.Model
        Trained model.
    image_path : str
        Path to the image file.
    class_names : list[str]
        Ordered class names.
    nutrition_db : pd.DataFrame
        Nutrition database.
    top_k : int
        Number of top predictions.

    Returns
    -------
    dict
        {
            "image_path": str,
            "is_food": bool,
            "predictions": [
                {
                    "rank": int,
                    "class_name": str,
                    "confidence": float,
                    "nutrition": { ... }
                }, ...
            ]
        }
    """
    image = Image.open(image_path).convert("RGB")
    top_predictions = predict_food(model, image, class_names, top_k=top_k)
    food_detected = is_food_image(top_predictions)

    prediction_details = []
    for rank, (cls_name, conf) in enumerate(top_predictions, start=1):
        nutrition = get_nutrition_info(cls_name, nutrition_db)
        prediction_details.append(
            {
                "rank": rank,
                "class_name": cls_name,
                "confidence": conf,
                "nutrition": nutrition,
            }
        )

    return {
        "image_path": image_path,
        "is_food": food_detected,
        "predictions": prediction_details,
    }
