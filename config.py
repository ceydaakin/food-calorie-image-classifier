"""
Configuration settings for the Food Calorie Image Classifier.
"""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "food_images")
NUTRITION_DB_PATH = os.path.join(BASE_DIR, "data", "nutrition_db.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "food_classifier.keras")
HISTORY_PLOT_PATH = os.path.join(BASE_DIR, "models", "training_history.png")
EVALUATION_DIR = os.path.join(BASE_DIR, "models", "evaluation")

# --- Image Settings ---
IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)

# --- Training Hyperparameters ---
BATCH_SIZE = 32
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 20
LEARNING_RATE_PHASE1 = 1e-3
LEARNING_RATE_PHASE2 = 1e-5

# --- Model Architecture ---
NUM_CLASSES = 101
UNFREEZE_LAYERS = 30
DROPOUT_RATE = 0.3
DENSE_UNITS = 256

# --- Prediction ---
CONFIDENCE_THRESHOLD = 0.5
TOP_K = 3

# --- Data Augmentation ---
ROTATION_RANGE = 30
WIDTH_SHIFT_RANGE = 0.2
HEIGHT_SHIFT_RANGE = 0.2
ZOOM_RANGE = 0.2
BRIGHTNESS_RANGE = (0.8, 1.2)
HORIZONTAL_FLIP = True
VALIDATION_SPLIT = 0.2

# --- Callbacks ---
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5

# --- Sample Dataset ---
SAMPLE_CLASSES = [
    "pizza", "sushi", "hamburger", "salad", "ice_cream",
    "steak", "pasta", "soup", "bread", "cake",
]
SAMPLE_IMAGES_PER_CLASS = 20
