# Food Calorie Image Classifier

Identify food items from photos and get instant calorie and macronutrient estimates. Built with MobileNetV2 transfer learning and a Streamlit web interface.

## Project Structure

```
food-calorie-image-classifier/
├── app.py                   # Streamlit web interface
├── config.py                # All configuration constants
├── model.py                 # MobileNetV2-based CNN definition
├── train.py                 # Two-phase training script
├── predict.py               # Prediction and nutrition lookup pipeline
├── evaluate.py              # Model evaluation (accuracy, confusion matrix)
├── preprocessing.py         # Image loading, augmentation, validation
├── requirements.txt         # Python dependencies
├── data/
│   ├── download_dataset.py  # Download Food-101 or create sample dataset
│   └── nutrition_db.csv     # Nutritional data for 100+ food items
├── BRD.md                   # Business Requirements Document
└── PRD.md                   # Product Requirements Document
```

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
# venv\Scripts\activate    # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate sample data (for testing)

Create a small mock dataset with 10 food categories and placeholder images:

```bash
python data/download_dataset.py --sample
```

To download the full Food-101 dataset (101 classes, ~5 GB) instead:

```bash
python data/download_dataset.py --full
```

### 4. Train the model

```bash
python train.py
```

Training runs in two phases:
- **Phase 1:** Classifier head only (base frozen), 10 epochs, lr=1e-3
- **Phase 2:** Fine-tune top 30 layers of MobileNetV2, 20 epochs, lr=1e-5

The trained model and class names are saved to `models/`.

### 5. Evaluate the model

```bash
python evaluate.py
```

Produces top-1/top-3 accuracy, a confusion matrix, and a classification report in `models/evaluation/`.

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

Open the URL shown in your terminal (usually http://localhost:8501). Upload or photograph a food item to get predictions and nutritional info.

## Configuration

All hyperparameters and paths live in `config.py`. Key settings:

| Parameter | Default | Description |
|---|---|---|
| `IMAGE_SIZE` | (224, 224) | Input resolution |
| `BATCH_SIZE` | 32 | Training batch size |
| `EPOCHS_PHASE1` | 10 | Frozen-base epochs |
| `EPOCHS_PHASE2` | 20 | Fine-tuning epochs |
| `LEARNING_RATE_PHASE1` | 1e-3 | Phase 1 learning rate |
| `LEARNING_RATE_PHASE2` | 1e-5 | Phase 2 learning rate |
| `NUM_CLASSES` | 101 | Number of food classes |
| `UNFREEZE_LAYERS` | 30 | Layers to unfreeze in Phase 2 |
| `DROPOUT_RATE` | 0.3 | Dropout probability |
| `DENSE_UNITS` | 256 | Hidden dense layer units |
| `CONFIDENCE_THRESHOLD` | 0.5 | Minimum confidence to accept a prediction |

## Notes

- The sample dataset uses random-pixel placeholder images and is only useful for verifying that the pipeline runs end-to-end. Train on the full Food-101 dataset for meaningful accuracy.
- Nutritional values in `data/nutrition_db.csv` are approximate and based on USDA reference data for standard serving sizes.
- The Streamlit app expects a trained model at the path specified in `config.MODEL_SAVE_PATH`. Run `python train.py` before launching the app.
