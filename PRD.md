# Product Requirements Document (PRD)
## Food Calorie Image Classifier

### 1. Overview
A deep learning application that accepts food images as input and estimates the calorie content of the depicted food items. The system uses Convolutional Neural Networks (CNNs) to classify food types and map them to nutritional data, providing users with quick calorie estimates from photos.

### 2. Problem Statement
Tracking calorie intake is essential for health management, but manually logging food and looking up nutritional information is tedious and error-prone. Users often skip meals or estimate inaccurately. A tool that can estimate calories directly from a food photo would dramatically reduce friction in dietary tracking.

### 3. Goals & Objectives
- Classify food images into 50+ food categories with > 80% top-3 accuracy
- Map classified food items to calorie estimates using a nutritional database
- Provide a simple interface for uploading food photos and receiving calorie estimates
- Return results within 3 seconds per image
- Support common food types across multiple cuisines

### 4. Target Users
| User Type | Description |
|-----------|-------------|
| Health-Conscious Individuals | People tracking daily calorie intake for weight management |
| Fitness Enthusiasts | Athletes and gym-goers monitoring macronutrient intake |
| Dietitians/Nutritionists | Professionals who want a quick estimation tool for client consultations |
| Diabetic Patients | Individuals who need to monitor carbohydrate and calorie intake closely |

### 5. Tech Stack
- **Language:** Python 3.10+
- **Deep Learning:** TensorFlow / Keras
- **Computer Vision:** OpenCV (image preprocessing)
- **Pre-trained Models:** MobileNetV2 or ResNet50 (transfer learning)
- **Dataset:** Food-101 (101 food categories, 101,000 images)
- **Nutritional Data:** USDA FoodData Central API or static CSV
- **Frontend:** Streamlit or Flask
- **Deployment:** TensorFlow Lite (optional for mobile)

### 6. Features & Requirements

#### 6.1 MVP (Phase 1)
| ID | Feature | Priority | Description |
|----|---------|----------|-------------|
| F1 | Image Upload | P0 | User uploads a food photo (JPEG, PNG) via web interface |
| F2 | Food Classification | P0 | CNN classifies the image into one of 101 food categories |
| F3 | Calorie Estimation | P0 | Map classified food to average calorie count per standard serving |
| F4 | Top-3 Predictions | P0 | Show top 3 predicted food classes with confidence scores |
| F5 | Nutritional Breakdown | P1 | Display calories, protein, carbs, and fat for the predicted food |
| F6 | Image Preview | P1 | Show uploaded image alongside results |
| F7 | Camera Capture | P1 | Allow direct camera capture on mobile browsers |

#### 6.2 Phase 2
| ID | Feature | Priority | Description |
|----|---------|----------|-------------|
| F8 | Portion Size Estimation | P2 | Use depth estimation or reference objects to estimate portion size |
| F9 | Multi-Food Detection | P2 | Detect and classify multiple food items in a single image |
| F10 | Meal Logging | P2 | Save classified meals to a daily food diary |
| F11 | Custom Food Training | P2 | Allow users to correct predictions and improve model over time |
| F12 | Barcode Scanning | P2 | Scan packaged food barcodes for exact nutritional info |

### 7. Data Pipeline

```
Input Image
  → Resize to 224x224
  → Normalize pixel values (0-1)
  → Data Augmentation (training only):
      - Random horizontal flip
      - Random rotation (±15°)
      - Random zoom (±10%)
      - Color jitter
  → CNN Model (MobileNetV2 / ResNet50)
  → Softmax output (101 classes)
  → Top-3 predictions with confidence
  → Nutritional DB lookup
  → Output: food name, calories, macros
```

### 8. Model Architecture

```
Base Model: MobileNetV2 (pre-trained on ImageNet)
  → Global Average Pooling
  → Dropout (0.3)
  → Dense (256, ReLU)
  → Dropout (0.3)
  → Dense (101, Softmax)

Training:
  - Phase 1: Freeze base, train head (10 epochs, lr=1e-3)
  - Phase 2: Unfreeze top 30 layers, fine-tune (20 epochs, lr=1e-5)
  - Optimizer: Adam
  - Loss: Categorical Cross-Entropy
  - Batch Size: 32
```

### 9. Nutritional Database Schema

```
FoodNutrition:
  - food_class (str)  -- matches CNN output class
  - food_name_display (str)  -- human-readable name
  - serving_size (str)  -- e.g., "1 cup", "1 piece"
  - serving_weight_g (float)
  - calories (float)
  - protein_g (float)
  - carbs_g (float)
  - fat_g (float)
  - fiber_g (float)
  - source (str)  -- USDA, manual, etc.
```

### 10. Non-Functional Requirements
- Classification + calorie lookup must complete within 3 seconds
- Model file size should be < 100MB for web deployment (use MobileNetV2)
- Support JPEG, PNG, and WebP image formats
- Handle images from 100x100 to 4000x4000 pixels
- Gracefully handle non-food images (display "Food not recognized" message)

### 11. Success Metrics
- Top-1 accuracy > 70% on Food-101 test set
- Top-3 accuracy > 85% on Food-101 test set
- Calorie estimate within ±30% of actual for standard servings
- Image-to-result latency < 3 seconds
- Non-food image rejection rate > 90%

### 12. Risks & Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Low accuracy on similar foods (e.g., spaghetti vs linguine) | Medium | Group similar foods into broader categories |
| Portion size unknown from image | High | Clearly state estimates are for "standard serving"; Phase 2 adds portion estimation |
| Non-food images submitted | Medium | Add confidence threshold; reject predictions below 50% confidence |
| Model too large for web deployment | Medium | Use MobileNetV2 (14MB) instead of ResNet50 (98MB) |
| Cultural food bias in training data | Medium | Augment Food-101 with additional datasets for underrepresented cuisines |

### 13. Timeline
| Phase | Duration | Deliverables |
|-------|----------|--------------|
| Phase 1 (MVP) | 4 weeks | Trained CNN + web interface with calorie estimation |
| Phase 2 | 4 weeks | Multi-food detection, portion estimation, meal logging |
| Phase 3 | Ongoing | Model improvements, new food categories, mobile optimization |
