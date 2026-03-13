# Business Requirements Document (BRD)
## Food Calorie Image Classifier

### 1. Executive Summary
This project develops an AI-powered calorie estimation tool that analyzes food photographs to identify food items and provide nutritional information. Using Convolutional Neural Networks trained on the Food-101 dataset, the application enables users to simply photograph their meal and receive instant calorie and macronutrient estimates, significantly reducing the friction associated with dietary tracking.

### 2. Business Objectives
1. **Reduce Tracking Friction:** Cut the time to log a meal from 2-3 minutes (manual search and entry) to under 10 seconds (snap a photo).
2. **Improve Accuracy:** Provide calorie estimates based on visual classification rather than user memory, reducing common estimation errors.
3. **Promote Health Awareness:** Make calorie tracking accessible to non-technical users who find traditional apps cumbersome.
4. **Enable Integration:** Build a classification engine that can be integrated into existing health and fitness applications via API.

### 3. Business Problem
- 60% of people who start calorie tracking abandon it within 2 weeks due to the manual effort required.
- Manual food logging is error-prone: users underestimate calorie intake by 30-50% on average.
- Existing image-based solutions (e.g., Lose It!, CalorieMama) are either paid, proprietary, or limited in food variety.
- No open-source, self-hostable solution exists that combines food image classification with nutritional data lookup.

### 4. Stakeholders
| Stakeholder | Role | Interest |
|-------------|------|----------|
| Project Owner | Product Lead | Overall product vision and accuracy targets |
| ML Engineer | Developer | Model architecture, training, and optimization |
| Backend Developer | Developer | API, nutritional database, inference pipeline |
| Frontend Developer | Developer | Web/mobile interface for image upload and results |
| Health-Conscious Users | End User | Quick, accurate calorie estimates |
| Fitness App Partners | Integration Partner | API for embedding calorie estimation |

### 5. Scope

#### 5.1 In Scope
- Training a CNN model on the Food-101 dataset (101 categories, 101K images)
- Transfer learning from MobileNetV2 pre-trained on ImageNet
- Image preprocessing pipeline (resize, normalize, augment)
- Web interface for photo upload and result display
- Nutritional database mapping (food class to calories and macros)
- Top-3 prediction display with confidence scores
- Basic non-food image detection (confidence thresholding)

#### 5.2 Out of Scope
- Real-time video food detection
- Portion size estimation from images (Phase 2)
- Multi-food detection in single image (Phase 2)
- Integration with wearable devices or fitness trackers
- User accounts, authentication, or meal history (Phase 2)
- Dietary recommendations or meal planning
- Medical or clinical-grade nutritional analysis

### 6. Business Rules
1. All calorie estimates must be clearly labeled as approximate and for standard serving sizes.
2. If model confidence is below 50%, display "Unable to identify food" rather than a potentially incorrect estimate.
3. Nutritional data must be sourced from USDA FoodData Central or equivalent authoritative source.
4. The system must not store uploaded food images beyond the session (privacy requirement for MVP).
5. Predictions must always show top-3 results so users can select the correct food if the top prediction is wrong.
6. A disclaimer must be visible: "This tool provides estimates only and should not replace professional dietary advice."

### 7. Functional Requirements
| ID | Requirement | Acceptance Criteria |
|----|-------------|-------------------|
| BR-01 | User uploads food image | System accepts JPEG, PNG, WebP files up to 10MB |
| BR-02 | System classifies food | Top-1 accuracy > 70%, top-3 accuracy > 85% on Food-101 test set |
| BR-03 | Calorie estimate displayed | Calories shown per standard serving with serving size indicated |
| BR-04 | Macronutrient breakdown shown | Protein, carbs, fat displayed in grams alongside calories |
| BR-05 | Confidence scores shown | Each of top-3 predictions shows percentage confidence |
| BR-06 | Non-food images handled | Images with < 50% confidence show appropriate error message |
| BR-07 | Results returned quickly | End-to-end latency < 3 seconds from upload to display |

### 8. Non-Functional Requirements
| ID | Requirement | Target |
|----|-------------|--------|
| NFR-01 | Inference latency | < 3 seconds per image |
| NFR-02 | Model accuracy | Top-3 accuracy > 85% |
| NFR-03 | Model size | < 100MB (MobileNetV2 preferred) |
| NFR-04 | Image format support | JPEG, PNG, WebP |
| NFR-05 | Concurrent users | 20 simultaneous (MVP) |
| NFR-06 | Privacy | No image storage beyond session |

### 9. Assumptions
- Food-101 dataset provides sufficient variety for a useful MVP (101 categories cover common foods).
- Users will photograph single food items or simple plates (not complex multi-course meals) for MVP.
- Standard serving sizes provide a reasonable calorie estimate for most use cases.
- MobileNetV2 transfer learning will achieve target accuracy with available training data.
- Users have access to a device with a camera and modern web browser.

### 10. Constraints
- Dataset: Food-101 has Western food bias; accuracy may be lower for Asian, African, and other cuisines.
- Compute: Model training requires GPU access (Google Colab free tier sufficient for MVP).
- Budget: Open-source tools only; no paid APIs or cloud ML services.
- Timeline: MVP within 4 weeks.
- Team: 1-2 developers.
- Accuracy: Without portion estimation, calorie accuracy is limited to per-serving averages.

### 11. Dependencies
| Dependency | Type | Risk Level |
|------------|------|------------|
| Food-101 dataset | External | Low - well-established, freely available |
| TensorFlow / Keras | Technical | Low - stable, well-documented |
| USDA FoodData Central | External | Low - government-maintained |
| GPU for training | Infrastructure | Medium - requires Colab or cloud GPU |
| OpenCV | Technical | Low |

### 12. Cost-Benefit Analysis
| Item | Cost | Benefit |
|------|------|---------|
| Development (4 weeks) | Developer time | Novel AI-powered health tool |
| GPU training (Colab) | Free (Colab) or ~$5 (cloud GPU) | Model training |
| Cloud hosting | ~$20/month (GPU instance for inference) | Real-time predictions |
| Data storage | Minimal (model files + nutrition CSV) | No ongoing data costs |
| **Total Monthly** | **~$20/month** | **Instant calorie tracking for unlimited users** |

### 13. Success Criteria
- CNN model achieves > 70% top-1 and > 85% top-3 accuracy on Food-101 test set.
- Web interface is functional: upload image, receive prediction + calories within 3 seconds.
- Nutritional database covers all 101 food categories with calories and macros.
- At least 5 test users successfully use the tool and rate it "easy to use."
- System correctly rejects non-food images > 90% of the time.
- MVP is deployed and accessible within 4 weeks of project start.
