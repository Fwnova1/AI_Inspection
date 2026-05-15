# Fruit AI Project: Two-Model Summary

## 1. Project Overview
- This project contains **two ML models**:
- **Model 1:** Fruit Quality Classifier (image classification with YOLOv8-cls)
- **Model 2:** Product Recommendation Model (tabular classification with XGBoost)
- Business goal:
- Detect fruit condition (fresh/rotten) for quality inspection.
- Predict reorder probability to recommend products to users.

## 2. Model 1: Fruit Quality Classifier (YOLOv8-cls)

### 2.1 Dataset
- Dataset path: `dataset/`
- Train split: `dataset/train`
- Validation split: `dataset/val`
- Data format: folder-per-class image classification dataset
- Label source: class folder names (e.g., fresh/rotten fruit classes)

### 2.2 Training Setup
- Training script: `training.py`
- Base model: `yolov8n-cls.pt`
- Training config:
- Epochs: `15`
- Image size: `224`
- Batch size: `16`
- Device: `0` (GPU)
- Command:
```bash
python training.py
```
- Trained weights used in evaluation:
- `C:/Users/admin/Desktop/Asd_project/runs/classify/train4/weights/best.pt`

### 2.3 Evaluation Setup
- Evaluation script: `evaluation.py`
- Evaluation dataset: `dataset/val`
- Metrics:
- `classification_report` (precision, recall, F1-score)
- `confusion_matrix`
- Command:
```bash
python evaluation.py
```

### 2.4 API Inference Output (Current)
- Endpoint: `POST /predict` in `api.py`
- Returns:
- `label`
- `confidence`, `confidence_percent`
- `gradcam`
- `size_grade`, `color_grade`, `fruit_grade` (A/B/C grading logic)

## 3. Model 2: Recommendation Model (XGBoost)

### 3.1 Dataset
- Primary feature dataset(s):
- `processed_data.csv` (baseline)
- `advanced_processed_data.csv` (improved feature set)
- Product lookup source:
- `merged_data.csv` (`product_id`, `product_name`)
- Target column:
- `reordered`

### 3.2 Baseline Training (V1)
- Script: `train_recom.py`
- Feature columns:
- `purchase_count`
- `avg_cart_position`
- `avg_days_between_orders`
- Split:
- `train_test_split(test_size=0.2, random_state=42)`
- Model:
- `XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, eval_metric="logloss")`
- Evaluation:
- `classification_report(y_test, preds)`

### 3.3 Advanced Training (V2)
- Script: `recom_training_2.py`
- Feature columns:
- `avg_cart_position`
- `avg_days_between_orders`
- `product_popularity`
- `user_total_orders`
- Split:
- `train_test_split(test_size=0.2, random_state=42)`
- Model:
- `XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
  )`
- Output model:
- `recommendation_model1.pkl` (saved by V2 script)

### 3.4 Recommendation Inference API
- Endpoint: `POST /recommend` in `api.py`
- Input:
- `user_id`, `top_k`
- Behavior:
- For known user: score products with trained model and return top-K.
- For unknown user: fallback to most popular products.
- Output includes:
- `product_id`, `product_name`, `score`, `reason`

## 4. Unified Notebook for Demo
- Notebook file: `model_inspect_and_evaluate.ipynb`
- Includes:
- Dataset inspection for image and tabular datasets
- Printing training scripts for both model families
- Running evaluation flows for:
- YOLO image model
- Recommendation baseline setup
- Recommendation V2 setup

## 5. Suggested Slide Structure for Canva
- Slide 1: Title + Objective
- Slide 2: System Architecture (2-model pipeline)
- Slide 3: Model 1 Dataset + Training
- Slide 4: Model 1 Evaluation + Grad-CAM + Fruit Grade A/B/C logic
- Slide 5: Model 2 Dataset + Features (V1 vs V2)
- Slide 6: Model 2 Evaluation + Recommendation API behavior
- Slide 7: Key Results + Limitations + Next Steps

## 6. Copy-Ready Comparison Table
| Item | Model 1: Fruit Classifier | Model 2: Recommender |
|---|---|---|
| Input | Fruit image | User-product features |
| Algorithm | YOLOv8n-cls | XGBoost Classifier |
| Target | Class label (fresh/rotten class) | `reordered` (0/1) |
| Main Dataset | `dataset/train`, `dataset/val` | `processed_data.csv`, `advanced_processed_data.csv` |
| Eval Metrics | Classification report, confusion matrix | Classification report |
| Deployment Endpoint | `POST /predict` | `POST /recommend` |
| Explainability | Grad-CAM | Score-based ranking |

## 7. Notes for Final Presentation
- Add actual numeric metrics from your latest evaluation runs into Slides 4 and 6.
- Keep one consistent train/val/test protocol for fair model comparison over time.
- Consider adding:
- ROC-AUC / PR-AUC for recommendation model
- Per-class error examples for fruit classifier
