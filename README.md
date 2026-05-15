# Fruit Classifier UI - Run Guide

This project serves the UI from `web/index.html` through FastAPI (`api.py`).

## Prerequisites

- Python 3.10+
- A virtual environment (recommended)
- Trained artifacts present in project root:
  - `yolov8n-cls.pt`
  - `recommendation_model.pkl`
  - `advanced_processed_data.csv`
  - `merged_data.csv`

## 1) Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2) Install dependencies

```powershell
pip install fastapi uvicorn[standard] numpy pandas pillow opencv-python torch ultralytics joblib python-multipart
```

## 3) Set environment variables (important)

`api.py` has a default `MODEL_PATH` that points outside this repo, so set it before running:

```powershell
$env:MODEL_PATH = "./yolov8n-cls.pt"
$env:RECOMMENDATION_MODEL_PATH = "./recommendation_model.pkl"
$env:RECOMMENDATION_FEATURES_PATH = "./advanced_processed_data.csv"
$env:RECOMMENDATION_SOURCE_PATH = "./merged_data.csv"
```

## 4) Start backend + UI server

Run from the project root:

```powershell
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

## 5) Open the UI

- Main UI: http://127.0.0.1:8000/
- Equivalent static path: http://127.0.0.1:8000/web/index.html
- Health check: http://127.0.0.1:8000/health

## How to use the UI

- Upload a fruit image and click **Classify Fruit**.
- Enter a numeric `user_id` and click **Get Recommendations**.

## Common issues

- `Model file not found`: verify `MODEL_PATH` points to an existing `.pt` file.
- `Recommendation model/features/source file not found`: verify the 3 recommendation env vars and file locations.
- `Please upload an image file`: ensure the uploaded file is a valid image type.