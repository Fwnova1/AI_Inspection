import base64
import io
import os
from pathlib import Path
from typing import Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "C:/Users/admin/Desktop/Asd_project/runs/classify/train4/weights/best.pt",
)
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
RECOMMENDATION_MODEL_PATH = os.getenv("RECOMMENDATION_MODEL_PATH", "recommendation_model.pkl")
RECOMMENDATION_FEATURES_PATH = os.getenv("RECOMMENDATION_FEATURES_PATH", "advanced_processed_data.csv")
RECOMMENDATION_SOURCE_PATH = os.getenv("RECOMMENDATION_SOURCE_PATH", "merged_data.csv")
RECOMMENDATION_FEATURE_COLUMNS = [
    "avg_cart_position",
    "avg_days_between_orders",
    "product_popularity",
    "user_total_orders",
]

app = FastAPI(title="Fruit Classifier API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model: YOLO | None = None
_recommendation_model = None
_recommendation_features: pd.DataFrame | None = None
_product_lookup: pd.DataFrame | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        model_file = Path(MODEL_PATH)
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        _model = YOLO(str(model_file))
    return _model


def get_recommendation_assets():
    global _recommendation_model, _recommendation_features, _product_lookup

    if _recommendation_model is None:
        model_file = Path(RECOMMENDATION_MODEL_PATH)
        if not model_file.exists():
            raise FileNotFoundError(f"Recommendation model file not found: {model_file}")
        _recommendation_model = joblib.load(model_file)

    if _recommendation_features is None:
        features_file = Path(RECOMMENDATION_FEATURES_PATH)
        if not features_file.exists():
            raise FileNotFoundError(f"Recommendation features file not found: {features_file}")
        _recommendation_features = pd.read_csv(features_file)

    if _product_lookup is None:
        source_file = Path(RECOMMENDATION_SOURCE_PATH)
        if not source_file.exists():
            raise FileNotFoundError(f"Recommendation source file not found: {source_file}")
        raw = pd.read_csv(source_file, usecols=["product_id", "product_name"])
        _product_lookup = raw.drop_duplicates(subset=["product_id"]).reset_index(drop=True)

    return _recommendation_model, _recommendation_features, _product_lookup


class RecommendRequest(BaseModel):
    user_id: int
    top_k: int = 5


def get_last_conv_layer(module: torch.nn.Module) -> torch.nn.Module:
    last_conv = None
    for child in module.modules():
        if isinstance(child, torch.nn.Conv2d):
            last_conv = child
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM generation.")
    return last_conv


def preprocess(image: Image.Image, device: torch.device) -> Tuple[torch.Tensor, np.ndarray]:
    rgb = image.convert("RGB")
    resized = rgb.resize((IMAGE_SIZE, IMAGE_SIZE))
    image_np = np.array(resized)
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)
    return tensor, image_np


def compute_size_grade(image: Image.Image) -> str:
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    white_ratio = float(np.count_nonzero(thresh == 255)) / float(thresh.size)
    fruit_ratio = max(white_ratio, 1.0 - white_ratio)

    if fruit_ratio >= 0.45:
        return "A"
    if fruit_ratio >= 0.25:
        return "B"
    return "C"


def compute_color_grade(image: Image.Image) -> str:
    hsv = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2HSV)
    sat_mean = float(hsv[:, :, 1].mean())
    val_mean = float(hsv[:, :, 2].mean())

    if sat_mean >= 90 and val_mean >= 70:
        return "A"
    if sat_mean >= 60 and val_mean >= 45:
        return "B"
    return "C"


def compute_fruit_grade(label: str, size_grade: str, color_grade: str) -> str:
    label_lower = label.lower()
    if "rotten" in label_lower:
        return "C"

    score_map = {"A": 3, "B": 2, "C": 1}
    avg_score = (score_map[size_grade] + score_map[color_grade]) / 2.0
    if avg_score >= 2.5:
        return "A"
    if avg_score >= 1.75:
        return "B"
    return "C"


def generate_gradcam(model: YOLO, image: Image.Image, class_idx: int) -> str:
    net = model.model
    net.eval()
    device = next(net.parameters()).device
    for param in net.parameters():
        param.requires_grad_(True)

    input_tensor, image_np = preprocess(image, device)
    input_tensor = input_tensor.requires_grad_(True)

    activations = []
    gradients = []

    target_layer = get_last_conv_layer(net)

    def forward_hook(_module, _in, out):
        # Clone to avoid view/in-place autograd conflicts on some classifier heads.
        activations.append(out.clone())
        out.register_hook(lambda grad: gradients.append(grad.clone()))

    f_handle = target_layer.register_forward_hook(forward_hook)

    try:
        with torch.enable_grad():
            logits = net(input_tensor)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            if not isinstance(logits, torch.Tensor):
                raise RuntimeError("Classifier forward pass did not return a tensor.")
            if not logits.requires_grad:
                raise RuntimeError("Classifier logits are detached from gradient graph.")

            score = logits[:, class_idx].sum()
            net.zero_grad(set_to_none=True)
            score.backward()

        if not activations or not gradients:
            raise RuntimeError("Unable to compute Grad-CAM hooks.")

        activation = activations[0][0]
        gradient = gradients[0][0]

        weights = gradient.mean(dim=(1, 2), keepdim=True)
        cam = (weights * activation).sum(dim=0)
        cam = F.relu(cam)

        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = cv2.resize(cam, (image_np.shape[1], image_np.shape[0]))

        heatmap = np.uint8(255 * cam)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = (0.45 * heatmap + 0.55 * image_np).astype(np.uint8)

        buffer = io.BytesIO()
        Image.fromarray(overlay).save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    finally:
        f_handle.remove()


@app.get("/")
def home() -> FileResponse:
    return FileResponse("web/index.html")


@app.get("/health")
def health() -> dict:
    model = get_model()
    return {"status": "ok", "model": str(MODEL_PATH), "classes": model.names}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    model = get_model()

    results = model.predict(source=image, imgsz=IMAGE_SIZE, verbose=False)
    result = results[0]

    if result.probs is None:
        raise HTTPException(status_code=500, detail="Model did not return classification probabilities.")

    top1 = int(result.probs.top1)
    confidence = float(result.probs.top1conf.item())
    label = result.names[top1]
    size_grade = compute_size_grade(image)
    color_grade = compute_color_grade(image)
    fruit_grade = compute_fruit_grade(label, size_grade, color_grade)

    try:
        gradcam = generate_gradcam(model, image, top1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Grad-CAM generation failed: {exc}") from exc

    return {
        "label": label,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 2),
        "class_index": top1,
        "size_grade": size_grade,
        "color_grade": color_grade,
        "fruit_grade": fruit_grade,
        "gradcam": gradcam,
    }


@app.post("/recommend")
def recommend(request: RecommendRequest) -> dict:
    model, features_df, product_lookup = get_recommendation_assets()

    top_k = max(1, min(int(request.top_k), 20))
    user_rows = features_df[features_df["user_id"] == request.user_id].copy()

    if user_rows.empty:
        popular = (
            features_df[["product_id", "product_popularity"]]
            .drop_duplicates(subset=["product_id"])
            .sort_values("product_popularity", ascending=False)
            .head(top_k)
        )
        popular = popular.merge(product_lookup, on="product_id", how="left")
        items = [
            {
                "product_id": int(row.product_id),
                "product_name": row.product_name if pd.notna(row.product_name) else f"Product {int(row.product_id)}",
                "score": None,
                "reason": "popular_fallback",
            }
            for row in popular.itertuples(index=False)
        ]
        return {
            "user_id": request.user_id,
            "top_k": top_k,
            "used_fallback": True,
            "recommendations": items,
        }

    candidate_features = user_rows[RECOMMENDATION_FEATURE_COLUMNS].copy()
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(candidate_features)[:, 1]
    else:
        scores = model.predict(candidate_features)

    user_rows["score"] = scores
    ranked = user_rows.sort_values("score", ascending=False).head(top_k)
    ranked = ranked.merge(product_lookup, on="product_id", how="left")

    items = [
        {
            "product_id": int(row.product_id),
            "product_name": row.product_name if pd.notna(row.product_name) else f"Product {int(row.product_id)}",
            "score": round(float(row.score), 6),
            "reason": "model_score",
        }
        for row in ranked.itertuples(index=False)
    ]

    return {
        "user_id": request.user_id,
        "top_k": top_k,
        "used_fallback": False,
        "recommendations": items,
    }


app.mount("/web", StaticFiles(directory="web"), name="web")
