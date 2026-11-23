from contextlib import asynccontextmanager
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Expected model filenames exported from the training notebook
MODEL_FILES = {
    "Decision Tree (Baseline)": "dt_model.pkl",
    "Random Forest (Bagging)": "rf_model.pkl",
    "XGBoost (Boosting)": "xgb_model.pkl",
    "LightGBM (Boosting)": "lgbm_model.pkl",
    "CatBoost (Boosting)": "catboost_model.pkl",
    "RF + ANN Hybrid (Stacking)": "rf_ann_hybrid.pkl",
}

DEFAULT_CATEGORIES: List[str] = [
    "Animation",
    "Autos & Vehicles",
    "Beauty & Makeup",
    "Business & Entrepreneurship",
    "Comedy",
    "DIY & Home Improvement",
    "Education",
    "Entertainment",
    "Food & Cooking",
    "Gaming",
    "Health & Wellness",
    "Lifestyle Influencers & Creators",
    "Movies & Film",
    "Music",
    "Nature & Environment",
    "News & Current Events",
    "Other",
    "Pets & Animals",
    "Religion & Spirituality",
    "Sports",
    "Technology",
    "Travel",
    "Vlogs & Daily Life",
]

LOADED_MODELS: Dict[str, Any] = {}


def load_models() -> None:
    """Load any available .pkl models from the models/ directory."""
    LOADED_MODELS.clear()
    for label, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if path.exists():
            try:
                LOADED_MODELS[label] = joblib.load(path)
                print(f"[LOADED] {label} <- {path}")
            except Exception as e:
                print(f"[ERROR] Failed loading {path}: {e}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_models()
    if not LOADED_MODELS:
        print("[INFO] No .pkl files found in models/. Running in MOCK BYPASS mode.")
    yield


app = FastAPI(title="Sri Lanka YouTube Ensemble Intelligence", lifespan=lifespan)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ---------- Request Schema ----------
class ChannelInput(BaseModel):
    category: str = Field(..., examples=["Food & Cooking"])
    subscribers: int = Field(..., ge=1, examples=[250000])
    total_views: int = Field(..., ge=1, examples=[35000000])
    total_videos: int = Field(..., ge=1, examples=[450])
    channel_age_months: float = Field(..., ge=1.0, examples=[48.0])


# ---------- Feature Engineering & OOD Bias Check ----------
def build_feature_dataframe(data: ChannelInput) -> pd.DataFrame:
    """Creates the exact engineered features your notebook models should train on."""
    views_per_video = data.total_views / max(data.total_videos, 1)
    views_per_subscriber = data.total_views / max(data.subscribers, 1)
    videos_per_month = data.total_videos / max(data.channel_age_months, 1.0)
    subscribers_per_video = data.subscribers / max(data.total_videos, 1)

    row = {
        "Subscribers": data.subscribers,
        "Views": data.total_views,
        "Videos": data.total_videos,
        "channel_age_months": data.channel_age_months,
        "views_per_video": views_per_video,
        "views_per_subscriber": views_per_subscriber,
        "videos_per_month": videos_per_month,
        "subscribers_per_video": subscribers_per_video,
        "log_subscribers": math.log1p(data.subscribers),
        "log_views": math.log1p(data.total_views),
        "log_videos": math.log1p(data.total_videos),
        "category": data.category,
    }
    return pd.DataFrame([row])


def check_ood_bias(data: ChannelInput) -> Dict[str, Any]:
    """Flags channels outside the typical SocialBlade Sri Lanka top-channel range."""
    reasons = []
    if data.subscribers < 15000:
        reasons.append("Subscribers below 15K (training data skews toward established channels).")
    if data.channel_age_months < 6:
        reasons.append("Channel is under 6 months old (high early-stage engagement variance).")
    if data.total_videos < 15:
        reasons.append("Fewer than 15 uploads (limited historical upload cadence).")

    return {
        "is_ood": len(reasons) > 0,
        "reasons": reasons,
    }


def generate_mock_predictions(data: ChannelInput) -> Dict[str, float]:
    """
    Bypass predictor used until .pkl models are trained.
    Generates realistic random Engagement Rate (%) across different size brackets.
    """
    # Smaller/niche channels typically show higher engagement than mega broadcasters
    if data.subscribers < 50_000:
        low, high = 3.8, 8.2
    elif data.subscribers < 500_000:
        low, high = 2.2, 5.4
    else:
        low, high = 0.9, 3.1

    base = random.uniform(low, high)
    return {
        "Random Forest (Bagging)": round(max(0.2, base + random.uniform(-0.35, 0.35)), 2),
        "XGBoost (Boosting)": round(max(0.2, base + random.uniform(-0.28, 0.28)), 2),
        "LightGBM (Boosting)": round(max(0.2, base + random.uniform(-0.30, 0.30)), 2),
        "CatBoost (Boosting)": round(max(0.2, base + random.uniform(-0.22, 0.22)), 2),
        "RF + ANN Hybrid (Stacking)": round(max(0.2, base + random.uniform(-0.15, 0.15)), 2),
    }


# ---------- Routes ----------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


def get_model_categories() -> List[str]:
    """Extract trained category labels from a loaded pipeline's OneHotEncoder if available."""
    for model in LOADED_MODELS.values():
        preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
        for _, transformer, cols in getattr(preprocessor, "transformers_", []):
            if "category" in cols:
                ohe = getattr(transformer, "named_steps", {}).get("onehot", transformer)
                cats = getattr(ohe, "categories_", None)
                if cats and len(cats[0]) > 0:
                    return sorted(str(c) for c in cats[0])
    return DEFAULT_CATEGORIES


@app.get("/api/overview")
async def get_overview():
    """Returns model status, benchmark metrics, meta-weights, categories, and EDA summaries."""
    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        return {
            "mode": "LIVE (.pkl)" if LOADED_MODELS else "MOCK BYPASS",
            "loaded_models": list(LOADED_MODELS.keys()),
            **saved,
            "categories": saved.get("categories") or get_model_categories(),
        }

    # Placeholder dashboard metrics until your notebook exports models/metrics.json
    return {
        "mode": "LIVE (.pkl)" if LOADED_MODELS else "MOCK BYPASS",
        "loaded_models": list(LOADED_MODELS.keys()),
        "categories": get_model_categories(),
        "metrics": [
            {"model": "Random Forest (Bagging)", "r2": 0.74, "rmse": 0.92, "mae": 0.68, "type": "Bagging"},
            {"model": "XGBoost (Boosting)", "r2": 0.79, "rmse": 0.81, "mae": 0.59, "type": "Boosting"},
            {"model": "LightGBM (Boosting)", "r2": 0.78, "rmse": 0.83, "mae": 0.61, "type": "Boosting"},
            {"model": "CatBoost (Boosting)", "r2": 0.81, "rmse": 0.77, "mae": 0.55, "type": "Boosting"},
            {"model": "RF + ANN Hybrid (Stacking)", "r2": 0.84, "rmse": 0.71, "mae": 0.51, "type": "Stacking Hybrid"},
        ],
        "meta_weights": {"Random Forest": 0.61, "ANN (MLPRegressor)": 0.39},
        "feature_importance": [
            {"feature": "views_per_subscriber", "importance": 0.29},
            {"feature": "videos_per_month", "importance": 0.21},
            {"feature": "views_per_video", "importance": 0.17},
            {"feature": "log_subscribers", "importance": 0.14},
            {"feature": "channel_age_months", "importance": 0.11},
            {"feature": "category", "importance": 0.08},
        ],
        "eda_categories": [
            {"category": "Food & Cooking", "avg_engagement": 4.6, "channels": 42},
            {"category": "DIY & Home Improvement", "avg_engagement": 3.9, "channels": 28},
            {"category": "Entertainment & Comedy", "avg_engagement": 5.1, "channels": 55},
            {"category": "Education & Tuition", "avg_engagement": 4.2, "channels": 34},
            {"category": "Tech & Reviews", "avg_engagement": 3.4, "channels": 23},
            {"category": "News & Media", "avg_engagement": 1.3, "channels": 31},
            {"category": "Beauty & Makeup", "avg_engagement": 3.7, "channels": 19},
        ],
    }


@app.post("/api/reload")
async def reload_models():
    """Reloads .pkl models from models/ without restarting the server."""
    load_models()
    return {
        "mode": "LIVE (.pkl)" if LOADED_MODELS else "MOCK BYPASS",
        "loaded_models": list(LOADED_MODELS.keys()),
    }


@app.post("/api/predict")
async def predict_engagement(data: ChannelInput):
    df = build_feature_dataframe(data)
    ood = check_ood_bias(data)

    predictions: Dict[str, float] = {}
    used_mode = "LIVE (.pkl)" if LOADED_MODELS else "MOCK BYPASS"

    if LOADED_MODELS:
        for label, model in LOADED_MODELS.items():
            pred = float(model.predict(df)[0])
            predictions[label] = round(max(0.0, pred), 2)
    else:
        predictions = generate_mock_predictions(data)

    # Highlight the hybrid prediction as the primary ensemble output
    primary_pred = predictions.get(
        "RF + ANN Hybrid (Stacking)",
        round(float(np.mean(list(predictions.values()))), 2),
    )

    return {
        "mode": used_mode,
        "primary_prediction": primary_pred,
        "predictions": predictions,
        "engineered_features": {
            "views_per_video": round(float(df["views_per_video"].iloc[0]), 1),
            "views_per_subscriber": round(float(df["views_per_subscriber"].iloc[0]), 2),
            "videos_per_month": round(float(df["videos_per_month"].iloc[0]), 2),
            "subscribers_per_video": round(float(df["subscribers_per_video"].iloc[0]), 1),
        },
        "ood_warning": ood,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
