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


app = FastAPI(title="Sri Lanka YouTube Daily Views Estimator", lifespan=lifespan)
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
    """Creates the exact 12-feature contract the notebook pipelines train on."""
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
        reasons.append("Channel is under 6 months old (high early-stage daily view variance).")
    if data.total_videos < 15:
        reasons.append("Fewer than 15 uploads (limited historical upload cadence).")

    return {
        "is_ood": len(reasons) > 0,
        "reasons": reasons,
    }


def generate_mock_predictions(data: ChannelInput) -> Dict[str, int]:
    """
    Bypass predictor used when no .pkl models exist in models/.
    Generates realistic size-adjusted Daily Average Views (views/day).
    """
    if data.subscribers < 50_000:
        low, high = 400, 3_500
    elif data.subscribers <= 500_000:
        low, high = 3_500, 25_000
    else:
        low, high = 25_000, 180_000

    base = random.uniform(low, high)
    return {
        "Decision Tree (Baseline)": int(round(max(0.0, base * random.uniform(0.84, 1.16)))),
        "Random Forest (Bagging)": int(round(max(0.0, base * random.uniform(0.92, 1.08)))),
        "XGBoost (Boosting)": int(round(max(0.0, base * random.uniform(0.91, 1.09)))),
        "LightGBM (Boosting)": int(round(max(0.0, base * random.uniform(0.90, 1.10)))),
        "CatBoost (Boosting)": int(round(max(0.0, base * random.uniform(0.93, 1.07)))),
        "RF + ANN Hybrid (Stacking)": int(round(max(0.0, base * random.uniform(0.95, 1.05)))),
    }


def get_model_categories() -> List[str]:
    """Extract trained category labels from a loaded pipeline (or TransformedTargetRegressor)."""
    for model in LOADED_MODELS.values():
        candidate = (
            getattr(model, "regressor_", None)
            or getattr(model, "regressor", None)
            or model
        )
        preprocessor = getattr(candidate, "named_steps", {}).get("preprocessor")
        for _, transformer, cols in getattr(preprocessor, "transformers_", []):
            if "category" in cols:
                ohe = getattr(transformer, "named_steps", {}).get("onehot", transformer)
                cats = getattr(ohe, "categories_", None)
                if cats and len(cats[0]) > 0:
                    return sorted(str(c) for c in cats[0])
    return DEFAULT_CATEGORIES


# ---------- Routes ----------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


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

    # Fallback dashboard metrics until the notebook exports models/metrics.json
    return {
        "mode": "LIVE (.pkl)" if LOADED_MODELS else "MOCK BYPASS",
        "loaded_models": list(LOADED_MODELS.keys()),
        "categories": get_model_categories(),
        "metrics": [
            {"model": "Decision Tree (Baseline)", "r2": 0.58, "rmse": 45200, "mae": 15100, "type": "Single Tree"},
            {"model": "Random Forest (Bagging)", "r2": 0.63, "rmse": 41400, "mae": 14500, "type": "Bagging"},
            {"model": "XGBoost (Boosting)", "r2": 0.62, "rmse": 42100, "mae": 14700, "type": "Boosting"},
            {"model": "LightGBM (Boosting)", "r2": 0.61, "rmse": 42800, "mae": 14800, "type": "Boosting"},
            {"model": "CatBoost (Boosting)", "r2": 0.64, "rmse": 40300, "mae": 14300, "type": "Boosting"},
            {"model": "RF + ANN Hybrid (Stacking)", "r2": 0.65, "rmse": 39100, "mae": 14050, "type": "Stacking Hybrid"},
        ],
        "meta_weights": {"Random Forest": 0.64, "ANN (MLPRegressor)": 0.36},
        "feature_importance": [
            {"feature": "log_views", "importance": 0.31},
            {"feature": "log_subscribers", "importance": 0.22},
            {"feature": "views_per_video", "importance": 0.16},
            {"feature": "videos_per_month", "importance": 0.13},
            {"feature": "channel_age_months", "importance": 0.10},
            {"feature": "category", "importance": 0.08},
        ],
        "eda_categories": [
            {"category": "News & Current Events", "median_daily_views": 48500, "channels": 38},
            {"category": "Entertainment", "median_daily_views": 31200, "channels": 71},
            {"category": "Music", "median_daily_views": 26400, "channels": 153},
            {"category": "Comedy", "median_daily_views": 18900, "channels": 28},
            {"category": "Food & Cooking", "median_daily_views": 14600, "channels": 42},
            {"category": "Gaming", "median_daily_views": 12800, "channels": 52},
            {"category": "Education", "median_daily_views": 9400, "channels": 73},
            {"category": "Technology", "median_daily_views": 7800, "channels": 65},
            {"category": "Vlogs & Daily Life", "median_daily_views": 11200, "channels": 49},
            {"category": "Beauty & Makeup", "median_daily_views": 6300, "channels": 17},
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
async def predict_daily_views(data: ChannelInput):
    df = build_feature_dataframe(data)
    ood = check_ood_bias(data)

    predictions: Dict[str, int] = {}
    used_mode = "LIVE (.pkl)" if LOADED_MODELS else "MOCK BYPASS"

    if LOADED_MODELS:
        for label, model in LOADED_MODELS.items():
            pred = float(model.predict(df)[0])
            predictions[label] = int(round(max(0.0, pred)))
    else:
        predictions = generate_mock_predictions(data)

    # Highlight the hybrid prediction as the primary ensemble output
    primary_pred = predictions.get(
        "RF + ANN Hybrid (Stacking)",
        int(round(float(np.mean(list(predictions.values()))))),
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
