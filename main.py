from fastapi.responses import FileResponse
import os
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "accident_demand_model.pkl"
DATA_PATH = BASE_DIR / "historical_features.csv"

# Keep this compatible with the Base44 published app. CORS is not authentication.
app = FastAPI(title="MediBridge AI Prediction API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://predict-safe-roads.base44.app",
        "https://*.base44.app",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

FEATURES = [
    "Previous_Month_Count",
    "Last_3_Months_Avg",
    "Previous_Year_Count",
    "Historical_Avg",
    "Severe_Accident_Ratio",
]

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    raise RuntimeError(f"Could not load model at {MODEL_PATH}: {exc}") from exc

try:
    history = pd.read_csv(DATA_PATH)
except Exception as exc:
    raise RuntimeError(f"Could not load historical features at {DATA_PATH}: {exc}") from exc

required = {"District", "Year", "Month", *FEATURES}
missing = required - set(history.columns)
if missing:
    raise RuntimeError(f"Historical CSV is missing required columns: {sorted(missing)}")

history["District"] = history["District"].astype(str).str.strip()
history["Year"] = pd.to_numeric(history["Year"], errors="coerce")
history["Month"] = pd.to_numeric(history["Month"], errors="coerce")


class HistoricalPredictionRequest(BaseModel):
    district: str = Field(min_length=1)
    year: int = Field(ge=2019, le=2100)
    month: int = Field(ge=1, le=12)


class FeaturePredictionRequest(BaseModel):
    previous_month_count: float = Field(ge=0)
    last_3_months_avg: float = Field(ge=0)
    previous_year_count: float = Field(ge=0)
    historical_avg: float = Field(ge=0)
    severe_accident_ratio: float = Field(ge=0, le=1)


def make_prediction(values: dict):
    X = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    prediction = str(model.predict(X)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        probabilities = {
            str(label): round(float(prob), 4)
            for label, prob in zip(model.classes_, probs)
        }
    return {"predicted_demand": prediction, "class_probabilities": probabilities}


@app.get("/")
def root():
    return {"service": "MediBridge AI Prediction API", "status": "running", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "historical_rows": int(len(history)),
        "model_features": FEATURES,
        "model_classes": [str(x) for x in model.classes_],
    }


@app.get("/districts")
def districts():
    return {"districts": sorted(history["District"].dropna().unique().tolist())}


@app.post("/predict")
def predict_historical(request: HistoricalPredictionRequest):
    district = request.district.strip()
    rows = history[
        (history["District"].str.casefold() == district.casefold())
        & (history["Year"] == request.year)
        & (history["Month"] == request.month)
    ]
    if rows.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No historical feature row found for {district}, "
                f"{request.year}-{request.month:02d}. This endpoint only looks up "
                "months present in historical_features.csv; it does not forecast "
                "new future feature values."
            ),
        )
    row = rows.iloc[0]
    values = {name: float(row[name]) for name in FEATURES}
    result = make_prediction(values)
    return {
        "district": str(row["District"]),
        "year": request.year,
        "month": request.month,
        "prediction_type": "historical_feature_lookup",
        **result,
        "input_features": values,
        "note": "Classification from stored historical features; not a new future forecast.",
    }


@app.post("/predict/features")
def predict_from_features(request: FeaturePredictionRequest):
    values = {
        "Previous_Month_Count": request.previous_month_count,
        "Last_3_Months_Avg": request.last_3_months_avg,
        "Previous_Year_Count": request.previous_year_count,
        "Historical_Avg": request.historical_avg,
        "Severe_Accident_Ratio": request.severe_accident_ratio,
    }
    return {
        "prediction_type": "provided_features",
        **make_prediction(values),
        "input_features": values,
        "note": "Prediction uses the five feature values supplied in this request.",
    }
    from fastapi.responses import FileResponse

@app.get("/analytics")
def analytics_dashboard():
    return FileResponse(
        BASE_DIR / "analytics.html",
        media_type="text/html"
    )


@app.get("/analytics-data/{filename}")
def analytics_data(filename: str):
    allowed_files = {
        "regression_results.csv",
        "regression_predictions.csv",
        "district_clusters.csv",
        "cluster_summary.csv",
        "kmeans_results.csv",
        "pca_variance.csv",
        "pca_data.csv",
        "2025_predictions.csv"
    }

    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail="File not found")

    path = BASE_DIR / filename

    if not path.is_file():
        raise HTTPException(status_code=404, detail="Data unavailable")

    return FileResponse(path, media_type="text/csv")
