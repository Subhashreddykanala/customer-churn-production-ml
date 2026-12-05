"""FastAPI inference service.   Run:  uvicorn src.serving.app:app --port 8000"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src import config as C
from src.data_pipeline import prepare_inference_frame
from src.serving.schemas import (BatchRequest, BatchResponse, Customer, HealthResponse,
                                 PredictResponse, Prediction)

log = logging.getLogger("churn-api")
STATE: dict = {}


def load_model(path=C.MODEL_PATH):
    bundle = joblib.load(path)
    STATE.update(pipeline=bundle["pipeline"], threshold=float(bundle["threshold"]), name=bundle["name"])
    log.info("Loaded model %s (threshold=%.3f)", bundle["name"], STATE["threshold"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()                      # load once at startup, not per request
    yield
    STATE.clear()


app = FastAPI(title="Customer Churn Prediction API", version="1.0.0", lifespan=lifespan)


def _risk(p: float, thr: float) -> str:
    return "high" if p >= thr else ("medium" if p >= 0.5 * thr else "low")


def _score(customers):
    if "pipeline" not in STATE:
        raise HTTPException(status_code=503, detail="Model not loaded")
    frame = prepare_inference_frame(pd.DataFrame([c.model_dump() for c in customers]))
    try:
        proba = STATE["pipeline"].predict_proba(frame)[:, 1]
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("Inference failure")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")
    thr = STATE["threshold"]
    return [Prediction(customerID=c.customerID, churn_probability=round(float(p), 4),
                       churn_prediction=int(p >= thr), risk_level=_risk(float(p), thr))
            for c, p in zip(customers, proba)]


@app.get("/health", response_model=HealthResponse)
def health():
    loaded = "pipeline" in STATE
    return HealthResponse(status="ok" if loaded else "unavailable", model_loaded=loaded,
                          model_name=STATE.get("name"), threshold=STATE.get("threshold"))


@app.post("/predict", response_model=PredictResponse)
def predict(customer: Customer):
    pred = _score([customer])[0]
    return PredictResponse(**pred.model_dump(), threshold=STATE["threshold"], model_name=STATE["name"])


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    preds = _score(req.customers)
    return BatchResponse(threshold=STATE["threshold"], model_name=STATE["name"], n=len(preds), predictions=preds)
