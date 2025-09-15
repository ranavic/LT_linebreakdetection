# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from data_prep import compute_features

MODEL_ARTIFACT = "models/fault_detector_v1.pkl"
artifact = joblib.load(MODEL_ARTIFACT)
model = artifact['model']; FEATURES = artifact['features']

app = FastAPI()

class Telemetry(BaseModel):
    timestamp: str
    feeder_id: str
    v_a: float; v_b: float; v_c: float
    i_a: float; i_b: float; i_c: float
    load_kw: float = 0.0
    last_gasp_flag: int = 0

@app.post("/predict")
def predict_single(t: Telemetry):
    row = pd.DataFrame([t.dict()])
    df = compute_features(row)
    X = df[FEATURES].fillna(0)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0,1] if hasattr(model, "predict_proba") else None
    return {"feeder_id": t.feeder_id, "fault": int(pred), "prob_fault": float(prob) if prob is not None else None}

@app.post("/predict_batch")
def predict_batch(rows: list[Telemetry]):
    df = pd.DataFrame([r.dict() for r in rows])
    df = compute_features(df)
    X = df[FEATURES].fillna(0)
    preds = model.predict(X).astype(int).tolist()
    probs = model.predict_proba(X)[:,1].tolist() if hasattr(model, "predict_proba") else None
    out = []
    for i, row in df.iterrows():
        out.append({"feeder_id": row.get('feeder_id'), "fault": int(preds[i]), "prob_fault": float(probs[i]) if probs else None})
    return {"predictions": out}
