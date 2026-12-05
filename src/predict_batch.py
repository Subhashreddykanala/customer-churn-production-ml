"""Batch prediction CLI for unseen CSV files.

Usage:
  python -m src.predict_batch --input new_customers.csv --output predictions.csv
  python -m src.predict_batch --input new.csv --output out.csv --threshold 0.5 --model artifacts/churn_pipeline.joblib
The input needs the 19 feature columns (customerID optional; Churn column ignored if present).
"""
from __future__ import annotations

import argparse
import sys
import time

import joblib
import pandas as pd

from src import config as C
from src.data_pipeline import prepare_inference_frame


def run(input_path, output_path, model_path=C.MODEL_PATH, threshold=None) -> pd.DataFrame:
    bundle = joblib.load(model_path)
    thr = float(bundle["threshold"] if threshold is None else threshold)
    raw = pd.read_csv(input_path)
    frame = prepare_inference_frame(raw)
    t0 = time.perf_counter()
    proba = bundle["pipeline"].predict_proba(frame)[:, 1]
    elapsed = time.perf_counter() - t0
    out = pd.DataFrame({"churn_probability": proba.round(4), "churn_prediction": (proba >= thr).astype(int)})
    if C.ID_COL in raw.columns:
        out.insert(0, C.ID_COL, raw[C.ID_COL].values)
    out.to_csv(output_path, index=False)
    print(f"Scored {len(out)} rows in {elapsed:.3f}s ({len(out)/max(elapsed,1e-9):,.0f} rows/s) | "
          f"model={bundle['name']} threshold={thr:.3f} | flagged as churn: {int(out.churn_prediction.sum())} "
          f"({out.churn_prediction.mean():.1%}) -> {output_path}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Batch churn prediction")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--threshold", type=float, default=None, help="override the tuned threshold")
    a = ap.parse_args(argv)
    try:
        run(a.input, a.output, a.model, a.threshold)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    main()
