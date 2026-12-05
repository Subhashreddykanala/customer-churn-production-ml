# Customer Churn Prediction - Production ML System

**BITS Pilani WILP - ML Model Engineering Assignment**
Author: Kanala Subhash Chandra Sekhara Reddy (2025em1200303)

End-to-end churn prediction on the IBM Telco Customer Churn dataset (7,043 customers, 26.5 % churn):
leakage-free pipeline -> baseline vs. advanced models -> threshold tuning -> Joblib artifact ->
FastAPI service -> batch CLI -> latency benchmarks -> drift monitoring -> tests.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.train                    # trains 3 models, writes artifacts/ + reports/metrics.json + figures
python -m pytest -q                    # 19 tests (data, model, API, CLI)
uvicorn src.serving.app:app --port 8000
python -m src.predict_batch --input data/sample_unseen.csv --output predictions.csv
python -m src.benchmark                # starts its own server on :8765, writes reports/benchmark.json
python -m src.drift_monitor --demo     # simulated drift scenarios -> reports/drift_report.json
python -m src.drift_monitor --current recent_production.csv
python -m src.bootstrap_ci             # paired bootstrap CIs on the test set
python reports/make_architecture.py && python reports/build_report.py   # regenerate the PDF report
```
Interactive API docs: http://localhost:8000/docs

## API
| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | liveness + model loaded / name / threshold |
| `/predict` | POST | score one customer -> probability, 0/1 decision, risk level |
| `/predict_batch` | POST | score up to 5,000 customers in one call |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
 "customerID":"7590-VHVEG","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,
 "PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No",
 "OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No",
 "Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
 "MonthlyCharges":29.85,"TotalCharges":29.85}'
```
Invalid payloads (unknown category, negative tenure, wrong types, missing fields) return HTTP 422.

## Design decisions
* **Split:** stratified 70/15/15. The dataset has no timestamps, so *no temporal validation was performed* (limitation).
* **Leakage control:** split first; imputation/scaling/one-hot live inside the sklearn `Pipeline`, fitted on train only;
  `customerID` dropped; threshold tuned on validation; test set used once for reporting and never for selection.
* **Imbalance:** `class_weight` (balanced) + validation-tuned decision threshold; metrics are PR-AUC / recall / F1, not accuracy.
* **Models:** Logistic Regression (baseline), Random Forest, HistGradientBoosting; each tuned by 5-fold CV random search
  (scoring = PR-AUC) on the training split. The production model is the advanced model with the best *validation* PR-AUC.
* **Artifact:** `artifacts/churn_pipeline.joblib` = dict(pipeline, threshold, name, features, sklearn_version, ...).
* **Note:** `data/sample_unseen.csv` is a 200-row random sample *of the same public file* for demonstrating the CLI;
  it overlaps training rows, so its predictions are not a performance estimate.
* Docker was not built or tested as part of this submission.

## Layout
```
src/config.py  data_pipeline.py  train.py  evaluate.py  predict_batch.py  benchmark.py  drift_monitor.py
src/serving/app.py  schemas.py      tests/test_model.py  test_api.py
artifacts/  data/  reports/(metrics.json, benchmark.json, drift_report.json, figures/)
```
