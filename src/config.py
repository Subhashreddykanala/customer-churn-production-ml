"""Central configuration: paths, column groups and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

MODEL_PATH = ARTIFACT_DIR / "churn_pipeline.joblib"       # production artifact
BASELINE_PATH = ARTIFACT_DIR / "baseline_logreg.joblib"   # baseline artifact
REFERENCE_PATH = ARTIFACT_DIR / "reference_features.csv"  # training features for drift
METRICS_PATH = REPORT_DIR / "metrics.json"

RANDOM_STATE = 42
TARGET = "Churn"
ID_COL = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUM_FEATURES = ["SeniorCitizen"]  # already 0/1, passed through
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + BINARY_NUM_FEATURES + CATEGORICAL_FEATURES

# 70 / 15 / 15 stratified split (no timestamps in the dataset -> no temporal split)
TEST_SIZE = 0.15
VAL_SIZE = 0.15
