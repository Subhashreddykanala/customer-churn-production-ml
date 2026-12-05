import pytest
from fastapi.testclient import TestClient

from src.serving.app import app

GOOD = {"customerID": "T-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
        "TotalCharges": 29.85}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # runs lifespan -> loads model
        yield c


def test_health(client):
    r = client.get("/health"); j = r.json()
    assert r.status_code == 200 and j["status"] == "ok" and j["model_loaded"] is True


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD); j = r.json()
    assert r.status_code == 200
    assert 0 <= j["churn_probability"] <= 1 and j["churn_prediction"] in (0, 1)
    assert j["risk_level"] in {"low", "medium", "high"} and j["customerID"] == "T-1"


def test_predict_null_total_charges(client):
    r = client.post("/predict", json={**GOOD, "TotalCharges": None, "tenure": 0})
    assert r.status_code == 200


def test_high_risk_profile_scores_higher_than_loyal_profile(client):
    loyal = {**GOOD, "Contract": "Two year", "tenure": 70, "InternetService": "DSL", "MonthlyCharges": 50,
             "TotalCharges": 3500, "PaymentMethod": "Bank transfer (automatic)", "OnlineSecurity": "Yes",
             "TechSupport": "Yes"}
    risky = {**GOOD, "InternetService": "Fiber optic", "MonthlyCharges": 95, "TotalCharges": 95}
    assert client.post("/predict", json=risky).json()["churn_probability"] > \
           client.post("/predict", json=loyal).json()["churn_probability"]


@pytest.mark.parametrize("patch", [{"Contract": "Weekly"}, {"tenure": -3}, {"MonthlyCharges": "abc"},
                                   {"SeniorCitizen": 5}])
def test_invalid_payload_rejected(client, patch):
    assert client.post("/predict", json={**GOOD, **patch}).status_code == 422


def test_missing_field_rejected(client):
    bad = dict(GOOD); bad.pop("tenure")
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict_batch", json={"customers": [GOOD, {**GOOD, "customerID": "T-2"}]})
    assert r.status_code == 200 and r.json()["n"] == 2
    assert client.post("/predict_batch", json={"customers": []}).status_code == 422
