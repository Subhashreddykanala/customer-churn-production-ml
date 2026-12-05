import joblib
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data_pipeline import clean, load_raw, prepare_inference_frame, split_data
from src.evaluate import compute_metrics, tune_threshold


@pytest.fixture(scope="module")
def df():
    return clean(load_raw())


def test_clean_total_charges_numeric(df):
    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 11          # blank strings -> NaN
    assert set(df[C.TARGET].unique()) == {0, 1}


def test_split_is_stratified_disjoint_and_complete(df):
    Xtr, Xv, Xte, ytr, yv, yte = split_data(df)
    assert len(Xtr) + len(Xv) + len(Xte) == len(df)
    assert not (set(Xtr.index) & set(Xv.index)) and not (set(Xtr.index) & set(Xte.index)) \
        and not (set(Xv.index) & set(Xte.index))
    for y in (ytr, yv, yte):
        assert abs(y.mean() - df[C.TARGET].mean()) < 0.01


def test_no_target_or_id_in_features(df):
    assert C.TARGET not in C.FEATURES and C.ID_COL not in C.FEATURES


def test_artifact_predicts_valid_probabilities(df):
    bundle = joblib.load(C.MODEL_PATH)
    proba = bundle["pipeline"].predict_proba(df[C.FEATURES].head(100))[:, 1]
    assert proba.shape == (100,) and np.all((proba >= 0) & (proba <= 1))
    assert 0 < bundle["threshold"] < 1


def test_pipeline_handles_nan_and_unseen_category(df):
    bundle = joblib.load(C.MODEL_PATH)
    row = df[C.FEATURES].head(1).copy()
    row["TotalCharges"] = np.nan
    row["PaymentMethod"] = "Crypto"                     # unseen category must not crash
    assert np.isfinite(bundle["pipeline"].predict_proba(row)[0, 1])


def test_inference_frame_rejects_missing_columns(df):
    with pytest.raises(ValueError):
        prepare_inference_frame(df[C.FEATURES].drop(columns=["tenure"]))


def test_threshold_tuning_and_metrics():
    y = np.array([0, 0, 0, 1, 1, 1]); p = np.array([.1, .2, .6, .4, .7, .9])
    thr = tune_threshold(y, p)
    m = compute_metrics(y, p, thr)
    assert m["tp"] + m["fn"] == 3 and m["tn"] + m["fp"] == 3 and 0 <= m["f1"] <= 1


def test_model_beats_trivial_baseline_on_holdout(df):
    from sklearn.metrics import average_precision_score
    _, _, Xte, _, _, yte = split_data(df)
    bundle = joblib.load(C.MODEL_PATH)
    pr = average_precision_score(yte, bundle["pipeline"].predict_proba(Xte)[:, 1])
    assert pr > yte.mean() + 0.2                          # far above the no-skill PR-AUC (~0.265)


def test_batch_cli_roundtrip(tmp_path):
    from src.predict_batch import run
    out = run(C.ROOT / "data" / "sample_unseen.csv", tmp_path / "o.csv")
    assert len(out) == 200 and set(out.churn_prediction.unique()) <= {0, 1}
    assert (tmp_path / "o.csv").exists()
