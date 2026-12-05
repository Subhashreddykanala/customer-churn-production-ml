"""Paired bootstrap on the held-out test set: 95% CIs for the selected model and its difference vs. baseline."""
import json
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from src import config as C
from src.data_pipeline import clean, load_raw, split_data

def main(B=2000):
    _, _, X_te, _, _, y_te = split_data(clean(load_raw()))
    prod, base = joblib.load(C.MODEL_PATH), joblib.load(C.BASELINE_PATH)
    pp, pb = prod["pipeline"].predict_proba(X_te)[:, 1], base["pipeline"].predict_proba(X_te)[:, 1]
    y = y_te.values; rng = np.random.default_rng(C.RANDOM_STATE); n = len(y)
    res = {"pr_auc": [], "roc_auc": [], "d_pr": [], "d_roc": []}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() in (0, n): continue
        a, b = average_precision_score(y[i], pp[i]), average_precision_score(y[i], pb[i])
        c, d = roc_auc_score(y[i], pp[i]), roc_auc_score(y[i], pb[i])
        res["pr_auc"].append(a); res["roc_auc"].append(c); res["d_pr"].append(a - b); res["d_roc"].append(c - d)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"B": B, "selected_pr_auc_ci95": ci(res["pr_auc"]), "selected_roc_auc_ci95": ci(res["roc_auc"]),
           "diff_vs_baseline_pr_auc_ci95": ci(res["d_pr"]), "diff_vs_baseline_roc_auc_ci95": ci(res["d_roc"])}
    (C.REPORT_DIR / "bootstrap_ci.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
