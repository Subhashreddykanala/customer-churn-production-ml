"""Data / prediction drift monitoring: PSI + Kolmogorov-Smirnov (numeric), PSI + chi-square (categorical).

Usage:
  python -m src.drift_monitor --demo                       # simulate drift scenarios, write report
  python -m src.drift_monitor --current new_data.csv       # compare a real production batch to training reference

Thresholds (industry convention):  PSI < 0.10 stable | 0.10-0.25 moderate (investigate) | > 0.25 significant (act)
Retraining policy: RETRAIN if score-PSI > 0.25 or >= 3 features alert; INVESTIGATE if 1-2 features alert,
>= 3 warn, or score-PSI > 0.10; also retrain on a schedule and whenever labelled performance (recall/PR-AUC) drops.
KS: flagged when p < 0.01 AND statistic >= 0.10  (p alone is over-sensitive on large samples).
"""
from __future__ import annotations

import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src.data_pipeline import clean, load_raw, prepare_inference_frame, split_data

PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_P, KS_STAT = 0.01, 0.10
EPS = 1e-4


def psi_numeric(ref, cur, bins: int = 10) -> float:
    ref, cur = pd.Series(ref).dropna().values, pd.Series(cur).dropna().values
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref); c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur) -> float:
    cats = sorted(set(pd.Series(ref).astype(str)) | set(pd.Series(cur).astype(str)))
    r = pd.Series(ref).astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    c = pd.Series(cur).astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def status(psi: float) -> str:
    return "alert" if psi > PSI_ALERT else ("warn" if psi > PSI_WARN else "ok")


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in C.NUMERIC_FEATURES:
        ks = stats.ks_2samp(ref[col].dropna(), cur[col].dropna())
        p = psi_numeric(ref[col], cur[col])
        rows.append({"feature": col, "type": "numeric", "psi": p, "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "status": status(p),
                     "ks_flag": bool(ks.pvalue < KS_P and ks.statistic >= KS_STAT)})
    for col in C.BINARY_NUM_FEATURES + C.CATEGORICAL_FEATURES:
        p = psi_categorical(ref[col], cur[col])
        ct = pd.crosstab(pd.concat([ref[col], cur[col]]).astype(str).values,
                         np.r_[np.zeros(len(ref)), np.ones(len(cur))])
        chi_p = float(stats.chi2_contingency(ct)[1]) if ct.shape[0] > 1 else 1.0
        rows.append({"feature": col, "type": "categorical", "psi": p, "ks_stat": np.nan,
                     "ks_pvalue": chi_p, "status": status(p), "ks_flag": False})
    return pd.DataFrame(rows)


def retraining_decision(fd: pd.DataFrame, score_psi: float) -> dict:
    """Tiered policy: a single drifting feature is a reason to investigate, not to retrain.
    Retrain only when the model's own output distribution has shifted or drift is widespread."""
    n_alert, n_warn = int((fd.status == "alert").sum()), int((fd.status == "warn").sum())
    if score_psi > PSI_ALERT or n_alert >= 3:
        action = "RETRAIN: widespread / score drift - retrain on recent data, re-tune threshold, shadow-deploy"
    elif n_alert >= 1 or n_warn >= 3 or score_psi > PSI_WARN:
        action = "INVESTIGATE: localized drift - check upstream data / business change, schedule review"
    else:
        action = "OK: no action"
    return {"features_alert": n_alert, "features_warn": n_warn, "score_psi": round(score_psi, 4), "action": action}


def monitor(ref: pd.DataFrame, cur: pd.DataFrame, bundle) -> dict:
    pipe = bundle["pipeline"]
    ref_s, cur_s = pipe.predict_proba(ref[C.FEATURES])[:, 1], pipe.predict_proba(cur[C.FEATURES])[:, 1]
    sp = psi_numeric(ref_s, cur_s)
    fd = feature_drift(ref[C.FEATURES], cur[C.FEATURES])
    thr = bundle["threshold"]
    return {"feature_drift": fd, "score_psi": sp,
            "positive_rate_ref": float((ref_s >= thr).mean()), "positive_rate_cur": float((cur_s >= thr).mean()),
            "decision": retraining_decision(fd, sp)}


# --------------------------------------------------------------------------- simulation
def simulate(df: pd.DataFrame, kind: str, rng) -> pd.DataFrame:
    d = df.copy()
    if kind == "moderate":      # price rise + mix shift toward fibre
        d["MonthlyCharges"] = d["MonthlyCharges"] * 1.12
        d["TotalCharges"] = d["TotalCharges"] * 1.12
    elif kind == "severe":      # new acquisition campaign: young base, month-to-month, e-check, fibre, pricier
        d["tenure"] = np.clip((d["tenure"] * 0.4).round(), 0, None).astype(int)
        d["MonthlyCharges"] = d["MonthlyCharges"] * 1.25
        d["TotalCharges"] = d["tenure"] * d["MonthlyCharges"]
        m = rng.random(len(d))
        d.loc[m < 0.55, "Contract"] = "Month-to-month"
        d.loc[rng.random(len(d)) < 0.35, "PaymentMethod"] = "Electronic check"
        d.loc[rng.random(len(d)) < 0.30, "InternetService"] = "Fiber optic"
    return d


def plot_demo(results: dict, ref: pd.DataFrame, cur_sets: dict):
    names = list(results)
    feats = results[names[0]]["feature_drift"]["feature"].tolist()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    w = 0.27
    top = results["severe"]["feature_drift"].sort_values("psi", ascending=False).head(8)["feature"].tolist()
    for i, n in enumerate(names):
        fd = results[n]["feature_drift"].set_index("feature").loc[top, "psi"]
        ax[0].bar(np.arange(len(top)) + i * w, fd.values, w, label=n)
    ax[0].axhline(PSI_WARN, color="orange", ls="--", lw=1); ax[0].axhline(PSI_ALERT, color="red", ls="--", lw=1)
    ax[0].set_xticks(np.arange(len(top)) + w); ax[0].set_xticklabels(top, rotation=40, ha="right", fontsize=8)
    ax[0].set_ylabel("PSI"); ax[0].set_title("Feature PSI (top 8 under severe drift)"); ax[0].legend(fontsize=8)
    bins = np.linspace(0, 1, 30)
    pipe = JOBLIB["pipeline"]
    ax[1].hist(pipe.predict_proba(ref[C.FEATURES])[:, 1], bins, alpha=.5, density=True, label="reference")
    ax[1].hist(pipe.predict_proba(cur_sets["severe"][C.FEATURES])[:, 1], bins, alpha=.5, density=True, label="severe drift")
    ax[1].set_title("Predicted-probability distribution"); ax[1].set_xlabel("P(churn)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "drift.png", dpi=160); plt.close(fig)


JOBLIB = None


def main():
    global JOBLIB
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--current", help="CSV of recent production data (feature columns required)")
    a = ap.parse_args()
    JOBLIB = bundle = joblib.load(C.MODEL_PATH)
    ref = pd.read_csv(C.REFERENCE_PATH)
    for col in C.CATEGORICAL_FEATURES: ref[col] = ref[col].astype(str)
    out = {}
    if a.demo:
        df = clean(load_raw())
        _, _, X_te, _, _, _ = split_data(df)
        rng = np.random.default_rng(C.RANDOM_STATE)
        sets = {"no_drift (held-out test)": X_te, "moderate": simulate(X_te, "moderate", rng),
                "severe": simulate(X_te, "severe", rng)}
        results = {k: monitor(ref, v, bundle) for k, v in sets.items()}
        short = {"no_drift (held-out test)": "no_drift", "moderate": "moderate", "severe": "severe"}
        plot_demo({short[k]: v for k, v in results.items()}, ref, {short[k]: v for k, v in sets.items()})
        for k, r in results.items():
            fd = r["feature_drift"]
            print(f"\n=== {k} === decision: {r['decision']['action']}")
            print(f"score PSI={r['score_psi']:.4f} | positive rate ref={r['positive_rate_ref']:.3f} cur={r['positive_rate_cur']:.3f}")
            print(fd.sort_values("psi", ascending=False).head(6).round(4).to_string(index=False))
            out[k] = {"decision": r["decision"], "score_psi": r["score_psi"],
                      "positive_rate_ref": r["positive_rate_ref"], "positive_rate_cur": r["positive_rate_cur"],
                      "feature_drift": fd.replace({np.nan: None}).to_dict(orient="records")}
        (C.REPORT_DIR / "drift_report.json").write_text(json.dumps(out, indent=2))
    elif a.current:
        cur = prepare_inference_frame(pd.read_csv(a.current))
        r = monitor(ref, cur, bundle)
        print(r["feature_drift"].round(4).to_string(index=False)); print(r["decision"])
    else:
        ap.error("use --demo or --current FILE")


if __name__ == "__main__":
    main()
