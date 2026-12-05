"""Train baseline + advanced models, tune threshold on validation, evaluate once on test.

Usage:  python -m src.train
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config as C
from src.data_pipeline import clean, load_raw, make_pipeline, split_data
from src.evaluate import compute_metrics, tune_threshold


def get_candidates():
    """name -> (pipeline, param distributions). class_weight handles the 73/27 imbalance."""
    lr = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced",
                                          solver="liblinear", random_state=C.RANDOM_STATE))
    rf = make_pipeline(RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                              random_state=C.RANDOM_STATE), scale_numeric=False)
    gb = make_pipeline(HistGradientBoostingClassifier(class_weight="balanced",
                                                      early_stopping=True,
                                                      random_state=C.RANDOM_STATE),
                       scale_numeric=False)
    return {
        "LogisticRegression": (lr, {"model__C": np.logspace(-3, 2, 20)}, 10),
        "RandomForest": (rf, {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [4, 6, 8, 12, None],
            "model__min_samples_leaf": [3, 5, 10, 20],
            "model__max_features": ["sqrt", 0.3, 0.5]}, 12),
        "HistGradientBoosting": (gb, {
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__max_iter": [150, 300, 500],
            "model__max_depth": [2, 3, 4, None],
            "model__min_samples_leaf": [20, 40, 80],
            "model__l2_regularization": [0.0, 1.0, 5.0]}, 12),
    }


def eda_figures(df: pd.DataFrame):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    df[C.TARGET].value_counts().sort_index().plot.bar(ax=ax[0], color=["#4c72b0", "#c44e52"])
    ax[0].set_xticklabels(["No churn", "Churn"], rotation=0); ax[0].set_title("Target distribution")
    (df.groupby("Contract")[C.TARGET].mean() * 100).plot.bar(ax=ax[1], color="#55a868")
    ax[1].set_ylabel("Churn rate (%)"); ax[1].set_title("Churn rate by contract"); ax[1].tick_params(axis="x", rotation=15)
    for lbl, g in df.groupby(C.TARGET):
        ax[2].hist(g["tenure"], bins=24, alpha=.6, label="Churn" if lbl else "No churn")
    ax[2].set_title("Tenure by churn"); ax[2].set_xlabel("tenure (months)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "eda.png", dpi=160); plt.close(fig)


def main():
    t0 = time.time()
    C.ARTIFACT_DIR.mkdir(exist_ok=True); C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    eda_figures(df)
    X_tr, X_val, X_te, y_tr, y_val, y_te = split_data(df)
    print(f"Split sizes  train={len(X_tr)} val={len(X_val)} test={len(X_te)} | "
          f"churn rate train={y_tr.mean():.4f} val={y_val.mean():.4f} test={y_te.mean():.4f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)
    results, fitted, val_proba, test_proba = {}, {}, {}, {}
    for name, (pipe, dist, n_iter) in get_candidates().items():
        print(f"\n== {name}: randomized search ({n_iter} iters x 5-fold CV, scoring=PR-AUC)")
        search = RandomizedSearchCV(pipe, dist, n_iter=n_iter, scoring="average_precision", cv=cv,
                                    random_state=C.RANDOM_STATE, n_jobs=1, refit=True)
        search.fit(X_tr, y_tr)                       # train split ONLY
        best = search.best_estimator_
        pv, pt = best.predict_proba(X_val)[:, 1], best.predict_proba(X_te)[:, 1]
        thr = tune_threshold(y_val, pv)              # threshold from VALIDATION only
        results[name] = {
            "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
            "cv_pr_auc": float(search.best_score_),
            "validation": compute_metrics(y_val, pv, thr),
            "test": compute_metrics(y_te, pt, thr),
        }
        fitted[name], val_proba[name], test_proba[name] = best, pv, pt
        print(f"   cv PR-AUC={search.best_score_:.4f}  val PR-AUC={results[name]['validation']['pr_auc']:.4f}"
              f"  thr={thr:.3f}  best={search.best_params_}")

    # model selection uses VALIDATION PR-AUC only (test set is never used to choose)
    baseline_name = "LogisticRegression"
    advanced = [n for n in results if n != baseline_name]
    selected = max(advanced, key=lambda n: results[n]["validation"]["pr_auc"])
    print(f"\nSelected production model (best validation PR-AUC among advanced models): {selected}")

    meta_common = {"features": C.FEATURES, "sklearn_version": sklearn.__version__,
                   "random_state": C.RANDOM_STATE, "trained_rows": int(len(X_tr))}
    joblib.dump({"pipeline": fitted[baseline_name], "threshold": results[baseline_name]["validation"]["threshold"],
                 "name": baseline_name, **meta_common}, C.BASELINE_PATH)
    joblib.dump({"pipeline": fitted[selected], "threshold": results[selected]["validation"]["threshold"],
                 "name": selected, "validation_metrics": results[selected]["validation"], **meta_common},
                C.MODEL_PATH)
    X_tr.to_csv(C.REFERENCE_PATH, index=False)       # reference distribution for drift monitoring

    # ---- figures -------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, p in test_proba.items():
        PrecisionRecallDisplay.from_predictions(y_te, p, ax=ax[0], name=n)
        RocCurveDisplay.from_predictions(y_te, p, ax=ax[1], name=n)
    ax[0].set_title("Precision-Recall (test)"); ax[1].set_title("ROC (test)")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "pr_roc_curves.png", dpi=160); plt.close(fig)

    thr_sel = results[selected]["validation"]["threshold"]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay.from_predictions(y_te, (test_proba[selected] >= thr_sel).astype(int), ax=ax,
                                            display_labels=["No churn", "Churn"], cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {selected} (test)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "confusion_matrix.png", dpi=160); plt.close(fig)

    pi = permutation_importance(fitted[selected], X_val, y_val, scoring="average_precision",
                                n_repeats=10, random_state=C.RANDOM_STATE, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=X_val.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    imp.plot.barh(ax=ax, color="#4c72b0"); ax.set_xlabel("Drop in PR-AUC when shuffled (validation)")
    ax.set_title("Permutation importance (top 10)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "feature_importance.png", dpi=160); plt.close(fig)

    out = {"split": {"train": len(X_tr), "validation": len(X_val), "test": len(X_te),
                     "churn_rate": {"train": float(y_tr.mean()), "validation": float(y_val.mean()),
                                    "test": float(y_te.mean())}},
           "baseline": baseline_name, "selected_model": selected, "models": results,
           "top_features_permutation": {k: float(v) for k, v in imp.iloc[::-1].items()},
           "train_seconds": round(time.time() - t0, 1)}
    C.METRICS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {C.MODEL_PATH.name}, {C.BASELINE_PATH.name}, metrics.json  ({out['train_seconds']}s)")
    print(json.dumps({n: results[n]["test"] for n in results}, indent=1))


if __name__ == "__main__":
    main()
