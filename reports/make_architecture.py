import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)

def arrow(ax, x1, y1, x2, y2, label=None, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333", ls=ls))
    if label: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=6.8, style="italic")

fig, ax = plt.subplots(figsize=(11, 5.4)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.4); ax.axis("off")
ax.text(0.1, 5.15, "OFFLINE  -  training & evaluation", fontsize=9, weight="bold", color="#1f4e79")
ax.text(0.1, 2.55, "ONLINE  -  serving & monitoring", fontsize=9, weight="bold", color="#7a3b00")
blue, green, orange, grey = "#dbe9f6", "#dff0d8", "#fde6cf", "#eeeeee"
y = 3.85
xs = [0.1, 2.3, 4.5, 6.7, 8.9]
labels = ["Raw CSV\n7,043 x 21", "Clean (stateless)\nTotalCharges->float\ndrop customerID", "Stratified split\n70 / 15 / 15", "sklearn Pipeline\nimpute+scale+OHE\n+ model", "5-fold CV search\nPR-AUC, 3 models"]
for x, t in zip(xs, labels): box(ax, x, y, 1.95, 1.05, t, blue)
for a, b in zip(xs[:-1], xs[1:]): arrow(ax, a + 1.95, y + .52, b, y + .52)
box(ax, 6.7, 2.85, 1.95, .75, "Threshold tuned on\nVALIDATION (max F1)", blue)
box(ax, 8.9, 2.85, 1.95, .75, "Held-out TEST\n(reported once)", blue)
arrow(ax, 9.87, y, 9.87, 3.6); arrow(ax, 7.7, y, 7.7, 3.6)
box(ax, 0.1, 1.55, 2.2, .85, "churn_pipeline.joblib\n(pipeline + threshold + meta)", grey)
arrow(ax, 9.87, 2.85, 1.2, 2.4, "serialize (Joblib)", ls="--")
box(ax, 2.9, 1.55, 2.2, .85, "FastAPI  /health\n/predict  /predict_batch\n(Pydantic validation)", green)
box(ax, 5.7, 1.55, 2.2, .85, "Benchmark\nlatency p50/p95/p99\nthroughput", orange)
box(ax, 0.1, 0.1, 2.2, .85, "Batch CLI\npredict_batch.py\n(unseen CSV -> CSV)", green)
box(ax, 2.9, 0.1, 2.0, .85, "reference_features.csv\n(train distribution)", grey)
box(ax, 5.7, 0.1, 2.2, .85, "Drift monitor\nPSI + KS + chi-square\nscore PSI", orange)
box(ax, 8.5, 0.1, 2.2, .85, "Decision policy\nOK / INVESTIGATE / RETRAIN\n(+ scheduled retrain)", "#f8d7da")
arrow(ax, 2.3, 1.97, 2.9, 1.97); arrow(ax, 5.1, 1.97, 5.7, 1.97)
arrow(ax, 1.2, 1.55, 1.2, .95, "loads")
arrow(ax, 4.9, .52, 5.7, .52, "ref")
arrow(ax, 4.6, 1.55, 6.3, .95, "live inputs", ls="--")
arrow(ax, 7.9, .52, 8.5, .52, "alerts")
arrow(ax, 9.6, .95, 9.87, 2.85, "retrain trigger -> re-run training", ls="--")
fig.tight_layout(); fig.savefig("reports/figures/architecture.png", dpi=170)
