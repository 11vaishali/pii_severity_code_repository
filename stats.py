"""
Significance tests reported in Section 6 (run after run.py).

Usage:  python stats.py
Reads results/metrics.csv and results/predictions.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

R = Path(__file__).parent / "results"
LABELS = ["None", "Low", "Medium", "High"]

m = pd.read_csv(R / "metrics.csv")
folds = m[m.split.str.match(r"cv\d")].pivot(index="split", columns="model", values="f1")
print("Per-fold macro F1:\n", folds[["LR", "RF_hybrid", "RF_TFIDF"]].round(4))
print("Folds where LR > RF_hybrid:", int((folds.LR > folds.RF_hybrid).sum()), "of 5")
print("Folds where RF_hybrid > RF_TFIDF:", int((folds.RF_hybrid > folds.RF_TFIDF).sum()), "of 5")

# keep_default_na=False: otherwise the tier label "None" is read as missing
p = pd.read_csv(R / "predictions.csv", keep_default_na=False)
h = p[p.split == "holdout"]
by = {k: g.set_index("id").sort_index() for k, g in h.groupby("model")}
y = by["LR"].true.to_numpy()
pred = {k: by[k].pred.to_numpy() for k in ["LR", "RF_hybrid", "RF_TFIDF"]}

def macro_f1(t, q):
    return f1_score(t, q, labels=LABELS, average="macro", zero_division=0)

rng = np.random.default_rng(42)
diffs = {"macro F1, LR - RF_hybrid": [], "macro F1, RF_hybrid - RF_TFIDF": [], "accuracy, RF_hybrid - LR": []}
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    diffs["macro F1, LR - RF_hybrid"].append(macro_f1(y[i], pred["LR"][i]) - macro_f1(y[i], pred["RF_hybrid"][i]))
    diffs["macro F1, RF_hybrid - RF_TFIDF"].append(macro_f1(y[i], pred["RF_hybrid"][i]) - macro_f1(y[i], pred["RF_TFIDF"][i]))
    diffs["accuracy, RF_hybrid - LR"].append(accuracy_score(y[i], pred["RF_hybrid"][i]) - accuracy_score(y[i], pred["LR"][i]))
for name, d in diffs.items():
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{name}: mean {d.mean():.4f}, 95% bootstrap CI [{lo:.4f}, {hi:.4f}]")

a, b = pred["RF_hybrid"] == y, pred["LR"] == y
n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
print(f"Exact McNemar (RF_hybrid vs LR accuracy): {n01} vs {n10} discordant, p = {binomtest(n01, n01 + n10).pvalue:.3f}")
