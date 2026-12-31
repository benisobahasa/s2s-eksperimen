"""Javanese negation study: error rate and how well ASR confidence flags broken negations.
python analyze_negation.py"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

a = pd.read_csv("results/negation_annotations.csv")
d = a.merge(pd.read_csv("results/run4_javanese_clean.csv").drop(columns=["ref", "hyp"]), on="path")
e = d[d.label != "unlabeled"]
y = (e.label == "broken").astype(int).to_numpy()
n, k, u = len(y), int(y.sum()), len(d) - len(y)
print(f"labeled {n}, broken {k} ({k/n:.1%}), unlabeled {u}")
print(f"bounds including unlabeled: {k/len(d):.1%} to {(k+u)/len(d):.1%}")
rng = np.random.default_rng(0)
for col in ("mod_logprob", "mod_minword", "mod_claimprob"):
    s = -e[col].to_numpy()
    boot = []
    for _ in range(4000):
        i = rng.integers(0, n, n)
        if 0 < y[i].sum() < n:
            boot.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{col:14s} AUROC {roc_auc_score(y, s):.3f}  CI95 [{lo:.3f}, {hi:.3f}]")
half = y[np.argsort(-e.mod_logprob.to_numpy(), kind="stable")][: n // 2]
print(f"most confident half: {half.sum()} of {len(half)} broken ({half.mean():.1%})")
