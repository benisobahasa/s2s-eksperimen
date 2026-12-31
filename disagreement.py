"""Compare models, and test whether disagreement flags broken negation: python disagreement.py"""
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

NEG = {"ora", "dudu", "ojo", "aja", "durung", "boten", "mboten"}


def words(t):
    return re.findall(r"[^\W\d_]+", str(t).lower())


def negs(t):
    return Counter(w for w in words(t) if w in NEG)


def cer(a, b):
    a, b = " ".join(words(a)), " ".join(words(b))
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1] / max(len(a), 1)


LABELS = sys.argv[1] if len(sys.argv) > 1 else "results/negation_annotations.csv"
d = pd.read_csv(LABELS)
d = d.merge(pd.read_csv("results/run4_javanese_clean.csv")[["path", "mod_logprob"]], on="path")
others = {}
for f in sorted(Path("results").glob("model_*.csv")):
    name = f.stem[6:]
    d = d.merge(pd.read_csv(f).rename(columns={"hyp": name}), on="path")
    others[name] = name
if not others:
    raise SystemExit("Run second_models.py first.")

print("Exact negator recall against the reference (automatic proxy, not human labels)")
total = sum(sum(negs(t).values()) for t in d.ref)
for name, col in {"turbo": "hyp", **others}.items():
    kept = sum(sum((negs(r) & negs(h)).values()) for r, h in zip(d.ref, d[col]))
    print(f"  {name:11s} {kept}/{total} = {kept / total:.1%}")

e = d[d.label.isin(["preserved", "broken"])]
y = (e.label == "broken").astype(int).to_numpy()
base = -e.mod_logprob.to_numpy()
signals = {"confidence (baseline)": base}
for name in others:
    dis = np.array([cer(h, o) for h, o in zip(e.hyp, e[name])])   # primary
    mis = np.array([float(negs(h) != negs(o)) for h, o in zip(e.hyp, e[name])])
    signals[f"disagreement {name}"] = dis
    signals[f"negator mismatch {name}"] = mis
    signals[f"confidence + disagreement {name}"] = pd.Series(base).rank().to_numpy() + pd.Series(dis).rank().to_numpy()

rng = np.random.default_rng(0)
boots = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(4000)) if 0 < y[i].sum() < len(y)]
print(f"\nAUROC for broken turbo negation, n={len(y)}; difference is against confidence")
for name, s in signals.items():
    diff = [roc_auc_score(y[i], s[i]) - roc_auc_score(y[i], base[i]) for i in boots]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"  {name:36s} {roc_auc_score(y, s):.3f}  diff CI95 [{lo:+.3f}, {hi:+.3f}]")
