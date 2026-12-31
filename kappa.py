"""Inter-annotator agreement: python kappa.py rater2.csv"""
import sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score

a = pd.read_csv("results/negation_annotations.csv")[["path", "label"]]
b = pd.read_csv(sys.argv[1])[["path", "label"]]
d = a.merge(b, on="path", suffixes=("_1", "_2"))
ok = d[d.label_1.isin(["preserved", "broken"]) & d.label_2.isin(["preserved", "broken"])]
print(f"compared {len(ok)} of {len(d)}")
print(f"raw agreement {(ok.label_1 == ok.label_2).mean():.1%}")
print(f"Cohen's kappa {cohen_kappa_score(ok.label_1, ok.label_2):.3f}")
print(pd.crosstab(ok.label_1, ok.label_2))
