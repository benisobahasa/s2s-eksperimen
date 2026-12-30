"""Step 2: compare abstention gates.
  A = raw avg_logprob
  B = logistic regression on model features
  C = logistic regression on model + signal features
The hypothesis is supported if the 95% CI of AURC(C) - AURC(B) lies entirely below 0."""
import argparse
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COVERAGE = (0.5, 0.7, 0.9)


def predict(df, cols, unseen=False):
    p = np.full(len(df), np.nan)
    y, X = df.wrong.to_numpy(), df[cols].to_numpy()
    folds = list(GroupKFold(5).split(X, y, df.id))
    if unseen:   # test condition AND sentences are both unseen in training
        folds = [(tr[np.isin(tr, c_tr)], te[np.isin(te, c_te)])
                 for c_tr, c_te in LeaveOneGroupOut().split(X, y, df.cond)
                 for tr, te in folds]
    for tr, te in folds:
        if len(te) == 0:
            continue
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean(); continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def curve(wrong, risk):
    order = np.argsort(risk, kind="stable")
    return np.cumsum(wrong[order]) / np.arange(1, len(wrong) + 1)


def report(df, scores, title, n_boot=2000):
    y = df.wrong.to_numpy()
    print(f"\n== {title} == (error rate without abstention: {y.mean():.3f})")
    print("gate      AURC   " + "  ".join(f"risk@{int(c*100)}%" for c in COVERAGE))
    for name, s in scores.items():
        c = curve(y, s)
        print(f"{name:8s} {c.mean():.4f}  " +
              "  ".join(f"{c[max(int(k*len(y))-1, 0)]:8.3f}" for k in COVERAGE))
    groups = [g for g in df.groupby("id").indices.values()]
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):   # bootstrap over sentences, not rows
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(curve(y[idx], scores["C"][idx]).mean() - curve(y[idx], scores["B"][idx]).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    verdict = ("signal features HELP" if hi < 0 else
               "signal features HURT" if lo > 0 else "NOT demonstrated")
    print(f"AURC C-B, CI95: [{lo:.4f}, {hi:.4f}] -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="out/features.csv")
    df = pd.read_csv(ap.parse_args().csv, dtype={"id": str})
    if df.id.nunique() < 5 or df.wrong.nunique() < 2:
        raise SystemExit("Need >=5 sentences with both correct and wrong examples.")
    mod = [c for c in df if c.startswith("mod_")]
    sig = [c for c in df if c.startswith("sig_")]
    print(f"{df.id.nunique()} sentences, {len(df)} rows")
    print(df.groupby(["lang", "cond"]).wrong.mean().unstack(0).round(3))
    for unseen, title in ((False, "Seen conditions"), (True, "Unseen conditions (drift)")):
        scores = {"A": -df.mod_logprob.to_numpy(),
                  "B": predict(df, mod, unseen), "C": predict(df, mod + sig, unseen)}
        report(df, scores, title)


if __name__ == "__main__":
    main()
