"""Langkah 2: bandingkan gate abstain.
  A = avg_logprob mentah
  B = regresi logistik, fitur model
  C = regresi logistik, fitur model + sinyal
Hipotesis didukung bila CI 95% dari AURC(C) - AURC(B) seluruhnya < 0."""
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
    if unseen:   # kondisi DAN kalimat uji tidak pernah dilihat saat latih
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
    print(f"\n== {title} == (tingkat salah tanpa abstain: {y.mean():.3f})")
    print("gate      AURC   " + "  ".join(f"risk@{int(c*100)}%" for c in COVERAGE))
    for name, s in scores.items():
        c = curve(y, s)
        print(f"{name:8s} {c.mean():.4f}  " +
              "  ".join(f"{c[max(int(k*len(y))-1, 0)]:8.3f}" for k in COVERAGE))
    groups = [g for g in df.groupby("id").indices.values()]
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):   # bootstrap per kalimat, bukan per baris
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(curve(y[idx], scores["C"][idx]).mean() - curve(y[idx], scores["B"][idx]).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    verdict = ("fitur sinyal MEMBANTU" if hi < 0 else
               "fitur sinyal MEMPERBURUK" if lo > 0 else "BELUM terbukti")
    print(f"AURC C-B, CI95: [{lo:.4f}, {hi:.4f}] -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="out/features.csv")
    df = pd.read_csv(ap.parse_args().csv, dtype={"id": str})
    if df.id.nunique() < 5 or df.wrong.nunique() < 2:
        raise SystemExit("Butuh >=5 kalimat dan ada contoh benar serta salah.")
    mod = [c for c in df if c.startswith("mod_")]
    sig = [c for c in df if c.startswith("sig_")]
    print(f"{df.id.nunique()} kalimat, {len(df)} baris")
    print(df.groupby(["lang", "cond"]).wrong.mean().unstack(0).round(3))
    for unseen, title in ((False, "Kondisi dikenal"), (True, "Kondisi baru (drift)")):
        scores = {"A": -df.mod_logprob.to_numpy(),
                  "B": predict(df, mod, unseen), "C": predict(df, mod + sig, unseen)}
        report(df, scores, title)


if __name__ == "__main__":
    main()
