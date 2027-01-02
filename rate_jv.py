"""python rate_jv.py form | analyze   (label files go in labels_jv/1, /2, /3)"""
import base64, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from confirm2 import PAGE, PART, SECOND, FEATURES


def form():
    d = pd.read_csv(FEATURES)[["path", "ref"]].merge(pd.read_csv(SECOND), on="path")
    for p, start in enumerate(range(0, len(d), PART), 1):
        data = [{"path": r.path, "ref": r.ref, "hyp": str(r.hyp), "q": ["neg"],
                 "audio": base64.b64encode((Path("data") / r.path).read_bytes()).decode()}
                for r in d.iloc[start:start + PART].itertuples()]
        html = PAGE.replace('KEY="c2-part-__P__"', 'KEY="jv-part-__P__"')
        html = html.replace("labels_part__P__", "jv_part__P__").replace("__P__", str(p))
        html = html.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
        Path(f"jv_form_{p}.html").write_text(html, encoding="utf-8")
        print(f"jv_form_{p}.html: {len(data)} sentences")
    for a in (1, 2, 3):
        Path(f"labels_jv/{a}").mkdir(parents=True, exist_ok=True)


def analyze(turbo_csv="results/c2_labelled.csv", folder="labels_jv"):
    d = pd.read_csv(turbo_csv)[["path", "label_neg"]]
    votes = []
    for a in (1, 2, 3):
        files = sorted(Path(folder, str(a)).glob("*.csv*"))
        if not files:
            raise SystemExit(f"No label files in {folder}/{a}")
        r = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("path", keep="last").set_index("path")
        if (~d.path.isin(r.index)).any():
            raise SystemExit(f"Annotator {a}: some sentences are missing.")
        votes.append(d.path.map(r.neg).fillna("").tolist())
    d["jv"] = [next((v for v in ("preserved", "broken") if list(x).count(v) >= 2), "") for x in zip(*votes)]
    e = d[d.jv.isin(["preserved", "broken"]) & d.label_neg.isin(["preserved", "broken"])]
    t, j = (e.label_neg == "broken").to_numpy(float), (e.jv == "broken").to_numpy(float)
    rng = np.random.default_rng(0)
    b = [(t - j)[rng.integers(0, len(t), len(t))].mean() for _ in range(4000)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    text = (f"n={len(e)}\nbroken turbo {t.mean():.1%}, Javanese model {j.mean():.1%}\n"
            f"difference CI95 [{lo:+.1%}, {hi:+.1%}]\n"
            f"Javanese model breaks negation less often: {'SUPPORTED' if lo > 0 else 'NOT SUPPORTED'}\n")
    d.to_csv("results/jv_labelled.csv", index=False)
    Path("results/jv_result.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    {"form": form, "analyze": analyze}[sys.argv[1]]()
