"""Confirmation study, as described in PREREGISTRATION.md.
python confirm.py prepare | second | form | analyze L1.csv L2.csv L3.csv"""
import base64, json, re, sys, tarfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

NEG = {"ora", "dudu", "ojo", "aja", "durung", "boten", "mboten"}
MODEL = "mainbreach1992/whisper-java-SLR41-SLR35"
FEATURES, SECOND = "out-confirm/features.csv", "results/confirm_second.csv"


def negs(t):
    return Counter(w for w in re.findall(r"[^\W\d_]+", str(t).lower()) if w in NEG)


def prepare():
    from huggingface_hub import hf_hub_download
    get = lambda f: hf_hub_download("google/fleurs", f"data/jv_id/{f}", repo_type="dataset")
    tsv, tar = get("dev.tsv"), get("audio/dev.tar.gz")
    dest = Path("data/dev_jv")
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    files = {p.name: p for p in dest.rglob("*.wav")}
    old = pd.read_csv("data/manifest.csv", dtype={"id": str})
    seen_text = set(old.text.str.strip())
    rows = []
    for line in Path(tsv).read_text(encoding="utf-8").splitlines():
        c = line.split("\t")
        if len(c) > 2 and c[1] in files and negs(c[2]) and c[2].strip() not in seen_text:
            rows.append({"id": c[0], "path": str(files[c[1]].relative_to("data")),
                         "text": c[2], "lang": "jw"})
    d = pd.DataFrame(rows).drop_duplicates("id")
    d.to_csv("data/manifest_dev.csv", index=False)
    print(len(d), "new sentences with a negator")


def second():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from run import load
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        proc = WhisperProcessor.from_pretrained(MODEL)
    except Exception:
        proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL).to(device).eval()
    rows = []
    paths = pd.read_csv("data/manifest_dev.csv").path
    for i, p in enumerate(paths, 1):
        f = proc(load(Path("data") / p), sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            try:
                ids = model.generate(f, language="javanese", task="transcribe")
            except ValueError:
                ids = model.generate(f)
        rows.append({"path": p, "hyp": proc.batch_decode(ids, skip_special_tokens=True)[0]})
        print(f"{i}/{len(paths)}", end="\r", flush=True)
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(SECOND, index=False)
    print("\nsaved", SECOND)


def form():
    src = Path("make_rater_form.py").read_text()
    for a, b in (('pd.read_csv("results/negation_annotations.csv")', f'pd.read_csv("{FEATURES}")'),
                 ('KEY="neg-rating"', 'KEY="neg-confirm"'),
                 ('a.download="rater2.csv"', 'a.download="confirm_labels.csv"'),
                 ('rater_form.html', 'confirm_form.html')):
        assert a in src, a
        src = src.replace(a, b)
    exec(compile(src, "form", "exec"), {"__name__": "__main__"})


def analyze(files, features=FEATURES, second_csv=SECOND):
    from sklearn.metrics import roc_auc_score
    if len(files) != 3:
        raise SystemExit("Give exactly three label files.")
    d = pd.read_csv(features)[["path", "hyp", "mod_logprob"]]
    d = d.merge(pd.read_csv(second_csv).rename(columns={"hyp": "other"}), on="path")
    votes = [d.path.map(pd.read_csv(f).set_index("path").label) for f in files]

    def majority(v):
        c = Counter(x for x in v if x in ("preserved", "broken", "no_negation")).most_common(1)
        return c[0][0] if c and c[0][1] >= 2 else "tie"
    d["label"] = [majority(v) for v in zip(*votes)]
    d[["path", "hyp", "other", "label"]].to_csv("results/confirm_majority.csv", index=False)
    e = d[d.label.isin(["preserved", "broken"])]
    y = (e.label == "broken").astype(int).to_numpy()
    if len(set(y)) < 2:
        raise SystemExit("Both preserved and broken sentences are needed.")
    base = -e.mod_logprob.to_numpy()
    mis = np.array([float(negs(a) != negs(b)) for a, b in zip(e.hyp, e.other)])
    rng = np.random.default_rng(0)
    diff = []
    for _ in range(4000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            diff.append(roc_auc_score(y[i], mis[i]) - roc_auc_score(y[i], base[i]))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    text = (f"n={len(y)}, broken={y.sum()} ({y.mean():.0%})\n"
            f"AUROC confidence {roc_auc_score(y, base):.3f}\n"
            f"AUROC negator mismatch {roc_auc_score(y, mis):.3f}\n"
            f"difference CI95 [{lo:+.3f}, {hi:+.3f}]\n"
            f"Primary hypothesis: {'SUPPORTED' if lo > 0 else 'NOT SUPPORTED'}\n")
    Path("results/confirm_result.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    cmd = sys.argv[1]
    analyze(sys.argv[2:]) if cmd == "analyze" else {"prepare": prepare, "second": second, "form": form}[cmd]()
