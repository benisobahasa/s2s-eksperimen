"""Three-annotator majority labels, agreement, model comparison; writes the Run 5 section.
python report.py"""
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

BIN = ["preserved", "broken"]
d = pd.read_csv("results/negation_annotations.csv")
raters = {"author": d.label}
for key in ("a", "b"):
    r = pd.read_csv(f"results/rater_{key}.csv").set_index("path").label
    raters[key.upper()] = d.path.map(r)


def majority(votes):
    label, n = Counter(v for v in votes if v in BIN + ["no_negation"]).most_common(1)[0]
    return label if n >= 2 else "tie"


maj = d.assign(label=[majority(v) for v in zip(*raters.values())])
maj.to_csv("results/negation_majority.csv", index=False)

agree = ["| Pair | n | Agreement | Cohen's kappa |", "|---|---|---|---|"]
for x, y in combinations(raters, 2):
    ok = raters[x].isin(BIN) & raters[y].isin(BIN)
    u, v = raters[x][ok], raters[y][ok]
    agree.append(f"| {x} vs {y} | {ok.sum()} | {(u == v).mean():.0%} | {cohen_kappa_score(u, v):.2f} |")

e = maj.merge(pd.read_csv("results/run4_javanese_clean.csv")[["path", "mod_logprob"]], on="path")
e = e[e.label.isin(BIN)]
y = (e.label == "broken").astype(int).to_numpy()
s = -e.mod_logprob.to_numpy()
half = y[np.argsort(s, kind="stable")][: len(y) // 2]
detector = subprocess.run([sys.executable, "disagreement.py", "results/negation_majority.csv"],
                          check=True, capture_output=True, text=True).stdout.strip()

section = "\n".join([
    "## Run 5: three annotators and two more models, 31 Dec 2026",
    "Two additional annotators (A, B) labeled the same 74 sentences with a form that hid the",
    "first labels and all scores. Agreement on preserved/broken:", "", *agree, "",
    f"**Majority label: turbo negation broken in {y.sum()} of {len(y)} sentences ({y.mean():.0%}).**",
    f"Confidence AUROC {roc_auc_score(y, s):.2f}; in the most confident half, "
    f"{half.sum()} of {len(half)} are still broken.", "",
    "Model comparison (MMS-1b Javanese adapter, and `mainbreach1992/whisper-java-SLR41-SLR35`)",
    "and disagreement detectors, scored against the majority labels:", "", "```", detector, "```", "",
    "**How to read this**",
    "- Negator recall is exact string matching, not human judgement of the other models.",
    "- The severe negator loss is specific to `large-v3-turbo` among the three models tested.",
    "- Six detector signals were compared without correction. The planned primary signal is",
    "  plain `disagreement`; a single marginal interval above zero is not evidence on its own.",
    "- The annotation guide was written after the author's first labels.",
    "- MMS training may include FLEURS training data, which could favour it here.", "",
    "Reproduce: `python second_models.py && python report.py`", ""])

for f, level in (("RESULTS.md", "## "), ("README.md", "### ")):
    text = Path(f).read_text()
    block = section.replace("## Run 5", level + "Run 5", 1)
    if "Run 5:" in text:
        continue
    if f == "README.md":
        i = text.index("## Next steps")
        j = text.index("## Setup")
        text = (text[:i] + block + "\n## Next steps\nHuman labels for the other two models, "
                "more sentences, and recordings in the Pantura Rembang dialect.\n\n" + text[j:])
    else:
        text = text.rstrip() + "\n\n" + block
    Path(f).write_text(text)
print(section)
