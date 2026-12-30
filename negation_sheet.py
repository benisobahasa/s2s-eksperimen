"""Javanese negation study.
python negation_sheet.py manifest   # build data/manifest_jw_neg.csv
python negation_sheet.py sheet      # build negation_sheet.csv from out-jw/features.csv"""
import re, sys
from pathlib import Path
import pandas as pd

NEG = r"\b(?:ora|dudu|ojo|aja|durung|boten|mboten)\b"

if sys.argv[1] == "manifest":
    d = pd.read_csv("data/manifest.csv", dtype={"id": str})
    d = d[(d.lang == "jw") & d.text.str.contains(NEG, flags=re.I)].drop_duplicates("id")
    d.to_csv("data/manifest_jw_neg.csv", index=False)
    print(len(d), "sentences")
else:
    out = Path("negation_sheet.csv")
    if out.exists():
        raise SystemExit("negation_sheet.csv already exists; not overwriting it.")
    d = pd.read_csv("out-jw/features.csv")
    d[["path", "ref", "hyp"]].assign(status="", note="").to_csv(out, index=False)
    print("Fill status with: correct / spelling / lost / changed")
