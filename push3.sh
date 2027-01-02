#!/bin/sh
# Run from the experiment folder: sh push3.sh
set -e
mkdir -p results/c2_labels
for a in 1 2 3; do mkdir -p results/c2_labels/$a; cp labels2/$a/*.csv* results/c2_labels/$a/; done
cp out-c2/features.csv results/c2_turbo.csv
python - <<'PY'
from pathlib import Path
body = """Second preregistered confirmation (PREREGISTRATION2.md), 1 Jan 2027.
150 sentences (FLEURS jv_id train), three annotators, pairwise kappa 0.82-0.89.

- Turbo negation broken: 62/150 (41%).
- AUROC: confidence 0.555, negator mismatch 0.834; difference CI95 [+0.169, +0.389].
- **Primary hypothesis: SUPPORTED.**
- Exploratory, not established: numbers (n=30) and time markers (n=46).

Full report: [PDF](docs/javanese-negation-report.pdf)
"""
p = Path("RESULTS.md"); s = p.read_text()
if "## Run 7" not in s:
    p.write_text(s.rstrip() + "\n\n## Run 7\n" + body)
p = Path("README.md"); s = p.read_text()
if "### Run 7" not in s:
    p.write_text(s.replace("## Next steps", "### Run 7\n" + body + "\n## Next steps", 1))
PY
git add README.md RESULTS.md docs push3.sh results/c2_*
git commit -m "Report second confirmation study: primary hypothesis supported"
git pull --rebase
git push
