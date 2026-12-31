#!/bin/sh
# Run from the experiment folder: sh push.sh
set -e
python report.py
git add README.md RESULTS.md ANNOTATION_GUIDE.md .gitignore requirements-models.txt push.sh
git add report.py second_models.py disagreement.py kappa.py make_rater_form.py
git add results/rater_a.csv results/rater_b.csv results/negation_majority.csv results/model_mms.csv results/model_whisper_jv.csv
git diff --cached --quiet || git commit -m "Add three-annotator labels and model comparison"
git push -u origin main
