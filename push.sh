#!/bin/sh
# Run from the experiment folder: sh push.sh
set -e
git add README.md RESULTS.md analyze_negation.py negation_sheet.py push.sh results/negation_annotations.csv results/run4_javanese_clean.csv
git diff --cached --quiet || git commit -m "Add Javanese negation study"
git push -u origin main
