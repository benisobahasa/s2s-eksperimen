#!/bin/sh
# Run from the experiment folder: sh push.sh
set -e
mkdir -p results
save() { if [ -f "$1/features.csv" ]; then cp "$1/features.csv" "results/$2.csv"; cp "$1/meta.json" "results/$2.meta.json"; fi; }
save out run1_pilot_small
save out-small run2_small_clean
save out-turbo run2_turbo_clean
save out-id run3_indonesian
rm -f results/features_id.csv results/meta_id.json
git add -A
git diff --cached --quiet || git commit -m "Translate to English and add results of all runs"
git push -u origin main
