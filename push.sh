#!/bin/sh
# Jalankan dari folder eksperimen: sh push.sh
set -e
mkdir -p results
cp out-id/features.csv results/features_id.csv
cp out-id/meta.json results/meta_id.json
[ -d .git ] || git init
git add .
git diff --cached --quiet || git commit -m "Eksperimen abstain: kode dan hasil awal"
git branch -M main
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/benisobahasa/s2s-eksperimen.git
git push -u origin main
