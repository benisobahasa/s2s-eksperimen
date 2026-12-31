#!/bin/sh
# Prepare the confirmation study: sh confirm.sh
set -e
python confirm.py prepare
CONDS=clean python run.py --manifest data/manifest_dev.csv --model large-v3-turbo --out out-confirm
python confirm.py second
python confirm.py form
