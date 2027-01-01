#!/bin/sh
# sh confirm2.sh
set -e
python confirm2.py prepare
CONDS=clean python run.py --manifest data/manifest_c2.csv --model large-v3-turbo --out out-c2
python confirm2.py second
python confirm2.py form
