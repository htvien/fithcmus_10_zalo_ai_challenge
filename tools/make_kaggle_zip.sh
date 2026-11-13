#!/usr/bin/env bash
# Package the code (no data, no models, no runs) as kaggle/datamate-code.zip for a private Kaggle dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f kaggle/datamate-code.zip
zip -qr kaggle/datamate-code.zip src configs eval tools tests training_code/data_generation research/experiments/intents.py \
    README.md predict.sh offline/*.in offline/*.lock offline/README.md -x "**/__pycache__/*" "*.pyc"
unzip -l kaggle/datamate-code.zip | tail -1
