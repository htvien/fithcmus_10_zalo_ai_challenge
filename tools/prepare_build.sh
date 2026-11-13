#!/usr/bin/env bash
# Prepare the Docker build context (run on the build machine, with internet, BEFORE `docker build`).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
# 1) training data (provided train split, unmodified) -> training_code/data/train
rm -rf training_code/data/train && mkdir -p training_code/data && cp -r data/train training_code/data/train
# 2) regenerate derived resources from train only, with logs
PYTHONPATH=src $PY training_code/data_generation/build_lexicons.py --data training_code/data/train | tee training_code/logs/build_lexicons.log
PYTHONPATH=src $PY training_code/data_generation/mine_fewshots.py --data training_code/data/train --cache /tmp/dm_cache | tee training_code/logs/mine_fewshots.log
# 3) model weights with pinned revisions + checksums (models/MANIFEST.json)
[ -d models/Qwen3-14B ] || $PY tools/download_models.py --only Qwen/Qwen3-14B
# 4) manifest of all training-side data
$PY tools/make_manifest.py
echo "build context ready"
