#!/usr/bin/env bash
# Full acceptance run on a Docker + 2 GPU host (guideline §10). usage: tools/docker_validate.sh <team> <data_dir>
set -euo pipefail
TEAM=${1:?team}; DATA=${2:?data dir}; IMG=zaic2026_datamate_${TEAM}:final
docker build --platform linux/amd64 -t "$IMG" .
docker image inspect -f '{{.Os}}/{{.Architecture}} {{.Size}}' "$IMG" | tee deployment/image_inspect.txt
docker run --rm --network none --entrypoint "" "$IMG" find /code -maxdepth 2 | tee deployment/image_tree.txt
for RUN in 1 2; do
  OUT=$(pwd)/runs/docker_run$RUN; rm -rf "$OUT"; mkdir -p "$OUT"
  /usr/bin/time -v docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
     -v "$DATA":/data:ro -v "$OUT":/result "$IMG" /code/predict.sh 2> "$OUT/time.txt"
  wc -l "$OUT/submission.jsonl" "$OUT/logs/questions.jsonl"
done
python tools/repro_check.py runs/docker_run1/submission.jsonl runs/docker_run2/submission.jsonl \
   $( [ -f "$DATA/answers.jsonl" ] && echo --answers "$DATA/answers.jsonl" ) | tee deployment/repro_docker.json
python tools/validate_submission.py "$DATA/questions.jsonl" runs/docker_run1 | tee deployment/submission_check.txt
set -o pipefail
docker save "$IMG" | gzip > "zaic2026_datamate_${TEAM}.tar.gz"
gzip -dc "zaic2026_datamate_${TEAM}.tar.gz" | wc -c | tee deployment/image_tar_bytes.txt
md5sum "zaic2026_datamate_${TEAM}.tar.gz" > "zaic2026_datamate_${TEAM}.tar.gz.md5"
