#!/bin/bash
# Offline re-scoring without a GPU: a fresh rules run on train and public, then replay of the recorded Kaggle LLM
# texts with the current code (eval/replay_llm.py).
# usage: bash eval/offline_pipeline.sh <out_dir> [kaggle_results_dir (default kaggle/datamate_results_v5)]
set -e
cd "$(dirname "$0")/.."
O=$1; K=${2:-kaggle/datamate_results_v5}
mkdir -p "$O"
export PYTHONPATH=src
(.venv/bin/python -m datamate.run --data data/train --out "$O/rules_train" --cache .cache --planner rules > "$O/rt.log" 2>&1 &&
 .venv/bin/python eval/replay_llm.py "$K/runs/hybrid" --data data/train --rules-log "$O/rules_train/logs/questions.jsonl" \
   --out "$O/hyb_train.jsonl" > "$O/ht.log" 2>&1) &
(.venv/bin/python -m datamate.run --data data/public_test --out "$O/rules_pub" --cache .cache --planner rules > "$O/rp.log" 2>&1 &&
 DUMP="$O/pub_dump.jsonl" .venv/bin/python eval/replay_llm.py "$K/runs/public_hybrid" --data data/public_test \
   --rules-log "$O/rules_pub/logs/questions.jsonl" --out "$O/hyb_pub.jsonl" > "$O/hp.log" 2>&1) &
wait
echo "rules train : $(.venv/bin/python eval/evaluate.py "$O/rules_train/submission.jsonl" 2>&1 | grep OVERALL)"
echo "hybrid train: $(grep '^after' "$O/ht.log")"
grep -A16 '^types' "$O/hp.log"
