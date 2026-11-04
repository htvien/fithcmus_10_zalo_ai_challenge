#!/usr/bin/env bash
# scripts/smoke.sh — Smoke test tự động cho Linux / HPC / Kaggle (< 15 phút)
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
REPO_DIR="$(dirname "$DIR")"

cd "$REPO_DIR"
python3 scripts/smoke.py

