#!/usr/bin/env bash
# Download wheels for an offline install. usage:
#   tools/build_wheelhouse.sh <lock file> <out dir> <python version, e.g. 3.13> [extra platform tag...]
# Every pinned requirement is fetched as a binary wheel for CPython <ver> on manylinux x86_64 (no deps resolution:
# the lock file is already complete). Failures are listed in <out>/FAILED.txt.
set -uo pipefail
LOCK=$1; OUT=$2; PYV=$3; shift 3
ABI="cp${PYV/./}"
# every manylinux_2_X tag up to glibc 2.39 (Kaggle) + legacy aliases
PLAT="--platform manylinux2014_x86_64 --platform manylinux1_x86_64 --platform linux_x86_64"
for minor in $(seq 5 39); do PLAT="$PLAT --platform manylinux_2_${minor}_x86_64"; done
for t in "$@"; do PLAT="$PLAT --platform $t"; done
PIP=${PIP:-python3 -m pip}
mkdir -p "$OUT"; : > "$OUT/FAILED.txt"
grep -Ev '^\s*(#|$)' "$LOCK" | while read -r req; do
  $PIP download -q --no-deps --only-binary=:all: --python-version "$PYV" --implementation cp \
       --abi "$ABI" --abi abi3 --abi none $PLAT -d "$OUT" "$req" >/dev/null 2>&1 || echo "$req" >> "$OUT/FAILED.txt"
done
echo "wheels: $(ls "$OUT"/*.whl 2>/dev/null | wc -l)  failed: $(wc -l < "$OUT/FAILED.txt")  size: $(du -sh "$OUT" | cut -f1)"
