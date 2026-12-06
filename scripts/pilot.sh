#!/usr/bin/env bash
# Pilot benchmark: neurochess `small` (8 unique layers) against recurrent cores
# of 1, 4 and 8 unique blocks. Same data, same data order, same steps.
#
#   caffeinate -i bash scripts/pilot.sh 2>&1 | tee -a runs/pilot.log
#
# Safe to stop and rerun: finished models are skipped, unfinished ones resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
STEPS=${STEPS:-16000}          # x batch 512 = about one pass over 8.4M positions
MODELS=${MODELS:-"small rec1 rec4 rec8"}
OUT=runs/pilot

until grep -q "^done:" data/prepare.log 2>/dev/null; do sleep 60; done
if [ ! -f data/val/evals-00000.npz ]; then
  mkdir -p data/val && mv data/evals/evals-00000.npz data/val/
fi

for preset in $MODELS; do
  dir=$OUT/$preset
  [ -f "$dir/done" ] && continue
  resume=()
  [ -f "$dir/last.pt" ] && resume=(--resume "$dir/last.pt")
  echo "=== $preset  $(date)"
  "$PY" -m neurochess.train --data data/evals --val data/val --preset "$preset" \
      --batch-size 512 --steps "$STEPS" --workers 0 --eval-every 2000 --save-every 1000 \
      --seed 0 --out "$dir" ${resume[@]+"${resume[@]}"}
  touch "$dir/done"
done

echo "=== sweep  $(date)"
weights=()
for preset in $MODELS; do weights+=("$OUT/$preset/last.pt"); done
"$PY" scripts/depth_sweep.py --weights "${weights[@]}" --data data/val --batches 40 \
    --puzzles data/puzzles.csv --max-puzzles 20000 --out "$OUT/sweep.csv" | tee "$OUT/sweep.txt"
echo "=== finished  $(date)"
