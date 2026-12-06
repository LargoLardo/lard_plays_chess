#!/usr/bin/env bash
# Progressive-loss experiment: can a recurrent engine beat neurochess `small`
# under the same constraints? The pass/fail rule is in runs/pl/PREREGISTERED.md.
#
#   caffeinate -i bash scripts/pl.sh >> runs/pl/pl.log 2>&1
#
# B (rec8-pl) runs end to end first, then A (rec4-pl). Every stage leaves a
# marker, so the script is safe to stop and rerun; matches resume mid-way.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=runs/pl
BASE=runs/pilot/small/last.pt
VAL=data/val/evals-00000.npz
PUZZLES=data/puzzles-100k/puzzles.csv
MOVETIME=0.2
GAMES=400
TUNE=(--data "$VAL" --positions 1000 --skip 100000 --movetime "$MOVETIME" --out "$OUT/tune.csv")

stage() {  # name command...: run once, skip on rerun
  local name=$1; shift
  [ -f "$OUT/.done-$name" ] && return 0
  echo "=== $name  $(date)"
  "$@"
  touch "$OUT/.done-$name"
}

train() {  # preset steps
  local dir=$OUT/$1 resume=()
  [ -f "$dir/last.pt" ] && resume=(--resume "$dir/last.pt")
  "$PY" -m neurochess.train --data data/evals --val data/val --preset "$1" --batch-size 512 \
      --steps "$2" --workers 0 --eval-every 2000 --save-every 1000 --seed 0 --out "$dir" \
      ${resume[@]+"${resume[@]}"} >> "$OUT/train-$1.log" 2>&1
}

sweep() {  # weights...
  "$PY" scripts/depth_sweep.py --weights "$@" --data data/val --batches 40 --puzzles "$PUZZLES" \
      --max-puzzles 100000 --out "$OUT/sweep.csv" | tee -a "$OUT/sweep.txt"
}

match() {  # engine
  "$PY" scripts/arena.py --weights "$OUT/$1/last.pt" $(cat "$OUT/$1.flags") --opponent-weights "$BASE" \
      --openings "$OUT/openings.fen" --games "$GAMES" --movetime "$MOVETIME" \
      --results "$OUT/match-$1.csv" --pgn "$OUT/match-$1.pgn" | tee -a "$OUT/match-$1.txt"
}

B_GRID=(--setting leaf=1 --setting leaf=1,deep=2 --setting leaf=1,deep=4
        --setting leaf=1,deep=2,refine=32 --setting leaf=1,deep=2,refine=128
        --setting leaf=1,deep=4,refine=32 --setting leaf=1,deep=4,refine=128)
A_GRID=(--setting leaf=1 --setting leaf=2 --setting leaf=1,deep=2 --setting leaf=1,deep=4
        --setting leaf=1,deep=2,refine=32 --setting leaf=1,deep=2,refine=128
        --setting leaf=1,deep=4,refine=32 --setting leaf=1,deep=4,refine=128)

[ -f "$OUT/openings.fen" ] || "$PY" scripts/make_openings.py --data "$VAL" --count 200 --out "$OUT/openings.fen"

# ---- B: rec8-pl (trained by a separate command when this script was written)
until [ -f "$OUT/rec8-pl/done" ]; do sleep 60; done
stage sweep-B sweep "$BASE" "$OUT/rec8-pl/last.pt"
stage tune-B "$PY" scripts/search_agreement.py --weights "$OUT/rec8-pl/last.pt" "${TUNE[@]}" "${B_GRID[@]}" \
    --best-flags "$OUT/rec8-pl.flags"
stage tune-base "$PY" scripts/search_agreement.py --weights "$BASE" --name small "${TUNE[@]}"
stage match-B match rec8-pl
stage control-B "$PY" scripts/search_agreement.py --weights runs/pilot/rec8/last.pt --name rec8-pilot \
    "${TUNE[@]}" "${B_GRID[@]}"

# ---- A: rec4-pl
stage train-A train rec4-pl 16977
stage sweep-A sweep "$OUT/rec4-pl/last.pt"
stage tune-A "$PY" scripts/search_agreement.py --weights "$OUT/rec4-pl/last.pt" "${TUNE[@]}" "${A_GRID[@]}" \
    --best-flags "$OUT/rec4-pl.flags"
stage match-A match rec4-pl
stage control-A "$PY" scripts/search_agreement.py --weights runs/pilot/rec4/last.pt --name rec4-pilot \
    "${TUNE[@]}" "${A_GRID[@]}"

echo "=== finished  $(date)"
for e in rec8-pl rec4-pl; do echo "--- $e: $(cat "$OUT/$e.flags")"; tail -4 "$OUT/match-$e.txt"; done
