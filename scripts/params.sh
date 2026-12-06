#!/usr/bin/env bash
# Weights vs strength: how much does each weight buy, and does looping buy more?
# Plain nets of 1, 2 and 4 layers against looped cores of the same sizes, all
# trained like runs/pilot (16k steps, same data, same order), then scored
# without search and in matches against `small`: at a fixed number of
# simulations (how good the net is) and at a fixed time (adds how fast it is).
# The plan, written before any results: runs/params/PLAN.md.
#
#   caffeinate -i bash scripts/params.sh >> runs/params/params.log 2>&1
#
# Waits for the runs/pl pipeline so nothing shares the GPU with a timed stage.
# Safe to stop and rerun: finished stages are skipped, matches resume mid-way.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=runs/params
BASE=runs/pilot/small/last.pt
GAMES=${GAMES:-200}  # 100 openings x both colours
NODES=400            # about what `small` searches in 0.2 s (runs/pl/tune.csv)
MOVETIME=0.2
mkdir -p "$OUT"

# name|weights|arena flags. Pilot nets were trained in runs/pilot.
ENGINES=(
  "plain1|$OUT/plain1/last.pt|"
  "plain2|$OUT/plain2/last.pt|"
  "plain4|$OUT/plain4/last.pt|"
  "rec1x4|runs/pilot/rec1/last.pt|--loops 4"
  "rec1x8|runs/pilot/rec1/last.pt|--loops 8"
  "rec1-auto|runs/pilot/rec1/last.pt|--halt-tol 0.01"
  "rec2x4|$OUT/rec2/last.pt|--loops 4"
  "rec4x2|runs/pilot/rec4/last.pt|--loops 2"
)
printf '%s\n' "${ENGINES[@]}" > "$OUT/engines.txt"

stage() {  # name command...: run once, skip on rerun
  local name=$1; shift
  [ -f "$OUT/.done-$name" ] && return 0
  echo "=== $name  $(date)"
  "$@"
  touch "$OUT/.done-$name"
}

train() {  # preset
  local dir=$OUT/$1 resume=()
  [ -f "$dir/last.pt" ] && resume=(--resume "$dir/last.pt")
  "$PY" -m neurochess.train --data data/evals --val data/val --preset "$1" --batch-size 512 \
      --steps 16000 --workers 0 --eval-every 2000 --save-every 1000 --seed 0 --out "$dir" \
      ${resume[@]+"${resume[@]}"} >> "$OUT/train-$1.log" 2>&1
}

sweep() {
  "$PY" scripts/depth_sweep.py --weights "$BASE" runs/pilot/rec1/last.pt runs/pilot/rec4/last.pt \
      runs/pilot/rec8/last.pt "$OUT/plain1/last.pt" "$OUT/plain2/last.pt" "$OUT/plain4/last.pt" \
      "$OUT/rec2/last.pt" --data data/val --batches 40 --puzzles data/puzzles.csv --max-puzzles 20000 \
      --out "$OUT/sweep.csv" | tee "$OUT/sweep.txt"
}

match() {  # nodes|time name weights flags
  local limit log=$OUT/match-$1-$2.txt
  if [ "$1" = nodes ]; then limit=(--nodes "$NODES"); else limit=(--movetime "$MOVETIME"); fi
  # $4 is unquoted on purpose: it holds zero or more flags
  "$PY" scripts/arena.py --weights "$3" $4 --opponent-weights "$BASE" --openings runs/pl/openings.fen \
      --games "$GAMES" "${limit[@]}" --results "$OUT/match-$1-$2.csv" --pgn "$OUT/match-$1-$2.pgn" \
      >> "$log" 2>&1
  echo "--- $1 $2: $(grep '^paired' "$log" | tail -1)"
}

lane() {  # mode name...: one engine's match after another
  local mode=$1 e name weights flags; shift
  for name in "$@"; do
    e=$(grep "^$name|" "$OUT/engines.txt")
    IFS='|' read -r name weights flags <<< "$e"
    stage "match-$mode-$name" match "$mode" "$name" "$weights" "$flags"
  done
}

until [ -f runs/pl/.done-control-A ] && ! pgrep -f "bash scripts/pl[.]sh" >/dev/null; do sleep 60; done

# Matches at a fixed number of simulations do not depend on timing, and a
# batch-32 search leaves the GPU mostly idle, so they share it: the pilot
# nets' matches run two at a time while the new nets train, the new nets'
# four at a time once trained. The 0.2 s matches are timed, so they run alone.
pids=()
lane nodes rec1x8 rec1-auto & pids+=($!)
lane nodes rec4x2 rec1x4 & pids+=($!)
for preset in plain1 plain2 plain4 rec2; do stage "train-$preset" train "$preset"; done
stage sweep sweep
for name in plain1 plain2 plain4 rec2x4; do lane nodes "$name" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done

for e in "${ENGINES[@]}"; do lane time "${e%%|*}"; done

echo "=== finished  $(date)"
"$PY" scripts/params_summary.py --dir "$OUT" | tee "$OUT/summary.txt"
