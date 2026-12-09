#!/usr/bin/env bash
# Each net's earlier checkpoints against the final small (plan: runs/ckpt/PLAN.md).
# 400 simulations per move, the first 50 openings with both colours. Rerunning skips
# finished matches and resumes unfinished ones.
#
#   nohup caffeinate -is bash scripts/ckpt.sh > runs/ckpt/ckpt.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
F=runs/full
OUT=${OUT:-runs/ckpt}
GAMES=${GAMES:-100}
NODES=${NODES:-400}
JOBS=${JOBS:-6}  # matches at once; they share the GPU
mkdir -p "$OUT"

stage() {  # name command...: run once, skip on rerun
  local name=$1; shift
  [ -f "$OUT/.done-$name" ] && return 0
  echo "=== $name  $(date)"
  "$@"
  touch "$OUT/.done-$name"
}

match() {  # name weights flags
  local log=$OUT/match-nodes-$1.txt
  # $3 is unquoted on purpose: it holds zero or more flags
  "$PY" scripts/arena.py --weights "$2" $3 --opponent-weights "$F/small/last.pt" \
      --openings runs/pl/openings.fen --games "$GAMES" --nodes "$NODES" \
      --results "$OUT/match-nodes-$1.csv" --pgn "$OUT/match-nodes-$1.pgn" >> "$log" 2>&1
  echo "--- $1: $(grep '^paired' "$log" | tail -1)"
}

specs=()  # name|weights|flags
for net in small rec2 plain2; do
  flags=""; [ "$net" = rec2 ] && flags="--loops 4"
  specs+=("$net-025k|$F/$net-s1/step-25000.pt|$flags" "$net-050k|$F/$net-s1/step-50000.pt|$flags"
          "$net-100k|$F/$net-s1/step-100000.pt|$flags" "$net-150k|$F/$net-s1/last.pt|$flags"
          "$net-166k|$F/$net-s2/last.pt|$flags")
done
for s in "${specs[@]}"; do
  IFS='|' read -r name w fl <<< "$s"
  [ -f "$w" ] || { echo "missing weights for $name: $w"; exit 1; }
done

echo "=== started  $(date)  (JOBS=$JOBS)"
for s in "${specs[@]}"; do
  IFS='|' read -r name w fl <<< "$s"
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 10; done
  stage "match-nodes-$name" match "$name" "$w" "$fl" &
done
wait
failed=0
for s in "${specs[@]}"; do [ -f "$OUT/.done-match-nodes-${s%%|*}" ] || failed=$((failed + 1)); done
[ "$failed" = 0 ] || echo "!!! $failed matches failed; rerun to retry them"

echo "=== finished  $(date)"
"$PY" scripts/ckpt_summary.py --dir "$OUT" --games "$GAMES" | tee "$OUT/summary.txt"
[ "$failed" = 0 ]
