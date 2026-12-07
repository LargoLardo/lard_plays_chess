#!/usr/bin/env bash
# Follow-up matches to the full run (plan: runs/followup/PLAN.md):
#   1. each final net against its 16-bit copy (scripts/fp16_all.sh makes them)
#   2. rec2 against plain2 directly at 0.2 s per move
# Same openings, game count and limits as scripts/full.sh. Rerunning skips
# finished matches and resumes unfinished ones.
#
#   nohup caffeinate -is bash scripts/followup.sh > runs/followup/followup.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
F=runs/full
OUT=${OUT:-runs/followup}
GAMES=${GAMES:-400}  # all 200 openings in runs/pl/openings.fen, both colours
NODES=${NODES:-400}
MOVETIME=${MOVETIME:-0.2}
JOBS=${JOBS:-6}      # node-limited matches at once; they share the GPU
mkdir -p "$OUT"

stage() {  # name command...: run once, skip on rerun
  local name=$1; shift
  [ -f "$OUT/.done-$name" ] && return 0
  echo "=== $name  $(date)"
  "$@"
  touch "$OUT/.done-$name"
}

match() {  # nodes|time name weights flags opponent-weights opponent-flags
  local limit log=$OUT/match-$1-$2.txt
  if [ "$1" = nodes ]; then limit=(--nodes "$NODES"); else limit=(--movetime "$MOVETIME"); fi
  # $4 and $6 are unquoted on purpose: each holds zero or more flags
  "$PY" scripts/arena.py --weights "$3" $4 --opponent-weights "$5" $6 --openings runs/pl/openings.fen \
      --games "$GAMES" "${limit[@]}" --results "$OUT/match-$1-$2.csv" --pgn "$OUT/match-$1-$2.pgn" \
      >> "$log" 2>&1
  echo "--- $1 $2: $(grep '^paired' "$log" | tail -1)"
}

loops() { if [ "$1" = rec2 ]; then echo "--$2loops 4"; fi; }  # net our|opponent-

specs=()  # name|weights|flags|opponent-weights|opponent-flags
for net in small rec2 plain2; do
  specs+=("fp16-$net|weights/fp16/full-$net-218k.pt|$(loops $net "")|$F/$net/last.pt|$(loops $net opponent-)")
done
for s in "${specs[@]}"; do
  IFS='|' read -r name w fl ow ofl <<< "$s"
  [ -f "$w" ] && [ -f "$ow" ] || { echo "missing weights for $name: $w or $ow"; exit 1; }
done

echo "=== started  $(date)  (JOBS=$JOBS)"
# A fixed number of simulations does not depend on timing, so these share the GPU.
for s in "${specs[@]}"; do
  IFS='|' read -r name w fl ow ofl <<< "$s"
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 10; done
  stage "match-nodes-$name" match nodes "$name" "$w" "$fl" "$ow" "$ofl" &
done
wait
failed=0
for s in "${specs[@]}"; do [ -f "$OUT/.done-match-nodes-${s%%|*}" ] || failed=$((failed + 1)); done
[ "$failed" = 0 ] || echo "!!! $failed node-limited matches failed; rerun to retry them"

# The timed match runs alone.
stage match-time-rec2x4-vs-plain2 match time rec2x4-vs-plain2 "$F/rec2/last.pt" "--loops 4" "$F/plain2/last.pt" ""

echo "=== finished  $(date)"
"$PY" scripts/followup_summary.py --dir "$OUT" --games "$GAMES" | tee "$OUT/summary.txt"
[ "$failed" = 0 ]
