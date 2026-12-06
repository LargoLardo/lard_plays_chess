#!/usr/bin/env bash
# Full-budget replication of the weights-vs-strength headline (runs/params,
# where every net got 7% of this training): small, rec2 and plain2 each go
# through the whole recipe the Lichess neurochess network went through
# (README, "How the playing network was trained"), with the same data in the
# same order, then are scored without search and in matches against small.
# The plan, written before any results: runs/full/PLAN.md.
#
#   nohup caffeinate -is bash scripts/full.sh >> runs/full/full.log 2>&1 &
#
# About 2.75 days on an M4 Pro: small then rec2 train on the GPU while plain2
# trains on the CPU alongside small (measured: small loses 10% of its speed,
# and the whole run finishes about 10 hours sooner than all on the GPU).
# Safe to stop and rerun: prepared data and finished stages are kept, training
# and matches resume where they stopped.
# SCALE=1000 shrinks every data set and step count, for an end-to-end test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
URL=https://database.lichess.org/lichess_db_eval.jsonl.zst
D=${D:-data/full}
OUT=${OUT:-runs/full}
SCALE=${SCALE:-1}
GAMES=${GAMES:-400}  # all 200 openings in runs/pl/openings.fen, both colours
NODES=${NODES:-400}
MOVETIME=${MOVETIME:-0.2}
BATCHES=${BATCHES:-40}
PUZZLES=${PUZZLES:-20000}
GPU_NETS=(small rec2)  # small first: it slows less than rec2 with the CPU busy
CPU_NETS=(plain2)
CPU_THREADS=4        # 4 of the 12 cores: about 90% of the speed of 8
POLL=$(( 60 / SCALE + 1 ))
mkdir -p "$D" "$OUT"
rm -f "$D"/.failed-*

stage() {  # name command...: run once, skip on rerun
  local name=$1; shift
  [ -f "$OUT/.done-$name" ] && return 0
  echo "=== $name  $(date)"
  "$@"
  touch "$OUT/.done-$name"
}

# --- Data. The selections of README's first run, scripts/finetune_endgames.sh
# and scripts/train_overnight.sh: each stage reads lines of the database the
# earlier ones did not, so every stage's positions are new.
prep() {  # name holdout-dir|- positions prepare_evals-flags...: stream the database into $D/name
  local name=$1 hold=$2 want=$(( $3 / SCALE )) log=$OUT/data-$1.log try before got
  shift 3
  [ -f "$D/.done-$name" ] && return 0
  touch "$log"
  for try in 1 2 3; do
    echo "=== data $name, try $try  $(date)" >> "$log"
    before=$(wc -l < "$log")
    rm -rf "$D/$name.tmp"
    # No pipefail here: curl is cut off once enough positions are read.
    # -I: the stream is downloaded data, so nothing on the path comes from here.
    (set +o pipefail; curl -sfL "$URL" | "$PY" -I scripts/prepare_evals.py - --out "$D/$name.tmp" \
        --max-positions "$want" --shard-size $(( 524288 / SCALE )) "$@") >> "$log" 2>&1 || true
    # A dropped download ends the stream early, so check the count, not the exit code.
    got=$(tail -n +$(( before + 1 )) "$log" | grep -E '^done: ' | tail -1 | cut -d' ' -f2 | tr -d ,)
    if [ "$got" = "$want" ]; then
      if [ "$hold" != - ]; then  # the first shard is held out for measuring
        rm -rf "$hold" && mkdir -p "$hold"
        mv "$(ls "$D/$name.tmp"/*.npz | head -1)" "$hold/"
      fi
      mv "$D/$name.tmp" "$D/$name"
      touch "$D/.done-$name"
      echo "=== data $name ready  $(date)"
      return 0
    fi
    sleep $(( 300 / SCALE ))
  done
  touch "$D/.failed-$name"
  echo "=== data $name FAILED after 3 tries, see $log"
  return 1
}

lane_a() {
  # stage 1: every 4th line from line 0, 30M positions
  prep evals "$D/val" 30000000 --prefix evals --num-workers 4 --worker 0
  # stage 2, general: lines 2 mod 4, 3M positions
  prep ft_gen - 3000000 --prefix gen --num-workers 4 --worker 2
  # stage 3, other positions: odd lines, 7+ pieces (stage 2 took the simplified ones), 11M
  prep v2_gen - 11000000 --prefix gen2 --num-workers 2 --worker 1 --min-pieces 7
}
lane_b() {
  # stage 2, simplified: odd lines, 6 or fewer knights, bishops, rooks and queens, 6M
  prep ft_end "$D/val_end" 6000000 --prefix end --num-workers 2 --worker 1 --max-pieces 6
  # stage 3, simplified: lines 2 mod 4 past the ones stage 2 used, 13M
  prep v2_end - 13000000 --prefix end2 --num-workers 4 --worker 2 --skip-lines $(( 13000000 / SCALE )) \
      --max-pieces 6
}

need() {  # data sets...: wait until they are prepared
  local n
  for n in "$@"; do
    until [ -f "$D/.done-$n" ]; do
      if [ -f "$D/.failed-$n" ]; then echo "=== stopping: data $n failed"; exit 1; fi
      sleep "$POLL"
    done
  done
}

# --- Training: the three runs of README's table, identical for every net.
train() {  # net stage device
  local net=$1 s=$2 dev=$3 dir start=() run=() env=()
  case $s in
    1) dir=$OUT/$net-s1
       run=(--data "$D/evals" --val "$D/val" --steps $(( 150000 / SCALE )) --eval-every $(( 5000 / SCALE ))
            --keep $(( 25000 / SCALE )) $(( 50000 / SCALE )) $(( 100000 / SCALE )))
       start=(--preset "$net") ;;
    2) dir=$OUT/$net-s2
       run=(--data "$D/ft_end" "$D/ft_gen" --val "$D/val_end" --steps $(( 16000 / SCALE ))
            --lr 1e-4 --warmup 500 --eval-every $(( 2000 / SCALE )))
       start=(--init "$OUT/$net-s1/last.pt") ;;
    3) dir=$OUT/$net
       run=(--data "$D/v2_end" "$D/v2_gen" --val "$D/val_end" --steps $(( 52100 / SCALE ))
            --lr 3e-4 --warmup 1000 --mix 8 --eval-every $(( 4000 / SCALE )))
       start=(--init "$OUT/$net-s2/last.pt") ;;
  esac
  [ -f "$dir/last.pt" ] && start=(--resume "$dir/last.pt")
  [ "$dev" = cpu ] && env=(OMP_NUM_THREADS="$CPU_THREADS")
  # No data workers: they cannot share memory here, and loading a batch takes
  # about 0.1 ms in the main process against about 450 ms on the GPU.
  env ${env[@]+"${env[@]}"} "$PY" -I -m neurochess.train "${run[@]}" "${start[@]}" --device "$dev" \
      --batch-size 512 --workers 0 --seed 0 --save-every 1000 --out "$dir" >> "$OUT/train-$net-s$s.log" 2>&1
}

guard() {  # log command...: run it, and start it again (it resumes) if its log stops growing
  local log=$1 try pid last size idle; shift
  for try in 1 2 3; do
    "$@" &
    pid=$!
    last=-1 idle=0
    while kill -0 "$pid" 2>/dev/null; do
      sleep "$POLL"
      size=$(wc -c < "$log" 2>/dev/null || echo 0)
      if [ "$size" = "$last" ]; then idle=$(( idle + 1 )); else idle=0 last=$size; fi
      if [ "$idle" -ge 30 ]; then  # 30 checks a minute apart; time asleep does not count
        echo "=== $(basename "$log") stopped growing: restarting it  $(date)"
        pkill -P "$pid" || true
        sleep 10
        kill "$pid" 2>/dev/null || true
      fi
    done
    if wait "$pid"; then return 0; fi
    echo "=== $(basename "$log"): try $try failed  $(date)"
  done
  return 1
}

net_lane() {  # device nets...: each net through all three stages
  local dev=$1 net s; shift
  for net in "$@"; do
    for s in 1 2 3; do
      case $s in 1) need evals ;; 2) need ft_end ft_gen ;; 3) need v2_end v2_gen ;; esac
      stage "train-$net-s$s" guard "$OUT/train-$net-s$s.log" train "$net" "$s" "$dev"
    done
  done
}

sweep() {  # held-out-dir name extra-flags...
  local dir=$1 name=$2; shift 2
  rm -f "$OUT/$name.csv"
  "$PY" -I scripts/depth_sweep.py --weights "$OUT/small/last.pt" "$OUT/rec2/last.pt" "$OUT/plain2/last.pt" \
      --data "$dir" --batches "$BATCHES" "$@" --out "$OUT/$name.csv" > "$OUT/$name.txt" 2>&1
}

match() {  # nodes|time name weights flags opponent-weights
  local limit log=$OUT/match-$1-$2.txt
  if [ "$1" = nodes ]; then limit=(--nodes "$NODES"); else limit=(--movetime "$MOVETIME"); fi
  # $4 is unquoted on purpose: it holds zero or more flags
  "$PY" scripts/arena.py --weights "$3" $4 --opponent-weights "$5" --openings runs/pl/openings.fen \
      --games "$GAMES" "${limit[@]}" --results "$OUT/match-$1-$2.csv" --pgn "$OUT/match-$1-$2.pgn" \
      >> "$log" 2>&1
  echo "--- $1 $2: $(grep '^paired' "$log" | tail -1)"
}

echo "=== started  $(date)  (SCALE=$SCALE)"
lane_a &
lane_b &
net_lane cpu ${CPU_NETS[@]+"${CPU_NETS[@]}"} &
cpu_lane=$!
net_lane mps "${GPU_NETS[@]}"
wait "$cpu_lane"
wait

stage sweep sweep "$D/val" sweep --puzzles data/puzzles.csv --max-puzzles "$PUZZLES"
stage sweep-end sweep "$D/val_end" sweep-end

SMALL=$OUT/small/last.pt REC2=$OUT/rec2/last.pt PLAIN2=$OUT/plain2/last.pt
printf '%s\n' "rec2x4|$REC2|--loops 4" "plain2|$PLAIN2|" > "$OUT/engines.txt"
# A fixed number of simulations does not depend on timing, so these share the
# GPU. The 0.2 s matches are timed, so they run alone.
pids=()
stage match-nodes-rec2x4 match nodes rec2x4 "$REC2" "--loops 4" "$SMALL" & pids+=($!)
stage match-nodes-plain2 match nodes plain2 "$PLAIN2" "" "$SMALL" & pids+=($!)
stage match-nodes-rec2x4-vs-plain2 match nodes rec2x4-vs-plain2 "$REC2" "--loops 4" "$PLAIN2" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
stage match-time-rec2x4 match time rec2x4 "$REC2" "--loops 4" "$SMALL"
stage match-time-plain2 match time plain2 "$PLAIN2" "" "$SMALL"

echo "=== finished  $(date)"
{
  "$PY" scripts/params_summary.py --dir "$OUT" --base "$SMALL" --games "$GAMES"
  echo
  echo "rec2x4 vs plain2 directly, $NODES simulations each: $(grep '^paired' "$OUT/match-nodes-rec2x4-vs-plain2.txt" | tail -1)"
  echo
  echo "held-out simplified positions (no search):"
  cat "$OUT/sweep-end.txt"
} | tee "$OUT/summary.txt"
