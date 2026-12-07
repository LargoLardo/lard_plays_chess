#!/usr/bin/env bash
# fp16 playing weights for every distinct checkpoint of the experiments, checked
# against the originals: the full run's six strengths per net, and each earlier
# experiment's final nets. Waits for scripts/full.sh to finish first, so the
# timed matches run with nothing else on the machine.
#
#   nohup caffeinate -is bash scripts/fp16_all.sh > runs/fp16/fp16.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=runs/fp16
mkdir -p "$OUT"

# [f]: the pattern must not match this script's own command line
while pgrep -f 'bash scripts/[f]ull.sh' > /dev/null; do sleep 60; done
[ -s runs/full/summary.txt ] || { echo "full.sh stopped without a summary; not starting"; exit 1; }

pairs=()
for net in small rec2 plain2; do
  pairs+=("runs/full/$net-s1/step-25000.pt=full-$net-025k" "runs/full/$net-s1/step-50000.pt=full-$net-050k"
          "runs/full/$net-s1/step-100000.pt=full-$net-100k" "runs/full/$net-s1/last.pt=full-$net-150k"
          "runs/full/$net-s2/last.pt=full-$net-166k" "runs/full/$net/last.pt=full-$net-218k")
done
for net in small rec1 rec4 rec8; do pairs+=("runs/pilot/$net/last.pt=pilot-$net"); done
for net in rec4-pl rec8-pl; do pairs+=("runs/pl/$net/last.pt=pl-$net"); done
for net in plain1 plain2 plain4 rec2; do pairs+=("runs/params/$net/last.pt=params-$net"); done

echo "=== started  $(date)"
# -I: the held-out shard came from a download, so nothing on the path comes from here
"$PY" -I scripts/fp16_export.py --out weights/fp16 --check-data data/full/val --batches 40 \
    --csv "$OUT/check.csv" "${pairs[@]}" | tee "$OUT/check.txt"
echo "=== finished  $(date)"
