#!/usr/bin/env python3
"""Table for scripts/ckpt.sh (plan: runs/ckpt/PLAN.md). Safe to run mid-run:
unfinished matches show their games so far.

    python scripts/ckpt_summary.py --dir runs/ckpt

Elo against the final small, 95% intervals paired by opening (both colours), as in
arena.py. The 218k column is runs/full's 400-game result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from followup_summary import cell, elo  # noqa: E402

NETS = [("small", None), ("rec2", "rec2x4"), ("plain2", "plain2")]  # name, runs/full match name
STEPS = ["025k", "050k", "100k", "150k", "166k"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs/ckpt")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--full", default="runs/full")
    args = ap.parse_args()
    out, full = Path(args.dir), Path(args.full)

    print("Elo against the final small (218k steps), 400 simulations per move each")
    print(f"earlier checkpoints: {args.games} games each; 218k: runs/full, 400 games\n")
    width = 22
    print(f"{'net':8}" + "".join(f"{s:>{width}}" for s in STEPS + ["218k"]))
    for net, full_name in NETS:
        row = [cell(elo(out / f"match-nodes-{net}-{s}.csv", args.games), args.games) for s in STEPS]
        row.append("0 (reference)" if full_name is None
                   else cell(elo(full / f"match-nodes-{full_name}.csv", 400), 400))
        print(f"{net:8}" + "".join(f"{c:>{width}}" for c in row))


if __name__ == "__main__":
    main()
