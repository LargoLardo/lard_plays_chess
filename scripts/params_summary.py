#!/usr/bin/env python3
"""The weights-vs-strength table for scripts/params.sh. Safe to run mid-study:
unfinished matches show their games so far.

    python scripts/params_summary.py --dir runs/params

Columns:
  weights   distinct parameters, millions
  passes    block passes per position without search (compute per evaluation)
  top1      network's move == Stockfish's best, no search (held-out positions)
  near2     within 2 win-probability points of Stockfish's best, no search
  puzzles   Lichess puzzles solved by the network's top move, no search
  elo@N     against `small`, both sides at N simulations per move: net quality
  elo@T     against `small`, both sides at T seconds per move: adds speed
  sims      simulations per move at T seconds, this engine / small
Elo intervals are 95%, paired by opening (both colours), as in arena.py.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arena import pentanomial_elo  # noqa: E402
from neurochess.model import load_model  # noqa: E402

SPEED = re.compile(r"(ours|theirs): (\d+) simulations per move")


def sweep_row(rows, model: str, flags: str, default_loops: int):
    if m := re.search(r"--halt-tol (\S+)", flags):
        mode, arg = "adaptive", float(m.group(1))
    else:
        m = re.search(r"--loops (\d+)", flags)
        mode, arg = "fixed", float(m.group(1) if m else default_loops)
    for r in rows:
        if r["model"] == model and r["mode"] == mode and float(r["arg"]) == arg:
            return r
    return None


def match_elo(path: Path, games: int) -> str:
    if not path.exists():
        return "-"
    with open(path, newline="") as f:
        scores = [float(r["score"]) for r in csv.DictReader(f)]
    pairs = [(scores[i] + scores[i + 1]) / 2 for i in range(0, len(scores) - 1, 2)]
    if len(pairs) < 2:
        return "-"
    elo, lo, hi = pentanomial_elo(pairs)
    partial = "" if len(scores) >= games else f" ({len(scores)}g)"
    return f"{elo:+4.0f} [{lo:+.0f},{hi:+.0f}]{partial}"


def speed(path: Path) -> str:
    if not path.exists():
        return "-"
    found = dict(SPEED.findall(path.read_text()))
    if "ours" not in found or "theirs" not in found:
        return "-"
    return f"{int(found['ours'])}/{int(found['theirs'])}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs/params")
    ap.add_argument("--base", default="runs/pilot/small/last.pt")
    ap.add_argument("--games", type=int, default=200, help="games per match, to mark unfinished ones")
    args = ap.parse_args()
    out = Path(args.dir)
    sweep = list(csv.DictReader(open(out / "sweep.csv"))) if (out / "sweep.csv").exists() else []
    engines = [("small", args.base, "")]
    engines += [tuple(line.split("|", 2)) for line in (out / "engines.txt").read_text().splitlines() if line]

    print(f"{'engine':<10} {'weights':>7} {'passes':>6} {'top1':>5} {'near2':>5} {'puzzles':>7}  "
          f"{'elo@400 sims':<22} {'elo@0.2s':<22} sims@0.2s")
    for name, weights, flags in engines:
        if not Path(weights).exists():
            print(f"{name:<10} (not trained yet)")
            continue
        model = load_model(weights, "cpu")
        row = sweep_row(sweep, Path(weights).parent.name, flags, model.cfg.loops)
        fmt = (lambda k, scale=100: f"{scale * float(row[k]):.1f}" if row and row.get(k) else "-")
        elo_n = "0 (reference)" if name == "small" else match_elo(out / f"match-nodes-{name}.csv", args.games)
        elo_t = "0 (reference)" if name == "small" else match_elo(out / f"match-time-{name}.csv", args.games)
        sims = "" if name == "small" else speed(out / f"match-time-{name}.txt")
        print(f"{name:<10} {model.num_parameters() / 1e6:6.2f}M {fmt('passes', 1):>6} {fmt('top1'):>5} "
              f"{fmt('near2'):>5} {fmt('puzzles'):>7}  {elo_n:<22} {elo_t:<22} {sims}")


if __name__ == "__main__":
    main()
