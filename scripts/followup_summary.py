#!/usr/bin/env python3
"""Tables for scripts/followup.sh (plan: runs/followup/PLAN.md). Safe to run
mid-run: unfinished matches show their games so far.

    python scripts/followup_summary.py --dir runs/followup

Elo intervals are 95%, paired by opening (both colours), as in arena.py.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arena import pentanomial_elo  # noqa: E402

NETS = [("small", "small"), ("rec2", "rec2x4"), ("plain2", "plain2")]


def elo(csv_path: Path, games: int):
    """(elo, lo, hi, games played), or None before 2 pairs."""
    if not csv_path.exists():
        return None
    with open(csv_path, newline="") as f:
        scores = [float(r["score"]) for r in csv.DictReader(f)]
    pairs = [(scores[i] + scores[i + 1]) / 2 for i in range(0, len(scores) - 1, 2)]
    if len(pairs) < 2:
        return None
    return (*pentanomial_elo(pairs), len(scores))


def cell(e, games: int) -> str:
    if e is None:
        return "-"
    partial = "" if e[3] >= games else f" ({e[3]}g)"
    return f"{e[0]:+.0f} [{e[1]:+.0f}, {e[2]:+.0f}]{partial}"


def same_games(pgn_path: Path) -> tuple[int, int]:
    """Pairs whose two games have the same moves (colours swapped), and pairs."""
    if not pgn_path.exists():
        return 0, 0
    text = io.StringIO(pgn_path.read_text())
    moves = []
    while (g := chess.pgn.read_game(text)) is not None:
        moves.append(" ".join(m.uci() for m in g.mainline_moves()))
    pairs = len(moves) // 2
    return sum(moves[2 * i] == moves[2 * i + 1] for i in range(pairs)), pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs/followup")
    ap.add_argument("--games", type=int, default=400)
    args = ap.parse_args()
    d, g = Path(args.dir), args.games

    print("1. 16-bit copy vs original, 400 simulations each")
    print(f"   {'net':<8} {'elo (copy - original)':<26} same game with both colours")
    for net, label in NETS:
        e = elo(d / f"match-nodes-fp16-{net}.csv", g)
        same, pairs = same_games(d / f"match-nodes-fp16-{net}.pgn")
        print(f"   {label:<8} {cell(e, g):<26} {same} of {pairs} pairs")

    print("\n2. rec2x4 vs plain2 directly, 0.2 s per move")
    print(f"   {cell(elo(d / 'match-time-rec2x4-vs-plain2.csv', g), g)}")
    for line in (d / "match-time-rec2x4-vs-plain2.txt").read_text().splitlines() \
            if (d / "match-time-rec2x4-vs-plain2.txt").exists() else []:
        if "simulations per move" in line:
            print(f"   {line.strip()}")


if __name__ == "__main__":
    main()
