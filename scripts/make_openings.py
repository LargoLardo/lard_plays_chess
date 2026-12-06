#!/usr/bin/env python3
"""Pick balanced starting positions for matches from a held-out shard.

    python scripts/make_openings.py --data data/val/evals-00000.npz --count 200 \
        --out runs/pl/openings.fen

Keeps positions with at least --min-pieces pieces (opening or early
middlegame) whose Stockfish score is within --max-imbalance of an even game,
so neither colour starts out winning. Positions are stored White to move;
arena.py plays each one twice, once with each colour.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_agreement import board_from_tokens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--skip", type=int, default=200_000, help="start here (away from the tuning positions)")
    ap.add_argument("--min-pieces", type=int, default=26)
    ap.add_argument("--max-imbalance", type=float, default=0.08, help="|expected score - 0.5|")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = np.load(args.data)
    fens, seen = [], set()
    i = args.skip
    while len(fens) < args.count and i < len(d["value"]):
        v = float(d["value"][i])
        if abs(v - 0.5) <= args.max_imbalance and int((d["tokens"][i] > 0).sum()) >= args.min_pieces:
            board = board_from_tokens(d["tokens"][i], d["meta"][i])
            if board is not None and board.legal_moves.count() > 1:
                key = board.board_fen()
                if key not in seen:
                    seen.add(key)
                    board.fullmove_number = 10  # cosmetic; nothing depends on it
                    fens.append(board.fen())
        i += 1
    Path(args.out).write_text("\n".join(fens) + "\n")
    print(f"wrote {len(fens)} openings to {args.out} (scanned {i - args.skip:,} positions)")


if __name__ == "__main__":
    main()
