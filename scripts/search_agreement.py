#!/usr/bin/env python3
"""Search strength at a fixed time per move, on held-out Stockfish positions.

    python scripts/search_agreement.py --weights runs/pl/rec8-pl/last.pt \
        --data data/val/evals-00000.npz --positions 1000 --movetime 0.2 \
        --setting leaf=1 --setting leaf=1,deep=2 --setting leaf=1,deep=2,refine=32 \
        --out runs/pl/tune.csv --best-flags runs/pl/rec8-pl.flags

For tuning search settings before a match: far less noisy per hour than games.
Each setting runs a fresh MCTS on the same positions for the same wall-clock
time, so cheaper evaluations show up as more nodes and deep ones as fewer.

A setting is comma-separated key=value:
  leaf=N    passes per new leaf (recurrent nets; default: the net's own)
  deep=N    passes for the root and busy nodes (0 = off)
  refine=N  deep-evaluate nodes with N visits (0 = the root only)

Metrics:
  near2  the search's move is within 2 win-probability points of Stockfish's best
  exact  the search's move is Stockfish's best
  z      McNemar z for near2 against the first setting (same positions; |z| > 2
         is unlikely to be noise)

Positions come from a shard, where they are stored from the side to move's
point of view; they are rebuilt as White-to-move boards, which is the same
position for the network and for Stockfish's scores.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.encoding import NO_EP, encode_board, move_to_index  # noqa: E402
from neurochess.evaluator import Evaluator  # noqa: E402
from neurochess.mcts import MCTS, SearchConfig  # noqa: E402
from neurochess.model import default_device, load_model  # noqa: E402

TEMPERATURE = 0.02  # prepare_evals.py: move weight = exp((wp - wp_best) / 0.02)


def board_from_tokens(tokens: np.ndarray, meta: np.ndarray) -> chess.Board | None:
    """Inverse of encode_board for a White-to-move board; None if it does not round-trip."""
    board = chess.Board(None)
    for sq, code in enumerate(tokens.tolist()):
        if code:
            board.set_piece_at(sq, chess.Piece((code - 1) % 6 + 1, code <= 6))
    board.turn = chess.WHITE
    cr = int(meta[0])
    board.set_castling_fen("".join(c for bit, c in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if cr & bit) or "-")
    board.ep_square = None if meta[1] == NO_EP else int(meta[1])
    board.halfmove_clock = int(meta[2])
    t, m = encode_board(board)
    if not (np.array_equal(t, tokens) and np.array_equal(m, meta)) or not board.is_valid():
        return None
    if board.is_game_over():
        return None
    return board


def load_positions(path: str, n: int, skip: int):
    """-> list of (board, {move: win-prob points below best}) from a shard."""
    d = np.load(path)
    out = []
    i = skip
    while len(out) < n and i < len(d["value"]):
        board = board_from_tokens(d["tokens"][i], d["meta"][i])
        if board is not None:
            idx, p = d["pol_idx"][i].astype(np.int64), d["pol_p"][i].astype(np.float64)
            by_index = {int(j): -TEMPERATURE * math.log(max(q, 1e-12) / p[0]) * 100
                        for j, q in zip(idx, p) if j >= 0}
            loss = {mv: by_index[k] for mv in board.legal_moves
                    if (k := move_to_index(mv, chess.WHITE)) in by_index}
            if loss:
                out.append((board, loss))
        i += 1
    return out


def parse_setting(text: str) -> dict[str, int]:
    out = {"leaf": 0, "deep": 0, "refine": 0}
    for part in filter(None, text.split(",")):
        key, value = part.split("=")
        if key not in out:
            raise ValueError(f"unknown setting {key!r} in {text!r}")
        out[key] = int(value)
    return out


def flags(s: dict[str, int]) -> str:
    """The same setting as arena.py flags."""
    parts = []
    if s["leaf"]:
        parts.append(f"--loops {s['leaf']}")
    if s["deep"]:
        parts.append(f"--deep-loops {s['deep']}")
    if s["refine"]:
        parts.append(f"--refine-visits {s['refine']}")
    return " ".join(parts)


def run_setting(model, device, positions, s, movetime: float, batch: int):
    ev = Evaluator(model, device, loops=s["leaf"] or None)
    mcts = MCTS(ev, SearchConfig(batch_size=batch, leaf_loops=s["leaf"], deep_loops=s["deep"],
                                 refine_visits=s["refine"]))
    mcts.search(chess.Board(), nodes=4 * batch)  # warm-up: first calls compile kernels
    ev.evals = ev.block_passes = 0
    near, exact, nodes, elapsed = [], [], 0, 0.0
    for board, loss in positions:
        mcts.reset()
        mcts.cache.clear()
        r = mcts.search(board, movetime=movetime)
        best = min(loss.values())
        near.append(r.move in loss and loss[r.move] <= best + 2.0 + 1e-6)
        exact.append(r.move in loss and loss[r.move] <= best + 1e-9)
        nodes += r.nodes
        elapsed += r.elapsed
    n = len(positions)
    return {"near2": float(np.mean(near)), "exact": float(np.mean(exact)), "nodes": nodes / n,
            "seconds": elapsed / n, "passes_per_eval": ev.block_passes / max(ev.evals, 1),
            "_near": np.array(near)}


def mcnemar_z(a: np.ndarray, b: np.ndarray) -> float:
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    return 0.0 if only_a + only_b == 0 else (only_b - only_a) / math.sqrt(only_a + only_b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="held-out shard (.npz)")
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--skip", type=int, default=100_000, help="start this far into the shard")
    ap.add_argument("--movetime", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--setting", action="append", default=[], help="repeatable; see above")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--name", default="", help="model name in the output (default: run directory)")
    ap.add_argument("--out", default="", help="append results to this CSV")
    ap.add_argument("--best-flags", default="", help="write the best setting's arena.py flags here")
    args = ap.parse_args()

    model = load_model(args.weights, args.device)
    name = args.name or Path(args.weights).parent.name
    positions = load_positions(args.data, args.positions, args.skip)
    settings = [parse_setting(s) for s in (args.setting or [""])]
    print(f"{name}: {len(positions)} positions from {args.data} (skip {args.skip}), "
          f"{args.movetime:g} s per move", flush=True)

    rows, first = [], None
    for text, s in zip(args.setting or ["default"], settings):
        res = run_setting(model, args.device, positions, s, args.movetime, args.batch_size)
        if first is None:
            first = res["_near"]
        z = mcnemar_z(first, res["_near"])
        rows.append({"model": name, "setting": text, "flags": flags(s), "near2": res["near2"],
                     "exact": res["exact"], "nodes": res["nodes"], "seconds": res["seconds"],
                     "passes_per_eval": res["passes_per_eval"], "z_vs_first": z,
                     "positions": len(positions), "movetime": args.movetime})
        print(f"  {text:<24} near2 {100 * res['near2']:5.1f}%  exact {100 * res['exact']:5.1f}%  "
              f"{res['nodes']:6.0f} nodes  {res['passes_per_eval']:4.1f} passes/eval  "
              f"z {z:+.2f}", flush=True)

    if args.out:
        new = not Path(args.out).exists()
        with open(args.out, "a", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
    if args.best_flags:
        best = max(rows, key=lambda r: r["near2"])  # ties go to the earlier, simpler setting
        Path(args.best_flags).write_text(best["flags"] + "\n")
        print(f"best: {best['setting']}  ->  {args.best_flags}: {best['flags'] or '(defaults)'}")


if __name__ == "__main__":
    main()
