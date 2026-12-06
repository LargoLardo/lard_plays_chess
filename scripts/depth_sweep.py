#!/usr/bin/env python3
"""Strength as a function of depth: held-out positions and puzzles, no search.

    python scripts/depth_sweep.py --weights runs/small/best.pt runs/rec1/best.pt \
        --data data/val --puzzles data/puzzles.csv --out runs/sweep.csv

Every recurrent checkpoint is scored at a range of fixed loop counts and with
adaptive halting at several thresholds; a normal checkpoint is one point.
Compute is reported as block passes per position (core size x loops), so a
1-block core at 8 loops and the 8-layer baseline sit at the same x value.

Metrics:
  top1      network's best move == Stockfish's best move (held-out shards)
  near2     network's best move is within 2 win-probability points of Stockfish's
            best (near-ties count; moves outside Stockfish's stored lines do not)
  pol_ce    cross-entropy against the soft Stockfish target
  v_mae     mean absolute error of the expected score (0-1 scale)
  puzzles   Lichess puzzles solved by always playing the network's top move;
            a different mate on the final move also counts
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.data import make_loader  # noqa: E402
from neurochess.encoding import encode_board, legal_move_indices  # noqa: E402
from neurochess.model import default_device, load_model, policy_loss  # noqa: E402
from neurochess.train import near_best  # noqa: E402

RATING_BUCKETS = [(0, 1200), (1200, 1600), (1600, 2000), (2000, 2400), (2400, 4000)]


def settings_for(cfg) -> list[tuple[str, float]]:
    if not cfg.recurrent:
        return [("fixed", 1)]
    top = 2 * cfg.train_depth  # twice the training maximum: tests extrapolation
    grid = [r for r in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24) if r <= top]
    return [("fixed", r) for r in grid] + [("adaptive", t) for t in (3e-2, 1e-2, 3e-3, 1e-3)]


@torch.no_grad()
def run(model, tokens, meta, mode, arg):
    """-> policy logits, value logits, block passes per position (tensor)."""
    k = model.cfg.n_layers
    if mode == "adaptive":
        policy, value, used = model.adaptive(tokens, meta, arg)
        return policy, value, used.float() * k
    policy, value = model(tokens, meta, loops=int(arg))
    return policy, value, torch.full((len(tokens),), float(k * int(arg)))


def load_val(paths, batch_size, batches):
    out = []
    for path in paths:
        for i, b in enumerate(make_loader(path, batch_size, workers=0, loop=False, shuffle=False)):
            if i >= batches:
                break
            out.append(b)
    return out


def score_val(model, val, device, mode, arg):
    n = top1 = near2 = ce = vmae = passes = 0.0
    for b in val:
        b = {key: v.to(device) for key, v in b.items()}
        policy, value, bp = run(model, b["tokens"], b["meta"], mode, arg)
        m = len(b["value"])
        top1 += (policy.argmax(1) == b["pol_idx"][:, 0]).float().sum().item()
        near2 += near_best(policy, b["pol_idx"], b["pol_p"]).float().sum().item()
        ce += policy_loss(policy, b["pol_idx"], b["pol_p"]).item() * m
        vmae += (model.expected_value(value) - b["value"].float()).abs().sum().item()
        passes += bp.sum().item()
        n += m
    return {"top1": top1 / n, "near2": near2 / n, "pol_ce": ce / n, "v_mae": vmae / n, "passes": passes / n}


def load_puzzles(path: str, limit: int):
    """Each puzzle -> the positions where we move, with the solution move.
    Lichess FENs are before the opponent's first move, which is Moves[0].
    Positions are encoded once here and reused for every depth setting."""
    positions, ratings = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if len(ratings) >= limit:
                break
            board = chess.Board(row["FEN"])
            moves = row["Moves"].split()
            board.push_uci(moves[0])
            pid = len(ratings)
            for j in range(1, len(moves), 2):
                legal = list(board.legal_moves)
                positions.append((pid, board.copy(stack=False), chess.Move.from_uci(moves[j]),
                                  j == len(moves) - 1, legal, legal_move_indices(board, legal)))
                board.push_uci(moves[j])
                if j + 1 < len(moves):
                    board.push_uci(moves[j + 1])
            ratings.append(int(row["Rating"]))
    enc = [encode_board(p[1]) for p in positions]
    tokens = torch.from_numpy(np.stack([e[0] for e in enc]))
    meta = torch.from_numpy(np.stack([e[1] for e in enc]))
    return positions, np.array(ratings), tokens, meta


def score_puzzles(model, puzzles, device, mode, arg, bs=1024):
    positions, ratings, tokens, meta = puzzles
    solved = np.ones(len(ratings), bool)
    passes = 0.0
    for i in range(0, len(positions), bs):
        policy, _, bp = run(model, tokens[i:i + bs].to(device), meta[i:i + bs].to(device), mode, arg)
        policy = policy.float().cpu().numpy()
        passes += bp.sum().item()
        for row, (pid, board, answer, last, legal, idx) in zip(policy, positions[i:i + bs]):
            pick = legal[int(np.argmax(row[idx]))]
            ok = pick == answer
            if not ok and last:
                board.push(pick)
                ok = board.is_checkmate()
                board.pop()
            solved[pid] &= ok
    out = {"puzzles": solved.mean(), "puzzle_passes": passes / len(positions)}
    for lo, hi in RATING_BUCKETS:
        sel = (ratings >= lo) & (ratings < hi)
        out[f"p{lo}-{hi}"] = solved[sel].mean() if sel.any() else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", nargs="*", default=[], help="held-out shard directories")
    ap.add_argument("--batches", type=int, default=40, help="val batches of --batch-size per path")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--puzzles", default="", help="Lichess puzzle CSV")
    ap.add_argument("--max-puzzles", type=int, default=10_000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default="", help="append results to this CSV")
    args = ap.parse_args()

    device = torch.device(args.device)
    val = load_val(args.data, args.batch_size, args.batches) if args.data else []
    puzzles = load_puzzles(args.puzzles, args.max_puzzles) if args.puzzles else None
    if puzzles:
        print(f"{len(puzzles[1]):,} puzzles, {len(puzzles[0]):,} positions to solve; "
              f"median rating {int(np.median(puzzles[1]))}")
    rows = []
    for weights in args.weights:
        model = load_model(weights, device)
        name = Path(weights).parent.name or Path(weights).stem
        cfg = model.cfg
        lo = cfg.loops_min or cfg.loops
        trained = f"trained on {lo}-{cfg.train_depth} loops"
        if cfg.detach_max:
            trained += f" (progressive loss: 0-{cfg.detach_max} free + {lo}-{cfg.loops_max} trained)"
        print(f"\n{name}: core {cfg.n_layers} blocks, {model.num_parameters() / 1e6:.1f}M params, {trained}")
        for mode, arg in settings_for(cfg):
            row = {"model": name, "core": cfg.n_layers, "mode": mode, "arg": arg}
            if val:
                row.update(score_val(model, val, device, mode, arg))
            if puzzles:
                row.update(score_puzzles(model, puzzles, device, mode, arg))
            rows.append(row)
            label = f"{mode} {arg:g}"
            passes = row.get("passes", row.get("puzzle_passes"))
            parts = [f"{label:<15} {passes:5.1f} passes"]
            if val:
                parts.append(f"top1 {100 * row['top1']:.1f}%  near2 {100 * row['near2']:.1f}%  "
                             f"pol_ce {row['pol_ce']:.3f}  "
                             f"v_mae {100 * row['v_mae']:.1f}")
            if puzzles:
                parts.append(f"puzzles {100 * row['puzzles']:.1f}%  (" + " ".join(
                    f"{100 * row[f'p{lo}-{hi}']:.0f}" for lo, hi in RATING_BUCKETS) + ")")
            print("  " + "  ".join(parts), flush=True)

    if args.out and rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        new = not Path(args.out).exists()
        with open(args.out, "a", newline="") as f:
            w = csv.DictWriter(f, keys)
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
