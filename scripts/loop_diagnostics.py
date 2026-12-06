#!/usr/bin/env python3
"""What does each extra pass through a recurrent core actually do?

    python scripts/loop_diagnostics.py --weights runs/pl/rec8-pl/last.pt runs/pilot/rec8/last.pt \
        --data data/val/evals-00000.npz --puzzles data/puzzles.csv

Per pass r (vs pass r-1), on held-out Stockfish positions:
  acc / near2     top move == Stockfish's best / within 2 win-prob points
  flips           share of positions whose top move changed
  fixed / broken  of those flips: wrong -> right, right -> wrong
  KL              mean KL(policy_r || policy_r-1), how far the move distribution moved
  dstate          relative change of the state the heads read, |x_r - x_r-1| / |x_r-1|
  block updates   per block, |block(x) - x| / |x|, in pass 1 vs pass 2
  inject          |inject(e)| / |inject_ln(x)|: how much of pass 2's input is the board again
Then the pass-2 gain split by how unsure pass 1 was, and by puzzle rating.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_sweep import RATING_BUCKETS, load_puzzles  # noqa: E402
from neurochess.model import load_model  # noqa: E402
from neurochess.train import near_best  # noqa: E402


@torch.no_grad()
def passes(model, tokens, meta, R):
    """-> per pass: (policy logits, value logits, head input, block update ratios, inject ratio)."""
    e = model.embed(tokens, meta)
    x, out = e, []
    for r in range(R):
        inj = float("nan")
        if r > 0:
            a, b = model.inject_ln(x), model.inject(e)
            inj = (b.norm(dim=-1) / a.norm(dim=-1)).mean().item()
            x = a + b
        upd = []
        for blk in model.blocks:
            y = blk(x)
            upd.append(((y - x).norm(dim=-1) / x.norm(dim=-1)).mean().item())
            x = y
        p, v = model.heads(x)
        out.append((p, v, model.out_ln(x), upd, inj))
    return out


def val_report(model, d, n, R, bs):
    stats = {k: [[] for _ in range(R)] for k in ("acc", "near2", "kl", "dstate", "ent", "ce", "top")}
    upd = np.zeros((R, model.cfg.n_layers))
    inj = np.zeros(R)
    nb = 0
    for i in range(0, n, bs):
        t = torch.from_numpy(d["tokens"][i:i + bs])
        m = torch.from_numpy(d["meta"][i:i + bs])
        idx = torch.from_numpy(d["pol_idx"][i:i + bs].astype(np.int64))
        prob = torch.from_numpy(d["pol_p"][i:i + bs].astype(np.float32))
        outs = passes(model, t, m, R)
        prev = None
        for r, (p, v, h, u, j) in enumerate(outs):
            lp = F.log_softmax(p.float(), -1)
            stats["acc"][r].append((p.argmax(1) == idx[:, 0]).numpy())
            stats["top"][r].append(p.argmax(1).numpy())
            stats["near2"][r].append(near_best(p, idx, prob).numpy())
            stats["ent"][r].append(-(lp.exp() * lp).sum(-1).numpy())
            q = prob * (idx >= 0)
            q = q / q.sum(1, keepdim=True)
            stats["ce"][r].append(-(q * lp.gather(1, idx.clamp(min=0))).sum(1).numpy())
            if prev is not None:
                stats["kl"][r].append((lp.exp() * (lp - prev[0])).sum(-1).numpy())
                stats["dstate"][r].append(((h - prev[1]).norm(dim=(1, 2)) / prev[1].norm(dim=(1, 2))).numpy())
            prev = (lp, h)
            upd[r] += u
            inj[r] += 0 if np.isnan(j) else j
        nb += 1
    cat = {k: [np.concatenate(v) if v else None for v in vs] for k, vs in stats.items()}
    return cat, upd / nb, inj / nb


@torch.no_grad()
def reliance(model, d, n, bs):
    """Pass-2 accuracy when its two inputs are tampered with. If swapping in another
    position's carried state barely hurts, pass 2 is redoing the work from the board
    rather than refining pass 1's answer."""
    keys = ("pass 1", "pass 2", "pass 2, state from another position", "pass 2, state zeroed",
            "pass 2, board from another position")
    hits = {k: 0.0 for k in keys}
    total = 0

    def second(x1, e):
        x = model.inject_ln(x1) + model.inject(e)
        for blk in model.blocks:
            x = blk(x)
        return model.heads(x)[0].argmax(1)

    for i in range(0, n, bs):
        t = torch.from_numpy(d["tokens"][i:i + bs])
        m = torch.from_numpy(d["meta"][i:i + bs])
        best = torch.from_numpy(d["pol_idx"][i:i + bs, 0].astype(np.int64))
        e = model.embed(t, m)
        x1 = model.core(e, e, True)
        other = torch.roll(torch.arange(len(t)), 1)
        picks = {"pass 1": model.heads(x1)[0].argmax(1), "pass 2": second(x1, e),
                 "pass 2, state from another position": second(x1[other], e),
                 "pass 2, state zeroed": second(torch.zeros_like(x1), e),
                 "pass 2, board from another position": second(x1, e[other])}
        for k, pk in picks.items():
            hits[k] += (pk == best).sum().item()
        total += len(t)
    return {k: v / total for k, v in hits.items()}


def puzzle_report(model, puzzles, R, bs):
    positions, ratings, tokens, meta = puzzles
    ok = np.zeros((R, len(positions)), bool)
    for i in range(0, len(positions), bs):
        outs = passes(model, tokens[i:i + bs], meta[i:i + bs], R)
        for r, (p, *_rest) in enumerate(outs):
            p = p.float().numpy()
            for k, (pid, board, answer, last, legal, idx) in enumerate(positions[i:i + bs]):
                pick = legal[int(np.argmax(p[k][idx]))]
                good = pick == answer
                if not good and last:
                    board.push(pick)
                    good = board.is_checkmate()
                    board.pop()
                ok[r, i + k] = good
    pos_rating = np.array([ratings[p[0]] for p in positions])
    return ok, pos_rating


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--positions", type=int, default=10240)
    ap.add_argument("--puzzles", default="")
    ap.add_argument("--max-puzzles", type=int, default=5000)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    d = np.load(args.data)
    puzzles = load_puzzles(args.puzzles, args.max_puzzles) if args.puzzles else None
    R = args.passes
    for w in args.weights:
        model = load_model(w, "cpu")
        name = Path(w).parent.name
        print(f"\n=== {name}  (core {model.cfg.n_layers} blocks)")
        s, upd, inj = val_report(model, d, args.positions, R, args.batch_size)
        print("pass   acc   near2   CE      moved  fixed broken   KL       dstate  entropy")
        for r in range(R):
            line = f"{r + 1:>4} {100 * s['acc'][r].mean():5.1f}  {100 * s['near2'][r].mean():5.1f}  {s['ce'][r].mean():.4f}"
            if r:
                a0, a1 = s["acc"][r - 1], s["acc"][r]
                moved = s["top"][r - 1] != s["top"][r]
                line += (f"  {100 * moved.mean():4.1f}%  {100 * np.mean(~a0 & a1):4.1f}% {100 * np.mean(a0 & ~a1):4.1f}%"
                         f"   {s['kl'][r].mean():.5f}  {s['dstate'][r].mean():.4f}")
            line += f"  {s['ent'][r].mean():.3f}"
            print(line)
        print("  (moved = top move changed; fixed/broken = wrong->right / right->wrong)")
        print("block update |block(x)-x|/|x|, pass 1:", " ".join(f"{u:.3f}" for u in upd[0]))
        print("                              pass 2:", " ".join(f"{u:.3f}" for u in upd[1]))
        print(f"inject |inject(e)| / |inject_ln(x)| in pass 2: {inj[1]:.3f}")
        print(f"best of passes 1-2 per position (oracle): {100 * np.mean(s['acc'][0] | s['acc'][1]):.1f}% "
              f"vs pass 1 {100 * s['acc'][0].mean():.1f}%")

        print("what pass 2 relies on (top-move accuracy):")
        for k, v in reliance(model, d, args.positions, args.batch_size).items():
            print(f"  {k:<38} {100 * v:5.1f}%")

        ent = s["ent"][0]
        qs = np.quantile(ent, [0.25, 0.5, 0.75])
        print("pass-2 gain by pass-1 uncertainty (policy entropy quartile):")
        for lo, hi, label in ((-1, qs[0], "most sure"), (qs[0], qs[1], "2nd"), (qs[1], qs[2], "3rd"),
                              (qs[2], 99, "least sure")):
            sel = (ent > lo) & (ent <= hi)
            print(f"  {label:<10} acc {100 * s['acc'][0][sel].mean():5.1f} -> {100 * s['acc'][1][sel].mean():5.1f}"
                  f"  CE {s['ce'][0][sel].mean():.3f} -> {s['ce'][1][sel].mean():.3f}")

        if puzzles:
            ok, pr = puzzle_report(model, puzzles, R, args.batch_size)
            print("puzzle moves found, by pass:", "  ".join(f"{r + 1}: {100 * ok[r].mean():.1f}%" for r in range(R)))
            print("  by rating, pass 1 -> pass 2 (fixed / broken):")
            for lo, hi in RATING_BUCKETS:
                sel = (pr >= lo) & (pr < hi)
                print(f"   {lo:>4}-{hi:<4} {100 * ok[0][sel].mean():5.1f} -> {100 * ok[1][sel].mean():5.1f}"
                      f"  ({100 * np.mean(~ok[0][sel] & ok[1][sel]):.1f} / {100 * np.mean(ok[0][sel] & ~ok[1][sel]):.1f})")


if __name__ == "__main__":
    main()
