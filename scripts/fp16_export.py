#!/usr/bin/env python3
"""Export checkpoints as fp16 playing weights, and check them against the originals.

    python scripts/fp16_export.py --out weights/fp16 --check-data data/full/val \
        runs/full/small/last.pt=full-small-218k runs/full/rec2/last.pt=full-rec2-218k

Each export keeps only the averaged (EMA) weights the engine plays with, stored
as 16-bit floats: an eighth of a training checkpoint, which also holds the raw
weights and the optimizer state. load_model reads an export unchanged and turns
it back into 32-bit floats. Training cannot resume from an export, so keep the
originals; they are never modified.

The check runs each original and its export on held-out positions (no search,
the net's default loop count) and reports how often their top moves agree, how
far the win probability moves, and each one's top-1 against Stockfish.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.data import make_loader  # noqa: E402
from neurochess.model import default_device, load_model  # noqa: E402


def export(src: str, dst: Path) -> int:
    """Write the fp16 playing weights of ``src`` to ``dst``; returns the number of weights."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
    half = {}
    for k, v in state.items():
        if v.is_floating_point():
            h = v.half()
            if not torch.isfinite(h).all():
                raise ValueError(f"{src}: {k} does not fit in fp16")
            half[k] = h
        else:
            half[k] = v
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    torch.save({"model_cfg": ckpt["model_cfg"], "model": half, "step": ckpt.get("step")}, tmp)
    tmp.replace(dst)
    return sum(v.numel() for v in state.values() if v.is_floating_point())


@torch.no_grad()
def compare(src: str, dst: Path, batches: list, device) -> dict:
    a = load_model(src, device)
    b = load_model(str(dst), device)
    assert next(b.parameters()).dtype == torch.float32
    n = agree = top_a = top_b = 0
    dv_sum = dv_max = 0.0
    for batch in batches:
        t, m = batch["tokens"].to(device), batch["meta"].to(device)
        best = batch["pol_idx"][:, 0].to(device)
        pa, va = a(t, m)
        pb, vb = b(t, m)
        ia, ib = pa.argmax(1), pb.argmax(1)
        agree += (ia == ib).sum().item()
        top_a += (ia == best).sum().item()
        top_b += (ib == best).sum().item()
        d = (a.expected_value(va) - b.expected_value(vb)).abs() * 100  # win-probability points
        dv_sum += d.sum().item()
        dv_max = max(dv_max, d.max().item())
        n += len(t)
    return {"positions": n, "top_move_agree": agree / n, "top1_fp32": top_a / n, "top1_fp16": top_b / n,
            "winprob_diff_mean": dv_sum / n, "winprob_diff_max": dv_max}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="checkpoint=name: write <out>/<name>.pt")
    ap.add_argument("--out", default="weights/fp16")
    ap.add_argument("--check-data", default="", help="held-out shards; empty skips the check")
    ap.add_argument("--batches", type=int, default=40, help="batches of 512 positions to check on")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--csv", default="", help="also write the results here")
    args = ap.parse_args()

    jobs = [p.split("=", 1) for p in args.pairs]
    for src, _ in jobs:
        if not Path(src).is_file():
            sys.exit(f"missing checkpoint: {src}")
    batches = []
    if args.check_data:
        for i, b in enumerate(make_loader(args.check_data, 512, workers=0, loop=False, shuffle=False)):
            if i >= args.batches:
                break
            batches.append(b)
    device = torch.device(args.device)

    rows = []
    print(f"{'name':<20} {'weights':>8} {'MB':>6}  {'agree':>7} {'top1 32':>7} {'top1 16':>7} "
          f"{'dwp mean':>8} {'dwp max':>7}", flush=True)
    for src, name in jobs:
        t0 = time.time()
        dst = Path(args.out) / f"{name}.pt"
        weights = export(src, dst)
        row = {"name": name, "source": src, "weights": weights, "mb": dst.stat().st_size / 1e6}
        if batches:
            row.update(compare(src, dst, batches, device))
            print(f"{name:<20} {weights / 1e6:>7.2f}M {row['mb']:>6.1f}  {row['top_move_agree']:>7.2%} "
                  f"{row['top1_fp32']:>7.2%} {row['top1_fp16']:>7.2%} {row['winprob_diff_mean']:>8.4f} "
                  f"{row['winprob_diff_max']:>7.3f}  ({time.time() - t0:.0f}s)", flush=True)
        else:
            print(f"{name:<20} {weights / 1e6:>7.2f}M {row['mb']:>6.1f}", flush=True)
        rows.append(row)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    total = sum(r["mb"] for r in rows)
    print(f"\n{len(rows)} files, {total:.0f} MB in {args.out}"
          + (f"; checked on {rows[0]['positions']:,} held-out positions" if batches else ""))


if __name__ == "__main__":
    main()
