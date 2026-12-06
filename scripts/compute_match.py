#!/usr/bin/env python3
"""How many training steps give a recurrent preset the same compute as a baseline?

    python scripts/compute_match.py --baseline small --baseline-steps 16000 rec8-pl rec4-pl

Times one optimiser step for every (no-gradient passes, total passes) pair a
preset's training schedule can draw, on this machine, interleaved round-robin
so thermal drift hits every configuration alike. The expected step time is
the average over the schedule (all pairs are equally likely); matched steps =
baseline steps x baseline step time / expected step time. Also prints the
block-pass estimate (forward 1, forward+backward 3) as a cross-check.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.encoding import POLICY_SIZE  # noqa: E402
from neurochess.model import PRESETS, ChessNet, default_device, policy_loss, value_loss  # noqa: E402


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def schedule(cfg):
    """All (detach, total) pairs, equally likely."""
    if not cfg.recurrent:
        return [(0, 1)]
    ks = range(max(cfg.loops_min, 1), cfg.loops_max + 1) if cfg.loops_max > 0 else [cfg.loops]
    return [(n, n + k) for n in range(cfg.detach_max + 1) for k in ks]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("presets", nargs="+")
    ap.add_argument("--baseline", default="small")
    ap.add_argument("--baseline-steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=4, help="timed steps per configuration per round")
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()

    device = torch.device(args.device)
    b = args.batch_size
    tokens = torch.randint(0, 13, (b, 64), dtype=torch.uint8, device=device)
    meta = torch.zeros((b, 3), dtype=torch.uint8, device=device)
    meta[:, 1] = 64
    idx = torch.randint(0, POLICY_SIZE, (b, 5), device=device)
    prob = torch.softmax(torch.randn(b, 5, device=device), 1)
    value = torch.rand(b, device=device)

    names = [args.baseline] + [p for p in args.presets if p != args.baseline]
    models, opts, jobs = {}, {}, []
    for name in names:
        torch.manual_seed(0)
        models[name] = ChessNet(PRESETS[name]).to(device).train()
        opts[name] = torch.optim.AdamW(models[name].parameters(), lr=1e-4)
        jobs += [(name, s) for s in schedule(PRESETS[name])]

    def step(name, detach, total):
        model, opt = models[name], opts[name]
        policy, v = model(tokens, meta, loops=total, detach=detach)
        loss = policy_loss(policy, idx, prob) + value_loss(v, value)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for name, (n, t) in jobs:  # warm up every shape once
        for _ in range(2):
            step(name, n, t)
    times = {job: 0.0 for job in jobs}
    for _ in range(args.rounds):
        for job in jobs:
            sync(device)
            t0 = time.perf_counter()
            for _ in range(args.steps):
                step(job[0], *job[1])
            sync(device)
            times[job] += (time.perf_counter() - t0) / (args.rounds * args.steps)

    base = times[(args.baseline, (0, 1))]
    base_units = 3 * PRESETS[args.baseline].n_layers
    print(f"{args.baseline}: {1000 * base:.0f} ms/step, {b / base:,.0f} pos/s, "
          f"{args.baseline_steps} steps\n")
    for name in names[1:]:
        cfg = PRESETS[name]
        pairs = schedule(cfg)
        for n, t in pairs:
            print(f"  {name} {n} free + {t - n} trained passes: {1000 * times[(name, (n, t))]:.0f} ms/step")
        mean = sum(times[(name, s)] for s in pairs) / len(pairs)
        units = sum(cfg.n_layers * (n + 3 * (t - n)) for n, t in pairs) / len(pairs)
        steps = round(args.baseline_steps * base / mean)
        print(f"{name}: expected {1000 * mean:.0f} ms/step = {mean / base:.3f}x {args.baseline} "
              f"(block-pass estimate {units / base_units:.3f}x)  ->  {steps} steps, "
              f"{steps * b / 1e6:.2f}M positions\n")


if __name__ == "__main__":
    main()
