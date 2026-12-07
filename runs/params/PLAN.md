# Weights vs strength: plan

Written on 2026-12-03, before any of this study's results. Driven by
`scripts/params.sh`; the table comes from `scripts/params_summary.py`.

## Questions

1. How does strength (accuracy without search, and Elo with search) grow with
   the number of distinct weights?
2. Does looping a small core buy more strength per weight than a plain net of
   the same size? This is the control that "rec1 gets 95% of the accuracy with
   24% of the weights" was missing.
3. At a fixed time per move, does a looped net's speed (smaller weights,
   fewer passes with early stopping) change the picture?

## Engines

All trained like `runs/pilot`: 16,000 steps of batch 512 over the same 8.4M
positions in the same order, seed 0, d_model 256. Only depth and weight
sharing differ.

| Engine | Distinct weights | Block passes per evaluation | Trained |
| --- | --- | --- | --- |
| plain1 | 3.41M | 1 | new |
| plain2 | 5.00M | 2 | new |
| plain4 | 8.18M | 4 | new |
| small (reference) | 14.54M | 8 | pilot |
| rec1x4, rec1x8 | 3.47M | 4, 8 | pilot rec1 (trained on 4-12 loops) |
| rec1-auto | 3.47M | adaptive, about 6 (halting tolerance 0.01) | pilot rec1 |
| rec2x4 | 5.06M | 8 | new (2-6 loops) |
| rec4x2 | 8.24M | 8 | pilot rec4 (1-3 loops) |

## Measurements

- No search (`depth_sweep.py`): top-1, near2 and puzzles, all nets.
- Matches against `small`, 200 games each (100 balanced openings from
  `runs/pl/openings.fen`, both colours), Elo with a paired 95% interval:
  - at 400 simulations per move for both sides (net quality, the main curve);
  - at 0.2 s per move for both sides (adds speed), with simulations per move
    recorded for each side.
- The 400-simulation matches run several at a time on the shared GPU, which
  only changes how long they take, since nothing in them depends on the clock. The 0.2 s matches run one
  at a time with nothing else on the GPU.
- Search settings are the defaults: no deep root evaluations, so the
  comparison is between nets, not search tricks.

## How results will be read

- "Looping buys strength per weight" needs a looped net to beat the plain
  net of its size (rec1x8 vs plain1, rec2x4 vs plain2, rec4x2 vs plain4) with
  an Elo interval that excludes 0 at 400 simulations.
- "Looped nets are faster" needs more simulations per move than `small` at
  0.2 s and a better Elo at 0.2 s than at 400 simulations.
- One seed and short training (about 7% of the real neurochess run), so the
  results describe this training budget only. Short training probably
  flatters the small nets.
- No absolute rating: Stockfish is not installed, so Elo is relative to
  `small`.
