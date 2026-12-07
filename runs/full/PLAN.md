# Full-budget replication: plan

Written on 2026-12-04, before any of this run's results. Driven by
`scripts/full.sh`; the table comes from `scripts/params_summary.py`.

## Why

In the weights-vs-strength study (`runs/params`), every net trained for
16,000 steps, about 7% of what the Lichess neurochess network got. Its
headline was that rec2 (a 2-block core looped 4 times, 5.06M weights) tied
`small` (8 blocks, 14.54M) at equal search: −14 [−48, +20] Elo. Short
training may flatter small nets, because extra training usually helps the net
with more weights more. This run gives all three nets the full budget.

## Nets

| Net | Distinct weights | Block passes per evaluation | Role |
| --- | --- | --- | --- |
| small | 14.54M | 8 | the Lichess network's architecture; the reference |
| rec2 | 5.06M | 8 (4 loops; trained on 2–6) | the looped net |
| plain2 | 5.00M | 2 | control: rec2's weights without looping |

## Training (identical for all three; only the network differs)

The three runs in README's "How the playing network was trained", with the
same data selection, learning rates and step counts:

1. 150,000 steps from scratch on 30M positions (every 4th line of the
   evaluation database from line 0). Learning rate 1e-3, warmup 2,000.
2. 16,000 steps from stage 1's averaged weights, on about 5.5M simplified
   positions (6 or fewer knights, bishops, rooks and queens) plus 3M general
   ones, none seen before. Learning rate 1e-4, warmup 500.
3. 52,100 steps from stage 2's averaged weights, on 13M simplified and 11M
   other new positions. Learning rate 3e-4, warmup 1,000, 8 shards mixed.

All at batch 512, no separate data workers (as in the study), seed 0, so every net sees the same
positions in the same order: 218,100 steps over 63M positions. The first
shard of stage 1's data (general positions) and the first shard of the
simplified set are held out for measuring.

small and then rec2 train on the GPU; plain2 trains on the CPU at the same
time, to finish about 10 hours sooner. Same 32-bit arithmetic, same starting
weights and data order, so only rounding differs between the devices.

Checkpoints are kept at five strengths for each net: 25,000, 50,000 and
100,000 steps into stage 1, the end of stage 1 (150,000), and the end
(218,100), plus the end of stage 2 (166,000). The matches below use only the
final ones.

## Measurements

- No search (`depth_sweep.py`): top-1, near2 and puzzles on the general
  held-out shard; top-1 and near2 on the simplified one.
- Matches of 400 games each (all 200 openings of `runs/pl/openings.fen`,
  both colours), Elo with a paired 95% interval:
  - at 400 simulations per move for both sides: rec2x4 vs small, plain2 vs
    small, and rec2x4 vs plain2 directly;
  - at 0.2 s per move for both sides: rec2x4 vs small and plain2 vs small,
    with simulations per move recorded for each side.
- The 400-simulation matches run three at a time on the GPU (nothing in them
  depends on the clock); the 0.2 s matches run one at a time with nothing
  else running.
- Default search settings, no deep root evaluations.

## Questions and how results will be read

1. **Does rec2 still match small at equal search?** It still matches if the
   interval for rec2x4 vs small at 400 simulations includes 0. It has fallen
   behind if the interval lies entirely below 0.
2. **Does looping still beat a plain net of the same size?** Yes if the
   interval for the direct rec2x4 vs plain2 match at 400 simulations lies
   entirely above 0. The study's figure was +146, about ±52, measured
   indirectly through small.
3. **At 0.2 s, how do rec2x4 and plain2 do against small?** Descriptive
   only. The study's figures were −16 and −9.
4. **Reproduction check:** does small reach the Lichess network's accuracy,
   Stockfish's first move "a little over half the time"? Descriptive only.

## Predictions (guesses, written down so they can be checked)

1. rec2 falls behind small: interval entirely below 0, somewhere around −50
   to −100.
2. rec2 still beats plain2, by less than the study's +146.
3. At 0.2 s, both rec2x4 and plain2 lose to small.
4. small's top-1 is between 50% and 53% on the general held-out shard.

## Caveats

- One seed per net.
- The recipe was tuned for small; the other nets might prefer other settings.
- A run whose log stops growing for 30 minutes is restarted from its last
  checkpoint (at most 1,000 steps back) by the pipeline.
- A stopped and resumed run reshuffles its data from the resume point (the
  loader's seed includes the step), so an interruption makes that net's data
  order differ slightly from the others'.
- The database is read from Lichess today, so the positions are not exactly
  the ones the Lichess network saw.
- Elo is relative to this run's small, not absolute.
- The two budgets train on different positions, so compare gaps between
  budgets, not raw numbers.
- Changed before any results: the plan first said 2 data workers. They hang
  in this environment (they cannot share memory), so batches are loaded in
  the main process instead, as in the study. This changes the data order,
  not the data or the speed.
