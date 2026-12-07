# Can a recurrent engine beat neurochess under the same constraints?

Written 2026-12-03 11:18 EST, before any trained model existed. Not to be edited after results arrive.

## Engines
- **Baseline:** neurochess `small`, `runs/pilot/small/last.pt` (8 unique blocks, 16,000 steps x 512).
- **B, `rec8-pl`:** the same 8 blocks, looped. Progressive loss: 0-1 passes without gradient, then 1
  trained pass. Starts from exactly the baseline's initial weights (tested). 14,354 steps.
- **A, `rec4-pl`:** 4 unique blocks, looped. 0-3 passes without gradient, then 1-2 trained passes. 16,977 steps.

## Same constraints
- Data: the same 16 training shards, the same data order (seed 0), batch 512, the same optimiser,
  schedule shape and EMA. Validation shard held out from all training.
- Training compute: equal expected step time x steps, measured on this machine
  (`scripts/compute_match.py`: small 461 ms/step; rec8-pl 514 ms; rec4-pl 434 ms).
- Search: the same MCTS code and parameters, 0.2 s per move for both sides, same machine,
  same process, alternating moves.

## Tuning (one shot, then frozen)
Each engine's search settings are picked by `scripts/search_agreement.py`: 1,000 held-out positions
(validation shard from index 100,000), 0.2 s per move, highest share of moves within 2 win-probability
points of Stockfish's best. The grid is in `scripts/pl.sh`. The winning flags are written to
`runs/pl/<engine>.flags` and used unchanged in the match.

## The test
400 games against the baseline: 200 balanced positions from the validation shard (from index 200,000,
>= 26 pieces, Stockfish score within 0.5 +/- 0.08), each played once with each colour
(`runs/pl/openings.fen`).

**An engine beats neurochess only if the 95% interval of its Elo difference, computed on game pairs
(pentanomial), lies entirely above 0.** An interval that contains 0 is a tie, whichever way the point
estimate leans. A and B are separate tests; with two tries, an engine whose interval only just clears
0 is weak evidence.

## Supporting measurements (no pass/fail)
Depth sweep with no search: top-1 and within-2-points agreement, value error and 100,000 puzzles by
rating, at each loop count. Pilot `rec8` and `rec4`, which had no progressive loss, run through the
same tuning grid as controls: they separate the effect of the training fix from the effect of the
new search.
