# Follow-up matches to the full run

Written on 2026-12-07, after `runs/full` finished and before any of these games were
played. Every match uses the same setup as `runs/full`: the 200 openings in
`runs/pl/openings.fen`, each played with both colours (400 games), and Elo with a 95%
interval computed on the 200 game pairs. `rec2` always runs 4 loops.

## Questions

1. **Do the 16-bit copies play like the originals?** Each of the three final nets
   (`small`, `rec2`, `plain2` at 218k steps) plays its own 16-bit copy from
   `weights/fp16`, at 400 simulations per move.
2. **Are `rec2` and `plain2` the same strength at equal time?** They play each other
   directly at 0.2 s per move. `runs/full` only compared them through `small`:
   −53 and −54, a difference of +1 with an interval about ±34 wide.

The node-limited matches don't depend on timing, so several share the GPU at once. The
timed match runs alone, after them.

## Reading the results

- Q1: if a match's interval includes 0, the copy plays the same as far as 400 games can
  tell. Report the interval either way.
- Q2: if the interval includes 0, there is no measurable difference at 0.2 s. Report how
  wide the interval is.

## Predictions

1. Each 16-bit copy is within 20 Elo of its original, and every interval includes 0.
2. The interval includes 0.

## Change

At first this plan also measured each net's earlier checkpoints against the final `small`
(15 matches). On 2026-12-07 at about 20:05 the user dropped them. Three had played about
20 games each; those games were deleted unread, and their results are not used.
