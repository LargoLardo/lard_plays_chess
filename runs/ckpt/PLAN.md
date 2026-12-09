# Earlier checkpoints against the final `small`

Written on 2026-12-08, before any of these games were played.

## Question

How strong was each network at each checkpoint saved during training? `runs/full` kept
checkpoints at 25,000, 50,000 and 100,000 steps into stage 1, at the end of stage 1
(150,000) and at the end of stage 2 (166,000), but its matches measured only the final
networks at 218,100 steps. `runs/followup` was first meant to measure these too and
dropped them (see its Change section). This is a new, shorter run.

## Setup

- 15 matches: each of `small`, `rec2` (at 4 loops) and `plain2`, at each of the five
  earlier checkpoints, against the final `small` (`runs/full/small/last.pt`).
- The original 32-bit checkpoints, with their averaged weights, as in `runs/full`.
- 400 simulations per move for both sides, as in `runs/full`'s equal-search matches. A
  fixed number of simulations does not depend on timing, so up to 6 matches run at once
  and the Lichess bot may keep running.
- The first 50 openings of `runs/pl/openings.fen`, each played with both colours: 100
  games per match, chosen by the user to keep the run to about 2 hours.
- Elo with a 95% interval computed on the 50 game pairs.
- The 218,100-step numbers are `runs/full`'s (400 games): `small` 0 by definition,
  `rec2` −31 [−55, −8], `plain2` −167 [−195, −142].

`scripts/ckpt.sh` runs it. One match, for example:

```bash
python scripts/arena.py --weights runs/full/rec2-s1/step-25000.pt --loops 4 \
    --opponent-weights runs/full/small/last.pt --openings runs/pl/openings.fen \
    --games 100 --nodes 400 --results runs/ckpt/match-nodes-rec2-025k.csv \
    --pgn runs/ckpt/match-nodes-rec2-025k.pgn
```

## Reading the result

Each number is Elo against the final `small`. 100 games give an interval about ±45 Elo
wide, so two checkpoints need to differ by about 65 Elo before the difference is clear.
Small steps late in training will not show; the overall trend should.

## Predictions

1. All three networks' 25,000-step checkpoints are more than 100 Elo behind the final
   `small`: each estimate is below −100.
2. At every checkpoint, `rec2`'s estimate is above `plain2`'s.
3. Each network gains less from 150,000 steps to the end than from 25,000 to 50,000
   steps.
