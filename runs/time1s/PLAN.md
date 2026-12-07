# rec2 vs plain2 at 1 s per move

Written on 2026-12-08, before any of these games were played.

## Question

At 0.2 s per move, `rec2` and `plain2` tie (−9 Elo [−32, +15], `runs/followup`). `plain2`
searches about 1.7 times as many positions in the same time, which makes up for its
weaker network (`rec2` wins by 154 Elo when both search 400 positions). Does the tie hold
with five times as long per move?

## Setup

The final networks from `runs/full` (218k steps), `rec2` at 4 loops, at 1 s per move,
with nothing else running on the machine. The first 50 openings of
`runs/pl/openings.fen`, each played with both colours: 100 games, chosen by the user to
keep the run to about 3 hours. Elo with a 95% interval computed on the 50 game pairs.

```bash
python scripts/arena.py --weights runs/full/rec2/last.pt --loops 4 \
    --opponent-weights runs/full/plain2/last.pt --openings runs/pl/openings.fen \
    --games 100 --movetime 1.0 --results runs/time1s/match-time-rec2x4-vs-plain2.csv \
    --pgn runs/time1s/match-time-rec2x4-vs-plain2.pgn
```

## Reading the result

100 games give an interval about ±45 Elo wide, so only a large gap will show.

- Interval entirely above 0: `rec2` is stronger at 1 s per move.
- Interval includes 0: no measurable difference in 100 games. Report the interval.
- Interval entirely below 0: `plain2` is stronger at 1 s per move.

## Prediction

`rec2` scores better than at 0.2 s: the Elo estimate is above −9. Extra search is worth
less the more an engine already searches, so `plain2`'s fixed 1.7 times as many positions
should count for less. The interval may still include 0.
