# lard_plays_chess

Can a chess network be just as strong with fewer weights, by reusing them?

A normal network sends the board through a stack of different blocks, each with its own
weights. A **looped** network has only a couple of blocks and sends the board through
them several times. It does the same amount of work per position with a fraction of the
weights. This repo tests that idea on [neurochess](https://github.com/evanzyang91/neurochess),
Evan Yang's transformer chess engine, used with his permission.

## Result

Three networks, each trained with neurochess's full recipe (218,100 steps on 63M positions
from the Lichess evaluation database):

| Network | Blocks | Weights | Passes per position | Top move matches Stockfish | Elo, 400 positions searched per move | Elo, 0.2 s per move |
| --- | --- | --- | --- | --- | --- | --- |
| `small` (neurochess) | 8 | 14.5M | 8 | 56.5% | 0 (reference) | 0 (reference) |
| `rec2` | 2, looped 4 times | 5.1M | 8 | 54.9% | −31 | −53 |
| `plain2` | 2 | 5.0M | 2 | 51.9% | −167 | −54 |

Elo is measured against `small` over 400 games (200 openings, each played with both
colours). The 95% intervals are in [runs/full/summary.txt](runs/full/summary.txt).

- **Looping helps, but doesn't fully replace weights.** When each engine searches the same
  number of positions, `rec2` comes within 31 Elo of `small` with a third of the weights.
  It beats the plain 2-block net by 154 Elo when they play each other.
- **Looping doesn't save time.** Four loops of 2 blocks cost about as much as 8 blocks, so
  at a fixed time per move `rec2` searches no more than `small` and loses by 53 Elo.
  `plain2` is cheaper, so it searches 1.7 times as many positions. That makes up for its
  weaker network, but only to the same −54.

## Earlier experiments

| Folder | Question | Answer |
| --- | --- | --- |
| `runs/pilot` | Do more loops make a looped net stronger? | Barely. Accuracy stops improving at about 8 passes. |
| `runs/pl` | With a different training loss and a smarter search, can a looped engine beat `small` at 0.2 s per move? | No: −60 and −90 Elo. |
| `runs/diag` | Why do extra loops help so little? | Strength follows the number of distinct weights. The second pass mostly redoes the first. |
| `runs/params` | How much strength does each weight buy? (short training) | `rec2` tied `small` with 35% of the weights. Full training (above) opened a 31 Elo gap. |
| `runs/full` | Does that hold with full training? | The result above. |

`runs/pl`, `runs/params` and `runs/full` each have a plan, written before any results,
and the games from their matches.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The trained networks are in the [fp16-weights release](https://github.com/LargoLardo/lard_plays_chess/releases/tag/fp16-weights):
28 files, 467 MB. To play one, or to match two:

```bash
python -m neurochess.uci --weights full-rec2-218k.pt
python scripts/arena.py --weights full-rec2-218k.pt --loops 4 \
    --opponent-weights full-small-218k.pt --nodes 400
```

To rerun the main experiment, run `bash scripts/full.sh`. It downloads the data itself,
takes about 2.75 days on an M4 Pro, and picks up where it left off if stopped.

## What's added to neurochess

- `neurochess/model.py`: looped networks, and presets for them (`rec1`, `rec2`, `rec4`,
  `rec8`) and for plain nets of the same sizes (`plain1`, `plain2`, `plain4`).
- `neurochess/train.py`: a random loop count in training, and `--keep` for extra
  checkpoints.
- Search and play: choose the loop count with `--loops` in `scripts/arena.py`, or with the
  `Loops` option in the UCI engine. `arena.py` also reports Elo paired by opening.
- `scripts/`: a pipeline per experiment (`pilot.sh`, `pl.sh`, `params.sh`, `full.sh`), the
  analysis tools they use, and `fp16_export.py`, which made the release files.

## Credit

The engine is Evan Yang's [neurochess](https://github.com/evanzyang91/neurochess), up to
commit `2bef695`: the network, search, training and data tools. It is used with his
permission. Its original README, covering how the engine works and how to train it, is in
[docs/neurochess.md](docs/neurochess.md).
