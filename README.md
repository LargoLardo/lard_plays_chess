<h1 align="center">RecurrentLardo</h1>

<p align="center">
  <a href="https://github.com/LargoLardo/lard_plays_chess/actions/workflows/tests.yml"><img alt="tests" src="https://img.shields.io/github/actions/workflow/status/LargoLardo/lard_plays_chess/tests.yml?branch=main&label=tests&logo=github"></a>
  <img alt="python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-orange?logo=python&logoColor=white">
  <a href="https://lichess.org/@/RecurrentLardo"><img alt="lichess rapid" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FRecurrentLardo&query=%24.perfs.rapid.rating&label=lichess%20rapid&logo=lichess&logoColor=white&color=brightgreen"></a>
  <a href="https://lichess.org/@/RecurrentLardo"><img alt="games played" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FRecurrentLardo&query=%24.count.all&label=games%20played&logo=lichess&logoColor=white&color=blue"></a>
</p>

Can a chess network be just as strong with fewer weights, if it reuses them?

A normal network passes the board through a stack of blocks, each with its own weights. A
**looped** network has only a couple of blocks and passes the board through them several
times, so it does the same amount of work per position with a fraction of the weights.
This repo tests that idea on [neurochess](https://github.com/evanzyang91/neurochess),
Evan Yang's transformer chess engine.

The short answer: looping makes a small network's evaluation much stronger, but not as strong as a big
one, and it doesn't make it any faster, meaning a plain small network of the same size will catch up in overall move strength through speed.

## Result

Three networks were trained with neurochess's full recipe (218,100 steps on 63M positions
from the Lichess evaluation database):

- `small`: neurochess's own network, 8 blocks.
- `rec2`: 2 blocks looped 4 times. That is the same 8 block passes per position as
  `small`, with a third of the weights.
- `plain2`: the same 2 blocks, run once.

Each box below is one pass through a block. The number says which block, so boxes with the
same number share their weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/networks-dark.svg">
  <img alt="small runs eight different blocks, numbered 1 to 8. rec2 runs blocks 1 and 2 four times over: the same eight passes with a third of the weights. plain2 runs blocks 1 and 2 once." src="docs/diagrams/networks-light.svg">
</picture>

Each played `small` for 400 games: 200 openings, each played with both colours. The last
two columns give Elo against `small`, with 95% intervals.

| Network | Weights | Block passes | Top move matches Stockfish | 400 positions searched per move | 0.2 s per move |
| --- | --- | --- | --- | --- | --- |
| `small` | 14.5M | 8 | 56.5% | reference | reference |
| `rec2` | 5.1M | 8 | 54.9% | −31 [−55, −8] | −53 [−77, −29] |
| `plain2` | 5.0M | 2 | 51.9% | −167 [−195, −142] | −54 [−78, −31] |

**When each engine searches the same number of positions, looping makes up most of the
missing weights.** `rec2` scores 45.5% against `small` (+87 =190 −123), 31 Elo behind. Against
`plain2`, the same blocks without the loop, it wins by 154 Elo.

**At a fixed time per move, looping buys nothing.** Four loops of 2 blocks cost about as
much as 8 blocks. So at 0.2 s per move `rec2` searches no more positions than `small`, and
falls 53 Elo behind. `plain2` is cheaper and searches 1.7 times as many positions in the
same time, which makes up for its weaker network. Played against each other at 0.2 s,
`rec2` and `plain2` tie: −9 Elo [−32, +15]. Given 1 s per move instead, `rec2` edged
ahead, +17 Elo [−28, +63], but 100 games are too few to tell that apart from a tie.

`rec2` also plays rapid on Lichess as
[RecurrentLardo](https://lichess.org/@/RecurrentLardo).

## How it got here

Each run has its own folder in `runs/`, in this order:

| Folder | Question | Answer |
| --- | --- | --- |
| `runs/pilot` | Do more loops make a looped network stronger? | Barely. Accuracy stops improving at about 8 passes. |
| `runs/pl` | With a different training loss and a smarter search, can a looped engine beat `small` at 0.2 s per move? | No: −60 and −90 Elo. |
| `runs/diag` | Why do extra loops help so little? | Strength follows the number of distinct weights. The second pass mostly redoes the first. |
| `runs/params` | How much strength does each weight buy? (short training) | `rec2` tied `small` with 35% of the weights. |
| `runs/full` | Does that hold with full training? | Not quite: `rec2` falls 31 Elo behind (the result above). |
| `runs/followup` | Do the 16-bit release weights play like the originals? Are `rec2` and `plain2` really tied at 0.2 s? | Yes to both. |
| `runs/time1s` | With 1 s per move, does `plain2`'s speed still make up for its weaker network? | Can't tell yet: `rec2` led by 17 Elo [−28, +63] over 100 games. |
| `runs/ckpt` | How strong was each network at the checkpoints saved during training? | `small` was at full strength by 100,000 of its 218,100 steps. `rec2` kept gaining to the end, and led `plain2` at every checkpoint. |

`runs/pl`, `runs/params`, `runs/full`, `runs/followup`, `runs/time1s` and `runs/ckpt` each have a plan,
written before any of their games were played, and the games themselves.

## Inside the engine

neurochess follows Lc0's transformer design: one token per square, attention between all
64 squares, and a policy head that scores each move by matching its from-square to its
to-square. This is `rec2`. `small` and `plain2` differ only in their blocks, as above.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/rec2-dark.svg">
  <img alt="Inside rec2: the board, seen from the side to move, becomes one token per square. The tokens go through block 1 and block 2 four times; before each loop after the first, the state is normalised and the board is added back in. A policy head gives 4,288 move odds and a value head an evaluation. Each block is attention with 8 heads, steered by smolgen, then a feed-forward layer, each with a skip connection." src="docs/diagrams/rec2-light.svg">
</picture>

To pick a move, the engine searches a tree of positions, asking the network about 32 of them
at a time:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/search-dark.svg">
  <img alt="The search: select 32 positions not yet in the tree, evaluate them with the network in one batch, pass each evaluation back up its path with the sign flipped at every move, and repeat. When the time is up, play the move searched the most." src="docs/diagrams/search-light.svg">
</picture>

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The trained networks are in the [fp16-weights release](https://github.com/LargoLardo/lard_plays_chess/releases/tag/fp16-weights):
28 files, 467 MB. They are 16-bit copies, which play the same as the originals: over 400
games against them, each final network's copy scored within 3 Elo, and every interval
included 0. To play one, or to match two:

```bash
python -m neurochess.uci --weights full-rec2-218k.pt
python scripts/arena.py --weights full-rec2-218k.pt --loops 4 \
    --opponent-weights full-small-218k.pt --nodes 400
```

To connect the engine to a Lichess bot account, see [docs/lichess.md](docs/lichess.md). To play
the three networks in a browser, where they run on your own GPU or CPU, see
[web/README.md](web/README.md).

To rerun the main experiment, run `bash scripts/full.sh`. It downloads the data itself,
takes about 2.75 days on an M4 Pro, and picks up where it left off if stopped.
After it, `bash scripts/fp16_all.sh` makes the 16-bit copies, `bash scripts/followup.sh`
reruns the follow-up matches and `bash scripts/ckpt.sh` the matches between checkpoints.

## What's added to neurochess

- `neurochess/model.py`: looped networks, and presets for them (`rec1`, `rec2`, `rec4`,
  `rec8`) and for plain networks of the same sizes (`plain1`, `plain2`, `plain4`).
- `neurochess/train.py`: a random loop count in training, and `--keep` for extra
  checkpoints.
- Search and play: choose the loop count with `--loops` in `scripts/arena.py`, or with the
  `Loops` option in the UCI engine. `arena.py` also reports Elo paired by opening.
- `scripts/`: a pipeline per experiment (`pilot.sh`, `pl.sh`, `params.sh`, `full.sh`,
  `followup.sh`, `ckpt.sh`), the analysis tools they use, and `fp16_export.py`, which made
  the release files.
- `web/`: a website for playing the three networks, which run in the browser, and
  `scripts/export_onnx.py`, which converts them for it.

## Credit

The engine is Evan Yang's [neurochess](https://github.com/evanzyang91/neurochess), up to
commit `2bef695`: the network, search, training and data tools. It is used with his
permission. Its original README, covering how the engine works and how to train it, is in
[docs/neurochess.md](docs/neurochess.md).
