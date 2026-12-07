# Recurrent neurochess

This repository is Evan Yang's [neurochess](https://github.com/evanzyang91/neurochess)
(up to commit `2bef695`), used with his permission, plus experiments on looped
("recurrent") networks: a few transformer blocks applied several times with the same
weights, instead of many distinct blocks applied once. [README.md](README.md) describes
the original engine.

## What was added

- **Looped networks** (`neurochess/model.py`): a core of N blocks run K times. The board
  embedding is added back in before each loop. During training the loop count is drawn
  at random from a range, so the net can run more or fewer loops when playing. Early
  stopping (adaptive halting) is optional.
- **Presets:**
  - `rec1`, `rec4` and `rec8`: 1-, 4- and 8-block cores.
  - `rec2`: a 2-block core, 4 loops, trained on 2–6.
  - `rec4-pl` and `rec8-pl`: trained with a progressive loss.
  - `plain1`, `plain2` and `plain4`: the same sizes without looping, as controls.
- **Training** (`neurochess/train.py`): loop schedules, and `--keep` to save extra
  checkpoints at given steps.
- **Search and play**: a loop count for searching (`mcts.py`, `evaluator.py`). It is set
  with `--loops` in `scripts/arena.py` and with the `Loops` option in the UCI engine
  (`uci.py`), which also has options for early stopping and for deeper evaluations at the
  root. `arena.py` also reports Elo with a 95% interval computed on game pairs (the same
  opening with both colours).
- **Scripts:**

  | Script | What it does |
  | --- | --- |
  | `scripts/pilot.sh`, `pl.sh`, `params.sh`, `full.sh` | one pipeline per experiment below: data, training, measurements, matches |
  | `scripts/depth_sweep.py` | accuracy and puzzles at each loop count, no search |
  | `scripts/loop_diagnostics.py` | what each extra pass through a looped core does |
  | `scripts/search_agreement.py` | search strength at a fixed time per move, against Stockfish's moves |
  | `scripts/compute_match.py` | training steps that give a looped net the same compute as a baseline |
  | `scripts/make_openings.py` | balanced starting positions for matches |
  | `scripts/params_summary.py` | the weights-vs-strength table |

## Experiments

Each experiment's plan, with its rules for reading the results, was written before any of
its results and is kept in its folder. Elo figures are against neurochess `small` (8
blocks, 14.54M weights), with 95% intervals.

| Folder | Question | Result |
| --- | --- | --- |
| `runs/pilot` | Do looped nets improve with more loops? | Barely. Accuracy levels off at about 8 block passes, whatever the core size. |
| `runs/pl` ([plan](runs/pl/PREREGISTERED.md)) | With a progressive loss and a search that varies depth, can a looped engine beat `small` at 0.2 s per move? | No: `rec8-pl` −90 [−118, −63], `rec4-pl` −60 [−88, −32]. |
| `runs/diag` | Why do extra loops help so little? | The plateau tracks the number of distinct weights. Pass 2 mostly recomputes from the board. |
| `runs/params` ([plan](runs/params/PLAN.md), [table](runs/params/summary.txt)) | How much strength does each weight buy, and does looping buy more? (7% of neurochess's training) | At 400 simulations, `rec2`×4 ties `small` (−14 [−48, +20]) with 35% of the weights. Looping beats a plain net of the same size for 1- and 2-block cores, not for 4. At 0.2 s per move, `plain4` +54 [+16, +93]. |
| `runs/full` ([plan](runs/full/PLAN.md)) | Does that hold with neurochess's full training (218,100 steps over 63M positions)? | At 400 simulations: `rec2`×4 vs `small` −31 [−55, −8], `plain2` vs `small` −167 [−195, −142], `rec2`×4 vs `plain2` +154 [+128, +183]. The 0.2 s matches are still running. |

## Reproducing

The pipelines download the Lichess evaluation database themselves and prepare it with
`scripts/prepare_evals.py`. For example, `bash scripts/full.sh` takes about 2.75 days on
an M4 Pro, and rerunning it resumes where it stopped. Checkpoints are not in the
repository: they are too large (233 MB each for `small`, including optimizer state).
