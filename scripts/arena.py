#!/usr/bin/env python3
"""Play matches to measure strength.

Against Stockfish with a capped rating (gives an absolute estimate):
    python scripts/arena.py --weights runs/base/best.pt \
        --opponent /usr/bin/stockfish --opponent-elo 2200 --games 100 --movetime 1.0

Against another checkpoint (did this training run help?):
    python scripts/arena.py --weights new.pt --opponent-weights old.pt --games 200 --nodes 400

Recurrent checkpoints take a loop count or a halting threshold per side:
    python scripts/arena.py --weights runs/rec1/best.pt --loops 12 \
        --opponent-weights runs/small/best.pt --games 200 --nodes 400

and can think longer where it matters (cheap leaves, deep root and busy nodes):
    python scripts/arena.py --weights runs/pl/rec8-pl/last.pt --loops 1 --deep-loops 2 \
        --refine-visits 32 --opponent-weights runs/pilot/small/last.pt \
        --openings runs/pl/openings.fen --games 400 --movetime 0.2 --results runs/pl/match.csv

Each opening is played twice, once with each colour. The final Elo interval
treats those two games as a pair (pentanomial), which is tighter and more
honest than counting the games as independent.

Stockfish's UCI_Elo scale is anchored to engine rating lists at long time
controls, so treat the number as a consistent yardstick, not as a Lichess
rating. The only way to get a Lichess rating is to play rated games there.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.evaluator import Evaluator  # noqa: E402
from neurochess.mcts import MCTS, SearchConfig  # noqa: E402

# Short, balanced opening stems so games do not repeat.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5", "e2e4 e7e5 g1f3 b8c6 f1c4", "e2e4 c7c5 g1f3 d7d6 d2d4",
    "e2e4 c7c5 g1f3 b8c6 d2d4", "e2e4 e7e6 d2d4 d7d5 b1c3", "e2e4 c7c6 d2d4 d7d5 b1c3",
    "d2d4 d7d5 c2c4 e7e6 b1c3", "d2d4 d7d5 c2c4 c7c6 g1f3", "d2d4 g8f6 c2c4 g7g6 b1c3",
    "d2d4 g8f6 c2c4 e7e6 g1f3", "c2c4 e7e5 b1c3 g8f6 g1f3", "g1f3 d7d5 g2g3 g8f6 f1g2",
    "e2e4 e7e5 g1f3 g8f6 f3e5", "e2e4 d7d6 d2d4 g8f6 b1c3", "d2d4 g8f6 c1g5 e7e6 e2e4",
    "e2e4 c7c5 b1c3 b8c6 g2g3",
]


class NetPlayer:
    def __init__(self, weights: str, device: str, nodes: int | None, movetime: float | None, batch: int,
                 loops: int | None = None, halt_tol: float | None = None,
                 deep_loops: int = 0, refine_visits: int = 0):
        self.evaluator = Evaluator.from_checkpoint(weights, device or None, loops=loops, halt_tol=halt_tol)
        self.mcts = MCTS(self.evaluator, SearchConfig(batch_size=batch, deep_loops=deep_loops,
                                                      refine_visits=refine_visits))
        self.nodes, self.movetime = nodes, movetime
        self.moves = self.simulations = 0
        self.seconds = 0.0
        self.mcts.search(chess.Board(), nodes=4 * batch)  # warm-up, so game 1's clock is fair
        self.mcts.reset()
        self.evaluator.evals = self.evaluator.block_passes = 0

    def new_game(self) -> None:
        self.mcts.reset()

    def play(self, board: chess.Board) -> chess.Move:
        result = self.mcts.search(board, nodes=self.nodes, movetime=self.movetime)
        self.moves += 1
        self.simulations += result.nodes
        self.seconds += result.elapsed
        return result.move

    def close(self) -> None:
        pass


class UciPlayer:
    def __init__(self, path: str, elo: int | None, movetime: float, threads: int = 1):
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        opts: dict = {"Threads": threads}
        if elo:
            opts.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
        self.engine.configure(opts)
        self.limit = chess.engine.Limit(time=movetime)

    def new_game(self) -> None:
        pass

    def play(self, board: chess.Board) -> chess.Move:
        return self.engine.play(board, self.limit).move

    def close(self) -> None:
        self.engine.quit()


def elo_from_score(score: float, n: int) -> tuple[float, float]:
    """Elo difference and an approximate 95% half-width."""
    s = min(max(score, 0.5 / n), 1 - 0.5 / n)
    elo = -400 * math.log10(1 / s - 1)
    se = math.sqrt(s * (1 - s) / n)
    lo = -400 * math.log10(1 / max(s - 1.96 * se, 1e-3) - 1)
    hi = -400 * math.log10(1 / min(s + 1.96 * se, 1 - 1e-3) - 1)
    return elo, (hi - lo) / 2


def pentanomial_elo(pair_scores: list[float]) -> tuple[float, float, float]:
    """Elo and 95% interval from game pairs (each pair: same opening, both colours).
    ``pair_scores`` are the mean score of each pair, in {0, .25, .5, .75, 1}."""
    x = np.asarray(pair_scores, float)
    n = len(x)
    s = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.5

    def elo(p):
        p = min(max(p, 1e-3), 1 - 1e-3)
        return -400 * math.log10(1 / p - 1)
    return elo(s), elo(s - 1.96 * se), elo(s + 1.96 * se)


def load_openings(path: str) -> list[str]:
    """One opening per line: a FEN, or UCI moves from the start position."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def opening_board(opening: str) -> chess.Board:
    if "/" in opening:
        return chess.Board(opening)
    board = chess.Board()
    for uci in opening.split():
        board.push_uci(uci)
    return board


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--opponent", default="", help="path to a UCI engine such as Stockfish")
    ap.add_argument("--opponent-elo", type=int, default=0, help="UCI_Elo cap for the opponent")
    ap.add_argument("--opponent-weights", default="", help="another neurochess checkpoint")
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=0, help="simulations per move for our side")
    ap.add_argument("--movetime", type=float, default=1.0, help="seconds per move (both sides)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--pgn", default="", help="append games to this PGN file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loops", type=int, default=None, help="core passes for a recurrent --weights net")
    ap.add_argument("--halt-tol", type=float, default=None, help="adaptive depth for --weights instead")
    ap.add_argument("--opponent-loops", type=int, default=None)
    ap.add_argument("--opponent-halt-tol", type=float, default=None)
    ap.add_argument("--deep-loops", type=int, default=0, help="recurrent --weights: passes for the root "
                    "and busy nodes; 0 = off")
    ap.add_argument("--refine-visits", type=int, default=0, help="deep-evaluate nodes with this many "
                    "visits; 0 = the root only")
    ap.add_argument("--opponent-deep-loops", type=int, default=0)
    ap.add_argument("--opponent-refine-visits", type=int, default=0)
    ap.add_argument("--openings", default="", help="file of FENs or UCI move stems, one per line")
    ap.add_argument("--results", default="", help="append one CSV row per game")
    args = ap.parse_args()

    nodes = args.nodes or None
    movetime = None if nodes else args.movetime
    ours = NetPlayer(args.weights, args.device, nodes, movetime, args.batch_size, args.loops, args.halt_tol,
                     args.deep_loops, args.refine_visits)
    if args.opponent_weights:
        theirs = NetPlayer(args.opponent_weights, args.device, nodes, movetime, args.batch_size,
                           args.opponent_loops, args.opponent_halt_tol,
                           args.opponent_deep_loops, args.opponent_refine_visits)
        their_name = Path(args.opponent_weights).parent.name or Path(args.opponent_weights).stem
    elif args.opponent:
        theirs = UciPlayer(args.opponent, args.opponent_elo or None, args.movetime)
        their_name = f"{Path(args.opponent).name}" + (f"@{args.opponent_elo}" if args.opponent_elo else "")
    else:
        ap.error("give --opponent or --opponent-weights")

    openings = load_openings(args.openings) if args.openings else OPENINGS
    if args.games > 2 * len(openings):
        print(f"warning: {args.games} games but only {len(openings)} openings; games will repeat",
              file=sys.stderr)
    # A given opening file is played in file order, so reruns and resumed runs
    # replay the same games; the built-in stems are shuffled by --seed.
    order = np.arange(len(openings)) if args.openings else np.random.default_rng(args.seed).permutation(len(openings))
    w = d = l = 0
    pair_scores: list[float] = []
    first_score = 0.5
    start = 0
    if args.results and Path(args.results).exists():  # resume an interrupted match
        with open(args.results, newline="") as f:
            for row in csv.DictReader(f):
                score, g = float(row["score"]), int(row["game"])
                assert g == start, f"{args.results}: games out of order at {g}"
                w, d, l = w + (score == 1.0), d + (score == 0.5), l + (score == 0.0)
                if g % 2 == 0:
                    first_score = score
                else:
                    pair_scores.append((first_score + score) / 2)
                start += 1
        if start:
            print(f"resuming after {start} games in {args.results}: +{w} ={d} -{l}", flush=True)
    try:
        for g in range(start, args.games):
            # each opening is played twice, once with each colour
            oi = int(order[(g // 2) % len(openings)])
            board = opening_board(openings[oi])
            we_are_white = (g % 2 == 0) == (board.turn == chess.WHITE)  # first game: we move first
            ours.new_game()
            theirs.new_game()
            while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
                player = ours if board.turn == we_are_white else theirs
                board.push(player.play(board))
            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                d += 1
                score = 0.5
            elif outcome.winner == we_are_white:
                w += 1
                score = 1.0
            else:
                l += 1
                score = 0.0
            if g % 2 == 0:
                first_score = score
            else:
                pair_scores.append((first_score + score) / 2)
            if args.results:
                new = not Path(args.results).exists()
                with open(args.results, "a") as f:
                    if new:
                        f.write("game,opening,we_are_white,score,plies,result\n")
                    f.write(f"{g},{oi},{int(we_are_white)},{score},{len(board.move_stack)},"
                            f"{board.result(claim_draw=True)}\n")
            n = w + d + l
            elo, margin = elo_from_score((w + 0.5 * d) / n, n)
            print(f"game {n}: +{w} ={d} -{l}  score {(w + 0.5 * d) / n:.3f}  "
                  f"elo diff {elo:+.0f} +/- {margin:.0f}", flush=True)
            if args.pgn:
                game = chess.pgn.Game.from_board(board)
                game.headers["Round"] = str(g + 1)
                game.headers["White"] = "neurochess" if we_are_white else their_name
                game.headers["Black"] = their_name if we_are_white else "neurochess"
                game.headers["Result"] = board.result(claim_draw=True)
                with open(args.pgn, "a") as f:
                    print(game, file=f, end="\n\n")
    finally:
        ours.close()
        theirs.close()

    n = w + d + l
    if n:
        elo, margin = elo_from_score((w + 0.5 * d) / n, n)
        print(f"\nvs {their_name}: +{w} ={d} -{l} over {n} games, elo diff {elo:+.0f} +/- {margin:.0f}")
        if len(pair_scores) >= 2:
            pe, lo, hi = pentanomial_elo(pair_scores)
            print(f"paired by opening ({len(pair_scores)} pairs): elo diff {pe:+.0f}, "
                  f"95% interval [{lo:+.0f}, {hi:+.0f}]")
        for side, player in (("ours", ours), ("theirs", theirs)):
            if isinstance(player, NetPlayer) and player.evaluator.evals:
                ev = player.evaluator
                print(f"{side}: {player.simulations / max(player.moves, 1):.0f} simulations per move, "
                      f"{player.seconds / max(player.moves, 1):.3f} s per move, "
                      f"{ev.block_passes / ev.evals:.2f} block passes per evaluation")
        if args.opponent_elo:
            print(f"estimated rating on Stockfish's UCI_Elo scale: {args.opponent_elo + elo:.0f}")


if __name__ == "__main__":
    main()
