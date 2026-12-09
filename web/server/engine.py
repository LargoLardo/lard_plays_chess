"""The three networks from the experiment, behind one stateless move function.

Every request carries the whole game as UCI moves from the starting position, so
any container can answer any request and no game state lives on the server.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import chess

from neurochess.encoding import winprob_to_cp
from neurochess.evaluator import Evaluator
from neurochess.mcts import MCTS, SearchConfig

# id -> weights file in the fp16-weights release, and loop count for looped nets
NETWORKS = {
    "small": ("full-small-218k.pt", None),
    "rec2": ("full-rec2-218k.pt", 4),
    "plain2": ("full-plain2-218k.pt", None),
}
MIN_MOVETIME = 0.1
MAX_MOVETIME = float(os.getenv("MAX_MOVETIME", "4"))
MAX_PLIES = 1000


class Engines:
    def __init__(self, weights_dir: str | Path, device: str | None = None):
        self.searchers: dict[str, MCTS] = {}
        for key, (filename, loops) in NETWORKS.items():
            evaluator = Evaluator.from_checkpoint(str(Path(weights_dir) / filename), device, loops=loops)
            searcher = MCTS(evaluator, SearchConfig(batch_size=32))
            searcher.search(chess.Board(), nodes=32)  # warm up before the first real request
            searcher.reset()
            self.searchers[key] = searcher
        self.device = str(next(iter(self.searchers.values())).evaluator.device)
        self.lock = threading.Lock()  # one search at a time: they share the processor

    def move(self, engine: str, moves: list[str], movetime: float) -> dict:
        if engine not in self.searchers:
            raise ValueError(f"unknown engine {engine!r}; choose from {', '.join(self.searchers)}")
        if len(moves) > MAX_PLIES:
            raise ValueError("game too long")
        board = chess.Board()
        for uci in moves:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                raise ValueError(f"not a move: {uci!r}") from None
            if move not in board.legal_moves:
                raise ValueError(f"illegal move {uci} after {len(board.move_stack)} plies")
            board.push(move)
        # The same endings the page detects: mate, stalemate, bare kings, a position seen
        # three times, or 50 moves without a capture or pawn move.
        if board.is_game_over() or board.is_repetition(3) or board.halfmove_clock >= 100:
            raise ValueError("the game is already over")
        movetime = min(max(float(movetime), MIN_MOVETIME), MAX_MOVETIME)

        with self.lock:
            searcher = self.searchers[engine]
            searcher.reset()  # no tree reuse between requests: each may be a different game
            result = searcher.search(board, movetime=movetime)

        # The search reports values for the side to move; the page shows White's view.
        mover = (result.q + 1.0) / 2.0
        white = mover if board.turn == chess.WHITE else 1.0 - mover

        pv, line = [], board.copy(stack=False)
        for move in result.pv[:10]:
            if move not in line.legal_moves:
                break
            pv.append(line.san(move))
            line.push(move)

        total = float(result.visits.sum()) or 1.0
        order = sorted(range(len(result.moves)), key=lambda i: -result.visits[i])[:5]
        top = [{
            "san": board.san(result.moves[i]),
            "uci": result.moves[i].uci(),
            "share": round(float(result.visits[i]) / total, 3),
            "score": round((float(result.child_q[i]) + 1.0) / 2.0, 3),  # for the engine
        } for i in order]

        return {
            "move": result.move.uci(),
            "san": board.san(result.move),
            "white_score": round(white, 4),
            "white_cp": winprob_to_cp(white),
            "pv": pv,
            "top": top,
            "sims": result.nodes,
            "seconds": round(result.elapsed, 3),
        }
