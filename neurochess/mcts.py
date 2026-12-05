"""Batched PUCT Monte-Carlo tree search.

The network is the only source of chess knowledge: there is no handcrafted
evaluation and no alpha-beta. Each simulation walks the tree by PUCT, and
leaves are gathered into batches (with virtual loss to spread them out) so
that one GPU forward pass serves many simulations.

Values are in [-1, 1]. ``W[i]`` on a node accumulates values from the point of
view of the player to move at that node, i.e. the player choosing child ``i``.

Recurrent networks can think for longer on the positions that matter. With
``deep_loops`` set, leaves are evaluated cheaply (``leaf_loops`` passes) and
the root, plus any node that reaches ``refine_visits`` visits, is evaluated
again at ``deep_loops`` passes. The deep result replaces the node's move
priors, so it steers which moves get explored; the node's value is left as
the search has already used it. Deep evaluations ride along with the next
batch of leaves, so they cost a few extra passes over a handful of positions
rather than a network call of their own.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import chess
import numpy as np

from .encoding import encode_board, legal_move_indices, winprob_to_cp


@dataclass
class SearchConfig:
    batch_size: int = 32
    cpuct_init: float = 1.75
    cpuct_base: float = 38739.0
    cpuct_factor: float = 3.9
    fpu_reduction: float = 0.33
    fpu_reduction_root: float = 0.1
    policy_temperature: float = 1.2
    max_collisions: int = 16
    cache_size: int = 400_000
    # self-play exploration
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.0
    # stop early when the runner-up can no longer catch up in the time left
    smart_pruning: bool = True
    # recurrent nets only: passes through the core per evaluation
    leaf_loops: int = 0     # new leaves; 0 = the evaluator's default
    deep_loops: int = 0     # 0 = no deep evaluations
    refine_visits: int = 0  # deep-evaluate nodes with this many visits; 0 = the root only


class Node:
    __slots__ = ("moves", "P", "N", "W", "VL", "children", "v", "terminal", "pending", "deep")

    def __init__(self) -> None:
        self.moves: list[chess.Move] | None = None  # None until expanded
        self.P = self.N = self.W = self.VL = None
        self.children: list["Node | None"] | None = None
        self.v = 0.0  # network value for the side to move here
        self.terminal: float | None = None  # exact value for the side to move here
        self.pending: list[chess.Move] | None = None
        self.deep = False  # priors come from a deep evaluation

    def expand(self, moves: list[chess.Move], priors: np.ndarray, v: float) -> None:
        n = len(moves)
        self.moves = moves
        self.P = priors
        self.N = np.zeros(n, np.int32)
        self.W = np.zeros(n, np.float32)
        self.VL = np.zeros(n, np.int32)
        self.children = [None] * n
        self.v = v
        self.pending = None

    def visits(self) -> int:
        return int(self.N.sum()) if self.N is not None else 0

    def q(self) -> float:
        """Value estimate for the side to move at this node."""
        n = self.N.sum()
        return float((self.v + self.W.sum()) / (1 + n))


@dataclass
class SearchResult:
    move: chess.Move
    q: float  # expected value for the side to move at the root, in [-1, 1]
    nodes: int
    elapsed: float
    pv: list[chess.Move]
    moves: list[chess.Move]
    visits: np.ndarray
    child_q: np.ndarray

    @property
    def score_cp(self) -> int:
        return winprob_to_cp((self.q + 1.0) / 2.0)

    def policy(self) -> np.ndarray:
        total = self.visits.sum()
        return self.visits / total if total > 0 else np.full(len(self.visits), 1.0 / len(self.visits))


def _softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    x = (x - x.max()) / temperature
    e = np.exp(x)
    return (e / e.sum()).astype(np.float32)


class MCTS:
    def __init__(self, evaluator: Callable, cfg: SearchConfig | None = None,
                 rng: np.random.Generator | None = None):
        self.evaluator = evaluator
        self.cfg = cfg or SearchConfig()
        self.rng = rng or np.random.default_rng()
        cfg = self.cfg
        if cfg.deep_loops:
            leaf = cfg.leaf_loops or getattr(evaluator, "default_loops", 1)
            if cfg.deep_loops <= leaf:
                raise ValueError(f"deep_loops ({cfg.deep_loops}) must exceed the leaf depth ({leaf})")
            if getattr(evaluator, "halt_tol", None) is not None:
                raise ValueError("deep evaluations need fixed-depth leaves, not adaptive halting")
            self._leaf_depth = leaf
        self.cache: dict = {}
        self.root: Node | None = None
        self._root_fen: str | None = None
        self._root_stack: list[chess.Move] = []

    # ------------------------------------------------------------------ tree

    def reset(self) -> None:
        self.root = None
        self._root_fen = None
        self._root_stack = []

    def _reuse_or_new_root(self, board: chess.Board) -> None:
        stack = board.move_stack
        start_fen = board.root().fen() if stack else board.fen()
        node = None
        if (self.root is not None and self.root.moves is not None and self._root_fen == start_fen
                and len(stack) >= len(self._root_stack)
                and stack[:len(self._root_stack)] == self._root_stack):
            node = self.root
            for move in stack[len(self._root_stack):]:
                try:
                    i = node.moves.index(move)
                except ValueError:
                    node = None
                    break
                node = node.children[i]
                if node is None or node.moves is None:
                    node = None
                    break
        deep = self.cfg.deep_loops > 0
        if node is None:
            node = Node()
            moves = list(board.legal_moves)
            priors, v, node_deep = self._evaluate_single(board, moves, deep)
            node.expand(moves, priors, v)
            node.deep = node_deep
        elif deep and not node.deep:
            node.P = self._evaluate_single(board, node.moves, True)[0]
            node.deep = True
        self.root = node
        self._root_fen = start_fen
        self._root_stack = list(stack)

    def _evaluate_single(self, board: chess.Board, moves: list[chess.Move], deep: bool = False):
        """-> (priors, value, deep). A deep request keeps any value already cached."""
        key = board._transposition_key()
        hit = self.cache.get(key)
        if hit is not None and (hit[2] or not deep):
            return hit
        tokens, meta = encode_board(board)
        loops = self.cfg.deep_loops if deep else self.cfg.leaf_loops
        logits, values = self._eval(tokens[None], meta[None], loops)
        priors = _softmax(logits[0][legal_move_indices(board, moves)], self.cfg.policy_temperature)
        v = hit[1] if hit is not None else float(values[0])
        self._cache_put(key, priors, v, deep)
        return priors, v, deep

    def _eval(self, tokens: np.ndarray, metas: np.ndarray, loops=None):
        if not loops:  # plain call, so any (tokens, meta) callable works as an evaluator
            return self.evaluator(tokens, metas)
        return self.evaluator(tokens, metas, loops=loops)

    def _cache_put(self, key, priors: np.ndarray, v: float, deep: bool = False) -> None:
        if len(self.cache) >= self.cfg.cache_size:
            self.cache.clear()
        self.cache[key] = (priors, v, deep)

    # ------------------------------------------------------------- selection

    def _select(self, node: Node, is_root: bool) -> int:
        cfg = self.cfg
        n = node.N + node.VL
        total = int(n.sum())
        c = cfg.cpuct_init + cfg.cpuct_factor * math.log((total + cfg.cpuct_base) / cfg.cpuct_base)
        visited = n > 0
        red = cfg.fpu_reduction_root if is_root else cfg.fpu_reduction
        fpu = node.q() - red * math.sqrt(float(node.P[visited].sum()))
        q = np.where(visited, (node.W - node.VL) / np.maximum(n, 1), fpu)
        u = c * node.P * (math.sqrt(total) if total > 0 else 1.0) / (1 + n)
        return int(np.argmax(q + u))

    def _descend(self, board: chess.Board, refine: list | None = None):
        """Walk from the root to a leaf, pushing moves on ``board``.
        Returns (path, leaf, status); status is 'terminal', 'new', 'cached' or 'collision'.
        Nodes passed on the way that have earned a deep evaluation go on ``refine``."""
        node = self.root
        path: list[tuple[Node, int]] = []
        while True:
            if refine is not None and not node.deep and node.visits() >= self.cfg.refine_visits:
                node.deep = True  # queued; never queued twice
                t, m = encode_board(board)
                refine.append((node, board._transposition_key(), legal_move_indices(board, node.moves), t, m))
            i = self._select(node, not path)
            path.append((node, i))
            board.push(node.moves[i])
            child = node.children[i]
            if child is None:
                child = node.children[i] = Node()
                moves = list(board.legal_moves)
                if not moves:
                    child.terminal = -1.0 if board.is_check() else 0.0
                    return path, child, "terminal"
                if (board.halfmove_clock >= 100 or board.is_insufficient_material()
                        or (board.halfmove_clock >= 4 and board.is_repetition(2))):
                    # A single repetition inside the search already counts as a
                    # draw: whoever could avoid it and did not, is not winning.
                    child.terminal = 0.0
                    return path, child, "terminal"
                hit = self.cache.get(board._transposition_key())
                if hit is not None:
                    child.expand(moves, hit[0], hit[1])
                    child.deep = hit[2]
                    return path, child, "cached"
                child.pending = moves
                return path, child, "new"
            if child.terminal is not None:
                return path, child, "terminal"
            if child.moves is None:
                return path, child, "collision"
            node = child

    @staticmethod
    def _backup(path, v: float, remove_virtual_loss: bool) -> None:
        for node, i in reversed(path):
            v = -v
            node.N[i] += 1
            node.W[i] += v
            if remove_virtual_loss:
                node.VL[i] -= 1

    def _run_batch(self, board: chess.Board, budget: int) -> int:
        """Runs up to ``budget`` simulations sharing one network call. Returns the number completed."""
        cfg = self.cfg
        leaves: list[tuple[list, Node]] = []
        keys, idxs = [], []
        tokens, metas = [], []
        collisions: list[list] = []
        refine: list | None = [] if cfg.deep_loops and cfg.refine_visits else None
        done = 0
        target = min(cfg.batch_size, budget)
        while done + len(leaves) < target and len(collisions) < cfg.max_collisions:
            path, leaf, status = self._descend(board, refine)
            if status == "new":
                t, m = encode_board(board)
                tokens.append(t)
                metas.append(m)
                keys.append(board._transposition_key())
                idxs.append(legal_move_indices(board, leaf.pending))
                leaves.append((path, leaf))
                for node, i in path:
                    node.VL[i] += 1
            elif status == "collision":
                collisions.append(path)
                for node, i in path:
                    node.VL[i] += 1
            else:
                self._backup(path, leaf.terminal if status == "terminal" else leaf.v, False)
                done += 1
            for _ in path:
                board.pop()

        for path in collisions:
            for node, i in path:
                node.VL[i] -= 1

        r = len(refine) if refine else 0
        if r:
            # deep positions first: the network loops on that prefix only
            counts = [cfg.deep_loops] * r + [self._leaf_depth] * len(leaves)
            logits, values = self.evaluator(np.stack([q[3] for q in refine] + tokens),
                                            np.stack([q[4] for q in refine] + metas), loops=counts)
            for j, (node, key, idx, _, _) in enumerate(refine):
                node.P = _softmax(logits[j][idx], cfg.policy_temperature)
                self._cache_put(key, node.P, node.v, True)
        elif leaves:
            logits, values = self._eval(np.stack(tokens), np.stack(metas), cfg.leaf_loops)
        if leaves:
            for j, (path, leaf) in enumerate(leaves):
                moves = leaf.pending
                priors = _softmax(logits[r + j][idxs[j]], cfg.policy_temperature)
                v = float(values[r + j])
                self._cache_put(keys[j], priors, v)
                leaf.expand(moves, priors, v)
                self._backup(path, v, True)
            done += len(leaves)
        return done

    # ---------------------------------------------------------------- search

    def search(self, board: chess.Board, nodes: int | None = None, movetime: float | None = None,
               stop: threading.Event | None = None,
               on_info: Callable[["SearchResult"], None] | None = None,
               add_noise: bool = False) -> SearchResult:
        """Search ``board`` (not modified on return).

        nodes     stop after this many new simulations
        movetime  stop after this many seconds
        Both None means search until ``stop`` is set.
        """
        cfg = self.cfg
        t0 = time.perf_counter()
        board = board.copy(stack=True)
        self._reuse_or_new_root(board)
        root = self.root
        if not root.moves:
            raise ValueError("no legal moves in this position")

        if add_noise and cfg.dirichlet_eps > 0:
            noise = self.rng.dirichlet([cfg.dirichlet_alpha] * len(root.moves)).astype(np.float32)
            root.P = (1 - cfg.dirichlet_eps) * root.P + cfg.dirichlet_eps * noise

        done = 0
        last_info = t0
        forced = len(root.moves) == 1
        while not forced:
            if stop is not None and stop.is_set():
                break
            now = time.perf_counter()
            if movetime is not None and now - t0 >= movetime:
                break
            budget = cfg.batch_size if nodes is None else nodes - done
            if budget <= 0:
                break
            ran = self._run_batch(board, budget)
            if ran == 0:
                break  # tree fully resolved
            done += ran

            if cfg.smart_pruning and done >= 4 * cfg.batch_size:
                remaining = None
                if nodes is not None:
                    remaining = nodes - done
                if movetime is not None:
                    elapsed = time.perf_counter() - t0
                    by_time = int(done / max(elapsed, 1e-6) * max(movetime - elapsed, 0.0))
                    remaining = by_time if remaining is None else min(remaining, by_time)
                if remaining is not None and len(root.N) > 1:
                    top2 = np.partition(root.N, -2)[-2:]
                    if top2[1] - top2[0] > remaining:
                        break
            if on_info is not None and time.perf_counter() - last_info >= 1.0:
                last_info = time.perf_counter()
                on_info(self._result(board, done, t0))
        return self._result(board, done, t0)

    def _result(self, board: chess.Board, done: int, t0: float) -> SearchResult:
        root = self.root
        visits = root.N.astype(np.float64)
        child_q = np.where(root.N > 0, root.W / np.maximum(root.N, 1), root.q())
        best = self._best_index(root)
        pv = [root.moves[best]]
        node = root.children[best]
        while node is not None and node.moves and node.N.sum() > 0:
            i = self._best_index(node)
            pv.append(node.moves[i])
            node = node.children[i]
        q = float(child_q[best]) if root.N[best] > 0 else root.q()
        return SearchResult(root.moves[best], q, done, time.perf_counter() - t0, pv,
                            list(root.moves), visits, child_q)

    @staticmethod
    def _best_index(node: Node) -> int:
        # A move that mates on the spot beats any visit count.
        for i, child in enumerate(node.children):
            if child is not None and child.terminal == -1.0:
                return i
        if node.N.sum() == 0:
            return int(np.argmax(node.P))
        q = np.where(node.N > 0, node.W / np.maximum(node.N, 1), -1.0)
        return int(np.argmax(node.N + 1e-3 * q))


def select_move(result: SearchResult, temperature: float, rng: np.random.Generator) -> chess.Move:
    """Sample a move from visit counts; temperature 0 plays the search's choice."""
    if temperature <= 1e-3 or result.visits.sum() == 0:
        return result.move
    p = result.visits ** (1.0 / temperature)
    p = p / p.sum()
    return result.moves[int(rng.choice(len(p), p=p))]
