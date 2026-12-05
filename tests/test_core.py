import math
import random

import chess
import numpy as np
import pytest
import torch

from neurochess.data import ShardDataset, ShardWriter
from neurochess.encoding import (POLICY_SIZE, cp_to_winprob, encode_board, index_to_move,
                                 legal_move_indices, move_to_index, winprob_to_cp)
from neurochess.evaluator import Evaluator, UniformEvaluator
from neurochess.mcts import MCTS, SearchConfig
from neurochess.model import PRESETS, ChessNet, hl_gauss_targets, policy_loss, value_loss
from neurochess.timeman import allocate


def random_positions(n_games=30, seed=0):
    rng = random.Random(seed)
    for _ in range(n_games):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            yield board
            board.push(rng.choice(list(board.legal_moves)))


def test_move_index_roundtrip_and_uniqueness():
    promos = 0
    for board in random_positions():
        moves = list(board.legal_moves)
        idx = legal_move_indices(board, moves)
        assert len(set(idx.tolist())) == len(moves)
        assert idx.min() >= 0 and idx.max() < POLICY_SIZE
        for m, i in zip(moves, idx):
            assert index_to_move(int(i), board) == m
            promos += m.promotion is not None
    # promotions need a dedicated position to be sure they are covered
    board = chess.Board("1n2k3/P1P5/8/8/8/8/5p1p/K5R1 w - - 0 1")
    for b in (board, board.mirror()):
        moves = list(b.legal_moves)
        assert any(m.promotion == chess.KNIGHT for m in moves)
        idx = legal_move_indices(b, moves)
        assert len(set(idx.tolist())) == len(moves)
        for m, i in zip(moves, idx):
            assert index_to_move(int(i), b) == m


def test_encoding_is_colour_symmetric():
    for board in random_positions(10, seed=1):
        t1, m1 = encode_board(board)
        t2, m2 = encode_board(board.mirror())
        assert np.array_equal(t1, t2) and np.array_equal(m1, m2)
        mirrored = board.mirror()
        a = sorted(legal_move_indices(board, list(board.legal_moves)).tolist())
        b = sorted(legal_move_indices(mirrored, list(mirrored.legal_moves)).tolist())
        assert a == b


def test_encoding_details():
    board = chess.Board()
    tokens, meta = encode_board(board)
    assert tokens[chess.E1] == 6 and tokens[chess.E8] == 12 and tokens[chess.A2] == 1
    assert meta.tolist() == [15, 64, 0]
    # en passant only when capturable
    board = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
    assert encode_board(board)[1][1] == chess.E3 ^ 56
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    assert encode_board(board)[1][1] == 64
    assert abs(cp_to_winprob(0) - 0.5) < 1e-9
    assert abs(winprob_to_cp(cp_to_winprob(150)) - 150) <= 1


def test_model_shapes_and_losses():
    model = ChessNet(PRESETS["tiny"])
    boards = [b.copy() for b, _ in zip(random_positions(2, seed=2), range(8))]
    enc = [encode_board(b) for b in boards]
    tokens = torch.from_numpy(np.stack([e[0] for e in enc]))
    meta = torch.from_numpy(np.stack([e[1] for e in enc]))
    policy, value = model(tokens, meta)
    assert policy.shape == (8, POLICY_SIZE) and value.shape == (8, model.cfg.value_bins)
    ev = model.expected_value(value)
    assert ((ev > 0) & (ev < 1)).all()

    t = hl_gauss_targets(torch.tensor([0.0, 0.5, 1.0, 0.3]), 64)
    assert torch.allclose(t.sum(1), torch.ones(4), atol=1e-5)
    centers = (torch.arange(64) + 0.5) / 64
    assert abs(float((t[3] * centers).sum()) - 0.3) < 0.01

    idx = torch.tensor([[5, -1], [7, 9]] * 4)
    prob = torch.tensor([[1.0, 0.0], [0.5, 0.5]] * 4)
    loss = policy_loss(policy, idx, prob) + value_loss(value, torch.rand(8))
    loss.backward()
    assert torch.isfinite(loss)


def test_shards_roundtrip(tmp_path):
    w = ShardWriter(str(tmp_path), "t", k=2, shard_size=64)
    n = 0
    for board in random_positions(2, seed=3):
        tokens, meta = encode_board(board)
        w.add(tokens, meta, [n % 4000], [1.0], 0.25)
        n += 1
    w.close()
    ds = ShardDataset(str(tmp_path), batch_size=16, k=4, loop=False, shuffle=False)
    seen = 0
    for batch in ds:
        assert batch["pol_idx"].shape[1] == 4
        assert (batch["pol_idx"][:, 1:] == -1).all()
        assert torch.allclose(batch["value"], torch.full_like(batch["value"], 0.25))
        seen += len(batch["value"])
    assert seen == n


def uct(nodes_batch=8):
    return MCTS(UniformEvaluator(), SearchConfig(batch_size=nodes_batch), np.random.default_rng(0))


def test_mcts_finds_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    result = uct().search(board, nodes=400)
    assert result.move == chess.Move.from_uci("a1a8")
    assert board.fen() == "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"  # caller's board untouched


def test_mcts_avoids_mate_in_one_and_finds_mate_in_two():
    # Black must deal with Qxf7#
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    result = uct().search(board, nodes=3000)
    board.push(result.move)
    after = board.copy()
    mates = []
    for m in after.legal_moves:
        after.push(m)
        mates.append(after.is_checkmate())
        after.pop()
    assert not any(mates)

    # rook ladder, mate in two: 1.Rb7 Kg8 2.Ra8# (or 1.Ra7 and 2.Rb8#)
    board = chess.Board("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1")
    result = uct().search(board, nodes=6000)
    assert result.move.uci() in ("b1b7", "a2a7")
    assert result.q > 0.5


def test_mcts_tree_reuse_and_visit_accounting():
    mcts = uct()
    board = chess.Board()
    r1 = mcts.search(board, nodes=200)
    assert r1.nodes == 200 and int(r1.visits.sum()) == 200
    child_visits = int(r1.visits[r1.moves.index(r1.move)])
    board.push(r1.move)
    reply = next(iter(board.legal_moves))
    board.push(reply)
    r2 = mcts.search(board, nodes=50)
    assert r2.nodes == 50
    assert r2.visits.sum() >= 50
    assert child_visits > 0
    # no virtual loss left behind
    stack = [mcts.root]
    while stack:
        node = stack.pop()
        if node.moves is None:
            continue
        assert (node.VL == 0).all()
        stack += [c for c in node.children if c is not None]


def test_mcts_with_network_and_time_limit():
    evaluator = Evaluator(ChessNet(PRESETS["tiny"]), "cpu")
    mcts = MCTS(evaluator, SearchConfig(batch_size=8))
    result = mcts.search(chess.Board(), movetime=0.3)
    assert result.move in chess.Board().legal_moves
    assert result.nodes > 0 and result.elapsed < 2.0
    assert -1.0 <= result.q <= 1.0


def test_repetition_is_a_draw_in_search():
    board = chess.Board("6k1/8/8/8/8/8/8/R5K1 w - - 0 1")
    for uci in ["a1a2", "g8h8", "a2a1", "h8g8"]:
        board.push_uci(uci)
    mcts = uct()
    mcts.search(board, nodes=100)
    root = mcts.root
    # Ra2 recreates a position already seen in the game: scored as a draw
    repeat = root.children[root.moves.index(chess.Move.from_uci("a1a2"))]
    assert repeat is not None and repeat.terminal == 0.0
    fresh = root.children[root.moves.index(chess.Move.from_uci("a1a3"))]
    assert fresh is not None and fresh.terminal is None


def test_time_allocation():
    assert 5 < allocate(600, 0, ply=0) < 20
    assert allocate(600, 0, ply=40) > allocate(600, 0, ply=0)
    assert allocate(5, 0, ply=100) <= 1.0
    assert allocate(0.1, 0, ply=100) >= 0.02
    assert allocate(60, 5, ply=60) > 4


def _batch(n=16, seed=3):
    boards = [b.copy() for b, _ in zip(random_positions(4, seed=seed), range(n))]
    enc = [encode_board(b) for b in boards]
    return torch.from_numpy(np.stack([e[0] for e in enc])), torch.from_numpy(np.stack([e[1] for e in enc]))


def test_recurrent_depth_fixed_and_sampled():
    torch.manual_seed(0)
    model = ChessNet(PRESETS["tiny-rec"]).eval()
    tokens, meta = _batch()
    p_default, _ = model(tokens, meta)
    p3, _ = model(tokens, meta, loops=3)
    p1, _ = model(tokens, meta, loops=1)
    assert torch.equal(p_default, p3)  # eval mode uses cfg.loops = 3
    assert not torch.allclose(p1, p3)
    model.train()
    assert {model.pick_loops(None) for _ in range(300)} == {2, 3, 4}
    policy, value = model(tokens, meta)
    (policy_loss(policy, torch.zeros(16, 1, dtype=torch.long), torch.ones(16, 1)) +
     value_loss(value, torch.rand(16))).backward()
    assert model.inject.weight.grad is not None


def test_adaptive_depth_matches_fixed_depth_per_position():
    torch.manual_seed(0)
    model = ChessNet(PRESETS["tiny-rec"]).eval()
    with torch.no_grad():  # default init gives near-constant outputs; spread them out
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(8)
    tokens, meta = _batch()
    fixed = {r: model(tokens, meta, loops=r) for r in range(1, 7)}

    def kl(r):  # change between pass r-1 and pass r, per position
        terms = []
        for new, old in zip(fixed[r], fixed[r - 1]):
            lp, lq = torch.log_softmax(new, -1), torch.log_softmax(old, -1)
            terms.append((lp.exp() * (lp - lq)).sum(-1))
        return terms[0] + terms[1]

    s = kl(2).sort().values  # threshold between the 8th and 9th value: half the batch stops at pass 2
    tol = ((s[7] + s[8]) / 2).item()
    p, v, used = model.adaptive(tokens, meta, tol, max_loops=6)
    assert torch.equal(used == 2, kl(2) < tol)
    assert len(set(used.tolist())) > 1
    for i, r in enumerate(used.tolist()):
        assert torch.allclose(p[i], fixed[r][0][i], atol=1e-4)
        assert torch.allclose(v[i], fixed[r][1][i], atol=1e-4)
    _, _, used = model.adaptive(tokens, meta, 0.0, max_loops=5)
    assert (used == 5).all()
    _, _, used = model.adaptive(tokens, meta, 1e9, max_loops=5)
    assert (used == 2).all()  # min_loops = cfg.loops_min = 2


def test_non_recurrent_net_is_unchanged():
    model = ChessNet(PRESETS["tiny"]).eval()
    assert not any("inject" in k for k in model.state_dict())
    tokens, meta = _batch(4)
    with pytest.raises(ValueError):
        model(tokens, meta, loops=2)
    with pytest.raises(ValueError):
        model.adaptive(tokens, meta, 1e-3)


def test_evaluator_counts_block_passes():
    model = ChessNet(PRESETS["tiny-rec"])
    tokens, meta = (t.numpy() for t in _batch(8))
    ev = Evaluator(model, "cpu", loops=4)
    ev(tokens, meta)
    assert ev.block_passes == 8 * 4 * model.cfg.n_layers
    ev = Evaluator(model, "cpu", halt_tol=1e9)
    ev(tokens, meta)
    assert ev.block_passes == 8 * 2 * model.cfg.n_layers  # stops at min_loops


def _spread(model, scale=8):
    """Default init gives near-constant outputs; spread them out so depth matters."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(scale)
    return model


def test_recurrent_net_starts_from_the_plain_nets_weights():
    torch.manual_seed(5)
    plain = ChessNet(PRESETS["small"])
    after_plain = torch.get_rng_state()
    torch.manual_seed(5)
    rec = ChessNet(PRESETS["rec8-pl"])
    assert torch.equal(torch.get_rng_state(), after_plain)  # data order etc. unaffected
    rs = rec.state_dict()
    for k, v in plain.state_dict().items():
        assert torch.equal(v, rs[k]), k
    assert set(rs) - set(plain.state_dict()) == {"inject_ln.weight", "inject_ln.bias",
                                                  "inject.weight", "inject.bias"}


def test_train_schedules():
    rng = random.Random(0)
    rec8 = ChessNet(PRESETS["rec8-pl"])
    assert {rec8.train_schedule(rng) for _ in range(200)} == {(0, 1), (1, 2)}
    rec4 = ChessNet(PRESETS["rec4-pl"])
    seen = {rec4.train_schedule(rng) for _ in range(500)}
    assert seen == {(n, n + k) for n in range(4) for k in (1, 2)}
    assert ChessNet(PRESETS["tiny"]).train_schedule(rng) == (0, 1)
    state = torch.get_rng_state()
    rec4.train_schedule(rng)
    assert torch.equal(torch.get_rng_state(), state)


def test_progressive_loss_detaches_only_the_warmup_passes():
    torch.manual_seed(0)
    model = _spread(ChessNet(PRESETS["tiny-rec"]))
    tokens, meta = _batch(8)
    target = torch.zeros(8, 1, dtype=torch.long), torch.ones(8, 1)

    def grads(detach):
        model.zero_grad()
        policy, value = model(tokens, meta, loops=3, detach=detach)
        (policy_loss(policy, *target) + value_loss(value, torch.full((8,), 0.3))).backward()
        return policy.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    p_full, g_full = grads(0)
    p_pl, g_pl = grads(2)
    assert torch.allclose(p_full, p_pl, atol=1e-5)  # same forward computation
    assert set(g_pl) == set(g_full)  # the trained pass still reaches every weight ...
    assert not torch.allclose(g_full["blocks.0.ff1.weight"], g_pl["blocks.0.ff1.weight"])  # ... by a shorter path
    with pytest.raises(ValueError):
        model(tokens, meta, loops=2, detach=2)


def test_mixed_depth_batch_matches_each_position_alone():
    torch.manual_seed(0)
    model = _spread(ChessNet(PRESETS["tiny-rec"])).eval()
    tokens, meta = _batch(6)
    counts = [5, 5, 3, 2, 2, 1]
    p, v = model.forward_mixed(tokens, meta, counts)
    for i, c in enumerate(counts):
        pi, vi = model(tokens[i:i + 1], meta[i:i + 1], loops=c)
        assert torch.allclose(p[i], pi[0], atol=1e-4) and torch.allclose(v[i], vi[0], atol=1e-4)
    with pytest.raises(ValueError):
        model.forward_mixed(tokens, meta, [1, 2, 2, 2, 2, 2])
    ev = Evaluator(model, "cpu")
    ev(tokens.numpy(), meta.numpy(), loops=counts)
    assert ev.block_passes == sum(counts) * model.cfg.n_layers


def test_near_best_counts_moves_within_two_points():
    from neurochess.train import near_best
    idx = torch.tensor([[10, 20, 30], [10, 20, -1], [10, 20, 30]])
    # weights exp((wp - best) / 0.02): 20 is 1 point worse than 10, 30 is 3 points worse
    w = torch.tensor([1.0, math.exp(-0.5), math.exp(-1.5)])
    prob = torch.stack([w / w.sum(), torch.tensor([w[0], w[1], 0.0]) / (w[0] + w[1]), w / w.sum()])
    policy = torch.zeros(3, 64)
    policy[0, 20] = policy[1, 10] = policy[2, 30] = 1.0
    assert near_best(policy, idx, prob).tolist() == [True, True, False]
    policy[2] = 0.0
    policy[2, 40] = 1.0  # not among the stored lines
    assert not near_best(policy, idx, prob)[2]


class _Recorder:
    """Wraps an Evaluator and records the depth of every position it evaluates."""

    def __init__(self, ev):
        self.ev, self.calls = ev, []
        self.default_loops, self.halt_tol = ev.default_loops, None

    def __call__(self, tokens, meta, loops=None):
        depth = loops if isinstance(loops, list) else [loops or self.default_loops] * len(tokens)
        self.calls.append(depth)
        return self.ev(tokens, meta, loops=loops)


def test_search_deep_evaluates_root_and_busy_nodes():
    torch.manual_seed(0)
    model = _spread(ChessNet(PRESETS["tiny-rec"]), 4)
    rec = _Recorder(Evaluator(model, "cpu", loops=1))
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    mcts = MCTS(rec, SearchConfig(batch_size=8, deep_loops=3, refine_visits=6, smart_pruning=False))
    mcts.search(board, nodes=600)
    assert rec.calls[0] == [3]  # a new root is evaluated deep straight away
    deep = [n for c in rec.calls[1:] for n in c if n == 3]
    assert deep and all(set(c) <= {1, 3} for c in rec.calls)
    # the root's priors are the deep network's
    tokens, meta = encode_board(board)
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(tokens[None]), torch.from_numpy(meta[None]), loops=3)
    from neurochess.mcts import _softmax
    want = _softmax(logits[0].numpy()[legal_move_indices(board, mcts.root.moves)], 1.2)
    assert np.allclose(mcts.root.P, want, atol=1e-5) and mcts.root.deep

    # every node with enough visits got its deep evaluation (allowing for a
    # batch's worth of simulations passing through before the first completes)
    def walk(node):
        if node is None or node.moves is None:
            return
        if node.visits() >= 6 + 8:
            assert node.deep
        for child in node.children:
            walk(child)
    walk(mcts.root)

    # root only: no refinement inside the tree, but a reused root that was
    # never deep-evaluated gets a deep evaluation of its own
    rec.calls.clear()
    mcts = MCTS(rec, SearchConfig(batch_size=8, deep_loops=3, smart_pruning=False))
    mcts.search(board, nodes=100)
    assert rec.calls[0] == [3] and all(set(c) == {1} for c in rec.calls[1:])
    child = next(c for c in mcts.root.children if c is not None and c.moves)
    assert not child.deep
    board.push(mcts.root.moves[mcts.root.children.index(child)])
    rec.calls.clear()
    mcts.search(board, nodes=8)
    assert mcts.root is child and rec.calls[0] == [3] and child.deep


def test_search_without_deep_settings_calls_evaluator_plainly():
    calls = []

    class Plain(UniformEvaluator):
        def __call__(self, tokens, meta):  # no loops argument at all
            calls.append(len(tokens))
            return super().__call__(tokens, meta)

    MCTS(Plain(), SearchConfig(batch_size=8)).search(chess.Board(), nodes=64)
    assert sum(calls) >= 64
    with pytest.raises(ValueError):
        MCTS(Evaluator(ChessNet(PRESETS["tiny-rec"]), "cpu", loops=3), SearchConfig(deep_loops=2))
