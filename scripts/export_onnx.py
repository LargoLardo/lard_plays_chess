#!/usr/bin/env python3
"""Export the website's networks to ONNX, so they can run in the browser.

    pip install onnx onnxscript onnxruntime
    python scripts/export_onnx.py --weights-dir weights/fp16 --out web/frontend/public/models

Inputs are float arrays the page builds from the board, so the graph has no
integer maths and can run entirely on the GPU (WebGPU):

    pieces   [B, 64, 13]  one-hot piece code per square (see neurochess/encoding.py)
    ep       [B, 64]      1 on the en-passant square, if any
    globals  [B, 5]       4 castling flags, halfmove clock / 100 (capped at 1)

Outputs: ``policy`` [B, 4288] logits and ``value`` [B], the expected result in
[-1, 1] for the side to move, as neurochess.evaluator.Evaluator returns them.
Looped networks are unrolled at a fixed loop count.

The weights are stored as 16-bit floats with a cast back to 32 bits, which the
runtime folds away when it loads the model: half the download, 32-bit maths.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import chess
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurochess.encoding import NO_EP, NUM_PIECE_CODES, encode_board  # noqa: E402
from neurochess.model import ChessNet, load_model  # noqa: E402

# name -> (weights file in the fp16-weights release, loops)
NETWORKS = {
    "small": ("full-small-218k.pt", 1),
    "rec2": ("full-rec2-218k.pt", 4),
    "plain2": ("full-plain2-218k.pt", 1),
}


def block(blk, x):
    """neurochess.model.Block.forward, with attention written out as matmuls
    (scaled_dot_product_attention's default scale) so it exports cleanly."""
    b, n, d = x.shape
    heads = blk.n_heads
    h = blk.ln1(x)
    qkv = blk.qkv(h).view(b, n, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
    att = qkv[0] @ qkv[1].transpose(-1, -2) / math.sqrt(d // heads)
    if blk.smolgen is not None:
        att = att + blk.smolgen(h)
    a = (torch.softmax(att, -1) @ qkv[2]).transpose(1, 2).contiguous().reshape(b, n, d)
    x = x + blk.proj(a)
    return x + blk.ff2(F.silu(blk.ff1(blk.ln2(x))))


class Exported(nn.Module):
    def __init__(self, model: ChessNet, loops: int):
        super().__init__()
        self.model, self.loops = model, loops

    def forward(self, pieces, ep, globals_):
        m = self.model
        x = pieces @ m.piece_emb.weight + m.pos_emb
        x = x + ep.unsqueeze(-1) * m.ep_emb
        x = x + m.global_proj(globals_).unsqueeze(1)
        e = m.in_ln(x)
        x = e
        for r in range(self.loops):  # neurochess.model.ChessNet.core
            if r:
                x = m.inject_ln(x) + m.inject(e)
            for blk in m.blocks:
                x = block(blk, x)
        policy, value_logits = m.heads(x)
        return policy, m.expected_value(value_logits) * 2.0 - 1.0


def features(tokens: np.ndarray, meta: np.ndarray):
    """(tokens uint8[B, 64], meta uint8[B, 3]) -> the three float inputs."""
    b = len(tokens)
    pieces = np.zeros((b, 64, NUM_PIECE_CODES), np.float32)
    pieces[np.arange(b)[:, None], np.arange(64)[None, :], tokens] = 1.0
    ep = np.zeros((b, 64), np.float32)
    has = meta[:, 1] < NO_EP
    ep[np.arange(b)[has], meta[has, 1]] = 1.0
    castling = meta[:, 0].astype(np.int64)
    flags = np.stack([(castling >> i) & 1 for i in range(4)], 1).astype(np.float32)
    clock = np.minimum(meta[:, 2:3].astype(np.float32) / 100.0, 1.0)
    return pieces, ep, np.concatenate([flags, clock], 1)


def sample_positions(n: int, seed: int = 0):
    """Positions from random games, with every encoding feature represented."""
    rng = np.random.default_rng(seed)
    boards = []
    while len(boards) < n:
        board = chess.Board()
        for _ in range(int(rng.integers(0, 120))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(moves[int(rng.integers(len(moves)))])
        if not board.is_game_over():
            boards.append(board)
    encoded = [encode_board(b) for b in boards]
    return np.stack([t for t, _ in encoded]), np.stack([m for _, m in encoded])


def to_fp16_storage(model: onnx.ModelProto) -> onnx.ModelProto:
    """Store float initializers as float16, each followed by a cast back to float."""
    graph = model.graph
    keep, casts = [], []
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 16:
            keep.append(init)
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
        keep.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT,
                                      name=init.name + "_cast"))
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    return model


def export(name: str, weights: Path, loops: int, out: Path) -> None:
    import onnxruntime as ort

    model = load_model(str(weights), "cpu").float().eval()
    wrapper = Exported(model, loops).eval()
    tokens, meta = sample_positions(64)
    inputs = tuple(torch.from_numpy(a) for a in features(tokens, meta))
    path = out / f"{name}.onnx"
    batch = torch.export.Dim("batch", min=1, max=1024)
    torch.onnx.export(wrapper, inputs, str(path), input_names=["pieces", "ep", "globals"],
                      output_names=["policy", "value"], dynamo=True, external_data=False,
                      dynamic_shapes=({0: batch}, {0: batch}, {0: batch}), optimize=True)
    proto = onnx.load(str(path))
    onnx.save(to_fp16_storage(proto), str(path))
    onnx.checker.check_model(str(path))

    # The ONNX model must give the same outputs as the PyTorch one.
    with torch.no_grad():
        ref_p, ref_v = model(torch.from_numpy(tokens), torch.from_numpy(meta), loops=loops)
        ref_v = model.expected_value(ref_v) * 2.0 - 1.0
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got_p, got_v = sess.run(None, dict(zip(["pieces", "ep", "globals"], (a.numpy() for a in inputs))))
    dp = float(np.abs(got_p - ref_p.numpy()).max())
    dv = float(np.abs(got_v - ref_v.numpy()).max())
    same = float((got_p.argmax(1) == ref_p.numpy().argmax(1)).mean())
    ops = sorted({n.op_type for n in onnx.load(str(path)).graph.node})
    print(f"{name}: {path.stat().st_size / 1e6:.1f} MB, loops {loops}, max |diff| policy {dp:.2e} "
          f"value {dv:.2e}, same top move {same:.0%}\n  ops: {' '.join(ops)}")
    if dp > 1e-3 or dv > 1e-4:
        raise SystemExit(f"{name}: ONNX outputs differ from PyTorch")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", default="weights/fp16")
    ap.add_argument("--out", default="web/frontend/public/models")
    ap.add_argument("--only", nargs="*", choices=list(NETWORKS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (filename, loops) in NETWORKS.items():
        if args.only and name not in args.only:
            continue
        export(name, Path(args.weights_dir) / filename, loops, out)


if __name__ == "__main__":
    main()
