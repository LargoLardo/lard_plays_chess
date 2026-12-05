"""Batched network inference for search."""
from __future__ import annotations

import numpy as np
import torch

from .model import ChessNet, autocast, default_device, load_model


class Evaluator:
    """Callable: (tokens uint8[B, 64], meta uint8[B, 3]) ->
    (policy logits float32[B, 4288], value float32[B] in [-1, 1] for the side to move)."""

    def __init__(self, model: ChessNet, device: str | torch.device | None = None,
                 compile_model: bool = False, loops: int | None = None,
                 halt_tol: float | None = None, max_loops: int | None = None):
        if device is None:
            device = default_device()
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.amp_dtype = None
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._fwd = torch.compile(self.model) if compile_model else self.model
        # Recurrent nets: fixed loop count, or adaptive halting when halt_tol is set.
        self.loops, self.halt_tol, self.max_loops = loops, halt_tol, max_loops
        self.evals = 0
        self.block_passes = 0  # compute actually spent, for comparing depths

    @property
    def default_loops(self) -> int:
        return self.loops if self.loops is not None else self.model.cfg.loops

    @classmethod
    def from_checkpoint(cls, path: str, device=None, **kw) -> "Evaluator":
        return cls(load_model(path, "cpu"), device, **kw)

    @torch.inference_mode()
    def __call__(self, tokens: np.ndarray, meta: np.ndarray,
                 loops: int | list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``loops`` overrides the depth for this call: one count for the whole
        batch, or one per position (non-increasing, deep positions first)."""
        t = torch.from_numpy(tokens).to(self.device)
        m = torch.from_numpy(meta).to(self.device)
        k = self.model.cfg.n_layers
        with autocast(self.device, self.amp_dtype):
            if isinstance(loops, (list, tuple)):
                policy, value = self.model.forward_mixed(t, m, list(loops))
                self.block_passes += sum(loops) * k
            elif loops is not None:
                policy, value = self._fwd(t, m, loops)
                self.block_passes += self.model.pick_loops(loops) * k * len(tokens)
            elif self.halt_tol is not None:
                policy, value, used = self.model.adaptive(t, m, self.halt_tol, self.max_loops)
                self.block_passes += int(used.sum().item()) * k
            else:
                policy, value = self._fwd(t, m, self.loops)
                self.block_passes += self.model.pick_loops(self.loops) * k * len(tokens)
        v = self.model.expected_value(value) * 2.0 - 1.0
        self.evals += len(tokens)
        return policy.float().cpu().numpy(), v.float().cpu().numpy()


class UniformEvaluator:
    """Flat policy, zero value. Turns the search into plain UCT; used in tests."""

    evals = 0

    def __call__(self, tokens: np.ndarray, meta: np.ndarray, loops=None) -> tuple[np.ndarray, np.ndarray]:
        from .encoding import POLICY_SIZE
        self.evals += len(tokens)
        return np.zeros((len(tokens), POLICY_SIZE), np.float32), np.zeros(len(tokens), np.float32)
