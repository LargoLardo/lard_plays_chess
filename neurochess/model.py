"""Encoder-only transformer over the 64 squares.

Design follows the Lc0 "Chessformer" line of work:
  * one token per square, learned positional embedding
  * smolgen: a small bottleneck network that reads the whole position and
    emits a per-head 64x64 additive attention bias, so attention can follow
    the actual geometry of the position (open files, diagonals, pins ...)
  * attention policy head: move logit = <from-square query, to-square key>
  * small head depth (32) and a narrow feed-forward block

The value head is categorical over win-probability bins (HL-Gauss targets)
instead of a scalar regression, which trains more stably on noisy targets.

Recurrent depth (optional): the n_layers blocks form a weight-shared core
that runs `loops` times. Before every pass after the first, the state is
re-normalised and the board embedding is added back in ("input injection"),
so the network cannot lose track of the position however long it loops.
Training draws the loop count at random per batch, so every depth in
[loops_min, loops_max] gives usable outputs; `adaptive()` then lets each
position stop once its outputs stop changing.

Progressive loss (detach_max > 0): each training batch first runs n ~ U{0..
detach_max} passes without gradient, then the trained passes. The trained
passes start from wherever the network's own thinking had got to, so the
core learns "improve this answer" rather than "finish by pass k", which is
what lets extra passes help at test time (Bansal et al., 2022).
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NO_EP, NUM_PIECE_CODES, POLICY_SIZE


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 512
    smolgen: bool = True
    smolgen_compress: int = 32
    smolgen_hidden: int = 256
    smolgen_gen: int = 256
    policy_dim: int = 256
    value_bins: int = 64
    value_hidden: int = 256
    dropout: float = 0.0
    # Recurrent depth. Effective depth = n_layers * loops.
    loops: int = 1      # passes through the core at inference (default)
    loops_min: int = 0  # training draws loops uniformly from [loops_min, loops_max];
    loops_max: int = 0  # 0 = always use `loops`
    detach_max: int = 0  # progressive loss: up to this many no-gradient passes first

    @property
    def recurrent(self) -> bool:
        return max(self.loops, self.loops_max + self.detach_max) > 1

    @property
    def train_depth(self) -> int:
        """Deepest pass count seen in training."""
        return max(self.loops, self.loops_max + self.detach_max)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ModelConfig] = {
    # 0.6M params, for tests and CPU smoke runs
    "tiny": ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, smolgen_compress=8,
                        smolgen_hidden=64, smolgen_gen=64, policy_dim=64, value_hidden=64),
    # 15M params: the quickest route to a useful engine
    "small": ModelConfig(d_model=256, n_layers=8, n_heads=8, d_ff=512),
    # 32M params: recommended target for a single 24 GB GPU
    "base": ModelConfig(d_model=384, n_layers=12, n_heads=12, d_ff=768, policy_dim=384),
    # 58M params: needs a few hundred million positions to pay off
    "large": ModelConfig(d_model=512, n_layers=15, n_heads=16, d_ff=1024, policy_dim=512,
                         value_hidden=512),
    # Recurrent versions of `small`: a core of 1, 4 or 8 unique blocks, looped.
    # rec1 and rec4 average 8 block passes in training, the same compute as `small`.
    # rec8 is `small` itself at 1 loop; training it on 1-2 loops costs 1.5x.
    "rec1": ModelConfig(n_layers=1, loops=8, loops_min=4, loops_max=12),
    "rec4": ModelConfig(n_layers=4, loops=2, loops_min=1, loops_max=3),
    "rec8": ModelConfig(n_layers=8, loops=1, loops_min=1, loops_max=2),
    # Progressive-loss versions, compute-matched to `small` (see scripts/compute_match.py).
    # rec4-pl: 0-3 free passes, then 1-2 trained ones; leaves run 1 pass (4 blocks).
    # rec8-pl: 0-1 free passes, then 1 trained one; at 1 pass it is `small`.
    "rec4-pl": ModelConfig(n_layers=4, loops=1, loops_min=1, loops_max=2, detach_max=3),
    "rec8-pl": ModelConfig(n_layers=8, loops=1, loops_min=1, loops_max=1, detach_max=1),
    # Weights-vs-strength study (scripts/params.sh): plain nets the size of the
    # recurrent cores, the control for "looping buys strength per weight", and a
    # 2-block core that averages 8 block passes in training like rec1 and rec4.
    "plain1": ModelConfig(n_layers=1),
    "plain2": ModelConfig(n_layers=2),
    "plain4": ModelConfig(n_layers=4),
    "rec2": ModelConfig(n_layers=2, loops=4, loops_min=2, loops_max=6),
    # for tests
    "tiny-rec": ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, smolgen_compress=8,
                            smolgen_hidden=64, smolgen_gen=64, policy_dim=64, value_hidden=64,
                            loops=3, loops_min=2, loops_max=4),
}


class Smolgen(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_out: nn.Linear):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.gen = cfg.smolgen_gen
        self.compress = nn.Linear(cfg.d_model, cfg.smolgen_compress, bias=False)
        self.fc1 = nn.Linear(64 * cfg.smolgen_compress, cfg.smolgen_hidden)
        self.ln1 = nn.LayerNorm(cfg.smolgen_hidden)
        self.fc2 = nn.Linear(cfg.smolgen_hidden, cfg.n_heads * cfg.smolgen_gen)
        self.ln2 = nn.LayerNorm(cfg.n_heads * cfg.smolgen_gen)
        # Weight shared across layers; not registered here to avoid duplicates.
        object.__setattr__(self, "_shared_out", shared_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.compress(x).flatten(1)
        h = self.ln1(F.silu(self.fc1(h)))
        h = self.ln2(F.silu(self.fc2(h))).view(b, self.n_heads, self.gen)
        return self._shared_out(h).view(b, self.n_heads, 64, 64)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_out: nn.Linear | None):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.smolgen = Smolgen(cfg, shared_out) if shared_out is not None else None
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.ff2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        bias = self.smolgen(h).to(qkv.dtype) if self.smolgen is not None else None
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        x = x + self.drop(self.ff2(F.silu(self.ff1(self.ln2(x)))))
        return x


class ChessNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        d = cfg.d_model

        self.piece_emb = nn.Embedding(NUM_PIECE_CODES, d)
        self.pos_emb = nn.Parameter(torch.zeros(64, d))
        self.ep_emb = nn.Parameter(torch.zeros(d))
        self.global_proj = nn.Linear(5, d)  # 4 castling flags + halfmove clock
        self.in_ln = nn.LayerNorm(d)

        self.smolgen_out = nn.Linear(cfg.smolgen_gen, 64 * 64, bias=False) if cfg.smolgen else None
        self.blocks = nn.ModuleList(Block(cfg, self.smolgen_out) for _ in range(cfg.n_layers))
        self.out_ln = nn.LayerNorm(d)

        self.pol_in = nn.Linear(d, cfg.policy_dim)
        self.pol_from = nn.Linear(cfg.policy_dim, cfg.policy_dim, bias=False)
        self.pol_to = nn.Linear(cfg.policy_dim, cfg.policy_dim, bias=False)
        self.pol_promo = nn.Linear(cfg.policy_dim, 3)

        self.val_in = nn.Linear(d, 32)
        self.val_fc = nn.Linear(64 * 32, cfg.value_hidden)
        self.val_out = nn.Linear(cfg.value_hidden, cfg.value_bins)
        centers = (torch.arange(cfg.value_bins, dtype=torch.float32) + 0.5) / cfg.value_bins
        self.register_buffer("bin_centers", centers, persistent=False)

        self.apply(self._init)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.ep_emb, std=0.02)

        if cfg.recurrent:
            # Only recurrent configs get these, so non-recurrent checkpoints load
            # unchanged. Built last on a forked RNG: every other weight, and the
            # RNG state afterwards, match the plain network of the same shape.
            with torch.random.fork_rng(devices=[]):
                self.inject_ln = nn.LayerNorm(d)
                self.inject = nn.Linear(d, d)
                self._init(self.inject)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed(self, tokens: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        tokens = tokens.long()
        meta = meta.long()
        x = self.piece_emb(tokens) + self.pos_emb
        ep = F.one_hot(meta[:, 1].clamp(max=NO_EP), NO_EP + 1)[:, :NO_EP].to(x.dtype)
        x = x + ep.unsqueeze(-1) * self.ep_emb
        castling = meta[:, 0:1]
        flags = torch.cat([torch.div(castling, 2 ** i, rounding_mode="floor") % 2 for i in range(4)],
                          dim=1).to(x.dtype)
        clock = (meta[:, 2:3].to(x.dtype) / 100.0).clamp(max=1.0)
        x = x + self.global_proj(torch.cat([flags, clock], dim=1)).unsqueeze(1)
        return self.in_ln(x)

    def core(self, x: torch.Tensor, e: torch.Tensor, first: bool) -> torch.Tensor:
        """One pass through the blocks. Later passes re-inject the embedding ``e``."""
        if not first:
            x = self.inject_ln(x) + self.inject(e)
        for block in self.blocks:
            x = block(x)
        return x

    def pick_loops(self, loops: int | None) -> int:
        if loops is None:
            cfg = self.cfg
            if self.training and cfg.loops_max > 0:
                return int(torch.randint(max(cfg.loops_min, 1), cfg.loops_max + 1, ()).item())
            loops = cfg.loops
        if loops > 1 and not self.cfg.recurrent:
            raise ValueError("this network has no recurrent core; it only runs with loops=1")
        return max(int(loops), 1)

    def train_schedule(self, rng) -> tuple[int, int]:
        """(passes without gradient, total passes) for one training batch.
        ``rng`` is a random.Random, so sampling leaves torch's RNG alone."""
        cfg = self.cfg
        if not cfg.recurrent:
            return 0, 1
        k = rng.randint(max(cfg.loops_min, 1), cfg.loops_max) if cfg.loops_max > 0 else cfg.loops
        n = rng.randint(0, cfg.detach_max) if cfg.detach_max > 0 else 0
        return n, n + k

    def forward(self, tokens: torch.Tensor, meta: torch.Tensor,
                loops: int | None = None, detach: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (policy logits [B, 4288], value-bin logits [B, bins]).

        ``loops`` overrides the number of passes through the core; by default
        it is drawn at random in training and ``cfg.loops`` in eval mode.
        The first ``detach`` passes run without gradient (progressive loss)."""
        e = self.embed(tokens, meta)
        x = e
        total = self.pick_loops(loops)
        if not 0 <= detach < total:
            raise ValueError(f"detach={detach} must leave at least one of {total} passes trained")
        if detach:
            with torch.no_grad():
                for r in range(detach):
                    x = self.core(x, e, r == 0)
        for r in range(detach, total):
            x = self.core(x, e, r == 0)
        return self.heads(x)

    def forward_mixed(self, tokens: torch.Tensor, meta: torch.Tensor,
                      counts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Like forward, but position i gets ``counts[i]`` passes, so a search can
        send a few deep evaluations along with a batch of shallow ones. ``counts``
        must be non-increasing: the deep positions come first. Each output is the
        same as running that position alone at its own depth."""
        if len(counts) != len(tokens):
            raise ValueError("one pass count per position")
        if any(a < b for a, b in zip(counts, counts[1:])) or (counts and counts[-1] < 1):
            raise ValueError("counts must be non-increasing and at least 1")
        if counts and counts[0] > 1 and not self.cfg.recurrent:
            raise ValueError("this network has no recurrent core; it only runs with loops=1")
        e = self.embed(tokens, meta)
        x = e
        for r in range(counts[0] if counts else 0):
            n = sum(c > r for c in counts)  # still looping: a prefix, since counts are sorted
            head = self.core(x[:n], e[:n], r == 0)
            x = head if n == len(counts) else torch.cat([head, x[n:]])
        return self.heads(x)

    @torch.no_grad()
    def adaptive(self, tokens: torch.Tensor, meta: torch.Tensor, tol: float,
                 max_loops: int | None = None, min_loops: int | None = None):
        """Loop until each position's outputs stop changing.

        A position stops after pass r once KL(policy_r || policy_r-1) +
        KL(value_r || value_r-1) < ``tol``, or at ``max_loops``. Stopped
        positions leave the batch, so easy positions really do cost less.
        Returns (policy logits, value logits, loops used per position)."""
        cfg = self.cfg
        if not cfg.recurrent:
            raise ValueError("adaptive depth needs a recurrent core")
        max_loops = max_loops or 2 * cfg.train_depth
        min_loops = min(max(min_loops or cfg.loops_min or 1, 1), max_loops)
        e = self.embed(tokens, meta)
        b = e.shape[0]
        out_p = e.new_empty((b, POLICY_SIZE))
        out_v = e.new_empty((b, cfg.value_bins))
        used = torch.zeros(b, dtype=torch.long, device=e.device)
        active = torch.arange(b, device=e.device)
        x, prev = e, None
        for r in range(1, max_loops + 1):
            x = self.core(x, e[active], r == 1)
            if r + 1 < min_loops:
                continue  # no outputs needed yet
            p, v = self.heads(x)
            lp, lv = F.log_softmax(p.float(), -1), F.log_softmax(v.float(), -1)
            done = torch.zeros(len(active), dtype=torch.bool, device=e.device)
            if r >= min_loops:
                if r == max_loops:
                    done[:] = True
                elif prev is not None:
                    kl = (lp.exp() * (lp - prev[0])).sum(-1) + (lv.exp() * (lv - prev[1])).sum(-1)
                    done = kl < tol
            idx = active[done]
            out_p[idx], out_v[idx], used[idx] = p[done].to(out_p.dtype), v[done].to(out_v.dtype), r
            keep = ~done
            active, x, prev = active[keep], x[keep], (lp[keep], lv[keep])
            if len(active) == 0:
                break
        return out_p, out_v, used

    def heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.out_ln(x)
        b = x.shape[0]

        p = F.silu(self.pol_in(x))
        q = self.pol_from(p)
        k = self.pol_to(p)
        from_to = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])  # [B, 64, 64]
        promo = self.pol_promo(k[:, 56:64])  # [B, 8 to-files, 3 pieces]
        under = from_to[:, 48:56, 56:64].unsqueeze(-1) + promo.unsqueeze(1)  # [B, 8, 8, 3]
        policy = torch.cat([from_to.reshape(b, -1), under.reshape(b, -1)], dim=1)
        assert policy.shape[1] == POLICY_SIZE

        v = F.silu(self.val_in(x)).flatten(1)
        value = self.val_out(F.silu(self.val_fc(v)))
        return policy, value

    def expected_value(self, value_logits: torch.Tensor) -> torch.Tensor:
        """Expected score in [0, 1] for the side to move."""
        return (F.softmax(value_logits.float(), dim=-1) * self.bin_centers).sum(-1)


def hl_gauss_targets(value: torch.Tensor, bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    """Smooth categorical targets for scalar values in [0, 1] (HL-Gauss)."""
    value = value.float().clamp(0.0, 1.0)
    edges = torch.linspace(0.0, 1.0, bins + 1, device=value.device)
    sigma = sigma_ratio / bins
    cdf = torch.special.erf((edges[None, :] - value[:, None]) / (math.sqrt(2.0) * sigma))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-8)


def policy_loss(logits: torch.Tensor, idx: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a sparse soft target. idx [B, K] (-1 = padding)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    picked = logp.gather(1, idx.clamp(min=0).long())
    prob = prob.float() * (idx >= 0)
    prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return -(prob * picked).sum(dim=1).mean()


def value_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    t = hl_gauss_targets(target, logits.shape[-1])
    return -(t * F.log_softmax(logits.float(), dim=-1)).sum(dim=1).mean()


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"


def autocast(device: torch.device, dtype: torch.dtype | None):
    """Mixed precision on CUDA; a no-op everywhere else."""
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def save_checkpoint(path: str, model: ChessNet, **extra) -> None:
    torch.save({"model_cfg": model.cfg.to_dict(), "model": model.state_dict(), **extra}, path)


def load_model(path: str, device: str | torch.device = "cpu", use_ema: bool = True) -> ChessNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ChessNet(ModelConfig(**ckpt["model_cfg"]))
    state = ckpt["ema"] if use_ema and ckpt.get("ema") is not None else ckpt["model"]
    model.load_state_dict(state)
    return model.to(device).eval()
