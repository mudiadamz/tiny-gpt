"""
gpt_numpy.py - a complete GPT written from scratch in pure NumPy.

This is the "source of truth" library that files 08/09/10 import. It contains
the SAME architecture as a real GPT (nanoGPT-style, decoder-only transformer),
but every single operation - including the backward pass (the gradients) - is
written out by hand so nothing is hidden behind autograd.

The pipeline, top to bottom, is exactly the milestone you wanted to explain:

    token ids  (B, T)
      -> token embeddings + position embeddings   (B, T, C)     [embeddings]
      -> N transformer blocks                      (B, T, C)     [attention + mlp]
      -> final layernorm                           (B, T, C)
      -> head (linear)                             (B, T, vocab) [logits]
      -> softmax + sample                          next token

Every layer is a small object with two methods:

    forward(x)      : compute the output, and CACHE whatever we need
    backward(dout)  : given the gradient of the loss w.r.t. our output,
                      return the gradient w.r.t. our input, and ACCUMULATE
                      the gradients w.r.t. our parameters.

"backward" is just the chain rule applied locally, one layer at a time.
PyTorch does this for you automatically; here we do it ourselves so you can
see there is no magic. compare.py proves our gradients match PyTorch's to ~1e-6.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int           # number of distinct tokens
    block_size: int = 32      # maximum context length (how many tokens it sees)
    n_layer: int = 2          # number of transformer blocks stacked on top of each other
    n_head: int = 4           # number of attention heads
    n_embd: int = 64          # embedding / model width (must be divisible by n_head)


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def softmax(x, axis=-1):
    """Numerically stable softmax along `axis`."""
    x = x - np.max(x, axis=axis, keepdims=True)   # subtract max -> no overflow
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


# ----------------------------------------------------------------------------
# layers
#
# Each layer follows the same shape contract during training:
#   forward(x) -> y          (and stashes activations on self for backward)
#   backward(dy) -> dx       (and stashes parameter grads on self)
# ----------------------------------------------------------------------------
class Linear:
    """y = x @ W^T + b   (PyTorch's nn.Linear convention: W has shape (out, in))."""

    def __init__(self, in_features, out_features, bias=True, rng=None, std=0.02):
        rng = rng or np.random.default_rng(0)
        self.W = (rng.standard_normal((out_features, in_features)) * std).astype(np.float64)
        self.b = np.zeros(out_features) if bias else None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b) if bias else None

    def forward(self, x):
        self.x = x                       # cache input for the backward pass
        y = x @ self.W.T                 # (..., in) @ (in, out) -> (..., out)
        if self.b is not None:
            y = y + self.b
        return y

    def backward(self, dy):
        # dy has shape (..., out). Flatten all leading dims into one "row" axis.
        x2 = self.x.reshape(-1, self.x.shape[-1])      # (N, in)
        dy2 = dy.reshape(-1, dy.shape[-1])             # (N, out)
        self.dW[...] = dy2.T @ x2                       # (out, in)
        if self.b is not None:
            self.db[...] = dy2.sum(axis=0)             # (out,)
        dx = dy @ self.W                                # (..., out) @ (out, in) -> (..., in)
        return dx

    def params(self):
        p = OrderedDict(weight=self.W)
        if self.b is not None:
            p["bias"] = self.b
        return p

    def grads(self):
        g = OrderedDict(weight=self.dW)
        if self.b is not None:
            g["bias"] = self.db
        return g


class Embedding:
    """A lookup table: row `i` of `weight` is the vector for token id `i`."""

    def __init__(self, num_embeddings, embedding_dim, rng=None, std=0.02):
        rng = rng or np.random.default_rng(0)
        self.weight = (rng.standard_normal((num_embeddings, embedding_dim)) * std).astype(np.float64)
        self.dW = np.zeros_like(self.weight)

    def forward(self, idx):
        self.idx = idx                   # cache which rows we picked
        return self.weight[idx]          # fancy indexing -> (..., embedding_dim)

    def backward(self, dout):
        # Gradient flows back only to the rows we actually used. If a token id
        # appears more than once, its gradients ADD up - np.add.at does that.
        self.dW[...] = 0.0
        np.add.at(self.dW, self.idx, dout)
        return None                      # no gradient w.r.t. integer indices

    def params(self):
        return OrderedDict(weight=self.weight)

    def grads(self):
        return OrderedDict(weight=self.dW)


class LayerNorm:
    """Normalize each vector (over the last dim) to mean 0, var 1, then scale+shift.

    Keeps activations well-behaved so deep stacks train. Matches torch.nn.LayerNorm
    (biased variance, eps inside the sqrt, learnable weight `gamma` and bias `beta`)."""

    def __init__(self, dim, eps=1e-5):
        self.gamma = np.ones(dim)        # "weight" in PyTorch
        self.beta = np.zeros(dim)        # "bias"   in PyTorch
        self.eps = eps
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)

    def forward(self, x):
        self.mu = x.mean(axis=-1, keepdims=True)
        self.var = x.var(axis=-1, keepdims=True)            # biased variance (divides by D)
        self.istd = 1.0 / np.sqrt(self.var + self.eps)
        self.xhat = (x - self.mu) * self.istd               # normalized
        return self.gamma * self.xhat + self.beta

    def backward(self, dout):
        D = dout.shape[-1]
        # grads for the affine parameters (sum over every position in the batch)
        self.dgamma[...] = (dout * self.xhat).reshape(-1, D).sum(axis=0)
        self.dbeta[...] = dout.reshape(-1, D).sum(axis=0)
        # grad back through the normalization (standard layernorm backward)
        dxhat = dout * self.gamma
        dx = self.istd * (
            dxhat
            - dxhat.mean(axis=-1, keepdims=True)
            - self.xhat * (dxhat * self.xhat).mean(axis=-1, keepdims=True)
        )
        return dx

    def params(self):
        return OrderedDict(weight=self.gamma, bias=self.beta)

    def grads(self):
        return OrderedDict(weight=self.dgamma, bias=self.dbeta)


class GELU:
    """Smooth activation used inside the MLP (tanh approximation, as in GPT-2).

    gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) ))"""

    C = np.sqrt(2.0 / np.pi)
    A = 0.044715

    def forward(self, x):
        self.x = x
        self.inner = self.C * (x + self.A * x ** 3)
        self.t = np.tanh(self.inner)
        return 0.5 * x * (1.0 + self.t)

    def backward(self, dout):
        x = self.x
        # d/dx of gelu, by the product + chain rule
        dinner = self.C * (1.0 + 3.0 * self.A * x ** 2)
        dgelu = 0.5 * (1.0 + self.t) + 0.5 * x * (1.0 - self.t ** 2) * dinner
        return dout * dgelu

    def params(self):
        return OrderedDict()

    def grads(self):
        return OrderedDict()


class CausalSelfAttention:
    """Multi-head causal self-attention - the part that lets tokens look at
    EARLIER tokens and mix information. This is where "adam" can attend to "who"."""

    def __init__(self, config: GPTConfig, rng=None):
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        # one matmul produces query, key and value for every head at once
        self.c_attn = Linear(config.n_embd, 3 * config.n_embd, rng=rng)
        self.c_proj = Linear(config.n_embd, config.n_embd, rng=rng)

    def _split_heads(self, x):
        # (B, T, C) -> (B, n_head, T, head_dim)
        B, T, C = x.shape
        x = x.reshape(B, T, self.n_head, self.head_dim)
        return x.transpose(0, 2, 1, 3)

    def _merge_heads(self, x):
        # (B, n_head, T, head_dim) -> (B, T, C)
        B, nh, T, hd = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, nh * hd)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.c_attn.forward(x)                 # (B, T, 3C)
        q, k, v = np.split(qkv, 3, axis=-1)          # each (B, T, C)
        q = self._split_heads(q)                     # (B, nh, T, hd)
        k = self._split_heads(k)
        v = self._split_heads(v)

        # attention scores: how much each query attends to each key
        scale = 1.0 / np.sqrt(self.head_dim)
        att = (q @ k.transpose(0, 1, 3, 2)) * scale  # (B, nh, T, T)

        # causal mask: position i may NOT look at positions j > i (the future)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)   # True above the diagonal
        att = np.where(mask, -np.inf, att)

        p = softmax(att, axis=-1)                    # (B, nh, T, T), rows sum to 1
        y = p @ v                                    # weighted sum of values (B, nh, T, hd)
        y = self._merge_heads(y)                     # (B, T, C)
        out = self.c_proj.forward(y)                 # final linear mix across heads

        self.cache = (q, k, v, p, scale, mask, B, T, C)
        return out

    def backward(self, dout):
        q, k, v, p, scale, mask, B, T, C = self.cache
        dy = self.c_proj.backward(dout)              # (B, T, C)
        dy = self._split_heads(dy)                   # (B, nh, T, hd)

        # y = p @ v
        dv = p.transpose(0, 1, 3, 2) @ dy            # (B, nh, T, hd)
        dp = dy @ v.transpose(0, 1, 3, 2)            # (B, nh, T, T)

        # softmax backward (per row): ds = p * (dp - sum_j dp_j p_j)
        ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
        ds = ds * scale                              # undo the 1/sqrt(hd) scaling

        # att = q @ k^T
        dq = ds @ k                                  # (B, nh, T, hd)
        dk = ds.transpose(0, 1, 3, 2) @ q            # (B, nh, T, hd)

        dq = self._merge_heads(dq)                   # (B, T, C)
        dk = self._merge_heads(dk)
        dv = self._merge_heads(dv)
        dqkv = np.concatenate([dq, dk, dv], axis=-1) # (B, T, 3C)
        dx = self.c_attn.backward(dqkv)
        return dx

    def params(self):
        return _merge_named({"c_attn": self.c_attn, "c_proj": self.c_proj}, "params")

    def grads(self):
        return _merge_named({"c_attn": self.c_attn, "c_proj": self.c_proj}, "grads")


class MLP:
    """A small per-token feed-forward network: expand to 4x width, GELU, project back.
    Attention mixes tokens together; the MLP then "thinks" about each token on its own."""

    def __init__(self, config: GPTConfig, rng=None):
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, rng=rng)
        self.gelu = GELU()
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, rng=rng)

    def forward(self, x):
        return self.c_proj.forward(self.gelu.forward(self.c_fc.forward(x)))

    def backward(self, dout):
        return self.c_fc.backward(self.gelu.backward(self.c_proj.backward(dout)))

    def params(self):
        return _merge_named({"c_fc": self.c_fc, "c_proj": self.c_proj}, "params")

    def grads(self):
        return _merge_named({"c_fc": self.c_fc, "c_proj": self.c_proj}, "grads")


class Block:
    """One transformer block. Two ideas, each wrapped in a residual connection:
        x = x + attention(layernorm(x))   # tokens share information
        x = x + mlp(layernorm(x))         # each token is processed further
    The residual ("x +") is what lets gradients flow cleanly through deep stacks."""

    def __init__(self, config: GPTConfig, rng=None):
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config, rng=rng)
        self.ln2 = LayerNorm(config.n_embd)
        self.mlp = MLP(config, rng=rng)

    def forward(self, x):
        self.x = x
        self.n1 = self.ln1.forward(x)
        self.a = self.attn.forward(self.n1)
        self.x1 = x + self.a
        self.n2 = self.ln2.forward(self.x1)
        self.m = self.mlp.forward(self.n2)
        return self.x1 + self.m

    def backward(self, dout):
        # x2 = x1 + m   -> gradient splits to both branches
        dx1 = dout.copy()
        dx1 += self.ln2.backward(self.mlp.backward(dout))
        # x1 = x + a    -> gradient splits again
        dx = dx1.copy()
        dx += self.ln1.backward(self.attn.backward(dx1))
        return dx

    def params(self):
        return _merge_named(
            {"ln1": self.ln1, "attn": self.attn, "ln2": self.ln2, "mlp": self.mlp}, "params"
        )

    def grads(self):
        return _merge_named(
            {"ln1": self.ln1, "attn": self.attn, "ln2": self.ln2, "mlp": self.mlp}, "grads"
        )


# ----------------------------------------------------------------------------
# the full model
# ----------------------------------------------------------------------------
class GPT:
    def __init__(self, config: GPTConfig, seed=1337):
        self.config = config
        rng = np.random.default_rng(seed)
        self.wte = Embedding(config.vocab_size, config.n_embd, rng=rng)   # token  embeddings
        self.wpe = Embedding(config.block_size, config.n_embd, rng=rng)   # position embeddings
        self.blocks = [Block(config, rng=rng) for _ in range(config.n_layer)]
        self.ln_f = LayerNorm(config.n_embd)
        self.head = Linear(config.n_embd, config.vocab_size, bias=False, rng=rng)

    # -- forward / loss --------------------------------------------------------
    def forward(self, idx, targets=None):
        """idx: (B, T) integer token ids. Returns (logits, loss-or-None)."""
        B, T = idx.shape
        assert T <= self.config.block_size, "sequence longer than block_size"

        tok = self.wte.forward(idx)                       # (B, T, C)
        self.pos_idx = np.arange(T)
        pos = self.wpe.forward(self.pos_idx)              # (T, C)
        x = tok + pos                                     # broadcast add -> (B, T, C)

        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        logits = self.head.forward(x)                     # (B, T, vocab)

        loss = None
        if targets is not None:
            loss = self._cross_entropy(logits, targets)
        return logits, loss

    def _cross_entropy(self, logits, targets):
        B, T, V = logits.shape
        flat = logits.reshape(B * T, V)
        tgt = targets.reshape(B * T)
        probs = softmax(flat, axis=-1)
        self._ce_cache = (probs, tgt, B, T, V)
        # negative log-likelihood of the correct token, averaged over all positions
        nll = -np.log(probs[np.arange(B * T), tgt] + 1e-12)
        return nll.mean()

    # -- backward --------------------------------------------------------------
    def backward(self):
        """Run after forward(..., targets=...). Fills every layer's .grad arrays."""
        probs, tgt, B, T, V = self._ce_cache
        # d loss / d logits for softmax + cross-entropy is beautifully simple:
        dlogits = probs.copy()
        dlogits[np.arange(B * T), tgt] -= 1.0
        dlogits /= (B * T)
        dlogits = dlogits.reshape(B, T, V)

        dx = self.head.backward(dlogits)
        dx = self.ln_f.backward(dx)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        # dx is now the gradient w.r.t. (token_emb + pos_emb)
        self.wte.backward(dx)
        self.wpe.backward(dx.sum(axis=0))                 # position emb shared across batch

    # -- parameter / gradient registries (ordered, names match gpt_torch.py) ---
    def named_parameters(self):
        return self._collect("params")

    def named_grads(self):
        return self._collect("grads")

    def _collect(self, which):
        out = OrderedDict()
        out.update(_prefix("wte", getattr(self.wte, which)()))
        out.update(_prefix("wpe", getattr(self.wpe, which)()))
        for i, block in enumerate(self.blocks):
            out.update(_prefix(f"blocks.{i}", getattr(block, which)()))
        out.update(_prefix("ln_f", getattr(self.ln_f, which)()))
        out.update(_prefix("head", getattr(self.head, which)()))
        return out

    def num_params(self):
        return sum(p.size for p in self.named_parameters().values())

    # -- generation ------------------------------------------------------------
    def generate(self, idx, max_new_tokens, temperature=1.0, greedy=False, rng=None):
        """idx: (1, T) starting context. Append tokens one at a time."""
        rng = rng or np.random.default_rng(0)
        idx = np.array(idx, dtype=np.int64)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]   # never exceed block_size
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :]                     # only the last position matters
            if greedy:
                nxt = np.argmax(logits, axis=-1)
            else:
                probs = softmax(logits / max(temperature, 1e-8), axis=-1)
                nxt = np.array([rng.choice(probs.shape[-1], p=probs[0])])
            idx = np.concatenate([idx, nxt.reshape(1, 1)], axis=1)
        return idx


# ----------------------------------------------------------------------------
# tiny utilities for building the ordered name->array dictionaries
# ----------------------------------------------------------------------------
def _prefix(prefix, d):
    return OrderedDict((f"{prefix}.{k}", v) for k, v in d.items())


def _merge_named(children: dict, which: str):
    out = OrderedDict()
    for name, child in children.items():
        out.update(_prefix(name, getattr(child, which)()))
    return out


# ----------------------------------------------------------------------------
# a hand-written Adam optimizer (so even training has no hidden machinery)
# ----------------------------------------------------------------------------
class Adam:
    def __init__(self, params: OrderedDict, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = params                              # name -> array (updated IN PLACE)
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: OrderedDict):
        self.t += 1
        for k, p in self.params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)   # in-place update


# ----------------------------------------------------------------------------
# self-test: numerical gradient check (run `python 0...` indirectly, or directly)
# ----------------------------------------------------------------------------
def _grad_check():
    """Verify our hand-written backward pass against finite differences.

    For a tiny perturbation h, the true gradient satisfies
        d loss / d theta  ~=  (loss(theta + h) - loss(theta - h)) / (2h)
    We compare that estimate to what backward() computed for a few parameters."""
    rng = np.random.default_rng(0)
    cfg = GPTConfig(vocab_size=11, block_size=8, n_layer=2, n_head=2, n_embd=16)
    model = GPT(cfg, seed=0)
    B, T = 3, 6
    idx = rng.integers(0, cfg.vocab_size, size=(B, T))
    targets = rng.integers(0, cfg.vocab_size, size=(B, T))

    _, loss = model.forward(idx, targets)
    model.backward()
    grads = model.named_grads()
    params = model.named_parameters()

    h = 1e-5
    worst = 0.0
    for name in ["wte.weight", "blocks.0.attn.c_attn.weight",
                 "blocks.1.ln1.weight", "blocks.0.mlp.c_fc.bias", "head.weight"]:
        p = params[name]
        # check a single random entry of this parameter tensor
        flat = p.reshape(-1)
        i = rng.integers(0, flat.size)
        orig = flat[i]
        flat[i] = orig + h
        _, lp = model.forward(idx, targets)
        flat[i] = orig - h
        _, lm = model.forward(idx, targets)
        flat[i] = orig
        num = (lp - lm) / (2 * h)
        ana = grads[name].reshape(-1)[i]
        rel = abs(num - ana) / max(1e-12, abs(num) + abs(ana))
        worst = max(worst, rel)
        print(f"  {name:32s} numeric={num:+.6e} analytic={ana:+.6e} rel_err={rel:.2e}")
    print(f"\nloss={loss:.4f}  worst relative error={worst:.2e}",
          "  OK" if worst < 1e-4 else "  *** TOO HIGH ***")


if __name__ == "__main__":
    print("Self-test: comparing hand-written gradients to finite differences\n")
    _grad_check()
