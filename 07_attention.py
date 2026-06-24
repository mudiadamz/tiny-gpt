"""
07_attention.py - SELF-ATTENTION: how a token reads from earlier tokens.

Where we are in the pipeline:

    who is adam ?
      -> tokens        (02_tokenizer.py: "who is adam ?" -> [32, 13, 3, 1])
      -> embeddings    (03_embeddings.py: each id + its position -> a VECTOR)
      -> ATTENTION     (this file: tokens compare and MIX those vectors)
      -> transformer   (08: wrap attention + an MLP in residuals & layernorm)
      -> ...           -> logits -> next token

This is the heart of the transformer. Up to now each token's vector lived on
its own: the embedding of "adam" knew nothing about "who" sitting before it.
Attention is the step where a token gets to LOOK BACK at the tokens before it
and pull in information from them. That is how, by the time we reach the end of
"who is adam ?", the final position has gathered enough context to predict
"adam" as the next token.

The mechanism is "scaled dot-product attention", and it is built from three
roles every token plays at once. For each token we compute three vectors:

    query (Q): "what am I looking for?"
    key   (K): "what do I offer / advertise?"
    value (V): "what do I pass on if you attend to me?"

A token's query is dot-producted with every (earlier) token's key. A big dot
product means "this key matches what I'm looking for", so that token gets a big
attention WEIGHT. The output for a position is then the weighted sum of the
VALUES - mostly the values of the tokens it attended to most.

Two details make it work and we implement both BY HAND below:

  - SCALING by 1/sqrt(d_k): dot products grow with vector length, which would
    push softmax into a near-one-hot spike. Dividing by sqrt(head_dim) keeps the
    scores in a sane range.
  - the CAUSAL MASK: token i may only attend to tokens j <= i. It must NOT peek
    at the future (that would be cheating when the whole job is to predict the
    next token). We enforce this by setting future scores to -inf before softmax,
    which makes their weight exactly 0.

This file is pure NumPy and uses ONE example ("who is adam ?"). It reproduces
exactly what gpt_numpy.py's `CausalSelfAttention.forward` does - same
1/sqrt(head_dim) scaling, same np.triu causal mask, same softmax - just laid
out step by step on a single sequence so you can see every number. The backward
pass (the gradients) lives in gpt_numpy.py; here the forward pass is the lesson.
"""

import os

import numpy as np

from corpus import TEXT
from tokenizer import Tokenizer


# ---------------------------------------------------------------------------
# softmax - the SAME numerically-stable softmax gpt_numpy.py uses.
# It turns a row of scores into a row of weights that are all >= 0 and sum to 1.
# Subtracting the row max first prevents exp() from overflowing; note that
# exp(-inf) = 0, which is exactly how the causal mask zeroes out the future.
# ---------------------------------------------------------------------------
def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# single-head scaled dot-product self-attention, written out in full.
#
#   X : (T, d)        one row per token (the embeddings from file 03)
#   Wq, Wk, Wv : (d, d_k)   weight matrices that project X into Q, K, V
#
# returns the output (T, d_k) AND the attention-weight matrix (T, T) so the
# demo can print who-attends-to-whom.
# ---------------------------------------------------------------------------
def attention(X, Wq, Wk, Wv):
    T, d = X.shape

    # 1) project the inputs into the three roles. Each is (T, d_k):
    #    row t of Q is token t's query, etc.
    Q = X @ Wq                                  # (T, d_k)  "what am I looking for"
    K = X @ Wk                                  # (T, d_k)  "what do I offer"
    V = X @ Wv                                  # (T, d_k)  "what do I pass on"
    d_k = Q.shape[1]

    # 2) raw scores: how much each query matches each key (a dot product).
    #    scores[i, j] = Q[i] . K[j]  -> how much token i wants token j.
    #    Scale by 1/sqrt(d_k) so the numbers stay moderate (same as gpt_numpy.py).
    scores = (Q @ K.T) / np.sqrt(d_k)           # (T, T)

    # 3) CAUSAL MASK: zero out the future. np.triu(..., k=1) is True strictly
    #    ABOVE the diagonal, i.e. positions j > i (later tokens). Set those
    #    scores to -inf; after softmax they become exactly 0.
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)    # (T, T), upper triangle = -inf

    # 4) softmax each ROW -> attention weights. Row i sums to 1 and tells us how
    #    token i distributes its attention over tokens 0..i.
    weights = softmax(scores, axis=-1)          # (T, T)

    # 5) the output: each token's new vector is the weighted sum of VALUES.
    out = weights @ V                           # (T, d_k)
    return out, weights


# ---------------------------------------------------------------------------
# pretty-print a (T, T) attention matrix as a labeled grid.
# rows = the QUERY token (who is doing the looking),
# cols = the KEY token   (who is being looked at).
# ---------------------------------------------------------------------------
def print_attention_grid(weights, tokens):
    T = len(tokens)
    width = max(len(t) for t in tokens) + 1
    header = " " * (width + 4) + "".join(f"{t:>8s}" for t in tokens)
    print(header)
    print(" " * (width + 4) + "".join(f"{'(key)':>8s}" for _ in tokens))
    for i in range(T):
        row = "".join(f"{weights[i, j]:8.2f}" for j in range(T))
        print(f"{tokens[i]:>{width}s} (q) {row}")


if __name__ == "__main__":
    # Build the SAME tokenizer the rest of the project uses.
    tok = Tokenizer.from_text(TEXT)

    prompt = "who is adam ?"
    ids = tok.encode(prompt)
    words = tok.tokenize(prompt)
    T = len(ids)

    print("=" * 70)
    print("SELF-ATTENTION on a single sequence:", repr(prompt))
    print("=" * 70)
    print(f"tokens : {list(zip(words, ids))}")
    print(f"        T = {T} positions\n")

    # ---------------------------------------------------------------------
    # Inputs X: one vector per token. We use small random embeddings here so
    # the lesson is self-contained. (The real model learns these in 09_train.py;
    # what matters for attention is only the SHAPE and the MATH, not the values.)
    # n_embd = 8 keeps each vector short and readable, like file 03.
    # ---------------------------------------------------------------------
    d = 8
    rng = np.random.default_rng(0)              # fixed seed -> identical every run
    X = rng.standard_normal((T, d)) * 0.5       # (T, d), our stand-in embeddings

    # Random query/key/value projection matrices (d -> d_k). Here d_k = d.
    Wq = rng.standard_normal((d, d)) * 0.5
    Wk = rng.standard_normal((d, d)) * 0.5
    Wv = rng.standard_normal((d, d)) * 0.5

    out, weights = attention(X, Wq, Wk, Wv)

    print(f"X shape          : {X.shape}   (T, d) - one input vector per token")
    print(f"attention weights: {weights.shape}   (T, T) - row=query, col=key")
    print(f"output shape     : {out.shape}   (T, d) - one CONTEXT vector per token\n")

    # ---------------------------------------------------------------------
    # The payoff visual: who attends to whom.
    # ---------------------------------------------------------------------
    print("-" * 70)
    print("ATTENTION WEIGHTS  (each ROW is one token's attention, sums to 1.0)")
    print("-" * 70)
    print_attention_grid(weights, words)

    # Confirm the two structural facts the mask + softmax guarantee.
    upper = weights[np.triu_indices(T, k=1)]    # the future positions (j > i)
    print(f"\nupper triangle (attention to FUTURE tokens) max = {upper.max():.2e}")
    print("  -> ~0 everywhere above the diagonal: the causal mask works.")
    print("     The first token 'who' can only attend to itself, so its row is")
    print("     1.00 in column 0 and 0 elsewhere - it has no past to look at.")
    row_sums = weights.sum(axis=1)
    print(f"each row sums to 1.0 : {np.round(row_sums, 6).tolist()}")
    print("  -> every token spreads exactly 100% of its attention over the")
    print("     tokens it is ALLOWED to see (itself and everything before it).")

    # ---------------------------------------------------------------------
    # MULTI-HEAD attention, in one paragraph + a shape check.
    # ---------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("MULTI-HEAD ATTENTION (what gpt_numpy.py actually runs)")
    print("=" * 70)
    print("One attention is one 'point of view'. Multi-head runs SEVERAL in")
    print("parallel on SLICES of the vector: split the d-dim vector into n_head")
    print("pieces of size head_dim = d / n_head, do the exact attention above")
    print("INSIDE each slice (its own Q,K,V and its own 1/sqrt(head_dim) scaling")
    print("and causal mask), then CONCATENATE the head outputs back to width d.")
    print("Different heads can specialize - e.g. one tracks the subject, another")
    print("tracks punctuation - and the model blends them with a final linear.\n")

    # Demonstrate the split/concat with the trained model's real config.
    n_embd, n_head = 64, 4
    head_dim = n_embd // n_head
    print(f"trained model: n_embd = {n_embd}, n_head = {n_head} "
          f"-> head_dim = {head_dim}")
    print(f"  {n_head} heads x head_dim {head_dim} = {n_head * head_dim} = n_embd "
          f"(concatenation rebuilds the full width)")
    print("This is exactly CausalSelfAttention.forward in gpt_numpy.py:")
    print("  qkv = c_attn(x); split into heads; scores * 1/sqrt(head_dim);")
    print("  np.triu causal mask -> softmax -> weights @ v; merge heads; c_proj.")

    # ---------------------------------------------------------------------
    # OPTIONAL: show one head of the actually-trained attention, if available.
    # This uses the same math as above, just with learned weights from the
    # checkpoint - so the grid reflects what the model genuinely learned.
    # ---------------------------------------------------------------------
    HERE = os.path.dirname(os.path.abspath(__file__))
    ckpt = os.path.join(HERE, "checkpoint.npz")
    if os.path.exists(ckpt):
        print("\n" + "-" * 70)
        print("BONUS: head 0 of the TRAINED block-0 attention on", repr(prompt))
        print("-" * 70)
        data = np.load(ckpt)

        # Rebuild the layer-0 input the way the model does: token emb + pos emb.
        wte = data["wte.weight"]                # (vocab, n_embd)
        wpe = data["wpe.weight"]                # (block_size, n_embd)
        x = wte[ids] + wpe[np.arange(T)]        # (T, n_embd)

        # gpt_numpy.py applies LayerNorm before attention (the "ln1" inside the
        # block). We mimic it so the trained Q/K/V see the inputs they expect.
        g = data["blocks.0.ln1.weight"]
        b = data["blocks.0.ln1.bias"]
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xn = (x - mu) / np.sqrt(var + 1e-5) * g + b

        # c_attn is one Linear that emits Q, K, V stacked: weight (3*n_embd, n_embd).
        Wc = data["blocks.0.attn.c_attn.weight"]   # (3*n_embd, n_embd)
        bc = data["blocks.0.attn.c_attn.bias"]     # (3*n_embd,)
        qkv = xn @ Wc.T + bc                        # (T, 3*n_embd)
        q_all, k_all, v_all = np.split(qkv, 3, axis=-1)

        # Take HEAD 0 only: the first head_dim columns of Q and K.
        q0 = q_all[:, :head_dim]                    # (T, head_dim)
        k0 = k_all[:, :head_dim]
        scores = (q0 @ k0.T) / np.sqrt(head_dim)
        scores = np.where(np.triu(np.ones((T, T), bool), k=1), -np.inf, scores)
        w0 = softmax(scores, axis=-1)

        print_attention_grid(w0, words)
        last = words[-1]
        focus = int(np.argmax(w0[-1]))
        print(f"\nReading the LAST row: when predicting what follows {prompt!r},")
        print(f"the '{last}' position attends most to {words[focus]!r} "
              f"({w0[-1, focus]*100:.0f}% of its attention).")
        print("That gathered context is what the rest of the network turns into")
        print("a next-token prediction (the trained model answers 'adam').")
    else:
        print("\n(no checkpoint.npz found - skipping the trained-attention bonus.")
        print(" run 09_train.py to see attention weights the model actually learned.)")

    print("\n" + "=" * 70)
    print("Next stop -> 08_transformer.py: wrap attention + an MLP with residual")
    print("connections and layernorm into a BLOCK, then stack the blocks. That")
    print("stack, plus embeddings in and a linear head out, IS the GPT.")
    print("=" * 70)
