"""
03_embeddings.py - EMBEDDINGS: turn a token id into a vector.

Where we are in the pipeline:

    who is adam ?
      -> tokens        (02_tokenizer.py: "who is adam ?" -> [32, 13, 3, 1])
      -> EMBEDDINGS    (this file: each id -> a row of numbers, a VECTOR)
      -> attention     (07: tokens compare and mix these vectors)
      -> ...           -> logits -> next token

In file 01 we met VECTORS: lists of numbers you can add, scale, and compare
with cosine similarity. A token id like 3 ("adam") is just an index - the
numbers 0..34 carry no meaning, 3 is not "more" than 2. So we cannot feed raw
ids to the math of a neural net and expect anything sensible.

An EMBEDDING fixes this. It is a lookup table: a matrix of shape
(vocab_size, n_embd) where ROW i is the vector for token id i.

    embedding(3)  =  row 3 of the matrix  =  a length-n_embd vector

That is the whole trick - "embedding a token" means "go fetch its row".
At the start these rows are random, so they mean nothing. During training
(09_train.py) the rows are nudged so that tokens used in similar ways end up
with similar vectors. We prove that at the bottom of this file using the
trained checkpoint and cosine similarity (the same idea from file 01).

This file imports nothing from the model - it is pure NumPy, building the
exact same lookup that gpt_numpy.py's `Embedding` layer does, by hand.
"""

import os

import numpy as np

from corpus import TEXT
from tokenizer import Tokenizer


# ---------------------------------------------------------------------------
# 1) a token embedding is just indexing into a matrix
# ---------------------------------------------------------------------------
def embed(table, ids):
    """Look up one row per token id.

    table : (vocab_size, n_embd)  - row i is the vector for token id i
    ids   : list/array of T token ids
    returns: (T, n_embd)          - one vector per token, in order
    """
    return table[ids]            # NumPy "fancy indexing" does the whole lookup


# ---------------------------------------------------------------------------
# cosine similarity - reused from file 01 (vectors).
# Two vectors point the "same way" when this is near +1, opposite near -1.
# We use it to ask: which token vectors are most alike?
# ---------------------------------------------------------------------------
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def nearest_tokens(table, itos, query_token, k=5):
    """Return the k tokens whose embedding is most cosine-similar to query_token
    (excluding the query itself)."""
    q = itos.index(query_token)
    qv = table[q]
    sims = [(cosine(qv, table[i]), tok) for i, tok in enumerate(itos) if i != q]
    sims.sort(reverse=True)              # highest similarity first
    return sims[:k]


if __name__ == "__main__":
    # Build the SAME tokenizer the rest of the project uses.
    tok = Tokenizer.from_text(TEXT)
    V = tok.vocab_size                   # 35 tokens in our tiny vocabulary

    # A small, readable embedding size. The real model uses n_embd=64; here we
    # use 8 so a single token's vector fits on one line and stays legible.
    n_embd = 8
    rng = np.random.default_rng(0)       # fixed seed -> identical output every run

    # The token embedding table: one row per vocabulary entry.
    # Tiny values (std 0.02) match how gpt_numpy.py initializes its Embedding.
    wte = rng.standard_normal((V, n_embd)) * 0.02

    print("=" * 64)
    print("TOKEN EMBEDDINGS: an id -> a vector (a lookup table)")
    print("=" * 64)
    print(f"vocab_size = {V},  n_embd = {n_embd}")
    print(f"token embedding table shape: {wte.shape}   (vocab_size, n_embd)\n")

    prompt = "who is adam ?"
    ids = tok.encode(prompt)
    print(f"prompt : {prompt!r}")
    print(f"tokens : {list(zip(tok.tokenize(prompt), ids))}")
    print(f"        (each token is now an integer id, 0..{V - 1})\n")

    # The lookup: "who is adam ?" -> 4 token ids -> 4 vectors.
    tok_emb = embed(wte, ids)            # (T, n_embd), T = 4 here
    print(f"after embedding, shape = {tok_emb.shape}   (T, n_embd) - one vector per token")
    for word, i, vec in zip(tok.tokenize(prompt), ids, tok_emb):
        nums = "  ".join(f"{x:+.3f}" for x in vec)
        print(f"  id {i:2d}  {word:5s} -> [ {nums} ]")

    # ---------------------------------------------------------------------
    # 2) POSITION embeddings: the model also needs to know WHERE each token is
    # ---------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("POSITION EMBEDDINGS: tell the model the ORDER of the tokens")
    print("=" * 64)
    print("The token lookup alone is 'bag of words': it gives 'adam' the same")
    print("vector whether it is 1st or 3rd. But order changes meaning -")
    print("'adam builds' is not 'builds adam'. So we add a SECOND table that")
    print("depends only on POSITION (0, 1, 2, ...), not on which token sits there.\n")

    block_size = 16                      # max context length (matches the trained model)
    wpe = rng.standard_normal((block_size, n_embd)) * 0.02
    print(f"position embedding table shape: {wpe.shape}   (block_size, n_embd)\n")

    T = len(ids)
    positions = np.arange(T)             # [0, 1, 2, 3] - one slot per token in the prompt
    pos_emb = embed(wpe, positions)      # (T, n_embd)
    print(f"positions {positions.tolist()} -> pos_emb shape {pos_emb.shape}")

    # The model's actual input is the SUM of the two embeddings (same as
    # gpt_numpy.py: `x = tok + pos`). Each token vector gets a position-specific
    # nudge, so identical tokens at different positions become distinguishable.
    x = tok_emb + pos_emb                # (T, n_embd)
    print(f"\ninput x = token_emb + pos_emb   ->   shape {x.shape}   (T, n_embd)")
    print("this (T, n_embd) block is exactly what flows into attention (file 07).\n")

    # Concrete proof that position matters: swap the order of two tokens and the
    # input vectors change, even though the same words are present.
    swapped_ids = [ids[1], ids[0]] + ids[2:]            # swap token 0 and token 1
    x_swapped = embed(wte, swapped_ids) + pos_emb
    diff = np.abs(x[0] - x_swapped[0]).max()
    print(f"swap the first two tokens ({tok.itos[ids[0]]!r} <-> {tok.itos[ids[1]]!r}):")
    print(f"  position 0's input vector changes by up to {diff:.3f} per number")
    print("  -> same words, different order, different vectors. Order is encoded.")

    # ---------------------------------------------------------------------
    # 3) PAYOFF: random rows mean nothing; TRAINING gives them meaning.
    # ---------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("DO THESE VECTORS MEAN ANYTHING?")
    print("=" * 64)

    HERE = os.path.dirname(os.path.abspath(__file__))
    ckpt = os.path.join(HERE, "checkpoint.npz")

    if os.path.exists(ckpt):
        # The trained token-embedding table lives under key 'wte.weight'.
        # Shape (vocab_size, n_embd) = (35, 64) - same idea, just wider rows.
        data = np.load(ckpt)
        trained = data["wte.weight"]
        print(f"loaded TRAINED token embeddings from checkpoint.npz: {trained.shape}\n")
        print("Nearest neighbors by cosine similarity (file 01's tool) - training")
        print("has pulled tokens that play similar roles close together:\n")
        for query in ("adam", "curious"):
            print(f"  closest to {query!r}:")
            for sim, neighbor in nearest_tokens(trained, tok.itos, query, k=4):
                print(f"      {neighbor:12s} cos = {sim:+.3f}")
            print()
        print("These rows started as random noise (like `wte` above). Gradient")
        print("descent (05) shaped them so that meaning lives in the geometry.")
    else:
        print("No checkpoint.npz found, so we only have the RANDOM table above.")
        print("Random rows carry no meaning yet - nearest neighbors would be")
        print("arbitrary. Run 09_train.py to shape these vectors, then this")
        print("section will show that similar tokens get similar vectors.")

    print("\nNext stop -> 07_attention.py, where tokens COMPARE these vectors")
    print("(again with a dot product) to decide what to pay attention to.")
