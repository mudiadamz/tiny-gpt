"""
08_transformer.py - ASSEMBLE THE TRANSFORMER and watch one forward pass.

By now we have all the pieces:

    07_attention.py taught the heart of the model - how tokens read from
    earlier tokens. This file STACKS that attention together with everything
    else (embeddings, layernorms, MLPs, a final head) into the complete GPT
    and pushes "who is adam ?" through it once, printing the SHAPE at every
    stage. Seeing the shapes flow is the whole point: a transformer is just a
    fixed pipeline that turns a (1, T) row of token ids into a (1, T, vocab)
    block of next-token scores.

Where this sits in the journey:

    ... -> attention (07) -> [TRANSFORMER (08)] -> logits -> next token (10)

We do NOT re-implement anything here. We import the finished, gradient-checked
building blocks from gpt_numpy.py - the same library that 09_train.py trains and
10_generate.py runs. Our job is only to wire them up and narrate the data flow.

Run:  python 08_transformer.py
"""

import json
import os

import numpy as np

# These all come from the from-scratch NumPy library - no torch, no magic.
from gpt_numpy import GPT, GPTConfig, softmax
from corpus import TEXT
from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "checkpoint.npz")


def maybe_load_trained(model):
    """If a trained checkpoint exists, copy its weights into `model` IN PLACE so
    the predictions are meaningful. Guarded so this file still runs without it -
    with random weights the SHAPES are identical, only the numbers are noise."""
    if not os.path.exists(WEIGHTS):
        return False
    data = np.load(WEIGHTS)
    for name, arr in model.named_parameters().items():
        arr[...] = data[name]          # name <-> array matches gpt_torch.py exactly
    return True


def banner(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 1. text -> token ids.  This is everything 02_tokenizer.py taught us.
    # ------------------------------------------------------------------
    banner("1. the input: text -> token ids")
    tok = Tokenizer.from_text(TEXT)
    prompt = "who is adam ?"
    ids = tok.encode(prompt)               # a flat list of T integers
    x = np.array([ids])                    # add a batch dim -> shape (1, T)

    print(f"prompt   : {prompt!r}")
    print(f"tokens   : {tok.tokenize(prompt)}")
    print(f"ids      : {ids}")
    print(f"x.shape  : {x.shape}   (B=1 sequence, T={x.shape[1]} tokens)")

    # ------------------------------------------------------------------
    # 2. build the model.  Exactly the config 09_train.py used.
    # ------------------------------------------------------------------
    banner("2. the model: GPTConfig + GPT")
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=16,
                    n_layer=2, n_head=4, n_embd=64)
    model = GPT(cfg, seed=1337)
    trained = maybe_load_trained(model)

    print(f"vocab_size : {cfg.vocab_size}")
    print(f"block_size : {cfg.block_size}  (longest context the model can see)")
    print(f"n_layer    : {cfg.n_layer}   (transformer blocks stacked)")
    print(f"n_head     : {cfg.n_head}   (attention heads per block)")
    print(f"n_embd     : {cfg.n_embd}  (C: width of every token vector)")
    print(f"parameters : {model.num_params():,}")
    print(f"weights    : {'TRAINED (loaded checkpoint.npz)' if trained else 'RANDOM (no checkpoint - shapes are real, numbers are noise)'}")

    # ------------------------------------------------------------------
    # 3. the forward pass, stage by stage, watching the shape change.
    #    We call the SAME sub-modules GPT.forward() calls, so these are the
    #    real intermediate tensors - just printed so we can see them.
    # ------------------------------------------------------------------
    banner("3. the pipeline: follow the shapes")
    B, T = x.shape
    C = cfg.n_embd

    # (a) token embeddings: look up a C-vector for each of the T token ids.
    tok_emb = model.wte.forward(x)              # (B, T, C)
    print(f"(a) token embeddings   wte[ids]          -> {tok_emb.shape}   ids (1,{T}) become (1,{T},{C}) vectors")

    # (b) position embeddings: a C-vector for each POSITION 0..T-1, so the model
    #     can tell "who"(pos 0) from "adam"(pos 2). Added onto the token vectors.
    pos = np.arange(T)
    pos_emb = model.wpe.forward(pos)            # (T, C)
    h = tok_emb + pos_emb                       # broadcast add -> (B, T, C)
    print(f"(b) + position embeddings wpe[0..T-1]    -> {h.shape}   one vector per (token, position)")

    # (c) the transformer blocks. Each block keeps the shape the same (B,T,C);
    #     it just REFINES the vectors. We stack n_layer of them in sequence.
    for i, block in enumerate(model.blocks):
        h = block.forward(h)                    # (B, T, C) in, (B, T, C) out
        print(f"(c) transformer block {i}                 -> {h.shape}   shape unchanged, contents refined")

    # (d) a final layernorm to keep the last activations well-scaled.
    h = model.ln_f.forward(h)                   # (B, T, C)
    print(f"(d) final layernorm    ln_f              -> {h.shape}")

    # (e) the head: a single linear layer that maps each C-vector to one score
    #     per vocabulary token. That score block is the LOGITS.
    logits = model.head.forward(h)              # (B, T, vocab)
    print(f"(e) head (linear C->vocab)               -> {logits.shape}   one score per possible next token, at every position")

    # Sanity check: doing it by hand must match GPT.forward() doing it for us.
    logits_full, _ = model.forward(x)
    assert np.allclose(logits, logits_full), "stage-by-stage must equal GPT.forward()"
    print("\n(check) stage-by-stage logits == model.forward(x) logits ->",
          np.allclose(logits, logits_full))

    # ------------------------------------------------------------------
    # 4. what is INSIDE one block?  Two residual sub-layers.
    # ------------------------------------------------------------------
    banner("4. one transformer block, in words")
    print("""\
A block does exactly two things, each wrapped in a residual ("x + ..."):

    x = x + attention(layernorm(x))     # tokens SHARE information (07)
    x = x + mlp(layernorm(x))           # each token is THOUGHT ABOUT on its own

Why layernorm FIRST?  It rescales each vector to mean 0 / variance 1 before the
heavy math, which keeps numbers in a sane range so training is stable.

Why the residual "x + ..."?  It gives the gradient a clean shortcut straight
back to earlier layers, so even a deep stack trains without the signal fading.
Each sub-layer only has to learn a small CORRECTION to x, not rebuild it.

Why STACK blocks?  One block lets a token gather facts from earlier tokens once;
stacking lets later blocks reason over what earlier blocks already figured out -
shallow patterns first, then patterns-of-patterns. Here we stack n_layer=%d.""" % cfg.n_layer)

    # ------------------------------------------------------------------
    # 5. the payoff: turn the LAST position's logits into a next-token guess.
    #    Only the final position matters - it has seen the whole prompt.
    # ------------------------------------------------------------------
    banner("5. logits -> probabilities -> the predicted next token")
    last = logits[0, -1]                        # (vocab,) scores after the full prompt
    probs = softmax(last)                       # (vocab,) sums to 1
    top5 = np.argsort(probs)[::-1][:5]          # five most likely next tokens

    print(f"prompt   : {prompt!r}")
    print("top-5 next-token predictions:")
    for i in top5:
        bar = "#" * int(probs[i] * 40)
        print(f"  {tok.itos[i]:12s} {probs[i] * 100:5.1f}%  {bar}")
    print(f"\n=> the model predicts: {tok.itos[top5[0]]!r}")
    if trained:
        print("   (a trained model should answer 'adam' -> 'who is adam ? adam ...')")
    else:
        print("   (random weights -> this guess is meaningless; run 09_train.py first)")

    # ------------------------------------------------------------------
    # where this leads
    # ------------------------------------------------------------------
    banner("recap")
    print("This is the COMPLETE architecture - the very same one in gpt_torch.py,")
    print("proven identical to ~1e-16 (forward AND gradients) by compare.py.")
    print("Next: 09_train.py teaches these weights, and 10_generate.py runs the")
    print("trained model to continue 'who is adam ?' one token at a time.")
