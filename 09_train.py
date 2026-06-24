"""
09_train.py - teach the tiny GPT to continue "who is adam ?".

Training is a loop of four steps, repeated thousands of times:

    1. FORWARD : run a batch of token windows through the model -> loss
    2. BACKWARD: compute the gradient of the loss w.r.t. every parameter
                 (our hand-written backward pass from gpt_numpy.py)
    3. STEP    : nudge every parameter a little to make the loss smaller (Adam)
    4. repeat

The "loss" is cross-entropy: how surprised the model is by the true next token.
As training proceeds it drops toward 0, meaning the model has memorized our tiny
corpus and can reproduce it. We then save the weights for 10_generate.py.

Run:  python 09_train.py
"""

import json
import os
from dataclasses import asdict

import numpy as np

from corpus import TEXT
from gpt_numpy import GPT, GPTConfig, Adam
from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "checkpoint.npz")
META = os.path.join(HERE, "checkpoint.json")


def get_batch(data, block_size, batch_size, rng):
    """Pick `batch_size` random windows. y is x shifted left by one token:
    at every position the target is simply 'the next token'."""
    ix = rng.integers(0, len(data) - block_size, size=batch_size)
    x = np.stack([data[i:i + block_size] for i in ix])
    y = np.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x, y


def main():
    # --- data ---------------------------------------------------------------
    tok = Tokenizer.from_text(TEXT)
    data = np.array(tok.encode(TEXT), dtype=np.int64)
    print(f"corpus: {len(data)} tokens, vocabulary: {tok.vocab_size} tokens\n")

    # --- model --------------------------------------------------------------
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=16,
                    n_layer=2, n_head=4, n_embd=64)
    model = GPT(cfg, seed=1337)
    print(f"model: {model.num_params():,} parameters "
          f"({cfg.n_layer} layers, {cfg.n_head} heads, width {cfg.n_embd})\n")

    # --- optimizer ----------------------------------------------------------
    opt = Adam(model.named_parameters(), lr=3e-3)

    # --- training loop ------------------------------------------------------
    rng = np.random.default_rng(0)
    steps, batch_size = 3000, 16
    for step in range(1, steps + 1):
        x, y = get_batch(data, cfg.block_size, batch_size, rng)
        _, loss = model.forward(x, y)     # 1. forward
        model.backward()                  # 2. backward (fills .grad arrays)
        opt.step(model.named_grads())     # 3. step (update parameters in place)
        if step == 1 or step % 250 == 0:
            print(f"  step {step:5d} / {steps}   loss {loss:.4f}")

    # --- save checkpoint ----------------------------------------------------
    np.savez(WEIGHTS, **model.named_parameters())
    with open(META, "w") as f:
        json.dump({"vocab": tok.itos, "config": asdict(cfg)}, f)
    print(f"\nsaved weights  -> {os.path.basename(WEIGHTS)}")
    print(f"saved metadata -> {os.path.basename(META)}")

    # --- quick sanity-check sample ------------------------------------------
    prompt = "who is adam ?"
    ids = np.array([tok.encode(prompt)])
    out = model.generate(ids, max_new_tokens=12, greedy=True)
    print(f"\ngreedy continuation of {prompt!r}:")
    print(f"  {tok.decode(out[0])}")


if __name__ == "__main__":
    main()
