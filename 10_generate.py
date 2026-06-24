"""
10_generate.py - the payoff. Load the trained weights and watch the model
turn "who is adam ?" into a continuation, one token at a time.

This file also TRACES a single prediction end to end, which is exactly the
milestone you set out to explain:

    "who is adam ?"
        -> tokens        (integer ids)
        -> embeddings    (each token + its position becomes a vector)
        -> attention     (tokens read from earlier tokens)
        -> transformer   (blocks refine the vectors)
        -> logits        (one score per possible next token)
        -> next token    (softmax -> pick the most likely token: "adam")

Generation just repeats that last step: predict the next token, append it,
and feed the longer sequence back in.

Run (after 09_train.py):  python 10_generate.py
"""

import json
import os

import numpy as np

from gpt_numpy import GPT, GPTConfig, softmax
from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "checkpoint.npz")
META = os.path.join(HERE, "checkpoint.json")


def load_model():
    if not os.path.exists(WEIGHTS):
        raise SystemExit("No checkpoint found - run `python 09_train.py` first.")
    with open(META) as f:
        meta = json.load(f)
    tok = Tokenizer(meta["vocab"])
    cfg = GPTConfig(**meta["config"])
    model = GPT(cfg)
    data = np.load(WEIGHTS)
    for name, arr in model.named_parameters().items():
        arr[...] = data[name]            # load trained values in place
    return model, tok, cfg


def trace_one_prediction(model, tok, prompt):
    """Show the whole pipeline for a single next-token prediction."""
    ids = tok.encode(prompt)
    print(f"\n--- tracing one prediction for {prompt!r} ---")
    print(f"tokens      : {list(zip(tok.tokenize(prompt), ids))}")

    x = np.array([ids])
    logits, _ = model.forward(x)         # (1, T, vocab)
    last = logits[0, -1]                 # logits for the NEXT token after the prompt
    probs = softmax(last)

    order = np.argsort(probs)[::-1][:5]  # top-5 most likely next tokens
    print("top-5 next-token predictions:")
    for i in order:
        bar = "#" * int(probs[i] * 40)
        print(f"  {tok.itos[i]:12s} {probs[i]*100:5.1f}%  {bar}")
    print(f"=> next token: {tok.itos[order[0]]!r}")


def main():
    model, tok, cfg = load_model()
    print(f"loaded model: {model.num_params():,} parameters, "
          f"vocab {tok.vocab_size}, block_size {cfg.block_size}")

    prompt = "who is adam ?"

    # 1) trace a single prediction (the milestone, made concrete)
    trace_one_prediction(model, tok, prompt)

    # 2) full greedy continuation (always pick the most likely token)
    ids = np.array([tok.encode(prompt)])
    greedy = model.generate(ids, max_new_tokens=12, greedy=True)
    print(f"\ngreedy continuation:\n  {tok.decode(greedy[0])}")

    # 3) sampled continuations (a little randomness via temperature)
    print("\nsampled continuations (temperature 0.8):")
    for s in range(3):
        out = model.generate(ids, max_new_tokens=12, temperature=0.8,
                             rng=np.random.default_rng(s))
        print(f"  {tok.decode(out[0])}")


if __name__ == "__main__":
    main()
