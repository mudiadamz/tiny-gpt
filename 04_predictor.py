"""
04_predictor.py - the simplest possible next-token predictor (NO learning yet).

Where we are in the journey:

    who is adam  ->  tokens (02)  ->  embeddings (03)  ->  [THIS FILE]  ->  ...

Files 01-03 turned text into token ids and ids into vectors. Before we build the
heavy machinery (gradient descent in 05, neural nets in 06, attention in 07), it
helps to see the *shape* of the whole task with the crudest model that works:

    given one token, predict the next token.

We do it by plain COUNTING - a "bigram" model. We walk the corpus once and tally
how often token b follows token a. No weights, no training loop, no calculus.
And yet it already predicts sensible continuations, because the corpus is tiny
and repetitive.

This file introduces three ideas that come back UNCHANGED at the very end of the
real GPT (see the last lines of gpt_numpy.py's generate()):

    LOGITS   - raw, unnormalized scores for each possible next token.
    SOFTMAX  - turns logits into a probability distribution (they sum to 1).
    SAMPLING - pick the next token from that distribution (or take the argmax).

The punchline at the bottom: counting works with ZERO training, but it can only
ever look back ONE token. "who is adam ?" and "from scratch ?" would get the same
prediction from the '?' alone. To use the embeddings from file 03 and look at
MANY earlier tokens at once, we must LEARN weights -> gradient descent (05) and
attention (07).
"""

import numpy as np

from corpus import TEXT
from tokenizer import Tokenizer


# ----------------------------------------------------------------------------
# softmax: logits -> probabilities
#
# This is the SAME function defined in gpt_numpy.py. We rewrite it here so this
# lesson stands alone. The "subtract the max" trick changes nothing about the
# result (softmax is shift-invariant) but stops exp() from overflowing on large
# logits - the standard numerically-stable formulation.
# ----------------------------------------------------------------------------
def softmax(x, axis=-1):
    """Turn a vector of scores into a probability distribution along `axis`."""
    x = x - np.max(x, axis=axis, keepdims=True)   # shift so the largest score is 0
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


# ----------------------------------------------------------------------------
# build the bigram count matrix
#
# counts[a, b] = number of times token b immediately follows token a in TEXT.
# Shape is (vocab, vocab). Every row a is "what tends to come after token a".
# ----------------------------------------------------------------------------
def build_counts(ids, vocab_size):
    counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    # zip(ids, ids[1:]) yields every adjacent (current, next) pair in order.
    for a, b in zip(ids[:-1], ids[1:]):
        counts[a, b] += 1.0
    return counts


# ----------------------------------------------------------------------------
# counts -> logits -> probabilities, for ONE context token
#
# We turn counts into logits with log(counts + smoothing). Two reasons:
#   - log makes the scores additive and lets softmax recover probabilities that
#     are proportional to the counts (this is exactly what we want).
#   - "smoothing" (a tiny constant added to every count) means a token we never
#     saw follow `a` still gets a small, non-zero probability instead of log(0).
# This mirrors the real GPT, which also produces logits and then softmaxes them.
# ----------------------------------------------------------------------------
def logits_for(counts, a, smoothing=0.1):
    return np.log(counts[a] + smoothing)          # shape (vocab,)


def probs_for(counts, a, temperature=1.0, smoothing=0.1):
    logits = logits_for(counts, a, smoothing)
    # temperature reshapes the distribution before softmax:
    #   <1 sharpens (more confident), >1 flattens (more random), 1 leaves it as-is.
    return softmax(logits / max(temperature, 1e-8))


def topk(tok, p, k=5):
    """Return the k highest-probability (token, probability) pairs, sorted."""
    order = np.argsort(-p)[:k]                     # indices of the largest probs
    return [(tok.itos[j], float(p[j])) for j in order]


# ----------------------------------------------------------------------------
# generation: append one token at a time, looking only at the PREVIOUS token
# ----------------------------------------------------------------------------
def generate(tok, counts, prompt, n_new=10, greedy=True, temperature=1.0, seed=0):
    rng = np.random.default_rng(seed)
    ids = tok.encode(prompt)
    for _ in range(n_new):
        a = ids[-1]                               # the bigram model sees ONLY this
        p = probs_for(counts, a, temperature)
        if greedy:
            nxt = int(np.argmax(p))               # always the single most likely token
        else:
            nxt = int(rng.choice(len(p), p=p))    # sample proportional to probability
        ids.append(nxt)
    return tok.decode(ids)


# ----------------------------------------------------------------------------
# demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    tok = Tokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    counts = build_counts(ids, tok.vocab_size)

    print(f"corpus: {len(ids)} tokens, vocabulary of {tok.vocab_size} words")
    print(f"bigram count matrix shape: {counts.shape} (rows = current token)\n")

    # --- 1) what follows the context token 'adam'? --------------------------
    print('top next-token probabilities after "adam":')
    p_adam = probs_for(counts, tok.stoi["adam"])
    for word, prob in topk(tok, p_adam, k=5):
        print(f"  {prob:6.1%}  {word!r}")
    print()

    # --- 2) the headline question: "who is adam ?" --------------------------
    # The bigram model only looks at the LAST token, which is '?'. So this is
    # really "what follows '?'" - and the corpus answers it every time with 'adam'.
    print('after "who is adam ?", the last token is "?".')
    print('top next-token probabilities after "?":')
    p_q = probs_for(counts, tok.stoi["?"])
    for word, prob in topk(tok, p_q, k=5):
        print(f"  {prob:6.1%}  {word!r}")
    best = topk(tok, p_q, k=1)[0][0]
    print(f'\ngreedy prediction after "?": {best!r}  '
          f'(the corpus always continues "... ? adam ...")\n')

    # --- 3) generate ~10 tokens from the prompt -----------------------------
    prompt = "who is adam ?"
    print(f'generating from {prompt!r}:')
    print(f"  greedy (argmax)      : {generate(tok, counts, prompt, greedy=True)!r}")
    print(f"  sampled (temp=0.8)   : "
          f"{generate(tok, counts, prompt, greedy=False, temperature=0.8, seed=0)!r}")
    print(f"  sampled (temp=1.2)   : "
          f"{generate(tok, counts, prompt, greedy=False, temperature=1.2, seed=1)!r}")

    # --- the lesson ---------------------------------------------------------
    print()
    print("note: greedy gets stuck in a loop ('adam is a curious engineer who ...')")
    print("because each step depends on ONLY the previous token, so the same token")
    print("always maps to the same next token. This bigram model needed no training")
    print("- we just counted - but it can never use context like 'who is ___ ?' as a")
    print("whole. To look back over MANY tokens we must LEARN weights, which means")
    print("gradient descent (05) and, eventually, attention (07). Logits + softmax +")
    print("sampling, though, stay exactly as they are here, right through to the GPT.")
