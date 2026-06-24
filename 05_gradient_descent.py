"""
05_gradient_descent.py - HOW LEARNING WORKS: loss, gradients, gradient descent.

In file 04 we built a bigram predictor by COUNTING: "after token X, which token
came next most often?". That works, but real models do not count - they LEARN, by
slowly adjusting numbers (parameters) to make their mistakes smaller. This file
shows the single idea that powers all of deep learning, from one knob to a GPT:

    1. measure how wrong you are with a number, the LOSS
    2. compute the GRADIENT: which way to nudge each parameter to shrink the loss
    3. take a small step downhill:   parameter <- parameter - lr * gradient
    4. repeat until the loss stops dropping

Where this sits in the journey:

    ... vectors (01) -> tokens (02) -> embeddings (03)
        -> simple predictor by COUNTING (04)
        -> THIS FILE: the same prediction, but LEARNED by gradient descent (05)
        -> stack layers + a nonlinearity to get a neural net (06) ...

We do everything in pure NumPy and derive every gradient by hand, exactly like
gpt_numpy.py does - so when you later meet PyTorch's autograd, you know there is
no magic underneath.

The file has two parts:
    PART A - intuition: minimize a one-variable function so you can SEE the loop.
    PART B - the real thing: re-learn file 04's bigram with cross-entropy loss,
             and watch a single linear layer rediscover "after '?' comes 'adam'".
"""

import numpy as np

from corpus import TEXT
from tokenizer import Tokenizer


# A stable softmax: turn a row of arbitrary "logits" into probabilities that sum
# to 1. Identical to the one in gpt_numpy.py. Subtracting the max avoids exp()
# overflowing - it does not change the result (softmax is shift-invariant).
def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


# ============================================================================
# PART A - intuition: gradient descent on a single number
# ============================================================================
# Forget machine learning for a moment. Suppose our "loss" is just
#
#     loss(w) = (w - 3)^2
#
# This is a bowl-shaped curve with its lowest point at w = 3. We want gradient
# descent to FIND w = 3 on its own, starting from a bad guess, using only the
# loss and its gradient - never being told the answer.
#
# The gradient is the slope of the curve, from basic calculus:
#
#     d/dw (w - 3)^2 = 2 * (w - 3)
#
# The slope points UPHILL (toward larger loss). To go downhill we step in the
# OPPOSITE direction, scaled by a small "learning rate" lr:
#
#     w <- w - lr * gradient
#
# If w is too big the gradient is positive, so we subtract and w shrinks toward
# 3. If w is too small the gradient is negative, so w grows toward 3. Either
# way we slide into the bottom of the bowl.
def part_a():
    print("=" * 64)
    print("PART A - gradient descent on loss(w) = (w - 3)^2")
    print("=" * 64)
    print("target: the lowest point of the bowl is at w = 3\n")

    w = -4.0          # a deliberately bad starting guess
    lr = 0.1          # learning rate: how big a step we take each iteration

    print(f"{'iter':>4}  {'w':>9}  {'loss':>9}  {'gradient':>9}")
    for i in range(21):
        loss = (w - 3.0) ** 2            # how wrong we are right now
        grad = 2.0 * (w - 3.0)          # slope: the hand-derived gradient
        if i % 2 == 0:                   # print every other step to stay readable
            print(f"{i:>4}  {w:>9.5f}  {loss:>9.5f}  {grad:>+9.5f}")
        w = w - lr * grad                # THE update rule: step downhill

    print(f"\nstarted at w = -4.0, gradient descent found w = {w:.5f} (target 3.0)")
    print("Notice: the loss shrinks every step and w slides toward the answer,")
    print("guided ONLY by the gradient. That is the entire idea.\n")


# ============================================================================
# PART B - the real thing: LEARN the bigram instead of counting it
# ============================================================================
# In file 04 we predicted the next token by counting bigrams. Here we LEARN the
# very same prediction. The model is the simplest possible thing:
#
#     - input  : the current token as a ONE-HOT vector of length V (vocab size).
#                one-hot for token id 7 is [0,...,0,1,0,...,0] with the 1 at index 7.
#     - weights: a single matrix W of shape (V, V), no nonlinearity, no bias.
#     - logits : scores = onehot @ W. Because onehot just selects a row, this is
#                literally "row W[current_token] is the score for each next token".
#     - probs  : softmax(scores), a probability for every possible next token.
#
# So row W[i] of our learned matrix plays the same role as the count row for
# token i did in file 04 - but we never count; we discover it by descent.
#
# LOSS - cross-entropy. For one example whose true next token is `t`, the loss is
#
#     loss = -log( probs[t] )
#
# This is small when the model gives the correct token a high probability, and
# large when it is surprised. Averaged over all N examples, that is our number.
#
# THE GRADIENT - the famous clean result. With p = softmax(logits) and a one-hot
# target, the gradient of cross-entropy with respect to the LOGITS is just
#
#     d loss / d logits = (p - onehot_target) / N
#
# (the same line you saw in gpt_numpy.py's backward()). Intuitively: push DOWN
# the probability we wrongly gave to other tokens, push UP the probability of the
# right one. Then, since logits = X @ W, the chain rule gives the weight gradient
#
#     d loss / d W = X^T @ (d loss / d logits)
#
# That is all the calculus we need. Both lines are derived, not borrowed.

def build_dataset():
    """Turn the corpus into (current_token, next_token) integer pairs - exactly
    the bigram pairs file 04 counted, but now we will train on them."""
    tok = Tokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    x = np.array(ids[:-1], dtype=np.int64)   # current token at each position
    y = np.array(ids[1:], dtype=np.int64)    # the token that actually came next
    return tok, x, y


def forward(W, x_ids, y_ids):
    """Run the linear model and compute the loss. Returns (loss, probs).

    We never materialize the big one-hot matrix: `W[x_ids]` already selects the
    right rows, which is exactly what onehot @ W computes - just faster."""
    logits = W[x_ids]                         # (N, V): each row is the selected W row
    probs = softmax(logits, axis=-1)          # (N, V): next-token probabilities
    N = len(y_ids)
    # negative log-likelihood of the correct next token, averaged over examples
    loss = -np.log(probs[np.arange(N), y_ids] + 1e-12).mean()
    return loss, probs


def backward(W, x_ids, y_ids, probs):
    """Hand-written gradient of the loss w.r.t. W. Mirrors gpt_numpy.py."""
    N, V = probs.shape
    # d loss / d logits = (probs - onehot_target) / N  -- the clean softmax+CE result
    dlogits = probs.copy()
    dlogits[np.arange(N), y_ids] -= 1.0       # subtract 1 at the true-token slot
    dlogits /= N
    # logits = X @ W with X one-hot, so dW = X^T @ dlogits. With one-hot X this
    # just means: each example's dlogits row is ADDED into the W row it came from.
    dW = np.zeros_like(W)
    np.add.at(dW, x_ids, dlogits)             # accumulate by source token id
    return dW


def grad_check(W, x_ids, y_ids):
    """Trust, but verify. Compare a few hand-derived gradient entries to finite
    differences, the same self-test gpt_numpy.py uses:

        d loss / d W[i,j]  ~=  ( loss(W + h at i,j) - loss(W - h at i,j) ) / (2h)
    """
    loss, probs = forward(W, x_ids, y_ids)
    dW = backward(W, x_ids, y_ids, probs)

    rng = np.random.default_rng(0)
    h = 1e-5
    worst = 0.0
    print("  gradient check (hand-derived vs. finite differences):")
    for _ in range(4):
        i, j = rng.integers(0, W.shape[0]), rng.integers(0, W.shape[1])
        orig = W[i, j]
        W[i, j] = orig + h
        lp, _ = forward(W, x_ids, y_ids)
        W[i, j] = orig - h
        lm, _ = forward(W, x_ids, y_ids)
        W[i, j] = orig                        # restore
        numeric = (lp - lm) / (2 * h)
        analytic = dW[i, j]
        rel = abs(numeric - analytic) / max(1e-12, abs(numeric) + abs(analytic))
        worst = max(worst, rel)
        print(f"    W[{i:2d},{j:2d}]  numeric={numeric:+.6e}  "
              f"analytic={analytic:+.6e}  rel_err={rel:.1e}")
    print(f"  worst relative error = {worst:.1e}",
          " OK\n" if worst < 1e-4 else " *** TOO HIGH ***\n")


def part_b():
    print("=" * 64)
    print("PART B - LEARN the bigram by gradient descent (no counting)")
    print("=" * 64)

    tok, x_ids, y_ids = build_dataset()
    V = tok.vocab_size
    N = len(y_ids)
    print(f"corpus -> {N} (current, next) token pairs, vocabulary {V} tokens\n")

    # One weight matrix, started at zeros. With W = 0 every token is equally
    # likely, so the starting loss is exactly log(V) - a useful sanity baseline.
    W = np.zeros((V, V))
    print(f"before training, loss = {forward(W, x_ids, y_ids)[0]:.4f} "
          f"(= log(vocab) = {np.log(V):.4f}, i.e. pure guessing)\n")

    # Prove our gradient is correct BEFORE we rely on it to train.
    grad_check(W, x_ids, y_ids)

    # The training loop: forward -> backward -> step, exactly like 09_train.py.
    lr = 1.0
    steps = 300
    print("  training:")
    for step in range(1, steps + 1):
        loss, probs = forward(W, x_ids, y_ids)   # 1. forward  -> loss
        dW = backward(W, x_ids, y_ids, probs)    # 2. backward -> gradient
        W -= lr * dW                             # 3. step downhill
        if step == 1 or step % 50 == 0:
            print(f"    step {step:4d} / {steps}   loss {loss:.4f}")
    print()

    # The payoff: does the LEARNED model make file 04's prediction? After "?"
    # the only continuation in the corpus is "adam", so a trained model should
    # put almost all of its probability on "adam".
    prompt = "who is adam ?"
    last_id = tok.encode(prompt)[-1]             # the "?" token
    logits = W[last_id]
    probs = softmax(logits)
    pred_id = int(np.argmax(probs))
    print(f"prompt   : {prompt!r}")
    print(f"last token fed to the bigram model : {tok.itos[last_id]!r}")
    print(f"LEARNED prediction for the next token : {tok.itos[pred_id]!r} "
          f"(p = {probs[pred_id]:.3f})")
    print("top-3 next-token probabilities the model learned:")
    for j in np.argsort(-probs)[:3]:
        print(f"    {tok.itos[j]!r:>12}  {probs[j]:.3f}")

    assert tok.itos[pred_id] == "adam", "expected the learned model to predict 'adam'"
    print("\nGradient descent rediscovered the bigram from file 04 - but instead of")
    print("counting, it LEARNED row W['?'] so that softmax points to 'adam'.\n")


if __name__ == "__main__":
    part_a()
    part_b()

    print("=" * 64)
    print("Takeaway: loss + gradient + a small downhill step = learning.")
    print("Our model here is one linear layer, so it can only see the CURRENT")
    print("token (a bigram). Stacking layers and adding a nonlinearity gives a")
    print("true neural network that can learn richer patterns -> next: file 06.")
    print("=" * 64)
