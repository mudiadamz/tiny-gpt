"""
06_neural_net.py - a tiny neural net (a 2-layer MLP), forward AND backward by hand.

Where this sits in the journey:

    01 vectors -> 02 tokens -> 03 embeddings -> 04 a simple predictor
    -> 05 gradient descent -> 06 NEURAL NETS (you are here) -> 07 attention -> ...

Lesson 04 predicted the next token by plain counting; lesson 05 replaced that
with a single linear layer (logits = x @ W + b) trained by gradient descent.
A single linear layer is just a straight line (well, a flat plane), so it can
ONLY draw straight decision boundaries, and some problems are not linearly
separable. The classic proof is XOR:

        x1  x2 | y
        --------+---
         0   0  | 0
         0   1  | 1
         1   0  | 1
         1   1  | 0

There is no single straight line that puts the two y=1 points on one side and
the two y=0 points on the other. (Try it on paper: the 1s sit on one diagonal,
the 0s on the other.) A linear model is therefore stuck near 50% no matter how
long it trains. The fix is to STACK layers with a NONLINEARITY in between:

        h = tanh(x @ W1 + b1)        # hidden layer: bends the space
        y =      h @ W2 + b2         # output layer: now a line can separate it

The hidden layer warps the input space so the warped points BECOME linearly
separable. That bend is the whole reason "deep" learning works.

To train it we need gradients for every parameter. We get them with BACKPROP,
which is just the chain rule applied one layer at a time, back to front. To make
the connection to the rest of the project concrete, each layer below is a small
object with .forward(x) and .backward(dout) - the EXACT same pattern as the
Linear / GELU / LayerNorm classes in gpt_numpy.py. The whole transformer is built
out of layers like these; PyTorch just generates the .backward() for you instead
of you writing it (that equivalence is proven in compare.py).

Pure NumPy, deterministic (default_rng). Run:  python3 06_neural_net.py
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# layers - same forward/backward contract as the layers in gpt_numpy.py:
#   forward(x)    -> y      (and stash whatever backward needs on self)
#   backward(dy)  -> dx     (and stash parameter grads on self)
# ----------------------------------------------------------------------------
class Linear:
    """y = x @ W + b.

    Note: we use the (in, out) weight convention here for readability, so the
    forward is plainly `x @ W`. gpt_numpy.py's Linear uses PyTorch's (out, in)
    convention and writes `x @ W.T` - same math, different bookkeeping."""

    def __init__(self, in_features, out_features, rng):
        # Small random init breaks symmetry; if every weight started equal,
        # every hidden unit would compute the same thing forever.
        self.W = rng.standard_normal((in_features, out_features)) * 0.8   # (in, out)
        self.b = np.zeros(out_features)                                   # (out,)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x                       # cache input for backward
        return x @ self.W + self.b       # (N, in) @ (in, out) -> (N, out)

    def backward(self, dy):
        # dy is d loss / d output, shape (N, out). The chain rule gives:
        self.dW[...] = self.x.T @ dy     # (in, N) @ (N, out) -> (in, out)
        self.db[...] = dy.sum(axis=0)    # bias adds to every row, so grads sum
        dx = dy @ self.W.T               # (N, out) @ (out, in) -> (N, in)
        return dx


class Tanh:
    """The nonlinearity. tanh squashes any number into (-1, 1) with a smooth bend.
    Without a bend like this, two stacked Linear layers would collapse back into
    one Linear layer (a line composed with a line is still a line) - and XOR
    would stay unsolvable."""

    def forward(self, x):
        self.y = np.tanh(x)              # cache the OUTPUT; its derivative needs it
        return self.y

    def backward(self, dy):
        # d/dx tanh(x) = 1 - tanh(x)^2, and we already have tanh(x) = self.y
        return dy * (1.0 - self.y ** 2)


class MSELoss:
    """Mean squared error: average of (prediction - target)^2.

    Simple and smooth, perfect for this 4-row regression-style demo. (The GPT
    in gpt_numpy.py uses cross-entropy instead, because it predicts a token from
    a vocabulary rather than a number - but the forward/backward idea is identical.)"""

    def forward(self, pred, target):
        self.pred = pred
        self.target = target
        self.n = pred.size
        return np.mean((pred - target) ** 2)

    def backward(self):
        # d/dpred of mean((pred - target)^2) = 2 * (pred - target) / n
        return 2.0 * (self.pred - self.target) / self.n


# ----------------------------------------------------------------------------
# the network: Linear -> Tanh -> Linear, exactly like MLP in gpt_numpy.py
# (which is Linear -> GELU -> Linear). Same skeleton, friendlier activation.
# ----------------------------------------------------------------------------
class MLP:
    def __init__(self, in_features, hidden, out_features, rng):
        self.fc1 = Linear(in_features, hidden, rng)   # input  -> hidden
        self.act = Tanh()                             # the all-important bend
        self.fc2 = Linear(hidden, out_features, rng)  # hidden -> output

    def forward(self, x):
        # Read it as a left-to-right pipeline, just like MLP.forward in gpt_numpy.py.
        return self.fc2.forward(self.act.forward(self.fc1.forward(x)))

    def backward(self, dout):
        # Backward is the SAME pipeline run in REVERSE - this ordering IS the
        # chain rule. Each layer hands its dx to the layer that ran before it.
        return self.fc1.backward(self.act.backward(self.fc2.backward(dout)))

    def params_and_grads(self):
        # (parameter array, its gradient array) pairs, for the update step.
        return [
            (self.fc1.W, self.fc1.dW), (self.fc1.b, self.fc1.db),
            (self.fc2.W, self.fc2.dW), (self.fc2.b, self.fc2.db),
        ]


# ----------------------------------------------------------------------------
# the XOR dataset - the smallest task a linear model provably cannot solve
# ----------------------------------------------------------------------------
X = np.array([[0.0, 0.0],
              [0.0, 1.0],
              [1.0, 0.0],
              [1.0, 1.0]])
Y = np.array([[0.0],
              [1.0],
              [1.0],
              [0.0]])


def train(model, lr, steps):
    """Plain gradient descent (the lesson-05 idea): forward -> loss -> backward
    -> nudge every parameter a little DOWNHILL. No optimizer tricks needed here."""
    loss_fn = MSELoss()
    history = []
    for step in range(steps):
        pred = model.forward(X)               # forward pass over all 4 rows at once
        loss = loss_fn.forward(pred, Y)
        dpred = loss_fn.backward()            # d loss / d prediction
        model.backward(dpred)                 # fills every .dW / .db via the chain rule
        for p, g in model.params_and_grads():
            p -= lr * g                       # in-place step downhill
        history.append((step, loss))
    return history


# ----------------------------------------------------------------------------
# finite-difference gradient check - the same idea as gpt_numpy._grad_check:
# the true gradient must match (loss(p+h) - loss(p-h)) / (2h) for tiny h.
# ----------------------------------------------------------------------------
def grad_check(rng):
    model = MLP(2, 4, 1, rng)
    loss_fn = MSELoss()

    # one forward+backward to get the analytic gradients
    loss_fn.forward(model.forward(X), Y)
    model.backward(loss_fn.backward())

    def loss_at(param, idx, value):
        flat = param.reshape(-1)
        saved = flat[idx]
        flat[idx] = value
        l = loss_fn.forward(model.forward(X), Y)
        flat[idx] = saved                      # restore
        return l

    h = 1e-5
    worst = 0.0
    named = [("fc1.W", model.fc1.W, model.fc1.dW),
             ("fc1.b", model.fc1.b, model.fc1.db),
             ("fc2.W", model.fc2.W, model.fc2.dW),
             ("fc2.b", model.fc2.b, model.fc2.db)]
    for name, P, G in named:
        flat = P.reshape(-1)
        i = int(rng.integers(0, flat.size))    # check one random entry per tensor
        orig = flat[i]
        num = (loss_at(P, i, orig + h) - loss_at(P, i, orig - h)) / (2 * h)
        ana = G.reshape(-1)[i]
        rel = abs(num - ana) / max(1e-12, abs(num) + abs(ana))
        worst = max(worst, rel)
        print(f"  {name:6s}[{i}]  numeric={num:+.6e}  analytic={ana:+.6e}  rel_err={rel:.2e}")
    return worst


# ----------------------------------------------------------------------------
# demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    print("=" * 64)
    print("1) gradient check: does our hand-written backward match calculus?")
    print("=" * 64)
    worst = grad_check(np.random.default_rng(0))
    print(f"\n  worst relative error = {worst:.2e}",
          " -> OK, backprop is correct\n" if worst < 1e-4 else " -> *** TOO HIGH ***\n")

    print("=" * 64)
    print("2) a LINEAR model on XOR (no hidden layer) - this should FAIL")
    print("=" * 64)
    # A bare Linear layer is the model from lesson 05. It cannot bend space.
    linear = Linear(2, 1, np.random.default_rng(1))
    loss_fn = MSELoss()
    for _ in range(2000):
        loss = loss_fn.forward(linear.forward(X), Y)
        linear.backward(loss_fn.backward())
        linear.W -= 0.5 * linear.dW
        linear.b -= 0.5 * linear.db
    pred = linear.forward(X)
    print(f"  final loss = {loss:.4f}   (stuck near 0.25 = guessing)")
    print("  predictions:", np.round(pred.ravel(), 3),
          " <- all near 0.5: it gave up and split the difference\n")

    print("=" * 64)
    print("3) the MLP (Linear -> Tanh -> Linear) on XOR - this should LEARN")
    print("=" * 64)
    model = MLP(in_features=2, hidden=4, out_features=1, rng=np.random.default_rng(2))
    history = train(model, lr=0.5, steps=2000)
    print("  loss dropping during training (note the steep early drop):")
    # log-spaced checkpoints so we SEE the descent instead of a wall of zeros
    for step in [0, 25, 50, 100, 200, 400, 800, 1600, history[-1][0]]:
        print(f"    step {step:5d}   loss = {history[step][1]:.5f}")

    print("\n  final predictions vs the XOR truth table:")
    pred = model.forward(X)
    print("    x1 x2 | target | predicted | rounded")
    print("    ------+--------+-----------+--------")
    correct = 0
    for (x1, x2), t, p in zip(X, Y.ravel(), pred.ravel()):
        r = round(float(p))
        correct += (r == int(t))
        print(f"     {int(x1)}  {int(x2)} |   {int(t)}    |   {p:+.3f}  |   {r}")
    print(f"\n  {correct}/4 correct - the hidden layer bent space until a line could split it.")

    print("\n" + "-" * 64)
    print("This forward/backward-PER-LAYER pattern is exactly how the whole")
    print("transformer in gpt_numpy.py is built (Linear, LayerNorm, attention, MLP")
    print("all expose .forward/.backward). PyTorch just generates the backward for")
    print("you - compare.py proves the two agree to ~1e-16.")
    print("Next up: 07_attention.py, the one new layer that lets tokens look at")
    print("each other so 'adam' can attend to 'who'.")
