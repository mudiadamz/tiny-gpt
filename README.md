# tiny-gpt

A complete GPT built from scratch that one person can **fully understand**. The
whole project exists to answer a single question, end to end:

> **who is adam ?**  →  the model predicts the next token.

Everything the model knows comes from a tiny corpus about Adam (see
[`corpus.py`](corpus.py)): 117 tokens, a 35-word vocabulary. It is small and
repetitive on purpose, so a tiny model can memorize it in seconds and you can
trace every prediction back to the data. No magic, no autograd you can't see —
the forward pass *and* the backward pass (the gradients) are written out by
hand in pure NumPy, then checked against PyTorch to prove they are correct.

---

## The pipeline

Each arrow below is a milestone, and each milestone is a file. Read them in
order and the whole machine assembles itself:

```
  who is adam ?
        │
        ▼  02_tokenizer.py     text  →  integer token ids
     tokens
        │
        ▼  03_embeddings.py    each id  →  a vector
   embeddings
        │
        ▼  07_attention.py     tokens read from earlier tokens
   attention
        │
        ▼  08_transformer.py   blocks refine the vectors
  transformer
        │
        ▼                      one score per possible next token
     logits
        │
        ▼  10_generate.py      softmax → pick the most likely token
   next token  →  "adam"
```

Three lessons build the machinery the pipeline needs:

- **01 — vectors** ([`01_vectors.py`](01_vectors.py)): meaning as numbers; dot
  products and cosine similarity. The foundation of everything else.
- **04 — predictor** ([`04_predictor.py`](04_predictor.py)): the simplest
  next-token predictor (a bigram count table) — no learning yet.
- **05 — gradient descent** ([`05_gradient_descent.py`](05_gradient_descent.py)):
  how a model *learns* — follow the slope of the loss downhill.
- **06 — neural net** ([`06_neural_net.py`](06_neural_net.py)): a 2-layer MLP
  with forward *and* backward by hand; the building block of a transformer.

And the milestone steps themselves:

| step | file | idea |
|------|------|------|
| tokens      | [`02_tokenizer.py`](02_tokenizer.py)     | text ↔ integer ids |
| embeddings  | [`03_embeddings.py`](03_embeddings.py)   | an id becomes a vector |
| attention   | [`07_attention.py`](07_attention.py)     | tokens look back at earlier tokens |
| transformer | [`08_transformer.py`](08_transformer.py) | stack the blocks into a GPT |
| logits → next token | [`10_generate.py`](10_generate.py) | scores → the next word |

---

## Run it in order

Each file is standalone and prints clear, labeled output. From the project
folder:

```sh
python3 01_vectors.py          # words as 3D vectors; a cosine-similarity table
python3 02_tokenizer.py        # encode/decode "who is adam ?" to ids and back
python3 03_embeddings.py       # look up "who is adam ?" -> one vector per token
python3 04_predictor.py        # a bigram count model guesses the next token
python3 05_gradient_descent.py # roll a loss downhill to fit a simple function
python3 06_neural_net.py       # a tiny MLP learns XOR (which a linear model can't)
python3 07_attention.py        # causal self-attention: each token reads the past
python3 08_transformer.py      # assemble the full GPT from gpt_numpy.py
python3 09_train.py            # train on the corpus; loss falls; save checkpoint
python3 10_generate.py         # load the checkpoint; trace + generate from the prompt
```

And the from-scratch library has a built-in self-test:

```sh
python3 gpt_numpy.py           # gradient self-test: hand-written grads vs finite differences
```

Lessons **01–07** are pure NumPy (no PyTorch). Lesson **08** imports
[`gpt_numpy.py`](gpt_numpy.py). `09_train.py` writes `checkpoint.npz` +
`checkpoint.json`, which `10_generate.py` reads. A trained checkpoint is already
included, so you can run `10_generate.py` first if you're impatient.

---

## Your GPT vs PyTorch GPT

The same network is written twice:

- [`gpt_numpy.py`](gpt_numpy.py) — the from-scratch version. Every layer has a
  `forward(x)` you'd expect **and** a `backward(dout)` you write yourself. The
  backward pass is just the chain rule applied locally, one layer at a time.
- [`gpt_torch.py`](gpt_torch.py) — the *identical* architecture and math, but
  there are no `backward()` methods at all. You only write the forward pass;
  PyTorch's autograd records every operation and derives all the gradients for
  you when you call `loss.backward()`.

How do we know our hand-written calculus is right? [`compare.py`](compare.py)
builds both models, copies the **same weights** into each, feeds them the
**same input**, and checks two things:

1. the **forward** outputs (logits and loss) match, and
2. **every gradient**, for every parameter, matches.

```sh
python3 compare.py             # prints PASS: from-scratch GPT matches PyTorch to ~1e-16
```

If our NumPy backward had a single sign error, that check would scream. It
doesn't — so the from-scratch version is *provably* correct.

---

## Scale to a larger corpus (on your laptop's GPU)

The NumPy path (`09_train.py`) is for *understanding* — pure `float64` on the
CPU, so it crawls once the text and vocabulary grow. To actually train on a real
body of text, [`train_torch.py`](train_torch.py) trains the **same
architecture** in PyTorch on Apple-Silicon's GPU (the **MPS** backend), which is
10–100× faster. The from-scratch lesson is untouched.

```sh
# put any UTF-8 text in data/input.txt, then:
python3 train_torch.py --data data/input.txt --max-vocab 8000 \
    --block-size 128 --n-layer 4 --n-embd 256 --steps 5000
python3 generate_torch.py --prompt "who is adam ?"
```

What makes it fit on a laptop:

- **Apple GPU via MPS**, `float32`, with a warmup→cosine LR schedule and gradient
  clipping. Auto-falls back to CUDA or CPU. (~30k tok/s and <400 MB on an M1.)
- **Bounded vocabulary.** The word-level tokenizer ([`tokenizer.py`](tokenizer.py))
  caps the vocab at `--max-vocab` most-frequent words and maps everything rarer —
  and anything unseen at generation time — to a single `<unk>` token, so the
  embedding table and output head stay small no matter how big the corpus is.
- **A train/val split** with periodic validation loss and tokens/sec, plus one
  self-contained `checkpoint_torch.pt` (weights + config + vocab) to sample from.

The tiny `09`/`10` NumPy lesson and its strict word-level vocabulary still behave
exactly as before — the larger-corpus tooling is purely additive.

---

## Folder structure

```
tiny-gpt/
├── corpus.py               the tiny training text (everything the model knows)
├── tokenizer.py            word-level tokenizer: text <-> integer ids
├── gpt_numpy.py            the from-scratch GPT (forward AND backward by hand)
├── gpt_torch.py            the same GPT in PyTorch (autograd writes backward)
├── compare.py              proves NumPy and PyTorch match (forward + all gradients)
│
├── 01_vectors.py           meaning as numbers (dot product, cosine similarity)
├── 02_tokenizer.py         tokens: text -> ids -> text
├── 03_embeddings.py        embeddings: an id -> a vector
├── 04_predictor.py         simplest next-token predictor (bigram counts)
├── 05_gradient_descent.py  how a model learns (follow the slope downhill)
├── 06_neural_net.py        a 2-layer MLP, forward and backward by hand
├── 07_attention.py         causal self-attention (tokens read the past)
├── 08_transformer.py       assemble the full GPT
├── 09_train.py             train on the corpus -> checkpoint.npz + checkpoint.json
├── 10_generate.py          load the checkpoint, trace + generate the answer
│
├── train_torch.py          train the PyTorch GPT on a larger corpus (Apple GPU/MPS)
├── generate_torch.py       sample from a train_torch.py checkpoint
└── data/                   drop your own UTF-8 corpus here (.txt is git-ignored)
```

---

## Requirements

- **Python 3**
- **numpy** — required for everything.
- **torch** — needed for [`gpt_torch.py`](gpt_torch.py), [`compare.py`](compare.py),
  and the larger-corpus trainer ([`train_torch.py`](train_torch.py) /
  [`generate_torch.py`](generate_torch.py)). Lessons 01–10 run without it. On
  Apple Silicon the stock `pip install torch` already includes the MPS GPU
  backend.

```sh
pip install numpy        # required
pip install torch        # for the PyTorch comparison + larger-corpus training
```

---

## The one idea

A transformer is a machine that, given some tokens, **predicts the next token** —
and it can only ever predict what its data taught it. Our data is a few
sentences about Adam, so the only continuation it can learn for *"who is adam ?"*
is *"adam is a curious engineer ..."*. That's the whole point, and now you can
see every step of how it happens.
