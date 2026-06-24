"""
train_torch.py - train the GPT on a LARGER corpus, fast, on this laptop.

09_train.py trains the hand-written NumPy model (gpt_numpy.py) on the tiny
inline corpus. That path is for *understanding* - it is pure float64 NumPy on
the CPU, so it crawls once the corpus and vocabulary grow.

This script trains the *identical* architecture written in PyTorch
(gpt_torch.py) on Apple's GPU via the MPS backend. Same math, same parameter
names - but autograd + the GPU make it 10-100x faster, which is what you need
to fit a real body of text.

What it adds for a larger corpus:
  * loads text from a FILE (--data path/to/input.txt), not just the inline demo
  * a frequency-capped word vocabulary with "<unk>" (see tokenizer.py) so the
    embedding table and output head stay bounded no matter how big the corpus is
  * a train/val split with periodic validation loss, plus tokens/sec timing
  * float32 on the M1 GPU, and one self-contained checkpoint you can sample from

Examples
--------
  # tiny inline corpus, just to see it run on the GPU
  python3 train_torch.py

  # a real file, bigger model, capped vocabulary
  python3 train_torch.py --data data/input.txt --max-vocab 8000 \
      --block-size 128 --n-layer 4 --n-embd 256 --steps 5000

Then:  python3 generate_torch.py --prompt "who is adam ?"
"""

import argparse
import math
import os
import time
from dataclasses import asdict

import torch

from corpus import TEXT
from gpt_numpy import GPTConfig          # one config definition, shared with NumPy
from gpt_torch import GPT
from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoint_torch.pt")


def pick_device(requested):
    """Prefer the M1 GPU (MPS); fall back to CUDA, then CPU."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_text(path):
    """Read the corpus from a file, or fall back to the inline demo text."""
    if path:
        with open(path, encoding="utf-8") as f:
            return f.read()
    print("no --data given, using the tiny inline corpus from corpus.py")
    return TEXT


def get_batch(data, block_size, batch_size, device, generator):
    """Pick `batch_size` random windows. y is x shifted left by one token."""
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    # NOTE: a plain blocking copy is required here. With non_blocking=True the
    # MPS host->device copy can race the just-built (non-pinned) stack buffer,
    # so the GPU trains on corrupted batches and the loss silently diverges.
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, device, generator, iters=20):
    """Average loss over a few batches of each split (less noisy than one batch)."""
    model.eval()
    out = {}
    for name, data in splits.items():
        if len(data) <= block_size:        # split too small to sample a window
            continue
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(data, block_size, batch_size, device, generator)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def lr_at(step, total, base_lr, warmup):
    """Linear warmup then cosine decay to 10% of base - steadies longer runs."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 * base_lr + 0.5 * (0.9 * base_lr) * (1 + math.cos(math.pi * progress))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None, help="path to a UTF-8 text corpus")
    p.add_argument("--max-vocab", type=int, default=8000,
                   help="cap the word vocabulary; rarer words -> <unk>")
    p.add_argument("--block-size", type=int, default=128, help="context length")
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    p.add_argument("--out", default=CKPT, help="where to save the checkpoint")
    args = p.parse_args()

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    # one CPU generator drives batch sampling so runs are reproducible
    gen = torch.Generator().manual_seed(args.seed)

    # --- data ---------------------------------------------------------------
    text = load_text(args.data)
    tok = Tokenizer.from_text(text, max_vocab=args.max_vocab)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n_train = int(0.9 * len(ids))
    splits = {"train": ids[:n_train], "val": ids[n_train:]}

    block_size = min(args.block_size, len(splits["train"]) - 1)
    n_unk = int((ids == tok.unk_id).sum()) if tok.unk_id is not None else 0
    print(f"device   : {device}")
    print(f"corpus   : {len(ids):,} tokens  "
          f"(train {n_train:,} / val {len(ids) - n_train:,})")
    print(f"vocab    : {tok.vocab_size:,} tokens  "
          f"({n_unk:,} = {100 * n_unk / max(1, len(ids)):.1f}% mapped to <unk>)")
    if block_size < args.block_size:
        print(f"note     : block_size shrunk to {block_size} (corpus is small)")

    # --- model --------------------------------------------------------------
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size,
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model    : {n_params:,} parameters "
          f"({cfg.n_layer} layers, {cfg.n_head} heads, width {cfg.n_embd})\n")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.weight_decay)

    # --- training loop ------------------------------------------------------
    model.train()
    t0 = time.time()
    tokens_per_step = args.batch_size * block_size
    for step in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step - 1, args.steps, args.lr, args.warmup)

        x, y = get_batch(splits["train"], block_size, args.batch_size, device, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            if device == "mps":
                torch.mps.synchronize()       # so tokens/sec reflects real GPU time
            elapsed = time.time() - t0
            tps = tokens_per_step * step / elapsed
            ev = estimate_loss(model, splits, block_size, args.batch_size, device, gen)
            val = f"  val {ev['val']:.4f}" if "val" in ev else ""
            print(f"  step {step:5d}/{args.steps}   "
                  f"train {ev.get('train', loss.item()):.4f}{val}   "
                  f"lr {opt.param_groups[0]['lr']:.1e}   "
                  f"{tps:,.0f} tok/s")

    # --- save one self-contained checkpoint ---------------------------------
    torch.save({"model": model.state_dict(),
                "config": asdict(cfg),
                "vocab": tok.itos}, args.out)
    print(f"\nsaved checkpoint -> {os.path.basename(args.out)} "
          f"(weights + config + vocab)")

    # --- quick sample -------------------------------------------------------
    model.eval()
    prompt = "who is adam ?"
    try:
        start = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(start, max_new_tokens=20, temperature=0.8)
        print(f"\nsample from {prompt!r}:\n  {tok.decode(out[0].tolist())}")
    except KeyError:
        pass   # prompt words may not be in a custom corpus; skip the demo sample


if __name__ == "__main__":
    main()
