"""
generate_torch.py - sample from a model trained by train_torch.py.

Loads the single self-contained checkpoint (weights + config + vocabulary),
rebuilds the PyTorch GPT, and continues a prompt one token at a time on the
same Apple-GPU (MPS) backend used for training.

Run (after train_torch.py):
    python3 generate_torch.py --prompt "who is adam ?"
    python3 generate_torch.py --prompt "who is adam ?" --greedy
"""

import argparse
import os

import torch

from gpt_numpy import GPTConfig
from gpt_torch import GPT
from tokenizer import Tokenizer
from train_torch import CKPT, pick_device


def load(path, device):
    if not os.path.exists(path):
        raise SystemExit(f"no checkpoint at {path} - run `python3 train_torch.py` first.")
    # weights_only=False: our checkpoint also stores config + vocab, not just tensors
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    tok = Tokenizer(ckpt["vocab"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tok, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default="who is adam ?")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--greedy", action="store_true", help="always take the top token")
    p.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    p.add_argument("--ckpt", default=CKPT)
    args = p.parse_args()

    device = pick_device(args.device)
    model, tok, cfg = load(args.ckpt, device)
    print(f"loaded {sum(p.numel() for p in model.parameters()):,} params  "
          f"(vocab {tok.vocab_size}, block_size {cfg.block_size}, device {device})")

    ids = tok.encode(args.prompt)        # unknown words map to <unk> automatically
    start = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, greedy=args.greedy)
    print(f"\n{tok.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()
