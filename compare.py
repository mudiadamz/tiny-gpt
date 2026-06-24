"""
compare.py - "your GPT vs PyTorch GPT".

This is the proof that our from-scratch NumPy GPT is not just plausible but
*exactly* correct. The plan:

    1. build the NumPy GPT with random weights
    2. build the PyTorch GPT and copy the SAME weights into it
    3. feed both the SAME input
    4. check the forward outputs match  (logits, loss)
    5. run backward on both and check EVERY gradient matches

Our NumPy gradients were written by hand. PyTorch's were derived by autograd.
If they agree to ~1e-10, our hand-derived calculus is correct. That is the
moment you get to say: "I understand exactly what PyTorch is doing for me."

Run:  python compare.py
"""

import numpy as np
import torch

from gpt_numpy import GPT as NumpyGPT, GPTConfig
from gpt_torch import GPT as TorchGPT


def main():
    cfg = GPTConfig(vocab_size=17, block_size=12, n_layer=3, n_head=4, n_embd=32)
    B, T = 4, 10
    rng = np.random.default_rng(123)

    # --- 1. NumPy model with random weights ---------------------------------
    np_model = NumpyGPT(cfg, seed=7)

    # --- 2. PyTorch model, double precision, SAME weights -------------------
    torch.manual_seed(0)
    torch_model = TorchGPT(cfg).double()
    state = {k: torch.tensor(v, dtype=torch.float64)
             for k, v in np_model.named_parameters().items()}
    missing, unexpected = torch_model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"name mismatch: {missing} {unexpected}"
    print(f"model: {np_model.num_params():,} parameters, names matched between "
          f"NumPy and PyTorch\n")

    # --- 3. same input ------------------------------------------------------
    idx = rng.integers(0, cfg.vocab_size, size=(B, T))
    targets = rng.integers(0, cfg.vocab_size, size=(B, T))
    idx_t = torch.tensor(idx, dtype=torch.long)
    tgt_t = torch.tensor(targets, dtype=torch.long)

    # --- 4. forward ---------------------------------------------------------
    logits_np, loss_np = np_model.forward(idx, targets)
    logits_t, loss_t = torch_model(idx_t, tgt_t)

    logit_diff = np.abs(logits_np - logits_t.detach().numpy()).max()
    loss_diff = abs(float(loss_np) - float(loss_t))
    print("FORWARD")
    print(f"  loss  (numpy) = {float(loss_np):.10f}")
    print(f"  loss  (torch) = {float(loss_t):.10f}")
    print(f"  max |logit difference| = {logit_diff:.2e}")
    print(f"  |loss difference|       = {loss_diff:.2e}\n")

    # --- 5. backward --------------------------------------------------------
    np_model.backward()
    torch_model.zero_grad()
    loss_t.backward()

    np_grads = np_model.named_grads()
    torch_grads = {n: p.grad.detach().numpy() for n, p in torch_model.named_parameters()}

    print("BACKWARD  (gradient checks, max |difference| per parameter)")
    worst = 0.0
    for name in np_grads:
        d = np.abs(np_grads[name] - torch_grads[name]).max()
        worst = max(worst, d)
        print(f"  {name:32s} {d:.2e}")

    print(f"\nworst gradient difference across ALL parameters: {worst:.2e}")
    ok = logit_diff < 1e-9 and loss_diff < 1e-9 and worst < 1e-9
    print("\n" + ("PASS - the from-scratch GPT matches PyTorch exactly."
                  if ok else "FAIL - something diverged, investigate above."))
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
