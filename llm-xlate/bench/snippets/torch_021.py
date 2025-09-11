# bench/snippets/torch_021.py
# (Context from dataset row_021: HardSigmoid on the input.)

import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Row 21 behavior: apply HardSigmoid elementwise to x.
    No learnable parameters for this snippet, so `params` is unused.
    """
    # Ensure float32 for consistent comparison
    x = x.to(torch.float32)
    return F.hardsigmoid(x)
