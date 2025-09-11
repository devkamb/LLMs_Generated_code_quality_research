# bench/snippets/torch_023.py
# Source: bench/subset/row_023.py (ELU activation)

import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Applies ELU activation elementwise to x.
    No learnable parameters are used; `params` is accepted for API consistency.
    """
    x = x.to(torch.float32)
    return F.elu(x)
