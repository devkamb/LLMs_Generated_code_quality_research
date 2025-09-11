# bench/snippets/torch_024.py
# Source: bench/subset/row_024.py (CELU activation)

import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Applies CELU activation elementwise to x.
    No learnable parameters are used; `params` is accepted for API consistency.
    """
    x = x.to(torch.float32)
    return F.celu(x)
