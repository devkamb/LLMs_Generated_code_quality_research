# bench/snippets/torch_022.py
# Source: bench/subset/row_022.py (Softplus activation)

import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Applies Softplus activation elementwise to x.
    No learnable parameters are used; `params` is accepted for API consistency.
    """
    x = x.to(torch.float32)
    return F.softplus(x)
