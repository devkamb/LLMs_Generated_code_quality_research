import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Normalize (L2) across last dimension.
    """
    x = x.to(torch.float32)
    return F.normalize(x, p=2.0, dim=-1)
