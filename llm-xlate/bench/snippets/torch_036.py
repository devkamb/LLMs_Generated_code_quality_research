import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Softmin activation along last dimension.
    """
    x = x.to(torch.float32)
    return F.softmin(x, dim=-1)
