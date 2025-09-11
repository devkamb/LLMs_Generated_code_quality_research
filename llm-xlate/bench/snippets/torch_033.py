import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Hardshrink with default lambda=0.5:
      hardshrink(x) = x if |x| > λ else 0
    """
    x = x.to(torch.float32)
    return F.hardshrink(x, lambd=0.5)
