import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Softshrink with default lambda=0.5:
      softshrink(x) = sign(x) * max(|x| - λ, 0)
    """
    x = x.to(torch.float32)
    return F.softshrink(x, lambd=0.5)
