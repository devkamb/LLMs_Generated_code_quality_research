import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Softsign activation: x / (1 + |x|)
    """
    x = x.to(torch.float32)
    return F.softsign(x)
