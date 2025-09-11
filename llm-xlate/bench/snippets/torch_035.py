import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Mish activation: x * tanh(softplus(x))
    """
    x = x.to(torch.float32)
    return F.mish(x)
