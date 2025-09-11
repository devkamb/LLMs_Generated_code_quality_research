import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Tanhshrink: x - tanh(x)
    """
    x = x.to(torch.float32)
    return F.tanhshrink(x)
