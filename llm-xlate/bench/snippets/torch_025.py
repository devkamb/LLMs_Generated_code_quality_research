import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Applies LeakyReLU activation elementwise to x.
    """
    x = x.to(torch.float32)
    return F.leaky_relu(x, negative_slope=0.01)
