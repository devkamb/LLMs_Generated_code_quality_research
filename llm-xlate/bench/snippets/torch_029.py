import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Applies LogSigmoid activation elementwise to x.
    """
    x = x.to(torch.float32)
    return F.logsigmoid(x)
