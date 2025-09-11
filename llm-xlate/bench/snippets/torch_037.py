import torch
import torch.nn.functional as F

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    LogSoftmax activation along last dimension.
    """
    x = x.to(torch.float32)
    return F.log_softmax(x, dim=-1)
