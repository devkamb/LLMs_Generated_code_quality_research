import torch

def forward(x: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Dropout (p=0.5) in eval mode: no-op.
    """
    return x.clone().to(torch.float32)
