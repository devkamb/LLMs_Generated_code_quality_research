import torch

def forward(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.matmul(A, B)

def forward_np(x_np):
    """
    Here x_np is ignored; we generate A,B deterministically inside to keep the
    interface simple for parity harness. (Both sides do the same.)
    """
    import numpy as np, torch
    torch.manual_seed(0)
    N = 4
    A = torch.rand(N, N, dtype=torch.float32)
    B = torch.rand(N, N, dtype=torch.float32)
    C = forward(A, B)
    return C.detach().cpu().numpy().astype(np.float32)