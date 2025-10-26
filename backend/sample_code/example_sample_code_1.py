import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Single hidden-layer MLP: y = relu(x @ W + b)
    """
    def __init__(self, in_dim=3, out_dim=3):
        super().__init__()
        torch.manual_seed(0)
        self.W = nn.Parameter(torch.randn(in_dim, out_dim))
        self.b = nn.Parameter(torch.randn(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.W + self.b
        return torch.relu(y)

def forward_np(x_np):
    import numpy as np, torch
    torch.manual_seed(0)
    x = torch.tensor(x_np, dtype=torch.float32)
    m = Model(in_dim=x.shape[-1], out_dim=3)
    y = m(x)
    return y.detach().cpu().numpy().astype(np.float32)