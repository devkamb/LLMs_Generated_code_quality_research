import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # fixed params to avoid RNG
        W = torch.tensor([[1.0, -0.5, 0.25],
                          [0.2,  0.8, -0.3],
                          [0.0,  0.6,  0.9]], dtype=torch.float32)
        b = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32)
        self.W = nn.Parameter(W, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.W + self.b
        return torch.relu(y)

def get_inputs():
    torch.manual_seed(0)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs():
    return []

def forward_np(x_np):
    torch.manual_seed(0)
    x = torch.from_numpy(np.asarray(x_np)).float()
    y = Model()(x)
    return y.detach().cpu().numpy().astype(np.float32)