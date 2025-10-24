import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        W = torch.tensor([[ 0.4, -0.2, 0.6],
                          [-0.1,  0.3, 0.2],
                          [ 0.5,  0.1, 0.0]], dtype=torch.float32)
        b = torch.tensor([0.05, -0.15, 0.2], dtype=torch.float32)
        self.W = nn.Parameter(W, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, x):
        z = x @ self.W + self.b
        return torch.sigmoid(z)

def get_inputs():
    torch.manual_seed(9)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    x = torch.from_numpy(np.asarray(x_np)).float()
    return Model()(x).detach().cpu().numpy().astype(np.float32)