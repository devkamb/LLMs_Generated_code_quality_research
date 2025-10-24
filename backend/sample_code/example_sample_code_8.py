import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        s = torch.tensor([1.2, -0.7, 0.5], dtype=torch.float32)
        b = torch.tensor([-0.2, 0.2, 0.0], dtype=torch.float32)
        self.s = nn.Parameter(s, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, x):
        return x * self.s + self.b

def get_inputs():
    torch.manual_seed(7)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    x = torch.from_numpy(np.asarray(x_np)).float()
    return Model()(x).detach().cpu().numpy().astype(np.float32)