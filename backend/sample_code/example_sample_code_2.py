import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        W = torch.tensor([[0.5, 0.1, -0.2],
                          [0.3, 0.7,  0.4],
                          [-0.6, 0.2, 0.9]], dtype=torch.float32)
        b = torch.tensor([-0.1, 0.05, 0.0], dtype=torch.float32)
        self.W = nn.Parameter(W, requires_grad=False)
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, x):
        h = torch.tanh(x)
        return h @ self.W + self.b

def get_inputs():
    torch.manual_seed(1)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs():
    return []

def forward_np(x_np):
    x = torch.from_numpy(np.asarray(x_np)).float()
    y = Model()(x)
    return y.detach().cpu().numpy().astype(np.float32)