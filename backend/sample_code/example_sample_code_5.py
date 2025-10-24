import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        W1 = torch.tensor([[0.2, -0.1, 0.4],
                           [0.3,  0.5, 0.1],
                           [-0.4, 0.6, 0.2]], dtype=torch.float32)
        b1 = torch.tensor([0.0, 0.1, -0.1], dtype=torch.float32)
        W2 = torch.tensor([[0.1, 0.0, -0.2],
                           [0.3, 0.4,  0.5],
                           [0.2, -0.3, 0.6]], dtype=torch.float32)
        b2 = torch.tensor([0.05, 0.0, -0.05], dtype=torch.float32)
        self.W1 = nn.Parameter(W1, requires_grad=False)
        self.b1 = nn.Parameter(b1, requires_grad=False)
        self.W2 = nn.Parameter(W2, requires_grad=False)
        self.b2 = nn.Parameter(b2, requires_grad=False)

    def forward(self, x):
        h = torch.relu(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

def get_inputs():
    torch.manual_seed(4)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    x = torch.from_numpy(np.asarray(x_np)).float()
    return Model()(x).detach().cpu().numpy().astype(np.float32)