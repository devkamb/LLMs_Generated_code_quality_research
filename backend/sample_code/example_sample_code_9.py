import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def forward(self, x):
        return x + torch.nn.functional.softplus(x - 0.3, beta=1.5, threshold=20.0)

def get_inputs():
    torch.manual_seed(8)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    x = torch.from_numpy(np.asarray(x_np)).float()
    return Model()(x).detach().cpu().numpy().astype(np.float32)