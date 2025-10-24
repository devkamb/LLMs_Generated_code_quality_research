import torch, torch.nn as nn
import numpy as np

class Model(nn.Module):
    def forward(self, x):
        return torch.softmax(2.0 * x - 0.5, dim=-1)

def get_inputs():
    torch.manual_seed(3)
    x = torch.rand(2, 3, dtype=torch.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    x = torch.from_numpy(np.asarray(x_np)).float()
    return Model()(x).detach().cpu().numpy().astype(np.float32)