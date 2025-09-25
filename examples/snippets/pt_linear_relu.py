import torch
import torch.nn.functional as F

def forward_torch(x, W, b):
    # x: [N, D], W: [D, H], b: [H]
    h = F.relu(x @ W + b)
    return h
