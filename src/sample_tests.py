import torch
from typing import List, Dict, Any
from enum import Enum
import jax.numpy as jnp

"""
+++
An example of some Sample N Code. +++ has been used to denote docstrings for clarity.
+++

import torch
import torch.nn as nn

class Model(nn.Module):
    +++
    Simple model that performs a single square matrix multiplication (C = A * B)
    +++

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        +++
        Performs the matrix multiplication.

        Args:
        A (torch.Tensor): Input matrix A of shape (N, N).
        B (torch.Tensor): Input matrix B of shape (N, N).

        Returns:
        torch.Tensor: Output matrix C of shape (N, N).
        +++

        return torch.matmul(A, B)

N = 2048 * 2

def get_inputs():
    A = torch.rand(N, N)
    B = torch.rand(N, N)
    return [A, B]

def get_init_inputs():
    return [] # No special initialization inputs needed
"""

class Framework(Enum):
    PYTORCH = "pytorch"
    JAX = "jax"

def get_pytorch_tests_sample_1() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 1 (square matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: Small 2x2 matrices with known values
    A1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    B1 = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity matrices (3x3) to verify no-op multiplication
    N = 3
    A2 = torch.eye(N)
    B2 = torch.eye(N)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_1() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 1 (square matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: Small 2x2 matrices with known values
    A1 = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    B1 = jnp.array([[5.0, 6.0], [7.0, 8.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity matrices (3x3) to verify no-op multiplication
    N = 3
    A2 = jnp.eye(N, dtype=jnp.float32)
    B2 = jnp.eye(N, dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_tests(framework: Framework, sample_number: int) -> List[Dict[str, Any]]:
    """
    Returns a list of test cases for the given framework and sample number by dynamically looking up the corresponding function.
    """
    func_name = f"get_{framework.value}_tests_sample_{sample_number}"
    func = globals().get(func_name)
    return func() if func else []
