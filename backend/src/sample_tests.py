import torch
from typing import List, Dict, Any
from enum import Enum
import jax.numpy as jnp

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

def get_pytorch_tests_sample_2() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 2 (general matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: Small matrices (2x3) * (3x4) = (2x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity-like matrices (3x2) * (2x3) = (3x3)
    A2 = torch.eye(3)[:, :2]  # 3x2
    B2 = torch.eye(2)[:2, :3]  # 2x3, but adjusted for multiplication
    # Better: A2 3x2, B2 2x3
    A2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    B2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_2() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 2 (general matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: Small matrices (2x3) * (3x4) = (2x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity-like matrices (3x2) * (2x3) = (3x3)
    A2 = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    B2 = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_3() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 3 (batched matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: Small batched matrices (batch=1, 2x3 * 3x4 = 2x4)
    A1 = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])  # (1, 2, 3)
    B1 = torch.tensor([[[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]]])  # (1, 3, 4)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity batched matrices (batch=2, 2x2 * 2x2 = 2x2)
    A2 = torch.stack([torch.eye(2), torch.eye(2)])  # (2, 2, 2)
    B2 = torch.stack([torch.eye(2), torch.eye(2)])  # (2, 2, 2)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_3() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 3 (batched matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: Small batched matrices (batch=1, 2x3 * 3x4 = 2x4)
    A1 = jnp.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=jnp.float32)  # (1, 2, 3)
    B1 = jnp.array([[[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]]], dtype=jnp.float32)  # (1, 3, 4)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity batched matrices (batch=2, 2x2 * 2x2 = 2x2)
    A2 = jnp.stack([jnp.eye(2), jnp.eye(2)])  # (2, 2, 2)
    B2 = jnp.stack([jnp.eye(2), jnp.eye(2)])  # (2, 2, 2)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_4() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 4 (matrix-vector multiplication) with 2 sets of inputs.
    """
    # Test 1: Small matrix (2x3) * vector (3x1) = (2x1)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)
    B1 = torch.tensor([[7.0], [8.0], [9.0]])  # (3, 1)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity matrix (3x3) * vector (3x1) = (3x1)
    A2 = torch.eye(3)  # (3, 3)
    B2 = torch.tensor([[1.0], [2.0], [3.0]])  # (3, 1)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_4() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 4 (matrix-vector multiplication) with 2 sets of inputs.
    """
    # Test 1: Small matrix (2x3) * vector (3x1) = (2x1)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)  # (2, 3)
    B1 = jnp.array([[7.0], [8.0], [9.0]], dtype=jnp.float32)  # (3, 1)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: Identity matrix (3x3) * vector (3x1) = (3x1)
    A2 = jnp.eye(3, dtype=jnp.float32)  # (3, 3)
    B2 = jnp.array([[1.0], [2.0], [3.0]], dtype=jnp.float32)  # (3, 1)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_5() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 5 (matrix-scalar multiplication) with 2 sets of inputs.
    """
    # Test 1: Small matrix (2x3) * scalar
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    s1 = 2.0
    test1 = {"inputs": [A1, s1]}
    
    # Test 2: Identity matrix (3x3) * scalar
    A2 = torch.eye(3)
    s2 = 3.0
    test2 = {"inputs": [A2, s2]}
    
    return [test1, test2]

def get_jax_tests_sample_5() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 5 (matrix-scalar multiplication) with 2 sets of inputs.
    """
    # Test 1: Small matrix (2x3) * scalar
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    s1 = 2.0
    test1 = {"inputs": [A1, s1]}
    
    # Test 2: Identity matrix (3x3) * scalar
    A2 = jnp.eye(3, dtype=jnp.float32)
    s2 = 3.0
    test2 = {"inputs": [A2, s2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_6() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 6 (matrix multiplication with large K) with 2 sets of inputs.
    """
    # Test 1: Small (2x3) * (3x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x3)
    A2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    B2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_6() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 6 (matrix multiplication with large K) with 2 sets of inputs.
    """
    # Test 1: Small (2x3) * (3x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x3)
    A2 = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    B2 = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_7() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 7 (matrix multiplication with small K) with 2 sets of inputs.
    """
    # Test 1: (2x3) * (3x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x3)
    A2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    B2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_7() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 7 (matrix multiplication with small K) with 2 sets of inputs.
    """
    # Test 1: (2x3) * (3x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x3)
    A2 = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    B2 = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_8() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 8 (matrix multiplication with irregular shapes) with 2 sets of inputs.
    """
    # Test 1: (2x3) * (3x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x3)
    A2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    B2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_8() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 8 (matrix multiplication with irregular shapes) with 2 sets of inputs.
    """
    # Test 1: (2x3) * (3x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x3)
    A2 = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    B2 = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_9() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 9 (tall and skinny matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (4x2) * (2x3)
    A1 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    B1 = torch.tensor([[9.0, 10.0, 11.0], [12.0, 13.0, 14.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x4)
    A2 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    B2 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_9() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 9 (tall and skinny matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (4x2) * (2x3)
    A1 = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=jnp.float32)
    B1 = jnp.array([[9.0, 10.0, 11.0], [12.0, 13.0, 14.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) * (2x4)
    A2 = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32)
    B2 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_10() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 10 (3D tensor-matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (1,2,3) * (3,4)
    A1 = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2,3,2) * (2,3)
    A2 = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]])
    B2 = torch.tensor([[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_10() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 10 (3D tensor-matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (1,2,3) * (3,4)
    A1 = jnp.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2,3,2) * (2,3)
    A2 = jnp.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]], dtype=jnp.float32)
    B2 = jnp.array([[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_11() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 11 (4D tensor-matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (1,2,3,4) * (4,5)
    A1 = torch.rand(1, 2, 3, 4)
    B1 = torch.rand(4, 5)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2,3,4,5) * (5,6)
    A2 = torch.rand(2, 3, 4, 5)
    B2 = torch.rand(5, 6)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_11() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 11 (4D tensor-matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (1,2,3,4) * (4,5)
    A1 = jnp.array(torch.rand(1, 2, 3, 4).numpy(), dtype=jnp.float32)
    B1 = jnp.array(torch.rand(4, 5).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2,3,4,5) * (5,6)
    A2 = jnp.array(torch.rand(2, 3, 4, 5).numpy(), dtype=jnp.float32)
    B2 = jnp.array(torch.rand(5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_12() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 12 (diagonal matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: diag(3) @ (3x4)
    A1 = torch.tensor([1.0, 2.0, 3.0])
    B1 = torch.tensor([[4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: diag(2) @ (2x3)
    A2 = torch.tensor([2.0, 3.0])
    B2 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_12() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 12 (diagonal matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: diag(3) @ (3x4)
    A1 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    B1 = jnp.array([[4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: diag(2) @ (2x3)
    A2 = jnp.array([2.0, 3.0], dtype=jnp.float32)
    B2 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_13() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 13 (symmetric matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (2x2) symmetric
    A1 = torch.tensor([[1.0, 0.5], [0.5, 2.0]])
    B1 = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x3) symmetric
    A2 = torch.tensor([[1.0, 0.5, 0.0], [0.5, 2.0, 0.5], [0.0, 0.5, 3.0]])
    B2 = torch.tensor([[3.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 2.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_13() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 13 (symmetric matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (2x2) symmetric
    A1 = jnp.array([[1.0, 0.5], [0.5, 2.0]], dtype=jnp.float32)
    B1 = jnp.array([[2.0, 0.5], [0.5, 1.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x3) symmetric
    A2 = jnp.array([[1.0, 0.5, 0.0], [0.5, 2.0, 0.5], [0.0, 0.5, 3.0]], dtype=jnp.float32)
    B2 = jnp.array([[3.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 2.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_14() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 14 (upper triangular matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (2x2) upper triangular
    A1 = torch.tensor([[1.0, 2.0], [0.0, 3.0]])
    B1 = torch.tensor([[4.0, 5.0], [0.0, 6.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x3) upper triangular
    A2 = torch.tensor([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]])
    B2 = torch.tensor([[7.0, 8.0, 9.0], [0.0, 10.0, 11.0], [0.0, 0.0, 12.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_14() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 14 (upper triangular matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (2x2) upper triangular
    A1 = jnp.array([[1.0, 2.0], [0.0, 3.0]], dtype=jnp.float32)
    B1 = jnp.array([[4.0, 5.0], [0.0, 6.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x3) upper triangular
    A2 = jnp.array([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]], dtype=jnp.float32)
    B2 = jnp.array([[7.0, 8.0, 9.0], [0.0, 10.0, 11.0], [0.0, 0.0, 12.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_15() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 15 (lower triangular matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (2x2) lower triangular
    A1 = torch.tensor([[1.0, 0.0], [2.0, 3.0]])
    B1 = torch.tensor([[4.0, 0.0], [5.0, 6.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x3) lower triangular
    A2 = torch.tensor([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]])
    B2 = torch.tensor([[7.0, 0.0, 0.0], [8.0, 9.0, 0.0], [10.0, 11.0, 12.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_15() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 15 (lower triangular matrix multiplication) with 2 sets of inputs.
    """
    # Test 1: (2x2) lower triangular
    A1 = jnp.array([[1.0, 0.0], [2.0, 3.0]], dtype=jnp.float32)
    B1 = jnp.array([[4.0, 0.0], [5.0, 6.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x3) lower triangular
    A2 = jnp.array([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B2 = jnp.array([[7.0, 0.0, 0.0], [8.0, 9.0, 0.0], [10.0, 11.0, 12.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_16() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 16 (A.T @ B) with 2 sets of inputs.
    """
    # Test 1: (3x2).T @ (3x4) = (2x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2x3).T @ (2x4) = (3x4)
    A2 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    B2 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_16() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 16 (A.T @ B) with 2 sets of inputs.
    """
    # Test 1: (3x2).T @ (3x4) = (2x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2x3).T @ (2x4) = (3x4)
    A2 = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32)
    B2 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_17() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 17 (A @ B.T) with 2 sets of inputs.
    """
    # Test 1: (2x3) @ (4x3).T = (2x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0], [13.0, 14.0, 15.0], [16.0, 17.0, 18.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) @ (4x2).T = (3x4)
    A2 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    B2 = torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0], [13.0, 14.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_17() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 17 (A @ B.T) with 2 sets of inputs.
    """
    # Test 1: (2x3) @ (4x3).T = (2x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0], [13.0, 14.0, 15.0], [16.0, 17.0, 18.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (3x2) @ (4x2).T = (3x4)
    A2 = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32)
    B2 = jnp.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0], [13.0, 14.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_18() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 18 (A.T @ B.T) with 2 sets of inputs.
    """
    # Test 1: (3x2).T @ (4x2).T = (2x4)
    A1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B1 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]])
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2x3).T @ (4x3).T = (3x4)
    A2 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    B2 = torch.tensor([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0], [19.0, 20.0, 21.0, 22.0]])
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_jax_tests_sample_18() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 18 (A.T @ B.T) with 2 sets of inputs.
    """
    # Test 1: (3x2).T @ (4x2).T = (2x4)
    A1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    B1 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]], dtype=jnp.float32)
    test1 = {"inputs": [A1, B1]}
    
    # Test 2: (2x3).T @ (4x3).T = (3x4)
    A2 = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32)
    B2 = jnp.array([[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0], [15.0, 16.0, 17.0, 18.0], [19.0, 20.0, 21.0, 22.0]], dtype=jnp.float32)
    test2 = {"inputs": [A2, B2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_19() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 19 (ReLU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_19() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 19 (ReLU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_20() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 20 (LeakyReLU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_20() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 20 (LeakyReLU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_21() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 21 (Sigmoid activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_21() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 21 (Sigmoid activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_22() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 22 (Tanh activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_22() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 22 (Tanh activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_23() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 23 (Softmax activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 10)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_23() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 23 (Softmax activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 10).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_24() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 24 (LogSoftmax activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 10)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_24() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 24 (LogSoftmax activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 10).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_25() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 25 (Swish activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_25() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 25 (Swish activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_26() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 26 (GELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_26() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 26 (GELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_27() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 27 (SELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_27() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 27 (SELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_28() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 28 (HardSigmoid activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_28() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 28 (HardSigmoid activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_29() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 29 (Softplus activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_29() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 29 (Softplus activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_30() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 30 (Softsign activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_30() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 30 (Softsign activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_31() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 31 (ELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_31() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 31 (ELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_32() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 32 (HardTanh activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_32() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 32 (HardTanh activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor with mixed positive/negative
    x1 = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: All negative
    x2 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_33() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 33 (Batch Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_33() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 33 (Batch Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_34() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 34 (Instance Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_34() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 34 (Instance Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_35() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 35 (Group Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 6, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 6, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_35() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 35 (Group Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 6, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 6, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_36() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 36 (RMS Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_36() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 36 (RMS Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_37() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 37 (Frobenius norm normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_37() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 37 (Frobenius norm normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_38() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 38 (L1 normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_38() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 38 (L1 normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_39() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 39 (L2 normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_39() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 39 (L2 normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_40() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 40 (Layer Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_40() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 40 (Layer Normalization) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_41() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 41 (Max Pooling 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_41() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 41 (Max Pooling 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_42() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 42 (Max Pooling 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_42() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 42 (Max Pooling 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_43() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 43 (Max Pooling 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_43() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 43 (Max Pooling 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_44() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 44 (Average Pooling 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_44() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 44 (Average Pooling 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_45() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 45 (Average Pooling 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_45() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 45 (Average Pooling 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_46() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 46 (Average Pooling 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_46() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 46 (Average Pooling 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_47() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 47 (Sum reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 5, 6)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_47() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 47 (Sum reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_48() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 48 (Mean reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 5, 6)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_48() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 48 (Mean reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_49() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 49 (Max reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 5, 6)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_49() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 49 (Max reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_50() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 50 (Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_50() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 50 (Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_51() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 51 (Argmax) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 5, 6)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_51() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 51 (Argmax) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_52() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 52 (Argmin) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 5, 6)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_52() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 52 (Argmin) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_53() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 53 (Min reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 5, 6)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_53() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 53 (Min reduction) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 5, 6).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_54() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 54 (Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_54() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 54 (Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_55() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 55 (Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_55() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 55 (Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_56() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 56 (Convolution 2D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_56() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 56 (Convolution 2D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_57() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 57 (Transposed Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_57() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 57 (Transposed Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_58() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 58 (Transposed Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_58() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 58 (Transposed Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_59() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 59 (Convolution 3D asymmetric input) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_59() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 59 (Convolution 3D asymmetric input) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_60() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 60 (Convolution 3D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_60() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 60 (Convolution 3D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_61() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 61 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_61() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 61 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_62() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 62 (Convolution 2D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_62() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 62 (Convolution 2D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_63() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 63 (Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_63() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 63 (Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_64() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 64 (Transposed Convolution 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_64() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 64 (Transposed Convolution 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_65() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 65 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_65() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 65 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_66() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 66 (Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_66() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 66 (Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_67() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 67 (Convolution 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_67() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 67 (Convolution 1D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_68() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 68 (Transposed Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_68() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 68 (Transposed Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_69() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 69 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_69() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 69 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_70() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 70 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_70() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 70 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_71() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 71 (Transposed Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_71() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 71 (Transposed Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_72() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 72 (Transposed Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_72() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 72 (Transposed Convolution 3D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_73() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 73 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_73() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 73 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_74() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 74 (Transposed Convolution 1D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_74() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 74 (Transposed Convolution 1D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_75() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 75 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_75() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 75 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_76() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 76 (Convolution 1D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_76() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 76 (Convolution 1D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_77() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 77 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 4, 4, 4)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 8, 8, 8)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_77() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 77 (Transposed Convolution 3D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 4, 4, 4).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 8, 8, 8).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_78() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 78 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_78() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 78 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_79() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 79 (Transposed Convolution 1D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_79() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 79 (Transposed Convolution 1D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_80() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 80 (Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_80() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 80 (Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_81() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 81 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_81() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 81 (Transposed Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_82() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 82 (Depthwise Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_82() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 82 (Depthwise Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_83() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 83 (Depthwise Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_83() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 83 (Depthwise Convolution 2D asymmetric) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_84() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 84 (Depthwise Convolution 2D asymmetric input) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_84() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 84 (Depthwise Convolution 2D asymmetric input) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_85() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 85 (Depthwise Convolution 2D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_85() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 85 (Depthwise Convolution 2D asymmetric kernel) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_86() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 86 (Depthwise-Separable Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_86() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 86 (Depthwise-Separable Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_87() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 87 (Pointwise Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 3, 10, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 3, 20, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_87() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 87 (Pointwise Convolution 2D) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 3, 10, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 3, 20, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_88() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 88 (GELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_88() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 88 (GELU activation) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_89() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 89 (Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_89() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 89 (Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_90() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 90 (Cumulative Product) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_90() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 90 (Cumulative Product) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_91() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 91 (Reverse Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_91() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 91 (Reverse Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_92() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 92 (Exclusive Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_jax_tests_sample_92() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 92 (Exclusive Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [x1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [x2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_93() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 93 (Masked Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = torch.rand(2, 10)
    mask1 = torch.randint(0, 2, x1.shape).bool()
    test1 = {"inputs": [x1, mask1]}
    
    # Test 2: Larger tensor
    x2 = torch.rand(4, 20)
    mask2 = torch.randint(0, 2, x2.shape).bool()
    test2 = {"inputs": [x2, mask2]}
    
    return [test1, test2]

def get_jax_tests_sample_93() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 93 (Masked Cumulative Sum) with 2 sets of inputs.
    """
    # Test 1: Small tensor
    x1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    mask1 = jnp.array(torch.randint(0, 2, (2, 10)).bool().numpy(), dtype=bool)
    test1 = {"inputs": [x1, mask1]}
    
    # Test 2: Larger tensor
    x2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    mask2 = jnp.array(torch.randint(0, 2, (4, 20)).bool().numpy(), dtype=bool)
    test2 = {"inputs": [x2, mask2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_94() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 94 (Mean Squared Error Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = torch.rand(2, 10)
    targets1 = torch.rand(2, 10)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = torch.rand(4, 20)
    targets2 = torch.rand(4, 20)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_jax_tests_sample_94() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 94 (Mean Squared Error Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    targets1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    targets2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_95() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 95 (Cross Entropy Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = torch.rand(2, 10)
    targets1 = torch.randint(0, 10, (2,))
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = torch.rand(4, 20)
    targets2 = torch.randint(0, 20, (4,))
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_jax_tests_sample_95() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 95 (Cross Entropy Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    targets1 = jnp.array(torch.randint(0, 10, (2,)).float() * 2 - 1, dtype=jnp.int32)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    targets2 = jnp.array(torch.randint(0, 20, (4,)).float() * 2 - 1, dtype=jnp.int32)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_96() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 96 (Smooth L1 Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = torch.rand(2, 10)
    targets1 = torch.rand(2, 10)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = torch.rand(4, 20)
    targets2 = torch.rand(4, 20)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_jax_tests_sample_96() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 96 (Smooth L1 Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    targets1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    targets2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_97() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 97 (Scaled Dot Product Attention) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    Q1 = torch.rand(2, 2, 4, 8)
    K1 = torch.rand(2, 2, 4, 8)
    V1 = torch.rand(2, 2, 4, 8)
    test1 = {"inputs": [Q1, K1, V1]}
    
    # Test 2: Larger tensors
    Q2 = torch.rand(4, 4, 8, 16)
    K2 = torch.rand(4, 4, 8, 16)
    V2 = torch.rand(4, 4, 8, 16)
    test2 = {"inputs": [Q2, K2, V2]}
    
    return [test1, test2]

def get_jax_tests_sample_97() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 97 (Scaled Dot Product Attention) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    Q1 = jnp.array(torch.rand(2, 2, 4, 8).numpy(), dtype=jnp.float32)
    K1 = jnp.array(torch.rand(2, 2, 4, 8).numpy(), dtype=jnp.float32)
    V1 = jnp.array(torch.rand(2, 2, 4, 8).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [Q1, K1, V1]}
    
    # Test 2: Larger tensors
    Q2 = jnp.array(torch.rand(4, 4, 8, 16).numpy(), dtype=jnp.float32)
    K2 = jnp.array(torch.rand(4, 4, 8, 16).numpy(), dtype=jnp.float32)
    V2 = jnp.array(torch.rand(4, 4, 8, 16).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [Q2, K2, V2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_98() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 98 (KL Divergence Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = torch.rand(2, 10).softmax(dim=-1)
    targets1 = torch.rand(2, 10).softmax(dim=-1)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = torch.rand(4, 20).softmax(dim=-1)
    targets2 = torch.rand(4, 20).softmax(dim=-1)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_jax_tests_sample_98() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 98 (KL Divergence Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = jnp.array(torch.rand(2, 10).softmax(dim=-1).numpy(), dtype=jnp.float32)
    targets1 = jnp.array(torch.rand(2, 10).softmax(dim=-1).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = jnp.array(torch.rand(4, 20).softmax(dim=-1).numpy(), dtype=jnp.float32)
    targets2 = jnp.array(torch.rand(4, 20).softmax(dim=-1).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_99() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 99 (Triplet Margin Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    anchor1 = torch.rand(2, 10)
    positive1 = torch.rand(2, 10)
    negative1 = torch.rand(2, 10)
    test1 = {"inputs": [anchor1, positive1, negative1]}
    
    # Test 2: Larger tensors
    anchor2 = torch.rand(4, 20)
    positive2 = torch.rand(4, 20)
    negative2 = torch.rand(4, 20)
    test2 = {"inputs": [anchor2, positive2, negative2]}
    
    return [test1, test2]

def get_jax_tests_sample_99() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 99 (Triplet Margin Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    anchor1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    positive1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    negative1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [anchor1, positive1, negative1]}
    
    # Test 2: Larger tensors
    anchor2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    positive2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    negative2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [anchor2, positive2, negative2]}
    
    return [test1, test2]

def get_pytorch_tests_sample_100() -> List[Dict[str, Any]]:
    """
    Returns PyTorch test cases for sample 100 (Hinge Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = torch.rand(2, 10)
    targets1 = torch.randint(0, 2, (2, 10)).float() * 2 - 1
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = torch.rand(4, 20)
    targets2 = torch.randint(0, 2, (4, 20)).float() * 2 - 1
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_jax_tests_sample_100() -> List[Dict[str, Any]]:
    """
    Returns JAX test cases for sample 100 (Hinge Loss) with 2 sets of inputs.
    """
    # Test 1: Small tensors
    predictions1 = jnp.array(torch.rand(2, 10).numpy(), dtype=jnp.float32)
    targets1 = jnp.array((torch.randint(0, 2, (2, 10)).float() * 2 - 1).numpy(), dtype=jnp.float32)
    test1 = {"inputs": [predictions1, targets1]}
    
    # Test 2: Larger tensors
    predictions2 = jnp.array(torch.rand(4, 20).numpy(), dtype=jnp.float32)
    targets2 = jnp.array((torch.randint(0, 2, (4, 20)).float() * 2 - 1).numpy(), dtype=jnp.float32)
    test2 = {"inputs": [predictions2, targets2]}
    
    return [test1, test2]

def get_tests(framework: Framework, sample_number: int) -> List[Dict[str, Any]]:
    """
    Returns a list of test cases for the given framework and sample number by dynamically looking up the corresponding function.
    """
    func_name = f"get_{framework.value}_tests_sample_{sample_number}"
    func = globals().get(func_name)
    return func() if func else []
