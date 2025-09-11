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

def get_tests(framework: Framework, sample_number: int) -> List[Dict[str, Any]]:
    """
    Returns a list of test cases for the given framework and sample number by dynamically looking up the corresponding function.
    """
    func_name = f"get_{framework.value}_tests_sample_{sample_number}"
    func = globals().get(func_name)
    return func() if func else []
