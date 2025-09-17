import torch
import jax.numpy as jnp
import numpy as np
from onnx_equivalence_tester import ONNXEquivalenceTester, CodeGenerator

def test_simple_linear_model():
    """Test ONNX equivalence with a simple linear model."""
    
    pytorch_code = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)
        # Initialize with fixed weights for reproducible testing
        self.linear.weight.data = torch.tensor([[1.0, 0.5], [0.3, 1.2], [0.8, 0.1]]).T
        self.linear.bias.data = torch.tensor([0.1, 0.2])
    
    def forward(self, x):
        return self.linear(x)
"""
    
    jax_code = """
import jax.numpy as jnp

class Model:
    def __init__(self):
        self.weight = jnp.array([[1.0, 0.5], [0.3, 1.2], [0.8, 0.1]])
        self.bias = jnp.array([0.1, 0.2])
    
    def forward(self, x):
        return jnp.dot(x, self.weight) + self.bias
"""
    
    # Create test inputs
    test_inputs = {
        "pytorch": [torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)],
        "jax": [jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)]
    }
    
    # Test equivalence
    tester = ONNXEquivalenceTester()
    is_equivalent, message = tester.test_equivalence(pytorch_code, jax_code, test_inputs)
    
    print("Simple Linear Model Test:")
    print(f"Equivalent: {is_equivalent}")
    print(f"Message: {message}")
    print("-" * 50)
    
    return is_equivalent

def test_matrix_multiplication():
    """Test with matrix multiplication."""
    
    pytorch_code = """
import torch

class Model:
    def __init__(self):
        pass
    
    def forward(self, x, y):
        return torch.matmul(x, y)
"""
    
    jax_code = """
import jax.numpy as jnp

class Model:
    def __init__(self):
        pass
    
    def forward(self, x, y):
        return jnp.matmul(x, y)
"""
    
    # Create test inputs
    test_inputs = {
        "pytorch": [
            torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
            torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)
        ],
        "jax": [
            jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32),
            jnp.array([[5.0, 6.0], [7.0, 8.0]], dtype=jnp.float32)
        ]
    }
    
    # Test equivalence
    tester = ONNXEquivalenceTester()
    is_equivalent, message = tester.test_equivalence(pytorch_code, jax_code, test_inputs)
    
    print("Matrix Multiplication Test:")
    print(f"Equivalent: {is_equivalent}")
    print(f"Message: {message}")
    print("-" * 50)
    
    return is_equivalent

if __name__ == "__main__":
    print("Testing ONNX Equivalence System")
    print("=" * 50)
    
    test1_result = test_simple_linear_model()
    test2_result = test_matrix_multiplication()
    
    print(f"\nOverall Results:")
    print(f"Simple Linear Model: {'PASS' if test1_result else 'FAIL'}")
    print(f"Matrix Multiplication: {'PASS' if test2_result else 'FAIL'}")
    
    if test1_result and test2_result:
        print("\n✅ All tests passed! ONNX system is working correctly.")
    else:
        print("\n❌ Some tests failed. Check the implementation.")
