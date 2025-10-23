```python
import jax
import jax.numpy as jnp
import numpy as np
from typing import Tuple

"""
API Swaps & Pitfalls:
- torch.matmul → jnp.matmul
- torch.Tensor → jnp.ndarray
- nn.Module → Python class with params
- torch.rand → jax.random.uniform
- JAX is functional, so we use pure functions instead of stateful objects
"""

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def __init__(self):
        # No parameters needed for this model
        pass

    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs the matrix multiplication.

        Args:
        A (jnp.ndarray): Input matrix A of shape (N, N).
        B (jnp.ndarray): Input matrix B of shape (N, N).

        Returns:
        jnp.ndarray: Output matrix C of shape (N, N).
        """
        return jnp.matmul(A, B)

# Forward function that accepts numpy arrays
def forward_np(x_np: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    model = Model()
    A, B = x_np
    A_jax = jnp.array(A)
    B_jax = jnp.array(B)
    result = model(A_jax, B_jax)
    return np.array(result)

N = 2048 * 2

def get_inputs():
    key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    A = jax.random.uniform(key1, (N, N))
    B = jax.random.uniform(key2, (N, N))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

# Example usage
if __name__ == "__main__":
    A, B = get_inputs()
    model = Model()
    C = model(A, B)
    print(f"Output shape: {C.shape}")
    
    # Test forward_np
    A_np, B_np = np.array(A), np.array(B)
    C_np = forward_np((A_np, B_np))
    print(f"NumPy output shape: {C_np.shape}")
```