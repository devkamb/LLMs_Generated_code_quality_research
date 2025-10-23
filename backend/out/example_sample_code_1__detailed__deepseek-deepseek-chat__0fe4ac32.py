```python
import jax.numpy as jnp
import jax
import numpy as np

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def __init__(self):
        pass

    def forward(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs the matrix multiplication.

        Args:
        A (jnp.ndarray): Input matrix A of shape (N, N).
        B (jnp.ndarray): Input matrix B of shape (N, N).

        Returns:
        jnp.ndarray: Output matrix C of shape (N, N).
        """
        return jnp.matmul(A, B)

N = 2048 * 2

def get_inputs():
    key = jax.random.PRNGKey(0)
    key_A, key_B = jax.random.split(key)
    A = jax.random.uniform(key_A, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(key_B, (N, N), dtype=jnp.float32)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

def forward_np(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    """
    Wrapper for forward function to accept and return numpy arrays.

    Args:
    A_np (np.ndarray): Input matrix A of shape (N, N).
    B_np (np.ndarray): Input matrix B of shape (N, N).

    Returns:
    np.ndarray: Output matrix C of shape (N, N).
    """
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    model = Model()
    C = model.forward(A, B)
    return np.asarray(C, dtype=np.float32)
```