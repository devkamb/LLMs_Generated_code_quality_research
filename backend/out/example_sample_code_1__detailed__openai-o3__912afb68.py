```python
"""
PyTorch → JAX translation of the provided model.

API swaps & pitfalls
--------------------
torch.rand          → jax.random.uniform (explicit PRNG key required)
torch.matmul        → jax.numpy.matmul
Implicit global RNG → JAX’s functional RNG (keys must be passed/split)
Eager tensors       → JAX’s immutable DeviceArrays (convert to/from NumPy in
                      the adapter `forward_np`)
"""

import jax
import jax.numpy as jnp
import numpy as np

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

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


# ----------------------------------------------------------------------
# Helpers that mirror the original PyTorch utilities
# ----------------------------------------------------------------------
N = 2048 * 2  # same size as the PyTorch version
_model = Model()  # instantiate once

# Deterministic keys to mimic torch.rand's default RNG behavior
_key = jax.random.PRNGKey(0)
_key_A, _key_B = jax.random.split(_key)

def get_inputs():
    """
    Returns two JAX arrays A and B, each uniformly sampled in [0, 1)
    with shape (N, N) and dtype float32.
    """
    A = jax.random.uniform(_key_A, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(_key_B, (N, N), dtype=jnp.float32)
    return [A, B]

def get_init_inputs():
    """
    No special initialization inputs needed (kept for API parity).
    """
    return []

# ----------------------------------------------------------------------
# Public forward helpers
# ----------------------------------------------------------------------
def forward_jax(A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    """Pure JAX forward call."""
    return _model(A, B)

def forward_np(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    """
    NumPy bridge so external callers need not depend on JAX.

    Args:
        A_np: NumPy array with shape (N, N), dtype float32.
        B_np: NumPy array with shape (N, N), dtype float32.

    Returns:
        NumPy array with the same shape/dtype as the output of torch.matmul.
    """
    A = jnp.asarray(A_np)
    B = jnp.asarray(B_np)
    C = forward_jax(A, B)
    return np.array(C)  # move back to host NumPy


# ----------------------------------------------------------------------
# Minimal runnable example
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Generate inputs via the JAX helper for deterministic behavior
    A, B = get_inputs()
    C = forward_jax(A, B)
    print("JAX result:", C.shape, C.dtype)

    # Demonstrate NumPy bridge
    A_np, B_np = A.astype(np.float32), B.astype(np.float32)
    C_np = forward_np(A_np, B_np)
    print("NumPy result:", C_np.shape, C_np.dtype)
```