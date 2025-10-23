```python
# JAX translation of the PyTorch square-matmul example
#
# API swaps & pitfalls:
# - torch.Tensor       -> jnp.ndarray
# - torch.matmul       -> jnp.matmul (or jnp.dot for 2D)
# - torch.rand(shape)  -> jax.random.uniform(key, shape)
# - PyTorch has a global RNG; JAX requires explicit PRNGKey and splitting
# - Default PyTorch dtype (float32) matches JAX jnp.float32
# - JAX arrays are immutable; operations are functional

import jax
import jax.numpy as jnp

# Model: pure function performing a single square matrix multiplication
def forward(A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    """
    Performs the matrix multiplication.

    Args:
      A: input matrix of shape (N, N)
      B: input matrix of shape (N, N)

    Returns:
      C: output matrix of shape (N, N)
    """
    return jnp.matmul(A, B)


# Problem size
N = 2048 * 2

# Generate inputs A, B with the same semantics as torch.rand(N, N)
def get_inputs(key: jax.random.PRNGKey) -> tuple[jnp.ndarray, jnp.ndarray]:
    key_a, key_b = jax.random.split(key)
    A = jax.random.uniform(key_a, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(key_b, (N, N), dtype=jnp.float32)
    return A, B

# No special initialization inputs needed
def get_init_inputs() -> tuple[()]:
    return ()


# Minimal runnable example
if __name__ == "__main__":
    # Initialize PRNG
    key = jax.random.PRNGKey(0)
    # Get inputs
    A, B = get_inputs(key)
    # Run model
    C = forward(A, B)
    # Verify output
    print("C.shape:", C.shape)
    print("C.dtype:", C.dtype)
```