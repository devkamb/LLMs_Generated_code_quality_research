import jax
import jax.numpy as jnp
import numpy as np

# API swaps & pitfalls:
# - torch.matmul        -> jnp.matmul
# - torch.rand           -> jax.random.uniform (requires explicit PRNGKey & split)
# - nn.Module            -> pure function + jax.jit
# - JAX arrays immutable; JIT needs static shapes/dtypes
# - Converting np <-> JAX: jnp.array(...) and np.array(...)

N = 2048 * 2

# PRNG key for reproducibility
_key = jax.random.PRNGKey(0)

def get_inputs():
    global _key
    _key, k1, k2 = jax.random.split(_key, 3)
    A = jax.random.uniform(k1, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(k2, (N, N), dtype=jnp.float32)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

@jax.jit
def forward(A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    """
    Performs matrix multiplication C = A @ B
    Args:
      A: jnp.ndarray of shape (N, N)
      B: jnp.ndarray of shape (N, N)
    Returns:
      C: jnp.ndarray of shape (N, N)
    """
    return jnp.matmul(A, B)

def forward_np(A_np: np.ndarray, B_np: np.ndarray) -> np.ndarray:
    """
    Adapter to call the JIT-ed forward from NumPy arrays.
    """
    C = forward(jnp.array(A_np, dtype=jnp.float32),
                jnp.array(B_np, dtype=jnp.float32))
    return np.array(C)

# Minimal runnable example
if __name__ == "__main__":
    # Using JAX PRNG inputs
    A, B = get_inputs()
    C = forward(A, B)
    print("JAX forward:", C.shape, C.dtype)

    # Using NumPy adapter
    A_np = np.random.rand(N, N).astype(np.float32)
    B_np = np.random.rand(N, N).astype(np.float32)
    C_np = forward_np(A_np, B_np)
    print("forward_np:", C_np.shape, C_np.dtype)