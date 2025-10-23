import jax
import jax.numpy as jnp

N = 2048 * 2

def forward(A, B):
    """
    Performs the matrix multiplication.

    Args:
        A (jnp.ndarray): Input matrix A of shape (N, N).
        B (jnp.ndarray): Input matrix B of shape (N, N).

    Returns:
        jnp.ndarray: Output matrix C of shape (N, N).
    """
    return jnp.matmul(A, B)

def forward_np(A_np, B_np):
    import numpy as np
    import jax
    import jax.numpy as jnp
    # deterministic conversion
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    C = forward(A, B)
    return np.asarray(C, dtype=np.float32)

def get_inputs():
    key = jax.random.PRNGKey(0)
    key_A, key_B = jax.random.split(key)
    A = jax.random.uniform(key_A, (N, N), dtype=jnp.float32)
    B = jax.random.uniform(key_B, (N, N), dtype=jnp.float32)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed