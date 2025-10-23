import jax
import jax.numpy as jnp

def forward(x):
    """
    Performs matrix multiplication C = A @ B.

    Args:
        x: Tuple or list (A, B) where
           A and B are jax.numpy arrays of shape (N, N), dtype float32.

    Returns:
        jax.numpy.ndarray: Resulting matrix C with shape (N, N), dtype float32.
    """
    A, B = x  # unpack inputs
    A = jnp.asarray(A, dtype=jnp.float32)
    B = jnp.asarray(B, dtype=jnp.float32)
    return jnp.matmul(A, B)

def forward_np(x_np):
    """
    NumPy-compatible wrapper for `forward`.

    Args:
        x_np: Tuple (A_np, B_np) containing numpy.ndarray inputs.

    Returns:
        numpy.ndarray output of the matrix multiplication.
    """
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    A_np, B_np = x_np
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    y = forward((A, B))  # deterministic
    return np.asarray(y, dtype=np.float32)