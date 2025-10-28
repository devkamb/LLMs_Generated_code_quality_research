import jax
import jax.numpy as jnp

def model(A, B):
    """
    Performs the matrix multiplication.

    Args:
        A (jnp.ndarray): A 1D array representing the diagonal of the diagonal matrix. Shape: (N,).
        B (jnp.ndarray): A 2D array representing the second matrix. Shape: (N, M).

    Returns:
        jnp.ndarray: The result of the matrix multiplication. Shape: (N, M).
    """
    return jnp.diag(A) @ B

M = 4096
N = 4096

def get_inputs():
    A = jax.random.uniform(jax.random.PRNGKey(0), (N,))
    B = jax.random.uniform(jax.random.PRNGKey(1), (N, M))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed