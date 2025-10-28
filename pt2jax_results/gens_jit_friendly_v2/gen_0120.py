import jax
import jax.numpy as jnp

def batched_matrix_multiplication(A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    """
    Performs batched matrix multiplication.

    Args:
        A: Input tensor of shape (batch_size, m, k).
        B: Input tensor of shape (batch_size, k, n).

    Returns:
        C: Output tensor of shape (batch_size, m, n).
    """
    return jnp.matmul(A, B)

batch_size = 128
m = 128 * 4
k = 256 * 4
n = 512 * 4

def get_inputs():
    A = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, m, k))
    B = jax.random.uniform(jax.random.PRNGKey(1), (batch_size, k, n))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed