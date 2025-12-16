import jax
import jax.numpy as jnp

class Model:
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """
    def __init__(self):
        pass

    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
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
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    A = jax.random.uniform(key1, (batch_size, m, k))
    B = jax.random.uniform(key2, (batch_size, k, n))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed