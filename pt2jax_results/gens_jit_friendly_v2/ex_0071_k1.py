import jax
import jax.numpy as jnp

class Model:
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """
    def __init__(self):
        pass

    def forward(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs batched matrix multiplication.

        Args:
            A: Input tensor of shape (batch_size, m, k).
            B: Input tensor of shape (batch_size, k, n).

        Returns:
            C: Output tensor of shape (batch_size, m, n).
        """
        return jnp.einsum('bmk,bkn->bmn', A, B)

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