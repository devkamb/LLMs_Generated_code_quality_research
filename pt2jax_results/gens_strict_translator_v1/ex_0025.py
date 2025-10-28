import jax.numpy as jnp
from jax import jit

class Model:
    """
    Simple model that performs a single matrix multiplication (C = A * B)
    """
    def __init__(self):
        pass

    @jit
    def forward(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs matrix multiplication.

        Args:
            A: Input tensor of shape (M, K).
            B: Input tensor of shape (K, N).

        Returns:
            Output tensor of shape (M, N).
        """
        return jnp.matmul(A.T, B.T)

M = 1024 * 2
K = 4096 * 2
N = 2048 * 2

def get_inputs():
    A = jax.random.uniform(jax.random.PRNGKey(0), (K, M))
    B = jax.random.uniform(jax.random.PRNGKey(1), (N, K))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed