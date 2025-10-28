import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs matrix-vector multiplication (C = A * B).
    """
    def __init__(self):
        pass
    
    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs matrix-vector multiplication.

        Args:
            A: Input matrix of shape (M, K).
            B: Input vector of shape (K, 1).

        Returns:
            Output vector of shape (M, 1).
        """
        return jnp.matmul(A, B)

M = 256 * 8 # 2048
K = 131072 * 8 # 1048576

def get_inputs():
    A = jax.random.uniform(jax.random.PRNGKey(0), (M, K))
    B = jax.random.uniform(jax.random.PRNGKey(1), (K, 1))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed