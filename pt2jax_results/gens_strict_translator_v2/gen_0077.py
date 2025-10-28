import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a single matrix multiplication (C = A * B) with irregular shapes
    """
    def __init__(self):
        pass
    
    def forward(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs matrix multiplication of A and B.

        Args:
            A: Input tensor with shape (M, K).
            B: Input tensor with shape (K, N).

        Returns:
            C: Output tensor with shape (M, N).
        """
        return jnp.matmul(A, B)

M = 8205
K = 2949
N = 5921

def get_inputs():
    A = jax.random.uniform(jax.random.PRNGKey(0), (M, K))
    B = jax.random.uniform(jax.random.PRNGKey(1), (K, N))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed