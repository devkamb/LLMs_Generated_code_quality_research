import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def __init__(self):
        pass

    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        """
        Performs the matrix multiplication.

        Args:
            A (jnp.ndarray): Input matrix A of shape (N, N).
            B (jnp.ndarray): Input matrix B of shape (N, N).

        Returns:
            jnp.ndarray: Output matrix C of shape (N, N).
        """
        return jnp.matmul(A, B)


# Matrix size
N = 2048 * 2

def get_inputs():
    A = jax.random.uniform(jax.random.PRNGKey(0), (N, N))
    B = jax.random.uniform(jax.random.PRNGKey(1), (N, N))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed
