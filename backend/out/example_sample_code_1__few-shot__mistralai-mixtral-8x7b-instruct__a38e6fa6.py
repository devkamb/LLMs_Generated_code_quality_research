 import jax.numpy as jnp
import jax

class Model:
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def setup(self):
        # No learnable parameters
        return

    def __call__(self, A, B):
        """
        Performs the matrix multiplication.

        Args:
        A (jnp.ndarray): Input matrix A of shape (N, N).
        B (jnp.ndarray): Input matrix B of shape (N, N).

        Returns:
        jnp.ndarray: Output matrix C of shape (N, N).
        """

        return jnp.matmul(A, B)

N = 2048 * 2

def get_inputs(): 
    A = jnp.random.rand(N, N)
    B = jnp.random.rand(N, N)
    return A, B

def get_init_inputs():
    return () # No special initialization inputs needed

def forward_np(x_np):
    import numpy as np, jax, jax.numpy as jnp
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)
