import jax
import jax.numpy as jnp

class Model:
    """
    Performs 4D tensor-matrix multiplication: 
        C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]

    Args:
        A (jnp.ndarray): Input 4D tensor of shape (b, i, j, l)
        B (jnp.ndarray): Input matrix of shape (l, k)

    Returns:
        jnp.ndarray: Output 4D tensor of shape (b, i, j, k)
    """
    def __init__(self):
        pass

    def __call__(self, A, B):
        """
        Performs the 4D tensor-matrix multiplication.

        Args:
            A (jnp.ndarray): Input 4D tensor of shape (b, i, j, l)
            B (jnp.ndarray): Input matrix of shape (l, k)

        Returns:
            jnp.ndarray: Output 4D tensor of shape (b, i, j, k)
        """
        return jnp.einsum("bijl,lk->bijk", A, B)

# Test code
b = 8
i = 256
j = 512
l = 256
k = 768

def get_inputs():
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    A = jax.random.uniform(key1, (b, i, j, l))
    B = jax.random.uniform(key2, (l, k))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed