import numpy as np
import jax
import jax.numpy as jnp

N = 2048 * 2  # Matrix dimension


def forward(x):
    """
    Perform matrix multiplication C = A @ B.

    Args:
        x (tuple): (A, B) where each is a jax.numpy.ndarray of shape (N, N).

    Returns:
        jax.numpy.ndarray: Resulting matrix C of shape (N, N).
    """
    A, B = x
    return jnp.matmul(A, B)


def forward_np(x_np):
    """
    NumPy wrapper for `forward`.

    Args:
        x_np (tuple): (A_np, B_np) where each is a numpy.ndarray float32.

    Returns:
        numpy.ndarray: Output matrix C as float32.
    """
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    A_np, B_np = x_np
    A = jnp.asarray(A_np, dtype=jnp.float32)
    B = jnp.asarray(B_np, dtype=jnp.float32)
    y = forward((A, B))
    return np.asarray(y, dtype=np.float32)


def get_inputs():
    """
    Generate random input matrices.

    Returns:
        list: [A, B] each as numpy.ndarray float32 with shape (N, N).
    """
    A = np.random.rand(N, N).astype(np.float32)
    B = np.random.rand(N, N).astype(np.float32)
    return [A, B]


def get_init_inputs():
    """
    No special initialization inputs needed.
    """
    return []