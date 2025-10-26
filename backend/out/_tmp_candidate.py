import jax
import jax.numpy as jnp

def forward(x: jnp.ndarray) -> jnp.ndarray:
    """
    Standard-score normalisation along the last axis.

    Args:
        x: jax.numpy array of float32.

    Returns:
        Normalised array with the same shape as x.
    """
    mean = jnp.mean(x, axis=-1, keepdims=True)
    # PyTorch's torch.std uses unbiased=True (ddof=1) by default
    std = jnp.std(x, axis=-1, keepdims=True, ddof=1) + 1e-6
    return (x - mean) / std

def forward_np(x_np):
    """
    NumPy → JAX wrapper

    Args:
        x_np: numpy.ndarray float32

    Returns:
        numpy.ndarray float32 with the same shape as input
    """
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)