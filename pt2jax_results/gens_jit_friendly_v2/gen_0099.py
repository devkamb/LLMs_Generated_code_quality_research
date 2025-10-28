import jax
import jax.numpy as jnp

def rms_norm(x: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    """
    Applies RMS Normalization to the input tensor.

    Args:
        x (jnp.ndarray): Input tensor of shape (batch_size, num_features, *).

    Returns:
        jnp.ndarray: Output tensor with RMS Normalization applied, same shape as input.
    """
    # Calculate the RMS along the feature dimension
    rms = jnp.sqrt(jnp.mean(x ** 2, axis=1, keepdims=True) + eps)

    # Normalize the input by dividing by the RMS
    return x / rms

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features]