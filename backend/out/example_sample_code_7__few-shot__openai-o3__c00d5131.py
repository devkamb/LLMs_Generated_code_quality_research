import numpy as np
import jax.numpy as jnp
import jax
import jax.nn as jnn

# Fixed, non-trainable bias parameter
_b = jnp.array([0.3, -0.2, 0.1], dtype=jnp.float32)

def forward(x):
    """
    x : jax.numpy array (float32)
    returns: jax.numpy array (float32)
    """
    return jnn.tanh(x + _b)

def forward_np(x_np):
    """
    x_np : numpy.ndarray (float32)
    returns: numpy.ndarray (float32)
    """
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)  # deterministic
    return np.asarray(y, dtype=np.float32)