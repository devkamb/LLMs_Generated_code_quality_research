import numpy as np
import jax
import jax.numpy as jnp
import jax.nn as jnn

def forward(x):
    """
    x : jax.numpy.ndarray (float32)
    return : jax.numpy.ndarray (float32)
    """
    gate = jnn.sigmoid(x)
    return gate * (x + 0.25)

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)