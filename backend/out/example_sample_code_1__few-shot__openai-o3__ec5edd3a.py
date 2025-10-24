import numpy as np
import jax
import jax.numpy as jnp
import jax.nn as jnn

# Fixed parameters (float32)
W = jnp.array([[1.0, -0.5,  0.25],
               [0.2,  0.8, -0.3 ],
               [0.0,  0.6,  0.9 ]], dtype=jnp.float32)
b = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)

def forward(x):
    """
    x : jax.numpy.ndarray with shape (..., 3)
    returns relu(x @ W + b)
    """
    y = jnp.dot(x, W) + b
    return jnn.relu(y)

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)  # deterministic
    return np.asarray(y, dtype=np.float32)