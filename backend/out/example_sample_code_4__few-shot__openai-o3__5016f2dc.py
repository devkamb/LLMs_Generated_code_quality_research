import jax.numpy as jnp
import jax
import jax.nn as jnn

def forward(x):
    return jnn.softmax(2.0 * x - 0.5, axis=-1)

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)