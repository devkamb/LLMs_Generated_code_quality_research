import jax
import jax.numpy as jnp
import jax.nn as jnn

def forward(x):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    std  = jnp.std(x, axis=-1, ddof=1, keepdims=True) + 1e-6
    return (x - mean) / std

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)