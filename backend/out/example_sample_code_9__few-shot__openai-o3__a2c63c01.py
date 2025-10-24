import jax.numpy as jnp
import jax

def _softplus(x, beta=1.0, threshold=20.0):
    z = beta * x
    return jnp.where(z > threshold, x, jnp.log1p(jnp.exp(z)) / beta)

def forward(x):
    x = jnp.asarray(x, dtype=jnp.float32)
    return x + _softplus(x - 0.3, beta=1.5, threshold=20.0)

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)