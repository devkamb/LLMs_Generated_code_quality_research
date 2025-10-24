import jax
import jax.numpy as jnp

# Fixed parameters
W = jnp.array([[ 0.4, -0.2, 0.6],
               [-0.1,  0.3, 0.2],
               [ 0.5,  0.1, 0.0]], dtype=jnp.float32)
b = jnp.array([0.05, -0.15, 0.2], dtype=jnp.float32)

def forward(x):
    z = x @ W + b
    return jax.nn.sigmoid(z)

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)