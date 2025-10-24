import jax
import jax.numpy as jnp
import numpy as np

# Fixed parameters (no gradients required)
W = jnp.array([[0.5,  0.1, -0.2],
               [0.3,  0.7,  0.4],
               [-0.6, 0.2,  0.9]], dtype=jnp.float32)
b = jnp.array([-0.1, 0.05, 0.0], dtype=jnp.float32)

def forward(x):
    h = jax.nn.tanh(x)
    return jnp.matmul(h, W) + b

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)

def get_inputs():
    key = jax.random.PRNGKey(1)
    x = jax.random.uniform(key, (2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return []