```python
import jax.numpy as jnp
import jax
import numpy as np

def forward(x):
    W = jnp.array([[1.0, -0.5, 0.25],
                   [0.2,  0.8, -0.3],
                   [0.0,  0.6,  0.9]], dtype=jnp.float32)
    b = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)
    y = jnp.dot(x, W) + b
    return jax.nn.relu(y)

def forward_np(x_np):
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)  # deterministic
    return np.asarray(y, dtype=np.float32)

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return []
```