```python
import jax.numpy as jnp
import jax
import numpy as np

def forward(x):
    W1 = jnp.array([[0.2, -0.1, 0.4],
                   [0.3,  0.5, 0.1],
                   [-0.4, 0.6, 0.2]], dtype=jnp.float32)
    b1 = jnp.array([0.0, 0.1, -0.1], dtype=jnp.float32)
    W2 = jnp.array([[0.1, 0.0, -0.2],
                   [0.3, 0.4,  0.5],
                   [0.2, -0.3, 0.6]], dtype=jnp.float32)
    b2 = jnp.array([0.05, 0.0, -0.05], dtype=jnp.float32)
    
    h = jax.nn.relu(jnp.dot(x, W1) + b1)
    return jnp.dot(h, W2) + b2

def forward_np(x_np):
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)

def get_inputs():
    key = jax.random.PRNGKey(4)
    x = jax.random.uniform(key, (2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return []
```