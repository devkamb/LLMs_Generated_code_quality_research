```python
import jax.numpy as jnp
import numpy as np
import jax

def forward(x):
    s = jnp.array([1.2, -0.7, 0.5], dtype=jnp.float32)
    b = jnp.array([-0.2, 0.2, 0.0], dtype=jnp.float32)
    return x * s + b

def get_inputs():
    key = jax.random.PRNGKey(7)
    x = jax.random.uniform(key, (2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs(): 
    return []

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = forward(x)
    return np.asarray(y, dtype=np.float32)
```