```python
import jax.numpy as jnp
import jax.nn as jnn
import numpy as np
import jax

class Model:
    def forward(self, x):
        return x + jnn.softplus(x - 0.3, beta=1.5, threshold=20.0)

def get_inputs():
    key = jax.random.PRNGKey(8)
    x = jax.random.uniform(key, shape=(2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return []

def forward_np(x_np):
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = Model().forward(x)
    return np.asarray(y, dtype=np.float32)
```