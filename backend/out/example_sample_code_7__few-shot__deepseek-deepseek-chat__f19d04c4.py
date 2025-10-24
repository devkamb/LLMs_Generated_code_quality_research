```python
import jax.numpy as jnp
import jax
import numpy as np

class Model:
    def __init__(self):
        self.b = jnp.array([0.3, -0.2, 0.1], dtype=jnp.float32)

    def forward(self, x):
        return jax.nn.tanh(x + self.b)

def get_inputs():
    key = jax.random.PRNGKey(6)
    x = jax.random.uniform(key, (2, 3), dtype=jnp.float32)
    return [x]

def get_init_inputs(): return []

def forward_np(x_np):
    import numpy as np, jax.numpy as jnp, jax
    x = jnp.asarray(x_np, dtype=jnp.float32)
    y = Model().forward(x)
    return np.asarray(y, dtype=np.float32)
```